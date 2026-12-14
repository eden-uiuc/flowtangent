import gzip
import itertools
import json
import logging
import os
import sys
import string
import warnings
import importlib
from types import ModuleType

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from beartype.typing import Callable

from .base import FLOWTANGENT_REGISTRY, Module, field

# Import our tree utility for checking defaults during serialization
from .tree import is_equivalent

# Optional Packages

try:
    import orjson
    _HAS_ORJSON = True
except ImportError:
    _HAS_ORJSON = False

try:
    from safetensors import safe_open
    from safetensors.numpy import save_file as _st_save_file
    _HAS_SAFETENSORS = True
except ImportError:
    _HAS_SAFETENSORS = False

# ---------------------------------------------------------
# Input/Output Function Decorators
# ---------------------------------------------------------


def inputs(*dependencies: str):
    def decorator(func: Callable):
        func._inputs = set(dependencies)
        return func

    return decorator


def outputs(*outputs: str):
    def decorator(func: Callable):
        func._outputs = set(outputs)
        return func

    return decorator


def parse_io(io_string: str, var_map: dict | Any) -> set:
    io_parts = io_string.split(":")
    io_string = io_parts[0].strip()

    required_keys = [tup[1] for tup in string.Formatter().parse(io_string) if tup[1] is not None]

    if not required_keys:
        return {io_string}

    normalized_map = {}
    for full_key in required_keys:
        safe_key = full_key.replace(".", "___")
        io_string = io_string.replace(f"{{{full_key}}}", f"{{{safe_key}}}")

        parts = full_key.split(".")
        base_key = parts[0]
        attrs = parts[1:]

        base_val = var_map.get(base_key, []) if isinstance(var_map, dict) else getattr(var_map, base_key, [])
        base_list = [base_val] if isinstance(base_val, (str, int, float, bool)) else list(base_val)

        resolved_list = []
        for item in base_list:
            try:
                resolved_item = item
                for attr in attrs:
                    if attr.endswith("()"):
                        resolved_item = getattr(resolved_item, attr[:-2])()
                    else:
                        resolved_item = getattr(resolved_item, attr)
                resolved_list.append(resolved_item)
            except AttributeError:
                raise AttributeError(f"Could not resolve '{'.'.join(attrs)}' on {item}")

        normalized_map[safe_key] = resolved_list

    keys = list(normalized_map.keys())
    value_lists = list(normalized_map.values())

    resolved_paths = set()
    for combination in itertools.product(*value_lists):
        combo_dict = dict(zip(keys, combination))
        resolved_paths.add(io_string.format(**combo_dict))

    return resolved_paths


def jax_path_string(jax_path: tuple) -> str:
    """Converts internal JAX path tuple into standard Python syntax."""
    path_str = ""
    for p in jax_path:
        if hasattr(p, "name"):
            path_str += f".{p.name}"
        elif hasattr(p, "key"):
            path_str += f"['{p.key}']"
        elif hasattr(p, "idx"):
            path_str += f"[{p.idx}]"
    return path_str.lstrip(".")


# ----------------------------------------------------------
# Saving and Loading
# ----------------------------------------------------------


def _ft_root() -> Path:
    """Returns the absolute path to the src/flowtangent directory. Meant for developer internal use only"""
    # .parent steps up from src/flowtangent/utils to src/flowtangent
    return Path(os.path.dirname(os.path.abspath(__file__))).resolve().parent

_DEFAULT_INSTANCE_CACHE: dict[type, tuple[bool, Any]] = {}
_SENTINEL = object()
_ORJSON_SAFE_DTYPES = {
    np.dtype("float32"),
    np.dtype("float64"),
    np.dtype("int8"),
    np.dtype("int16"),
    np.dtype("int32"),
    np.dtype("int64"),
    np.dtype("uint8"),
    np.dtype("uint16"),
    np.dtype("uint32"),
    np.dtype("uint64"),
    np.dtype("bool"),
}
_SAFETENSORS_SAFE_DTYPES = _ORJSON_SAFE_DTYPES | {np.dtype("float16")}

def _get_cached_default(cls: type) -> tuple[bool, Any]:
    cached = _DEFAULT_INSTANCE_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        res = (True, cls())
    except TypeError:
        res = (False, None)
    _DEFAULT_INSTANCE_CACHE[cls] = res
    return res


def _normalize_for_safetensors(host_arr: np.ndarray) -> np.ndarray:
    """Ensures native byte-order, C-contiguity, and safetensors-compatible dtype."""
    if host_arr.dtype not in _SAFETENSORS_SAFE_DTYPES:
        # e.g. jax.numpy.bfloat16 -> promote to float32 for universal safetensors/numpy portability
        if np.issubdtype(host_arr.dtype, np.floating) or host_arr.dtype.name == "bfloat16":
            host_arr = host_arr.astype(np.float32)
        elif np.issubdtype(host_arr.dtype, np.signedinteger):
            host_arr = host_arr.astype(np.int64)
        elif np.issubdtype(host_arr.dtype, np.unsignedinteger):
            host_arr = host_arr.astype(np.uint64)

    if not host_arr.flags.c_contiguous or not host_arr.dtype.isnative:
        host_arr = np.ascontiguousarray(host_arr, dtype=host_arr.dtype.newbyteorder("="))
    return host_arr


def serialize_node(
    obj: Any,
    _use_numpy_passthrough: bool = False,
    _tensor_sink: Optional[dict[str, np.ndarray]] = None,
    _path: str = "root",
):
    """Recursively serializes FT Modules by saving only deviations from defaults in FT module registry."""
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj

    if isinstance(obj, (jax.Array, np.ndarray)):
        host_arr = np.asarray(obj)

        # --- Fast Binary Path: Safetensors Tensor Sink ---
        if _tensor_sink is not None:
            key = _path
            if key in _tensor_sink:
                key = f"{_path}__{len(_tensor_sink)}"
            _tensor_sink[key] = _normalize_for_safetensors(host_arr)
            return {"__type__": "safetensor", "key": key}

        # --- Legacy JSON / orjson Path ---
        if _use_numpy_passthrough:
            if host_arr.ndim == 0:
                data_payload = host_arr.tolist()
            else:
                if host_arr.dtype not in _ORJSON_SAFE_DTYPES:
                    if np.issubdtype(host_arr.dtype, np.floating) or host_arr.dtype.name == "bfloat16":
                        host_arr = host_arr.astype(np.float32)
                    elif np.issubdtype(host_arr.dtype, np.signedinteger):
                        host_arr = host_arr.astype(np.int64)
                    elif np.issubdtype(host_arr.dtype, np.unsignedinteger):
                        host_arr = host_arr.astype(np.uint64)

                if not host_arr.flags.c_contiguous or not host_arr.dtype.isnative:
                    host_arr = np.ascontiguousarray(host_arr, dtype=host_arr.dtype.newbyteorder("="))

                data_payload = host_arr if host_arr.dtype in _ORJSON_SAFE_DTYPES else host_arr.tolist()
        else:
            data_payload = host_arr.tolist()
        return {"__type__": "ndarray", "data": data_payload}

    cls = type(obj)
    if cls.__name__ in FLOWTANGENT_REGISTRY:
        has_default, default_obj = _get_cached_default(cls)
        default_dict = default_obj.__dict__ if has_default else None
        state = {}

        for k, v in obj.__dict__.items():
            if k.startswith("__"):
                continue

            if has_default:
                default_v = default_dict.get(k, _SENTINEL)  # type: ignore
                if default_v is not _SENTINEL and is_equivalent(v, default_v):
                    continue

            child_path = k if _path == "root" else f"{_path}.{k}"
            state[k] = serialize_node(v, _use_numpy_passthrough, _tensor_sink, child_path)

        return {"__class__": cls.__name__, "__module__": cls.__module__, "state": state}

    if isinstance(obj, list):
        return {
            "__type__": "list",
            "data": [
                serialize_node(i, _use_numpy_passthrough, _tensor_sink, f"{_path}.{idx}")
                for idx, i in enumerate(obj)
            ],
        }
    if isinstance(obj, tuple):
        return {
            "__type__": "tuple",
            "data": [
                serialize_node(i, _use_numpy_passthrough, _tensor_sink, f"{_path}.{idx}")
                for idx, i in enumerate(obj)
            ],
        }
    if isinstance(obj, dict):
        return {
            "__type__": "dict",
            "data": {
                k: serialize_node(v, _use_numpy_passthrough, _tensor_sink, f"{_path}.{k}")
                for k, v in obj.items()
            },
        }

    name = getattr(obj, "name", str(obj))
    warnings.warn(f"Attempted to save '{name}' with unregistered class {type(obj).__name__}.", UserWarning)
    return {"__type__": "unknown", "data": str(obj)}

def _resolve_registered_class(cls_name: str, module_hint: Optional[str] = None) -> type:
    """
    Resolves `cls_name` from `FLOWTANGENT_REGISTRY`, lazily importing matching exports
    from `flowtangent`'s `_LAZY_EXPORTS` hierarchy on demand if not yet loaded.
    """
    # 0. Fast path: already imported and registered
    cls = FLOWTANGENT_REGISTRY.get(cls_name)
    if cls is not None:
        return cls

    # 1. Exact module hint path (for checkpoints saved with "__module__")
    if module_hint and module_hint.startswith("flowtangent"):
        try:
            importlib.import_module(module_hint)
            cls = FLOWTANGENT_REGISTRY.get(cls_name)
            if cls is not None:
                return cls
        except ImportError:
            pass

    root_pkg = sys.modules.get("flowtangent")
    if root_pkg is None:
        root_pkg = importlib.import_module("flowtangent")

    # 2. Targeted O(1) lookup across `_LAZY_EXPORTS` dicts without importing unrelated heavy modules
    visited: set[str] = set()

    def _search_lazy_package(pkg: ModuleType, eager_sweep: bool) -> Optional[type]:
        pkg_name = pkg.__name__
        if pkg_name in visited:
            return None
        visited.add(pkg_name)

        lazy_map: dict[str, tuple[str, str | None]] = getattr(pkg, "_LAZY_EXPORTS", {})

        # First check if `cls_name` itself is a direct lazy hoist on `pkg`!
        if cls_name in lazy_map or hasattr(pkg, "__getattr__"):
            try:
                getattr(pkg, cls_name)
                if cls_name in FLOWTANGENT_REGISTRY:
                    return FLOWTANGENT_REGISTRY[cls_name]
            except AttributeError:
                pass

        # Next inspect child submodules declared in `_LAZY_EXPORTS` (e.g. ".models", ".data")
        for export_name, (rel_mod, attr_name) in lazy_map.items():
            # Skip pure plotting dependencies during fallback unless eager_sweep is requested
            if not eager_sweep and "plot" in rel_mod:
                continue

            if attr_name is None:
                # `export_name` is a lazy submodule alias (like "models" -> ".models")
                submod = getattr(pkg, export_name)
                if cls_name in FLOWTANGENT_REGISTRY:
                    return FLOWTANGENT_REGISTRY[cls_name]
                if isinstance(submod, ModuleType):
                    found = _search_lazy_package(submod, eager_sweep=eager_sweep)
                    if found is not None:
                        return found
            elif eager_sweep:
                # Force-trigger remaining lazy class hoists inside `pkg`
                getattr(pkg, export_name)
                if cls_name in FLOWTANGENT_REGISTRY:
                    return FLOWTANGENT_REGISTRY[cls_name]

        return FLOWTANGENT_REGISTRY.get(cls_name)

    # Pass 1: Check direct hoists + recurse into lazy subpackages (skipping `plots`)
    cls = _search_lazy_package(root_pkg, eager_sweep=False)
    if cls is not None:
        return cls

    # Pass 2: Full exhaustive sweep across all remaining `_LAZY_EXPORTS` & `dir(root_pkg)`
    visited.clear()
    cls = _search_lazy_package(root_pkg, eager_sweep=True)
    if cls is not None:
        return cls

    for name in dir(root_pkg):
        if not name.startswith("_"):
            getattr(root_pkg, name)
            if cls_name in FLOWTANGENT_REGISTRY:
                return FLOWTANGENT_REGISTRY[cls_name]

    raise ValueError(f"Class '{cls_name}' is not registered in FlowTangent and cannot be loaded.")

def deserialize_node(data: Any, _tensor_source: Optional[dict[str, jax.Array]] = None):
    """Deserializes FT modules by augmenting class defaults with data saved by serialize_node."""
    if not isinstance(data, dict):
        return data

    node_type = data.get("__type__")
    if node_type is not None:
        if node_type == "safetensor":
            if _tensor_source is None:
                raise ValueError("Encountered safetensor leaf without a loaded `_tensor_source` buffer.")
            return _tensor_source[data["key"]]
        if node_type == "ndarray":
            return jnp.asarray(np.asarray(data["data"]))
        if node_type == "list":
            return [deserialize_node(i, _tensor_source) for i in data["data"]]
        if node_type == "tuple":
            return tuple(deserialize_node(i, _tensor_source) for i in data["data"])
        if node_type == "dict":
            return {k: deserialize_node(v, _tensor_source) for k, v in data["data"].items()}
        return data

    cls_name = data.get("__class__")
    if cls_name is not None:
        cls = _resolve_registered_class(cls_name, data.get("__module__"))
        if cls is None:
            raise ValueError(f"Class '{cls_name}' is not registered and cannot be loaded.")

        try:
            instance = cls()
        except TypeError:
            instance = object.__new__(cls)

        for k, v in data["state"].items():
            object.__setattr__(instance, k, deserialize_node(v, _tensor_source))
        return instance

    return data


def save_data(
    obj: Any,
    filename: str | Path,
    safetensors: bool = True,
    compresslevel: int = 2,
) -> Path:
    """
    Saves FT modules to `.safetensors` (default, compact binary + JSON metadata header)
    or legacy gzipped JSON (`safetensors=False`).
    """
    file_path = Path(filename)
    # Respect explicit legacy extensions (.json.gz / .gz) if caller didn't rename the path,
    # or auto-append .safetensors when no extension was provided.
    if safetensors and file_path.suffix == "":
        file_path = file_path.with_suffix(".safetensors")
    file_path = file_path.resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if safetensors:
        if not _HAS_SAFETENSORS:
            raise ImportError(
                "Saving with `safetensors=True` requires the `safetensors` package (`pip install safetensors`). "
                "Install it or pass `safetensors=False` for gzipped JSON."
            )

        tensors: dict[str, np.ndarray] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            skeleton = serialize_node(obj, _use_numpy_passthrough=False, _tensor_sink=tensors)

        # safetensors requires at least one tensor buffer in the file body
        if not tensors:
            tensors["__ft_empty__"] = np.empty((0,), dtype=np.float32)

        skeleton_str = (
            orjson.dumps(skeleton).decode("utf-8")  # type: ignore
            if _HAS_ORJSON
            else json.dumps(skeleton, separators=(",", ":"))
        )
        has_f64 = any(arr.dtype == np.float64 for arr in tensors.values())
        metadata = {
            "format": "flowtangent",
            "root_class": type(obj).__name__,
            "has_float64": "true" if has_f64 else "false",
            "ft_skeleton": skeleton_str,
        }
        _st_save_file(tensors, str(file_path), metadata=metadata)
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            payload = serialize_node(obj, _use_numpy_passthrough=_HAS_ORJSON)

        if _HAS_ORJSON:
            raw_bytes = orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY)  # type: ignore
        else:
            raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

        with gzip.open(file_path, "wb", compresslevel=compresslevel) as f:
            f.write(raw_bytes)

    name = getattr(obj, "name", "")
    fmt_tag = "safetensors" if safetensors else "gzip-json"
    print(
        f"Successfully saved {type(obj).__name__} '{name}' ({fmt_tag}) to {file_path}"
        if name
        else f"Successfully saved {type(obj).__name__} ({fmt_tag}) to {file_path}"
    )
    return file_path


def load_data(filename: str | Path, safetensors: Optional[bool] = None) -> Any:
    """
    Loads FT modules from `.safetensors` or gzipped JSON.
    When `safetensors=None` (default), auto-detects the format from the file's magic bytes!
    """
    file_path = Path(filename).resolve()
    if not file_path.exists() and file_path.suffix == "" and file_path.with_suffix(".safetensors").exists():
        file_path = file_path.with_suffix(".safetensors")

    # Auto-detect gzip magic bytes (0x1f 0x8b) vs safetensors binary header
    if safetensors is None:
        with open(file_path, "rb") as f_probe:
            magic = f_probe.read(2)
        use_st = magic != b"\x1f\x8b" and file_path.suffix != ".json"
    else:
        use_st = safetensors

    if use_st:
        if not _HAS_SAFETENSORS:
            raise ImportError(
                f"Loading '{file_path.name}' requires `safetensors` (`pip install safetensors`)."
            )

        tensors: dict[str, jax.Array] = {}
        with safe_open(str(file_path), framework="np") as f:
            metadata = f.metadata() or {}
            if "ft_skeleton" not in metadata:
                raise ValueError(
                    f"'{file_path}' is a valid safetensors file, but lacks FlowTangent's `ft_skeleton` header."
                )
            if metadata.get("has_float64") == "true" and not jax.config.jax_enable_x64:
                warnings.warn(
                    f"'{file_path.name}' contains float64 weights, while `jax_enable_x64` is currently False. "
                    "Arrays will be downcast to float32; enable x64 before loading if Cholesky precision is required.",
                    UserWarning,
                )
            for k in f.keys():
                if k != "__ft_empty__":
                    tensors[k] = jnp.asarray(f.get_tensor(k))

        raw_skel = metadata["ft_skeleton"]
        payload = orjson.loads(raw_skel) if _HAS_ORJSON else json.loads(raw_skel)  # type: ignore
        obj = deserialize_node(payload, _tensor_source=tensors)
    else:
        with gzip.open(file_path, "rb") as f:
            raw_bytes = f.read()
        payload = orjson.loads(raw_bytes) if _HAS_ORJSON else json.loads(raw_bytes)  # type: ignore
        obj = deserialize_node(payload)

    name = getattr(obj, "name", "")
    print(
        f"Successfully loaded {type(obj).__name__} '{name}' from {file_path}"
        if name
        else f"Successfully loaded {type(obj).__name__} from {file_path}"
    )
    return obj


# ----------------------------------------------------------
# Logging
# ----------------------------------------------------------


class JAXCompileFilter(logging.Filter):
    """
    Filter for only logging a whitelist of particular functions to skip basic primitives/lower level functions.
    Primarily used for debugging or benchmarking.
    """

    def __init__(self, name: str = "", whitelist: Optional[tuple[str]] = None) -> None:
        super().__init__(name)
        self.whitelist = whitelist

    def filter(self, record):
        msg = record.getMessage()

        # 1. Identify if this is a compilation/tracing log
        is_compile_log = any(
            keyword in msg
            for keyword in ["Compiling", "tracing + transforming", "Finished jaxpr to MLIR", "Finished XLA compilation"]
        )

        # If it is a compile log, apply whitelist & formatting
        if is_compile_log and self.whitelist is not None:
            # Block it if it's not the main solve
            if not any([f"jit({w})" in msg for w in self.whitelist]):
                return False

            # If it is the main solve, truncate the massive PyTree dump
            if "with global shapes and types" in msg:
                parts = msg.split("with global shapes and types")
                prefix = parts[0] + "with global shapes and types"
                suffix = parts[1][:30] if len(parts) > 1 else ""

                record.msg = f"{prefix} {suffix} ... [PyTree Truncated]"
                record.args = ()

            return True

        # If it's NOT a compile log (e.g., GPU memory warning), let it through untouched
        return True


class LoggingSettings(Module):
    handle: Optional[str] = field(None, static=True)
    log_dir: Optional[str | Path] = field(None, static=True)

    format_string: str = field("[%(asctime)s] - %(levelname)s - %(message)s", static=True)
    date_format: str = field("%Y-%m-%d %H:%M:%S", static=True)
    stream_ouput: bool = field(False, static=True)
    jax_logging: bool = field(False, static=True)
    jax_compile_whitelist: Optional[tuple[str]] = field(None, static=True)

    def setup_logger(self, handle: Optional[str] = None) -> None:
        if self.log_dir is None and not self.stream_ouput:
            return
        else:
            if handle is None and self.handle is None:
                log_handle = "flowtangent"
            else:
                log_handle = handle if handle is not None else self.handle
            logger = logging.getLogger(log_handle)
            formatter = logging.Formatter(self.format_string)
            handlers = []

            if self.stream_ouput:
                sh = logging.StreamHandler()
                sh.setLevel(logging.INFO)
                sh.setFormatter(formatter)
                handlers.append(sh)

            if self.log_dir is not None:
                log_dir = Path(self.log_dir)
                log_dir.mkdir(parents=True, exist_ok=True)
                timestamp = datetime.now().strftime(self.date_format).replace(" ", "_").replace(":", "-")
                logfile = log_dir / f"main_{timestamp}.log"
                fh = logging.FileHandler(logfile)
                fh.setLevel(logging.INFO)
                fh.setFormatter(formatter)
                handlers.append(fh)

            for h in handlers:
                logger.addHandler(h)

            if self.jax_logging:
                jl = logging.getLogger("jax")
                jl.propagate = False
                jl.handlers.clear()
                j_filter = JAXCompileFilter("jax_compile_filter", self.jax_compile_whitelist)

                for h in handlers:
                    h.addFilter(j_filter)
                    jl.addHandler(h)

                if getattr(jax.config, "jax_log_compiles", False):
                    jl.setLevel(logging.INFO)
                else:
                    jl.setLevel(logging.WARNING)

            return
