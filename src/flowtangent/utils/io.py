import gzip
import itertools
import json
import logging
import os
import string
import warnings

try:
    import orjson
    _HAS_ORJSON = True
except ImportError:
    _HAS_ORJSON = False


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


def serialize_node(obj: Any, _use_numpy_passthrough: bool=False):
    """Recusively serializes FT Modules by saving only deviations from defaults in FT module registry"""
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj

    if isinstance(obj, (jax.Array, np.ndarray)):
        host_arr = np.asarray(obj)
        if _use_numpy_passthrough:
            # 1. 0D arrays (shape == ()) -> .tolist() unboxes to a single Python scalar in O(1)
            #    Wait: keep 0D wrapped in .tolist() so `jnp.asarray(np.asarray(scalar))` restores a 0D array!
            if host_arr.ndim == 0:
                data_payload = host_arr.tolist()
            else:
                # Promote float16 / bfloat16 -> float32 if present
                if host_arr.dtype not in _ORJSON_SAFE_DTYPES:
                    if np.issubdtype(host_arr.dtype, np.floating):
                        host_arr = host_arr.astype(np.float32)
                    elif np.issubdtype(host_arr.dtype, np.signedinteger):
                        host_arr = host_arr.astype(np.int64)
                    elif np.issubdtype(host_arr.dtype, np.unsignedinteger):
                        host_arr = host_arr.astype(np.uint64)

                # Ensure native byte order and C-contiguous memory layout for orjson's Rust slice reader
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
                default_v = default_dict.get(k, _SENTINEL)  #type: ignore
                if default_v is not _SENTINEL and is_equivalent(v, default_v):
                    continue

            state[k] = serialize_node(v, _use_numpy_passthrough)

        return {"__class__": cls.__name__, "state": state}

    if isinstance(obj, list):
        return {"__type__": "list", "data": [serialize_node(i, _use_numpy_passthrough) for i in obj]}
    if isinstance(obj, tuple):
        return {"__type__": "tuple", "data": [serialize_node(i, _use_numpy_passthrough) for i in obj]}
    if isinstance(obj, dict):
        return {"__type__": "dict", "data": {k: serialize_node(v, _use_numpy_passthrough) for k, v in obj.items()}}

    
    name = getattr(obj, "name", str(obj))
    warnings.warn(f"Attempted to save '{name}' with unregistered class {type(obj).__name__}.", UserWarning)
    return {"__type__": "unknown", "data": str(obj)}


def deserialize_node(data):
    """Deserializes FT modules by augmenting class defaults with data saved by serialize_node."""
    if not isinstance(data, dict):
        return data

    # Fast single-lookup dispatch on "__type__" vs "__class__"
    node_type = data.get("__type__")
    if node_type is not None:
        if node_type == "ndarray":
            # C-level NumPy list parser -> single contiguous buffer upload to JAX
            return jnp.asarray(np.asarray(data["data"]))
        if node_type == "list":
            return [deserialize_node(i) for i in data["data"]]
        if node_type == "tuple":
            return tuple(deserialize_node(i) for i in data["data"])
        if node_type == "dict":
            return {k: deserialize_node(v) for k, v in data["data"].items()}
        return data

    cls_name = data.get("__class__")
    if cls_name is not None:
        cls = FLOWTANGENT_REGISTRY.get(cls_name)
        if cls is None:
            raise ValueError(f"Class '{cls_name}' is not registered and cannot be loaded.")

        # Always construct a fresh instance so mutable defaults aren't shared across loads
        try:
            instance = cls()
        except TypeError:
            instance = object.__new__(cls)

        for k, v in data["state"].items():
            object.__setattr__(instance, k, deserialize_node(v))
        return instance

    return data


def save_data(obj: Any, filename: str | Path, compresslevel: int = 2):
    """Saves FT modules to gzipped JSON file (100% compatible with legacy load_data)."""
    file_path = Path(filename).resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        payload = serialize_node(obj, _use_numpy_passthrough=_HAS_ORJSON)

    # Encode full JSON buffer in C/Rust first, then compress in one bulk C-level gzip write
    if _HAS_ORJSON:
        raw_bytes = orjson.dumps(payload, option=orjson.OPT_SERIALIZE_NUMPY)  #type: ignore
    else:
        raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    with gzip.open(file_path, "wb", compresslevel=compresslevel) as f:
        f.write(raw_bytes)

    name = getattr(obj, "name", "")
    print(
        f"Successfully saved {type(obj).__name__} '{name}' to {file_path}"
        if name
        else f"Successfully saved {type(obj).__name__} to {file_path}"
    )


def load_data(filename: str | Path) -> Any:
    """Loads FT modules from gzipped JSON file."""
    with gzip.open(filename, "rb") as f:
        raw_bytes = f.read()

    payload = orjson.loads(raw_bytes) if _HAS_ORJSON else json.loads(raw_bytes)  #type: ignore

    obj = deserialize_node(payload)
    name = getattr(obj, "name", "")
    print(
        f"Successfully loaded {type(obj).__name__} '{name}' from {filename}"
        if name
        else f"Successfully loaded {type(obj).__name__} from {filename}"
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
