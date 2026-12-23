import dataclasses
import functools
import gzip
import importlib
import inspect
import itertools
import json
import logging
import os
import string
import sys
import warnings
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

import equinox as eqx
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


def inputs(*dependencies: str) -> Callable[[Callable], Callable]:
    """Annotate a callable with the PyTree path templates it reads as inputs.

    Attaches an ``_inputs`` set directly onto the decorated callable so downstream
    DAG builders and dependency resolvers can inspect accessed PyTree addresses
    via :func:`parse_io`.

    ### Usage Example
    ```python
    from flowtangent.utils.io import inputs


    @inputs(
        "state.freestream.mach",
        "system.wing.span",
    )
    def compute_aspect_ratio(state, system, settings):
        return state
    ```

    Args:
        *dependencies (str): Variable number of static or format-templated PyTree
            address strings read by the decorated function.

    Returns:
        Callable[[Callable], Callable]: Decorator attaching ``_inputs = set(dependencies)``
            to the target callable and returning it unchanged.
    """

    def decorator(func: Callable):
        func._inputs = set(dependencies)
        return func

    return decorator


def outputs(*outputs: str) -> Callable[[Callable], Callable]:
    """Annotate a callable with the PyTree path templates it writes or mutates.

    Attaches an ``_outputs`` set directly onto the decorated callable so downstream
    execution graphs can track state mutations and resolve producer-consumer edges
    via :func:`parse_io`.

    ### Usage Example
    ```python
    from flowtangent.utils.io import outputs


    @outputs("aero.cl", "aero.cd")
    def update_polars(state):
        return state
    ```

    Args:
        *outputs (str): Variable number of static or format-templated PyTree
            address strings produced by the decorated function.

    Returns:
        Callable[[Callable], Callable]: Decorator attaching ``_outputs = set(outputs)``
            to the target callable and returning it unchanged.
    """

    def decorator(func: Callable):
        func._outputs = set(outputs)
        return func

    return decorator


def parse_io(io_string: str, var_map: dict | Any) -> set:
    """Expand a templated I/O PyTree address string against a context mapping or object.

    Strips optional trailing ``:type`` or metadata suffixes, extracts ``{placeholder}``
    fields (supporting dotted attribute/zero-arg method chains such as ``{comp.name}``
    or ``{comp.label()}``), and evaluates the Cartesian product across sequence-valued
    variables to materialize concrete PyTree path strings.

    ### Process Architecture
    1. **Prefix & field extraction:** Strip any colon-delimited suffix from ``io_string``
       and parse format fields via ``string.Formatter``; return ``{io_string}`` early
       when no placeholders exist.
    2. **Dotted chain resolution:** Look up each base variable in ``var_map`` (via dict
       key or attribute), normalize scalars into single-element lists, and traverse any
       chained attributes or ``()`` zero-argument method calls on each element.
    3. **Cartesian path expansion:** Form ``itertools.product`` across all resolved
       placeholder lists and format each combination into a deduplicated set of paths.

    ### Usage Example
    ```python
    from flowtangent.utils.io import parse_io

    paths = parse_io(
        "surfaces.{wing}.{side}.cl:float",
        {"wing": ["main", "tail"], "side": "left"},
    )
    assert paths == {"surfaces.main.left.cl", "surfaces.tail.left.cl"}
    ```

    Args:
        io_string (str): Static or ``str.format``-templated PyTree path specification,
            optionally followed by a ``:`` metadata suffix.
        var_map (dict | Any): Dictionary or object supplying scalar or iterable values
            for the base placeholder identifiers in ``io_string``.

    Returns:
        set[str]: Deduplicated set of concrete PyTree path strings after expanding all
            placeholder combinations.

    Raises:
        AttributeError: If a dotted attribute or ``()`` method chain on a placeholder
            cannot be resolved on an element resolved from ``var_map``.
        TypeError: If a non-scalar base value resolved from ``var_map`` is not iterable.
    """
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
            except AttributeError as e:
                raise AttributeError(f"Could not resolve '{'.'.join(attrs)}' on {item}") from e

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
    """Returns the absolute path to the src/flowtangent directory. Meant for developer internal use only."""
    # .parent steps up from src/flowtangent/utils to src/flowtangent
    return Path(os.path.dirname(os.path.abspath(__file__))).resolve().parent


_DEFAULT_INSTANCE_CACHE: dict[type, tuple[bool, Any]] = {}
_SENTINEL = object()
_USE_CLASS_DEFAULT = object()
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


def _populate_missing_defaults(instance: Any, cls: type, set_keys: set[str]) -> None:
    """Fills unset declared dataclass fields using field defaults or matching `__init__` defaults."""
    if not dataclasses.is_dataclass(cls):
        return

    init_defaults: dict[str, Any] = {}
    try:
        sig = inspect.signature(cls.__init__)
        init_defaults = {
            name: p.default
            for name, p in sig.parameters.items()
            if name != "self" and p.default is not inspect.Parameter.empty
        }
    except (TypeError, ValueError):
        pass

    for f in dataclasses.fields(cls):
        if f.name in set_keys or hasattr(instance, f.name):
            continue
        if f.default is not dataclasses.MISSING:
            object.__setattr__(instance, f.name, f.default)
        elif f.default_factory is not dataclasses.MISSING:
            object.__setattr__(instance, f.name, f.default_factory())
        elif f.name in init_defaults:
            object.__setattr__(instance, f.name, init_defaults[f.name])


def _get_cached_default(cls: type) -> tuple[bool, Any]:
    cached = _DEFAULT_INSTANCE_CACHE.get(cls)
    if cached is not None:
        return cached
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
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


def _is_importable_callable(fn: Any) -> bool:
    """True if `fn` is a top-level named function/callable importable by module + qualname."""
    mod_name = getattr(fn, "__module__", None)
    qual_name = getattr(fn, "__qualname__", None)
    if not mod_name or not qual_name or mod_name == "__main__":
        return False
    if "<locals>" in qual_name or "<lambda>" in qual_name:
        return False
    try:
        mod = importlib.import_module(mod_name)
        target = mod
        for part in qual_name.split("."):
            target = getattr(target, part)
        return target is fn
    except Exception:
        return False


def serialize_node(
    obj: Any,
    _use_numpy_passthrough: bool = False,
    _tensor_sink: Optional[dict[str, np.ndarray]] = None,
    _path: str = "root",
):
    """Recursively serializes FT Modules by saving only deviations from defaults in FT module registry."""
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj

    if isinstance(obj, np.dtype):
        return {"__type__": "dtype", "name": obj.name}

    # Handle non-Module callables (activations, partial functions, closures)
    if callable(obj) and not isinstance(obj, eqx.Module):
        # 1. functools.partial of an importable function
        if isinstance(obj, functools.partial) and _is_importable_callable(obj.func):
            return {
                "__type__": "partial",
                "func": serialize_node(obj.func, _use_numpy_passthrough, _tensor_sink, f"{_path}.__func__"),
                "args": [
                    serialize_node(a, _use_numpy_passthrough, _tensor_sink, f"{_path}.__arg{i}__")
                    for i, a in enumerate(obj.args)
                ],
                "keywords": {
                    k: serialize_node(v, _use_numpy_passthrough, _tensor_sink, f"{_path}.{k}")
                    for k, v in (obj.keywords or {}).items()
                },
            }

        # 2. Top-level importable function (e.g., jax.nn.gelu, jnp.tanh) — zero registry needed!
        if _is_importable_callable(obj):
            return {
                "__type__": "callable",
                "module": obj.__module__,
                "qualname": obj.__qualname__,
            }

        # 3. Closure / lambda / runtime callback -> tell deserializer to use class default
        warnings.warn(
            f"Skipping unserializable dynamic callable {obj!r}; field will fall back to class default on load.",
            UserWarning,
            stacklevel=2,
        )
        return {"__type__": "class_default", "repr": repr(obj)}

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
                serialize_node(i, _use_numpy_passthrough, _tensor_sink, f"{_path}.{idx}") for idx, i in enumerate(obj)
            ],
        }
    if isinstance(obj, tuple):
        return {
            "__type__": "tuple",
            "data": [
                serialize_node(i, _use_numpy_passthrough, _tensor_sink, f"{_path}.{idx}") for idx, i in enumerate(obj)
            ],
        }
    if isinstance(obj, dict):
        return {
            "__type__": "dict",
            "data": {
                k: serialize_node(v, _use_numpy_passthrough, _tensor_sink, f"{_path}.{k}") for k, v in obj.items()
            },
        }

    name = getattr(obj, "name", repr(obj))
    warnings.warn(
        f"Attempted to save '{name}' with unregistered class `{type(obj).__name__}`; "
        f"field will fall back to class default on load.",
        UserWarning,
        stacklevel=2,
    )
    return {"__type__": "unknown", "data": str(obj)}


def _resolve_registered_class(cls_name: str, module_hint: Optional[str] = None) -> type:
    """Resolves `cls_name` from `FLOWTANGENT_REGISTRY`, lazily importing matching exports from `flowtangent`'s `_LAZY_EXPORTS` hierarchy on demand if not yet loaded."""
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
        if node_type == "dtype":
            return np.dtype(data["name"])
        if node_type == "list":
            items = [deserialize_node(i, _tensor_source) for i in data["data"]]
            return [i for i in items if i is not _USE_CLASS_DEFAULT]
        if node_type == "tuple":
            items = [deserialize_node(i, _tensor_source) for i in data["data"]]
            return tuple(i for i in items if i is not _USE_CLASS_DEFAULT)
        if node_type == "dict":
            out = {}
            for k, v in data["data"].items():
                val = deserialize_node(v, _tensor_source)
                if val is not _USE_CLASS_DEFAULT:
                    out[k] = val
            return out
        if node_type == "callable":
            # Guard with .get() in case a handmade/older dict lacks qualname
            mod_name = data.get("module")
            qual_name = data.get("qualname") or data.get("name")
            if mod_name and qual_name:
                try:
                    target: Any = importlib.import_module(mod_name)
                    for part in qual_name.split("."):
                        target = getattr(target, part)
                    return target
                except Exception as exc:
                    warnings.warn(
                        f"Could not re-import callable '{mod_name}.{qual_name}' ({exc}); falling back to class default.",  # noqa: E501
                        UserWarning,
                        stacklevel=2,
                    )
            return _USE_CLASS_DEFAULT
        if node_type == "partial":
            func = deserialize_node(data["func"], _tensor_source)
            if func is _USE_CLASS_DEFAULT or not callable(func):
                return _USE_CLASS_DEFAULT
            args = [deserialize_node(a, _tensor_source) for a in data.get("args", [])]
            keywords = {k: deserialize_node(v, _tensor_source) for k, v in data.get("keywords", {}).items()}
            if any(a is _USE_CLASS_DEFAULT for a in args) or any(v is _USE_CLASS_DEFAULT for v in keywords.values()):
                return _USE_CLASS_DEFAULT
            return functools.partial(func, *args, **keywords)
        if node_type in ("class_default", "unknown"):
            # Both new unserializable closures ("class_default") AND legacy checkpoints ("unknown")
            # cleanly defer to the class's default attribute value instead of injecting a raw dict/str!
            return _USE_CLASS_DEFAULT
        return data

    cls_name = data.get("__class__")
    if cls_name is not None:
        cls = _resolve_registered_class(cls_name, data.get("__module__"))
        if cls is None:
            raise ValueError(f"Class '{cls_name}' is not registered and cannot be loaded.")

        used_raw_new = False
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                instance = cls()
        except TypeError:
            instance = object.__new__(cls)
            used_raw_new = True

        set_keys: set[str] = set()
        for k, v in data["state"].items():
            val = deserialize_node(v, _tensor_source)
            if val is _USE_CLASS_DEFAULT:
                # If `cls()` succeeded, `instance` already holds the live default for `k`—do not overwrite it!
                continue
            object.__setattr__(instance, k, val)
            set_keys.add(k)

        if used_raw_new:
            _populate_missing_defaults(instance, cls, set_keys)

        return instance

    return data


def save_data(
    obj: Any,
    filename: str | Path,
    safetensors: bool = True,
    compresslevel: int = 2,
) -> Path:
    """Saves FT modules to `.safetensors or gzipped JSON."""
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
    """Loads FT modules from `.safetensors` or gzipped JSON."""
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
            raise ImportError(f"Loading '{file_path.name}' requires `safetensors` (`pip install safetensors`).")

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
    """Filter JAX compilation logs by a function whitelist and truncate verbose PyTree dumps.

    Inspects ``logging.LogRecord`` payloads emitted during JAX JIT tracing, MLIR
    lowering, and XLA compilation. When ``whitelist`` is configured, drops compilation
    records whose message does not match ``jit(<entry>)`` for at least one whitelisted
    name and truncates trailing ``with global shapes and types`` PyTree shape dumps
    in place while passing non-compilation warnings and errors through unchanged.

    ### Process Architecture
    1. **Compile-record detection:** Match formatted messages against JAX tracing and
       XLA compilation keywords; pass non-compilation records immediately.
    2. **Whitelist gating:** Reject compilation records lacking a ``jit(<name>)`` match
       when ``self.whitelist`` is provided.
    3. **PyTree payload truncation:** Shorten ``with global shapes and types`` suffixes
       to 30 characters and clear ``record.args`` so downstream formatters emit compact
       single-line summaries.

    ### Usage Example
    ```python
    import logging
    from flowtangent.utils.io import JAXCompileFilter

    log_filter = JAXCompileFilter("jax_compile_filter", whitelist=("solve_step",))
    logging.getLogger("jax").addFilter(log_filter)
    ```

    Attributes:
        name (str): Standard ``logging.Filter`` logger-hierarchy prefix inherited from
            the base class. Defaults to ``""``.
        whitelist (Optional[tuple[str, ...]]): Optional tuple of JIT-compiled function
            names allowed through the filter; permits all compilation records without
            truncation when ``None``. Defaults to ``None``.

    Args:
        name (str): Logger name filter prefix passed to ``logging.Filter.__init__``.
            Defaults to ``""``.
        whitelist (Optional[tuple[str, ...]]): Function identifiers matched as
            ``jit(<name>)`` inside JAX compile messages. Defaults to ``None``.
    """

    def __init__(self, name: str = "", whitelist: Optional[tuple[str, ...]] = None) -> None:
        """Initialize the JAX compilation filter with an optional function whitelist.

        Args:
            name (str): Logger name prefix passed to ``logging.Filter``. Defaults to ``""``.
            whitelist (Optional[tuple[str, ...]]): Tuple of whitelisted JIT function names,
                or ``None`` to allow all compile logs. Defaults to ``None``.
        """
        super().__init__(name)
        self.whitelist = whitelist

    def filter(self, record: logging.LogRecord):
        """Evaluate whether ``record`` should be emitted and truncate verbose PyTree dumps.

        Args:
            record (logging.LogRecord): Candidate log record intercepted from a logger or
                handler; ``record.msg`` and ``record.args`` may be mutated in place when
                truncating whitelisted PyTree type dumps.

        Returns:
            bool: ``True`` if the record should be emitted, ``False`` if suppressed by
                ``self.whitelist``.
        """
        if not record.name.startswith("jax"):
            return True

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
    """Static Equinox configuration container for FlowTangent and JAX runtime logging.

    Encapsulates console-stream and timestamped file-handler settings inside an
    immutable ``Module`` PyTree with static leaves, optionally routing and filtering
    ``"jax"`` compilation logs through ``JAXCompileFilter``.

    ### Process Architecture
    1. **Early exit & handle resolution:** Return immediately when both ``log_dir`` and
       ``stream_output`` are disabled; otherwise resolve the target logger name from the
       explicit ``handle`` argument, ``self.handle``, or ``"flowtangent"``.
    2. **Handler construction:** Attach ``INFO``-level ``StreamHandler`` and/or
       timestamped ``FileHandler`` instances formatted with ``self.format_string``.
    3. **JAX compiler log routing:** When ``jax_logging=True``, isolate the ``"jax"``
       logger, attach ``JAXCompileFilter`` with ``jax_compile_whitelist``, and match the
       log level to ``jax.config.jax_log_compiles``.

    ### Usage Example
    ```python
    from flowtangent.utils.io import LoggingSettings

    cfg = LoggingSettings(
        handle="flowtangent.opt", stream_output=True, jax_logging=False
    )
    cfg.setup_logger()
    ```

    Attributes:
        handle (Optional[str]): Default logger namespace passed to ``logging.getLogger``;
            falls back to ``"flowtangent"`` when ``None``. Defaults to ``None``.
        log_dir (Optional[str | Path]): Directory path where timestamped ``main_<ts>.log``
            files are created; disables file logging when ``None``. Defaults to ``None``.
        format_string (str): Standard ``logging.Formatter`` record template string.
            Defaults to ``"[%(asctime)s] - %(levelname)s - %(message)s"``.
        date_format (str): ``strftime`` pattern used to format log filename timestamps.
            Defaults to ``"%Y-%m-%d %H:%M:%S"``.
        stream_output (bool): Attach a console ``logging.StreamHandler`` at ``INFO`` level
            when ``True``. Defaults to ``False``.
        jax_logging (bool): Intercept the ``"jax"`` logger and apply ``JAXCompileFilter``
            across active handlers when ``True``. Defaults to ``False``.
        jax_compile_whitelist (Optional[tuple[str]]): Optional tuple of function or module
            substrings permitted through ``JAXCompileFilter``. Defaults to ``None``.
    """

    handle: Optional[str] = field(None, static=True)
    log_dir: Optional[str | Path] = field(None, static=True)

    format_string: str = field("[%(asctime)s] - %(levelname)s - %(message)s", static=True)
    date_format: str = field("%Y-%m-%d %H:%M:%S", static=True)
    stream_output: bool = field(False, static=True)
    jax_logging: bool = field(False, static=True)
    jax_compile_whitelist: Optional[tuple[str, ...]] = field(None, static=True)

    def setup_logger(self, handle: Optional[str] = None) -> None:
        """Configure and attach stream/file handlers for FlowTangent and optional JAX logs.

        Creates ``self.log_dir`` on disk if configured, attaches ``INFO``-level handlers
        to the resolved logger, and wires ``JAXCompileFilter`` onto the ``"jax"`` logger
        when ``self.jax_logging`` is enabled.

        ### Usage Example
        ```python
        from flowtangent.utils.io import LoggingSettings

        LoggingSettings(stream_output=True).setup_logger(handle="flowtangent.io")
        ```

        Args:
            handle (Optional[str]): Optional logger name overriding ``self.handle`` for
                this setup call; defaults to ``self.handle`` or ``"flowtangent"`` when
                both are ``None``. Defaults to ``None``.

        Raises:
            OSError: If ``self.log_dir`` is set and directory or log-file creation fails.
        """
        if self.log_dir is None and not self.stream_output:
            return
        else:
            if handle is None and self.handle is None:
                log_handle = "flowtangent"
            else:
                log_handle = handle if handle is not None else self.handle
            logger = logging.getLogger(log_handle)
            logger.propagate = False
            for old_h in list(logger.handlers):
                logger.removeHandler(old_h)
                old_h.close()

            formatter = logging.Formatter(self.format_string, datefmt=self.date_format)
            handlers: list[logging.Handler] = []

            if self.stream_output:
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

                jl.setLevel(logging.INFO if getattr(jax.config, "jax_log_compiles", False) else logging.WARNING)

            return
