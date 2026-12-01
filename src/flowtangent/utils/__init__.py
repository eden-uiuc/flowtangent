# src/flowtangent/utils/__init__.py
"""Utility functions and backend configuration for FlowTangent.

This package provides core system utilities, numerical environment setup,
and JAX cache initialization required for the framework's core processes.
"""

from typing import TYPE_CHECKING
from .._boot import bind_lazy_exports

# 1. Base / Syntax
from .backend import configure_environment
from .base import (
    null_step,
    field,
    static_field,
    method_field,
    private_field,
    empty_array,
    Module,
)

from . import backend, base, typing

# Don't load data/torch until you need to
if TYPE_CHECKING:
    from . import data
    from .data import Dataset, DataLoader

# 2. PyTree Facade
from .tree import (
    TreePath,
    Partial,
    update,
    get_actual_path,
    get_target,
    get_parent_target,
    get_all_targets,
    get_all_parents,
    is_equivalent,
    compute_tree_delta,
    apply_tree_delta,
    id_partition,
    inspect_leaves,
    scan_for_invalid_JAX_types,
    ArraySlice,
    # Upstream JAX/Equinox
    tree_map,
    tree_flatten,
    tree_unflatten,
    tree_leaves,
    tree_map_with_path,
    tree_flatten_with_path,
    partition,
    combine,
    is_array,
    is_array_like,
)



# 3. I/O and Serialization
from .io import (
    inputs,
    outputs,
    parse_io,
    jax_path_string,
    save_data,
    load_data,
    LoggingSettings,
)

# 4. Math and Display
from .display import format_array, MERMAID_STYLES
from .math import cubic_spline_blender

# 5. JAX Typing
from .typing import (
    ScalarFloat,
    ScalarInt,
    ScalarBool,
    TimeScalar,
    TimeVector3,
    TreePathLike,
)

_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "data": (".data", None),
    "LatentDataLoader": (".data", "LatentDataLoader"),
    "DataLoader": (".data", "DataLoader"),
}

__all__ = [
    "backend",
    "base",
    "typing",
    "null_step",
    "field",
    "static_field",
    "method_field",
    "private_field",
    "empty_array",
    "Module",
    "TreePath",
    "ArraySlice",
    "Partial",
    "update",
    "get_actual_path",
    "get_target",
    "get_parent_target",
    "get_all_targets",
    "get_all_parents",
    "is_equivalent",
    "compute_tree_delta",
    "apply_tree_delta",
    "id_partition",
    "inspect_leaves",
    "scan_for_invalid_JAX_types",
    "tree_map",
    "tree_flatten",
    "tree_unflatten",
    "tree_leaves",
    "tree_map_with_path",
    "tree_flatten_with_path",
    "partition",
    "combine",
    "is_array",
    "is_array_like",
    "configure_environment",
    "inputs",
    "outputs",
    "parse_io",
    "jax_path_string",
    "save_data",
    "load_data",
    "LoggingSettings",
    "format_array",
    "cubic_spline_blender",
    "MERMAID_STYLES",
    "ScalarFloat",
    "ScalarInt",
    "ScalarBool",
    "TimeScalar",
    "TimeVector3",
    "TreePathLike",
    "Dataset",
    "DataLoader",
]

__getattr__, __dir__ = bind_lazy_exports(__name__, globals(), _LAZY_EXPORTS)