# src/flowtangent/utils/tree.py
"""FlowTangent PyTree manipulation and traversal utilities.

This module provides an extended facade over native JAX and Equinox tree operations.
It introduces the `TreePath` abstraction to enable natural, string-based attribute
targeting (e.g., `"system.component.value"`), transparently resolves virtual or
aliased paths within FlowTangent modules, and includes robust debugging tools
for inspecting and validating complex PyTree structures prior to JIT compilation.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from collections import deque
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence, overload

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from beartype.typing import Callable
from equinox import Partial, combine, is_array, is_array_like, partition
from jax.numpy import s_ as ArraySlice  # noqa: N812

if TYPE_CHECKING:
    from ..core._settings import Settings

# -----------------------------------------------------------------------------
# UPSTREAM FACADE IMPORTS
# -----------------------------------------------------------------------------
from jax.tree_util import (
    tree_flatten,
    tree_flatten_with_path,
    tree_leaves,
    tree_map,
    tree_map_with_path,
    tree_unflatten,
)

# -----------------------------------------------------------------------------
# FLOWTANGENT WRAPPERS
# -----------------------------------------------------------------------------


def _is_static_attr(obj: Any, attr_name: str) -> bool:
    """Return True if `attr_name` on dataclass/eqx.Module `obj` is marked static."""
    if not dataclasses.is_dataclass(obj):
        return False
    for f in dataclasses.fields(obj):
        if f.name == attr_name:
            # Equinox stores static=True in field metadata or aux_data
            if f.metadata.get("static", False):
                return True
            try:
                leaves_with_field, _ = jax.tree_util.tree_flatten(
                    getattr(obj, attr_name), is_leaf=lambda x: x is getattr(obj, attr_name)
                )
                # Static fields are omitted when filtering array leaves
                arr_leaves, _ = eqx.filter(obj, eqx.is_array, is_leaf=lambda x: False)
                return getattr(arr_leaves, attr_name, None) is None and leaves_with_field is not None
            except Exception:
                return False
    return False


def _clone_with_attr(container: Any, attr_name: str, value: Any) -> Any:
    """Return a shallow clone of `container` with `attr_name` set to `value`, bypassing __init__."""
    if not hasattr(container, attr_name):
        raise AttributeError(f"'{type(container).__name__}' object has no attribute '{attr_name}'")

    if isinstance(container, tuple) and hasattr(container, "_replace"):
        return container._replace(**{attr_name: value})

    cls = type(container)
    if hasattr(container, "__dict__") and not getattr(cls, "__slots__", ()):
        cloned = object.__new__(cls)
        cloned.__dict__.update(container.__dict__)
        object.__setattr__(cloned, attr_name, value)
        return cloned

    cloned = copy.copy(container)
    object.__setattr__(cloned, attr_name, value)
    return cloned


def _set_attr_or_item(container: Any, step: Any, value: Any) -> Any:
    """Return a new container with `step` (str attr name or int/slice index) set to `value`."""
    if isinstance(step, str):
        return _clone_with_attr(container, step, value)

    if isinstance(step, (int, np.integer)):
        idx = int(step)
        if isinstance(container, tuple):
            return container[:idx] + (value,) + container[idx + 1 :]
        if isinstance(container, list):
            new_list = list(container)
            new_list[idx] = value
            return new_list
        if hasattr(container, "at"):
            return container.at[idx].set(value)

    if isinstance(step, slice):
        if isinstance(container, tuple):
            return container[: step.start] + tuple(value) + container[step.stop :]
        if isinstance(container, list):
            new_list = list(container)
            new_list[step] = value
            return new_list
        if hasattr(container, "at"):
            return container.at[step].set(value)

    raise TypeError(f"Unsupported path step {step!r} on {type(container).__name__}.")


def _get_step(container: Any, step: Any) -> Any:
    if isinstance(step, str):
        return getattr(container, step)
    if isinstance(step, (int, np.integer, slice)):
        return container[step]
    raise TypeError(f"Unsupported path step {step!r} on {type(container).__name__}.")


def _apply_canonical_static_update(root: Any, actual_path: Any, new_val: Any) -> Any:
    """Rebuild `root` along `actual_path`'s canonical steps to set a static target."""
    steps = getattr(actual_path, "steps", getattr(actual_path, "path", None))
    if not steps:
        raise ValueError("Canonical TreePath must expose `steps` or `path` to rebuild static fields.")

    if actual_path.path_slice != slice(None):
        parent_steps = steps[:-1]
        leaf_step = steps[-1]
        spine = []
        curr = root
        for s in parent_steps:
            spine.append((curr, s))
            curr = _get_step(curr, s)
        target_arr = _get_step(curr, leaf_step)
        updated_leaf = target_arr.at[actual_path.path_slice].set(new_val)
        rebuilt = _set_attr_or_item(curr, leaf_step, updated_leaf)
    else:
        spine = []
        curr = root
        for s in steps[:-1]:
            spine.append((curr, s))
            curr = _get_step(curr, s)
        rebuilt = _set_attr_or_item(curr, steps[-1], new_val)

    for parent, step in reversed(spine):
        rebuilt = _set_attr_or_item(parent, step, rebuilt)

    return rebuilt


def _targets_static(root: Any, actual_path: Any) -> bool:
    """Check whether the leaf referenced by `actual_path` is a static field."""
    steps = getattr(actual_path, "steps", getattr(actual_path, "path", None))
    if not steps:
        return False
    curr = root
    for s in steps[:-1]:
        curr = _get_step(curr, s)
    last = steps[-1]
    return isinstance(last, str) and _is_static_attr(curr, last)


@overload
def update(obj: Any, where_or_updates: Callable, val: Any, update_static: bool, **kwargs) -> Any: ...


@overload
def update(obj: Any, where_or_updates: TreePath | tuple | Sequence[TreePath | tuple], **kwargs) -> Any: ...


@overload
def update(obj: Any, where_or_updates: Any, val: Any, update_static: bool = False, **kwargs) -> Any: ...


def update(obj, where_or_updates, val=None, update_static=False, **kwargs):
    """FlowTangent wrapper for `eqx.tree_at` with simplified string/tuple pathing.

    Allows updating nested PyTree attributes using standard dot-notation strings,
    tuples of paths and values, or lists of updates. Handles canonicalization
    of virtual fields (e.g. `subcomponents` aliases).

    Examples:
        >>> updated_tree = update(tree, "branch.leaf", new_val)
        >>> updated_tree = update(
        ...     tree,
        ...     (
        ...         ("branch.leaf_1", new_val_1),
        ...         ("branch.leaf_2", new_val_2),
        ...     ),
        ... )

    Args:
        obj (Any): The base PyTree to update.
        where_or_updates: A specification of what to update. Can be:
            - A lambda function targeting the leaf.
            - A string path (e.g., `"wing.span"`).
            - A `TreePath` object.
            - A tuple of `(path, value)` or a sequence of such tuples.
        val (Any, optional): The new value (if `where_or_updates` is just the path). Defaults to None.
        **kwargs: Additional keyword arguments passed directly to `eqx.tree_at`.

    Raises:
        TypeError: If the update specification format is unrecognized.

    Returns:
        Any: A new instance of the PyTree with the applied updates.
    """
    if callable(where_or_updates):
        return eqx.tree_at(where_or_updates, obj, val, **kwargs)

    paths = []

    # Route 1: Explicit Single Update
    if val is not None:
        # If val is provided, where_or_updates is strictly the path.
        paths = [TreePath.cast(where_or_updates, default_val=val)]

    # Route 2: Implicit Updates (where_or_updates contains both paths and values)
    else:
        if isinstance(where_or_updates, TreePath):
            paths = [where_or_updates]

        elif isinstance(where_or_updates, str):
            paths = [TreePath.cast(where_or_updates)]

        elif isinstance(where_or_updates, (list, set)):
            paths = [TreePath.cast(u) for u in where_or_updates]

        elif isinstance(where_or_updates, tuple):
            try:
                # Try treating it as a single update spec first
                paths = [TreePath.cast(where_or_updates)]
            except TypeError:
                # If that fails (e.g. the first element isn't a valid path),
                # it MUST be a tuple containing multiple update specs.
                paths = [TreePath.cast(u) for u in where_or_updates]

        else:
            raise TypeError("update() requires a lambda, a string path, a TreePath, a tuple, or a sequence.")

    # Canonicalize and apply
    actual_paths = [get_actual_path(obj, p) for p in paths]

    static_indices = [i for i, p in enumerate(actual_paths) if _targets_static(obj, p)]
    if static_indices and not update_static:
        bad_paths = [paths[i] for i in static_indices]
        raise ValueError(
            f"Target(s) {bad_paths} resolve to static fields. Pass `update_static=True` "
            "to rebuild the parent PyTree with updated static values."
        )

    curr_obj = obj
    dynamic_pairs: list[tuple[Any, Any]] = []

    for idx, p in enumerate(actual_paths):
        val = paths[idx].value
        if idx in static_indices:
            curr_obj = _apply_canonical_static_update(curr_obj, p, val)
        else:
            dynamic_pairs.append((p, val))

    if not dynamic_pairs:
        return curr_obj

    new_leaves = []
    dyn_paths = []
    for p, val in dynamic_pairs:
        dyn_paths.append(p)
        if p.path_slice != slice(None):
            real_parent = get_parent_target(curr_obj, p)
            new_leaves.append(real_parent.at[p.path_slice].set(val))
        else:
            new_leaves.append(val)

    where_fn = partial(get_all_parents, input_map=dyn_paths)
    return eqx.tree_at(where_fn, curr_obj, tuple(new_leaves), **kwargs)


# -----------------------------------------------------------------------------
# CORE PYTREE UTILITIES
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class TreePath:
    """Parses and strictly holds JAX PyTree paths, values, and array slices.

    Translates human-readable string paths (`"system.energy"`) or tuples
    into explicit attribute sequences suitable for PyTree traversal.

    Attributes:
        path (tuple): The parsed sequence of attribute names or indices.
        value (Any): The corresponding value to set at the path destination.
        path_slice (slice | tuple | Any): The specific array slice to modify (if applicable).
        name (str): The reconstructed string representation of the path for debugging.
    """

    path: tuple
    value: Any
    path_slice: slice | tuple[slice, ...] | Any
    name: str

    @classmethod
    def cast(cls, item: Any, default_val: Any = None) -> "TreePath":
        """Strictly casts strings, path tuples, or update tuples into a TreePath.

        Args:
            item (Any): The raw path specification (string, tuple, or existing TreePath).
            default_val (Any, optional): The value to attach if `item` is purely a path. Defaults to None.

        Raises:
            TypeError: If the item cannot be resolved into a valid path structure.

        Returns:
            TreePath: The formalized path object.
        """
        if isinstance(item, cls):
            return item

        if isinstance(item, str):
            return cls(path=item, value=default_val)

        if isinstance(item, tuple):
            # Helper to check if something is strictly a path (str, or tuple of str/int)
            def is_path(p):
                return isinstance(p, str) or (isinstance(p, tuple) and all(isinstance(x, (str, int)) for x in p))

            # Case A: Two-element update tuple -> (path, value)
            if len(item) == 2 and is_path(item[0]):
                return cls(path=item[0], value=item[1])

            # Case B: Three-element update tuple -> (path, value, slice)
            if len(item) == 3 and is_path(item[0]) and isinstance(item[2], slice):
                return cls(path=item[0], value=item[1], path_slice=item[2])

            # Case C: The tuple IS the path (e.g. ("subcomponents", 0))
            if is_path(item):
                return cls(path=item, value=default_val)

        raise TypeError(f"Cannot automatically cast {item} into a TreePath.")

    def __init__(
        self,
        path: tuple | str | "TreePath" = ("state",),
        value: Optional[Any] = None,
        path_slice: Optional[slice | tuple[slice, ...]] | Any = None,
        name: Optional[str] = None,
    ):
        if isinstance(path, TreePath):
            object.__setattr__(self, "path", path.path)
            object.__setattr__(self, "value", path.value)
            object.__setattr__(self, "path_slice", path.path_slice)
            object.__setattr__(self, "name", path.name)
            return

        # 1. Flatten the path (handles mixed formats like ("system.energy", 0))
        parsed_path = []
        if isinstance(path, str):
            parsed_path = path.split(".")
        elif isinstance(path, tuple):
            for p in path:
                if isinstance(p, str | int):
                    parsed_path.append(p)
                else:
                    raise ValueError(f"Path elements must be strings or ints, got {type(p)}")
        else:
            raise ValueError("TreePath path must be a tuple or string.")

        object.__setattr__(self, "path", tuple(parsed_path))
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "path_slice", path_slice if path_slice is not None else slice(None))

        # 2. Build a readable name for aliases and debugging (e.g., "subcomponents[0].energy")
        if name is None:
            name_parts = []
            for p in parsed_path:
                if isinstance(p, int):
                    name_parts[-1] = f"{name_parts[-1]}[{p}]" if name_parts else f"[{p}]"
                else:
                    name_parts.append(p)
            object.__setattr__(self, "name", ".".join(name_parts))
        else:
            object.__setattr__(self, "name", name)

    def __len__(self):
        """Returns the number of elements in the path sequence."""
        return len(self.path)

    def _snip_lead(self) -> "TreePath":
        """Returns a new TreePath with the first path element removed."""
        return update(self, lambda p: p.path, self.path[1:])  # type: ignore

    def as_item(self) -> tuple[str, Any]:
        """Returns the path and value as a 2-tuple."""
        return (self.name, self.value)


def get_actual_path(obj: Any, path: str | tuple | TreePath) -> TreePath:
    """Resolves virtual path aliases into canonical PyTree hierarchy paths.

    If a path contains virtual field names (e.g., components referenced by their `name`
    attribute rather than their structural index), this function performs a breadth-first
    search to locate the canonical `getattr` path.

    Args:
        obj (Any): The root PyTree.
        path (str | tuple | TreePath): The literal or virtual path specification.

    Raises:
        RuntimeError: If attempting to resolve virtual attributes on a traced JAX array.
        AttributeError: If the virtual or literal attribute does not exist.
        ValueError: If a virtual attribute target cannot be found in the PyTree structure.

    Returns:
        TreePath: A canonicalized TreePath object pointing directly to the structural leaf.
    """
    path_obj = TreePath.cast(path)
    actual_keys = []
    current = obj

    for i, key in enumerate(path_obj.path):
        if isinstance(current, dict):
            actual_keys.append(key)
            current = current[key]
            continue

        is_real = hasattr(current.__class__, key) or (
            hasattr(current, "__dataclass_fields__") and key in current.__dataclass_fields__
        )

        if is_real:
            actual_keys.append(key)
            current = getattr(current, key)
        else:
            if isinstance(current, jax.core.Tracer):  # type: ignore
                raise RuntimeError(
                    f"Cannot resolve virtual attribute '{key}' on a JAX tracer. "
                    "Virtual paths (via bookkeeping or subcomponent aliases) are "
                    "illegal inside jit/vmap. Use canonical PyTree structure instead."
                )

            is_virtual = (hasattr(current, "_bookkeeping") and key in current._bookkeeping) or any(
                getattr(sc, "field_name", None) == key for sc in getattr(current, "subcomponents", [])
            )

            if not is_virtual:
                raise AttributeError(f"'{current.__class__.__name__}' has no real or virtual attribute '{key}'")

            target = current
            anchor_obj = current
            suffix = []

            for remaining_key in path_obj.path[i:]:
                if isinstance(remaining_key, int) or isinstance(target, dict):
                    target = target[remaining_key]  # type: ignore
                else:
                    target = getattr(target, remaining_key)
                if isinstance(target, eqx.Module):
                    anchor_obj = target
                    suffix = []
                else:
                    suffix.append(remaining_key)

            target_id = id(anchor_obj)

            # BFS to find where this target physically lives in the canonical tree
            def bfs(start_node):
                # Queue stores tuples of (current_object, path_to_object)
                queue = deque([(start_node, [])])

                while queue:
                    curr, current_path = queue.popleft()

                    if id(curr) == target_id:
                        return current_path

                    if isinstance(curr, type) or callable(curr):
                        continue

                    if hasattr(curr, "__dataclass_fields__"):
                        for f in curr.__dataclass_fields__:
                            try:
                                queue.append((getattr(curr, f), current_path + [f]))
                            except AttributeError:
                                pass
                    elif isinstance(curr, (tuple, list)):
                        for idx, val in enumerate(curr):
                            queue.append((val, current_path + [idx]))
                    elif isinstance(curr, dict):
                        for k, val in curr.items():
                            queue.append((val, current_path + [k]))
                return None

            found_path = bfs(current)
            if found_path is None:
                raise ValueError(f"Target object from virtual path '{key}' not found in canonical PyTree.")

            actual_keys.extend(found_path)
            actual_keys.extend(suffix)

            break

    return TreePath(path=tuple(actual_keys), path_slice=path_obj.path_slice)


def get_parent_target(obj: Any, path: str | tuple | TreePath) -> Any:
    """Traverses the PyTree and returns the leaf object referenced by the path.

    Ignores array slices if present in the `TreePath` object.

    Args:
        obj (Any): The root PyTree.
        path (str | tuple | TreePath): The path to traverse.

    Returns:
        Any: The target leaf object.
    """
    path_obj = TreePath.cast(path)
    for key in path_obj.path:
        if isinstance(obj, dict) or isinstance(key, int):
            obj = obj[key]
        else:
            obj = getattr(obj, key)
    return obj


def get_target(obj: Any, path: str | tuple | TreePath) -> Any:
    """Traverses the PyTree and returns the leaf object, applying slices if specified.

    Args:
        obj (Any): The root PyTree.
        path (str | tuple | TreePath): The path to traverse.

    Returns:
        Any: The target leaf object or sliced array section.
    """
    path_obj = TreePath.cast(path)
    parent = get_parent_target(obj, path_obj)
    if path_obj.path_slice != slice(None):
        return parent[path_obj.path_slice]
    return parent


def get_all_parents(s: Any, input_map: Sequence[str | tuple | TreePath]) -> tuple:
    """Retrieves all parent targets for a sequence of paths in a single pass."""
    return tuple(get_parent_target(s, path) for path in input_map)


def get_all_targets(s: Any, input_map: Sequence[str | tuple | TreePath]) -> tuple:
    """Retrieves all targets (applying slices) for a sequence of paths in a single pass."""
    return tuple(get_target(s, path) for path in input_map)


def is_equivalent(a: Any, b: Any) -> bool:
    """Compares PyTrees using exact numeric leaf equality and matching structure.

    Used to omit default-valued fields during serialization. Root types must
    match, but numeric leaves are converted to JAX arrays and squeezed, so
    singleton axes and numeric dtype differences need not prevent equality.

    ### Mathematical Formulation
    Numeric leaves compare $squeeze(a_i)$ and $squeeze(b_i)$ elementwise, with
    matching NaNs considered equal. Squeezed shapes must match.

    ### Process Architecture
    Check root types and PyTree structures, then compare corresponding numeric
    leaves or use ordinary inequality for other leaves. Flattening errors are
    caught and converted to `False`; conversion and comparison errors propagate.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.utils import is_equivalent

    assert is_equivalent(
        {"x": jnp.array([[1.0]])},
        {"x": jnp.array([1.0])},
    )
    ```

    Args:
        a (Any): The first object/PyTree.
        b (Any): The second object/PyTree.

    Returns:
        bool: Whether root types, structures, and all leaf comparisons match.
            A failure to flatten either input returns `False`.

    Raises:
        TypeError: If a numeric leaf cannot be converted to a supported JAX dtype.
        jax.errors.TracerBoolConversionError: If a numeric comparison requires
            converting a traced result to a Python boolean, such as under `jax.jit`.
    """
    if type(a) is not type(b):
        return False

    try:
        a_leaves, a_treedef = tree_flatten(a)
        b_leaves, b_treedef = tree_flatten(b)
    except Exception:
        return False

    if a_treedef != b_treedef:
        return False

    for la, lb in zip(a_leaves, b_leaves):
        is_num_a = isinstance(la, (jax.Array, np.ndarray, float, int, bool))
        is_num_b = isinstance(lb, (jax.Array, np.ndarray, float, int, bool))

        if is_num_a and is_num_b:
            arr_a = jnp.squeeze(jnp.asarray(la))
            arr_b = jnp.squeeze(jnp.asarray(lb))

            if arr_a.shape != arr_b.shape:
                return False

            if not jnp.array_equal(arr_a, arr_b, equal_nan=True):
                return False
        else:
            if la != lb:
                return False

    return True


def compute_tree_delta(old_tree: Any, new_tree: Any) -> tuple[list[int], list[Any]]:
    """Identifies changed leaves between two identically structured PyTrees.

    Produces leaf replacements for process history. Equality is checked only for
    two JAX arrays; other leaves are unchanged only when they are the same object.

    ### Mathematical Formulation
    For flattened leaves $o_i$ and $n_i$, include $i$ unless $o_i$ is $n_i$ or
    both are JAX arrays with equal shapes and all elements equal. Distinct arrays
    containing NaNs are considered changed.

    ### Process Architecture
    Flatten both inputs and compare paired leaves in order. Structures are not
    validated, and leaves beyond the shorter flattened input are ignored.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.utils import compute_tree_delta

    old, new = {"x": jnp.zeros(2)}, {"x": jnp.ones(2)}
    indices, values = compute_tree_delta(old, new)
    assert indices == [0]
    ```

    Args:
        old_tree (Any): Baseline PyTree; array leaves may be ND.
        new_tree (Any): Modified PyTree expected to have the same structure and
            flattened leaf order as `old_tree`.

    Returns:
        tuple[list[int], list[Any]]: A list of flattened leaf indices that changed,
            and a list of their corresponding new values.

    Raises:
        jax.errors.TracerBoolConversionError: If comparing distinct JAX arrays
            requires converting a traced equality result to a Python boolean.
    """
    old_leaves, _ = tree_flatten(old_tree)
    new_leaves, _ = tree_flatten(new_tree)

    changed_indices = []
    changed_leaves = []

    for i, (old, new) in enumerate(zip(old_leaves, new_leaves)):
        if old is new:
            continue
        if isinstance(old, jax.Array) and isinstance(new, jax.Array):
            if old.shape == new.shape and jnp.all(old == new):
                continue

        changed_indices.append(i)
        changed_leaves.append(new)

    return changed_indices, changed_leaves


def apply_tree_delta(base_tree: Any, delta_indices: list[int], delta_leaves: list[Any]) -> Any:
    """Reconstructs a new PyTree by applying a delta onto a base structure.

    Replaces flattened leaves while retaining the base tree's structure.
    Repeated indices use the last supplied replacement; unequal delta lengths
    are paired only up to the shorter length.

    ### Mathematical Formulation
    For flattened base leaves $b$, each paired index and value $(i, v)$ assigns
    $b_i = v$ before reconstruction with the original tree definition.

    ### Process Architecture
    Flatten the base, apply replacements in order, and reconstruct its PyTree.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.utils import apply_tree_delta

    updated = apply_tree_delta(
        {"x": jnp.zeros(2)}, [0], [jnp.ones(2)]
    )
    assert updated["x"].shape == (2,)
    ```

    Args:
        base_tree (Any): The base PyTree structure.
        delta_indices (list[int]): Flattened leaf indices. Negative indices count
            from the end, following Python list indexing.
        delta_leaves (list[Any]): The new leaf values corresponding to the indices.

    Returns:
        Any: A new PyTree with the delta applied.

    Raises:
        IndexError: If a paired index is outside the flattened leaf list.
    """
    old_leaves, treedef = tree_flatten(base_tree)
    new_leaves = list(old_leaves)
    for idx, leaf in zip(delta_indices, delta_leaves):
        new_leaves[idx] = leaf

    return tree_unflatten(treedef, new_leaves)


def id_partition(tree: Any, active_ids: set[int]) -> tuple[Any, Any, Any]:
    """Partitions a PyTree into dynamic and static halves based on an ID whitelist.

    Only array-like leaves whose exact memory ID matches the whitelist are kept
    dynamic; all other nodes become static structural references.

    Args:
        tree (Any): The PyTree to partition.
        active_ids (set[int]): A set of `id()` integers for leaves that should remain dynamic.

    Returns:
        tuple[Any, Any, Any]: The dynamic PyTree, the static PyTree, and the partition mask.
    """

    def is_active(leaf):
        return is_array_like(leaf) and id(leaf) in active_ids

    mask = tree_map(is_active, tree)
    dyn, stat = partition(tree, mask)
    return dyn, stat, mask


# -----------------------------------------------------------------------------
# DEBUGGING UTILITIES
# -----------------------------------------------------------------------------
def inspect_leaves(tree: Any, mask: Any, settings: Settings, tree_name: str = "Tree", depth: int = 3) -> None:
    """Summarizes PyTree leaf structure and prints or logs the kept/pruned counts.

    Groups leaves by path prefix to inspect a partition mask. Can print the
    summary and overwrite a structure log according to the logging settings.

    ### Mathematical Formulation
    For each path-prefix group $G$, the kept count is the number of truthy mask
    entries. Kept and pruned counts satisfy $K_G + P_G = |G|$.

    ### Process Architecture
    Pair flattened leaves with mask entries, group their path prefixes, then
    emit the summary. Entries beyond the shorter flattened input are ignored.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent import Settings, update
    from flowtangent.utils import inspect_leaves

    settings = update(Settings(), "logging.stream_ouput", True)
    inspect_leaves({"x": jnp.ones(2)}, {"x": True}, settings)
    ```

    Args:
        tree (Any): The PyTree being inspected.
        mask (Any): A matching boolean mask tree denoting which leaves were kept.
        settings (Settings): `logging.stream_ouput` enables printing;
            `logging.log_dir` enables file output; `verbose` prints the saved path.
        tree_name (str, optional): Root display label and filename prefix for
            `<tree_name>_structure.log`. Defaults to "Tree".
        depth (int, optional): Number of path elements in each group prefix.
            Zero groups everything at the root; negative values use Python slice
            semantics. Defaults to 3.

    Returns:
        None: Emits the configured output and creates parent log directories as needed.

    Raises:
        OSError: If log directory creation or file writing fails.
    """
    leaves_with_path, _ = tree_flatten_with_path(tree)
    mask_leaves, _ = tree_flatten(mask)

    summary = {}

    for (path, leaf), is_kept in zip(leaves_with_path, mask_leaves):
        path_strs = []
        for p in path:
            if hasattr(p, "name"):
                path_strs.append(f".{p.name}")
            elif hasattr(p, "key"):
                path_strs.append(f"['{p.key}']")
            elif hasattr(p, "idx"):
                path_strs.append(f"[{p.idx}]")
            else:
                path_strs.append(str(p))

        prefix = tree_name + "".join(path_strs[:depth])
        if not prefix:
            prefix = tree_name

        if prefix not in summary:
            summary[prefix] = {"kept": 0, "pruned": 0, "types": set()}

        if not is_kept:
            summary[prefix]["pruned"] += 1
        else:
            summary[prefix]["kept"] += 1
            summary[prefix]["types"].add(type(leaf).__name__)

    lines = []
    header = f"{'PyTree Path (Depth ' + str(depth) + ')':<{35 + 15 * depth}} | {'Kept':<6} | {'Pruned':<6} | {'Common Kept Types'}"  # noqa: E501
    lines.append(header)
    lines.append("-" * 100)

    for prefix, counts in sorted(summary.items()):
        if counts["kept"] > 0 or counts["pruned"] > 0:
            types_str = ", ".join(sorted(list(counts["types"]))[:3])
            lines.append(f"{prefix:<{35 + 15 * depth}} | {counts['kept']:<6} | {counts['pruned']:<6} | {types_str}")

    output_text = "\n".join(lines)

    if settings.logging.stream_ouput:
        print("\n" + output_text)

    if settings.logging.log_dir is not None:
        output_file = Path(settings.logging.log_dir) / f"{tree_name}_structure.log"
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
        with open(output_file, "w") as f:
            f.write(output_text)
        if getattr(settings, "verbose", False):
            print(f"\n{tree_name.title()} leaf structure log saved to {output_file}")


def scan_for_invalid_JAX_types(pytree: Any, name: Optional[str] = None) -> None:
    """Prints diagnostics for PyTree leaves outside a fixed set of numeric types.

    Provides a pre-compilation debugging report; it does not raise an exception
    for flagged leaves or certify that JAX compilation will succeed. Registered
    containers are traversed, and static Equinox fields are not scanned.

    ### Mathematical Formulation
    A leaf has $invalid(x) = 1$ if it is not an instance of any type in $T$,
    the set of JAX/NumPy arrays and Python `float`, `int`, `complex`, and `bool`.
    Array shape and dtype are not checked.

    ### Process Architecture
    Traverse the PyTree, print each flagged leaf's path, type, and value, and
    print a success message if no leaves are flagged.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.utils import scan_for_invalid_JAX_types

    scan_for_invalid_JAX_types(
        {"x": jnp.ones(2), "label": "example"}
    )
    ```

    Args:
        pytree (Any): The PyTree to validate.
        name (Optional[str], optional): Currently has no effect. The report uses
            `pytree.name` if present, otherwise "PyTree".

    Returns:
        None: Prints diagnostics without changing leaf values. PyTree traversal
            errors propagate to the caller.
    """
    tree_name = getattr(pytree, "name", "PyTree")
    scan_name = tree_name if name is None else tree_name
    print(f"--- Scanning {scan_name} for invalid dynamic leaves ---")
    found_invalid = False

    def check_leaf(path, leaf):
        nonlocal found_invalid
        valid_jax_types = (jax.Array, np.ndarray, float, int, complex, bool)

        if not isinstance(leaf, valid_jax_types):
            found_invalid = True
            path_str = ""
            for p in path:
                if hasattr(p, "name"):
                    path_str += f".{p.name}"
                elif hasattr(p, "key"):
                    path_str += f"[{repr(p.key)}]"
                elif hasattr(p, "idx"):
                    path_str += f"[{p.idx}]"
                else:
                    path_str += f"<{p}>"

            print(f"Invalid JAX Type Found: {scan_name}{path_str}\n   Type:  {type(leaf)}\n   Value: {leaf}\n")
        return leaf

    tree_map_with_path(check_leaf, pytree)

    if not found_invalid:
        print(f"{scan_name} is a valid PyTree.\n")


# -----------------------------------------------------------------------------
# EXPLICIT FACADE EXPORTS
# -----------------------------------------------------------------------------
__all__ = [
    # JAX & Equinox Native
    "Partial",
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
    "ArraySlice",
    # FlowTangent API Wrappers
    "update",
    # FlowTangent Custom Functions
    "TreePath",
    "get_parent_target",
    "get_target",
    "get_all_parents",
    "get_all_targets",
    "is_equivalent",
    "compute_tree_delta",
    "apply_tree_delta",
    "id_partition",
    "inspect_leaves",
    "scan_for_invalid_JAX_types",
]
