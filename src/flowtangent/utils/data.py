# type: ignore, noqa: PD011
# Dask and other data libraries aren't type hinted an so create nuisance errors.
# src/flowtangent/utils/data.py
"""FlowTangent data loading and dataset management utilities.

This module provides a unified data loading architecture that bridges the gap
between PyTorch's robust multi-processing data streams and JAX's functional
compilation requirements. It introduces a universal `Dataset` PyTree that duck-types
as a PyTorch Dataset, offering out-of-the-box lazy evaluation for massive on-disk
formats (Zarr, HDF5, Parquet, NetCDF) via dynamic file proxies.

Crucially, it replaces PyTorch's default collation with `numpy_collate` to guarantee
that downstream JAX optimizers never receive incompatible Torch tensors. It also
provides mechanisms for dynamic dataset expansion—like virtual columns and row
appends—to support active learning loops without mutating the original source files on disk.
"""

import importlib.util

_DATA_REQUIRED_PACKAGES = ("torch", "zarr", "xarray", "polars", "dask", "pyarrow", "h5py", "netCDF4", "numcodecs")
_MISSING_DATA_DEPS = [pkg for pkg in _DATA_REQUIRED_PACKAGES if importlib.util.find_spec(pkg) is None]

if _MISSING_DATA_DEPS:
    raise ImportError(
        f"`flowtangent.utils.data` requires optional dataset dependencies (missing: {', '.join(_MISSING_DATA_DEPS)}).\n"
        "Install them with:\n"
        '    pip install "flowtangent[data]"\n'
        "or with uv:\n"
        '    uv add "flowtangent[data]"'
    )

import copy
import math
import warnings
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import MISSING, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Optional, Union

import dask.array as da
import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import netCDF4 as nc  # noqa: N813
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.csv as pcsv
import pyarrow.parquet as pq
import scipy.io as sio
import torch
import xarray as xr
import zarr
from beartype.typing import Callable
from torch.utils.data import (
    BatchSampler,
    ChainDataset,
    ConcatDataset,
    IterableDataset,
    RandomSampler,
    # Samplers
    Sampler,
    SequentialSampler,
    StackDataset,
    Subset,
    SubsetRandomSampler,
    WeightedRandomSampler,
    # Utils
    get_worker_info,
)
from torch.utils.data import (
    DataLoader as TorchDataLoader,
)
from tqdm.dask import TqdmCallback

from .base import Module, static_field

# ----------------------------------------------------------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------------------------------------------------------


def numpy_collate(batch: list[Any]) -> Any:
    """Recursively collate a batch of PyTree-like samples into stacked NumPy arrays.

    Replaces ``torch.utils.data.default_collate`` for NumPy- and JAX-based training
    loops so DataLoader workers emit host-memory arrays without holding PyTorch
    autograd graphs. Preserves nested dictionaries, tuples, and lists while detaching
    any ``torch.Tensor`` leaves onto CPU prior to stacking.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    samples = [
        {"x": jnp.array([1.0, 2.0]), "y": 0.5},
        {"x": jnp.array([3.0, 4.0]), "y": 1.5},
    ]
    batch = ft.utils.data.numpy_collate(samples)
    _ = batch["x"].shape  # (2, 2)
    ```

    Args:
        batch (list[Any]): Non-empty list of samples sharing an identical container
            structure. Leaves may be 1D/ND NumPy or JAX arrays, PyTorch tensors,
            Python scalars (``int``, ``float``, ``bool``), or NumPy scalar generics.

    Returns:
        Any: Stacked ``np.ndarray`` along axis ``0``, or a nested ``dict``, ``tuple``,
            or ``list`` containing stacked ``np.ndarray`` leaves.

    Raises:
        IndexError: If ``batch`` is empty.
        TypeError: If a leaf element has an unsupported type.
        ValueError: If array leaves across samples have incompatible shapes for stacking.
        KeyError: If a subsequent dictionary sample is missing a key from ``batch[0]``.
    """
    elem = batch[0]

    if isinstance(elem, torch.Tensor):
        return np.stack([x.detach().cpu().numpy() for x in batch])
    elif isinstance(elem, (np.ndarray, jax.Array)):
        return np.stack([np.asarray(x) for x in batch])
    elif isinstance(elem, (int, float, bool, np.generic)):
        return np.array(batch)
    elif isinstance(elem, (tuple, list)):
        transposed = zip(*batch)
        return type(elem)(numpy_collate(samples) for samples in transposed)
    elif isinstance(elem, dict):
        return {key: numpy_collate([d[key] for d in batch]) for key in elem}
    else:
        raise TypeError(f"numpy_collate cannot handle batch of type {type(elem)}")


def _array_in_memory(arr: Any) -> bool:
    """Check whether an array-like object is already materialized in host/device RAM.

    Inspects Xarray ``_in_memory`` flags, Dask/Zarr chunk attributes, and backing
    module namespaces without dereferencing lazy buffers or triggering disk I/O.

    ### Usage Example
    ```python
    import numpy as np

    is_loaded = _array_in_memory(np.zeros((16, 4)))
    ```

    Args:
        arr (Any): Candidate array, ``xarray.DataArray``, ``xarray.Variable``, or
            lazy Dask/Zarr/HDF5 storage handle to inspect.

    Returns:
        bool: ``True`` if ``arr`` is resident in memory as an eager buffer, ``False``
            if backed by chunked or out-of-core lazy storage.
    """
    xr_flag = getattr(arr, "_in_memory", None)
    if xr_flag is not None:
        return bool(xr_flag)
    if getattr(arr, "chunks", None) is not None:
        return False
    if type(arr).__module__.startswith(("dask", "zarr", "h5py")):
        return False
    return isinstance(arr, (np.ndarray, jax.Array)) or hasattr(arr, "__array_interface__")


# ----------------------------------------------------------------------------------------------------------------------
# DataLoader
# ----------------------------------------------------------------------------------------------------------------------


class DataLoader(TorchDataLoader):
    """Wrap PyTorch's ``DataLoader`` to yield NumPy-collated batches for JAX workflows.

    Substitutes :func:`numpy_collate` as the default collation callback so multi-worker
    host data streams emit pure ``np.ndarray`` PyTrees instead of intermediate
    ``torch.Tensor`` objects, avoiding autograd graph overhead before JAX device transfer.

    ### Usage Example
    ```python
    import numpy as np
    import flowtangent as ft

    samples = [(np.ones(4), np.array([1.0])) for _ in range(8)]
    loader = ft.utils.data.DataLoader(
        samples, batch_size=4, shuffle=False
    )
    x_batch, y_batch = next(iter(loader))
    ```

    Attributes:
        dataset (Any): Underlying indexable or iterable dataset instance.
        batch_size (int | None): Number of samples collated per mini-batch.

    Args:
        dataset (Any): Dataset object from which samples are drawn.
        batch_size (int): Number of samples per batch. Defaults to ``1``.
        shuffle (bool): Reshuffle sample order at every epoch when ``True``. Defaults to ``False``.
        collate_fn (Callable[[list[Any]], Any]): Callback merging a list of samples into a
            mini-batch. Defaults to :func:`numpy_collate`.
        **kwargs (Any): Additional keyword arguments forwarded to ``torch.utils.data.DataLoader``
            (such as ``num_workers``, ``drop_last``, or ``pin_memory``).
    """

    def __init__(self, dataset, batch_size=1, shuffle=False, collate_fn=numpy_collate, **kwargs):
        """Initialize the NumPy-collated ``DataLoader`` facade.

        Args:
            dataset (Any): Dataset object from which samples are drawn.
            batch_size (int): Number of samples per batch. Defaults to ``1``.
            shuffle (bool): Reshuffle sample order at every epoch when ``True``. Defaults to ``False``.
            collate_fn (Callable[[list[Any]], Any]): Callback merging a list of samples into a
                mini-batch. Defaults to :func:`numpy_collate`.
            **kwargs (Any): Additional keyword arguments forwarded to ``torch.utils.data.DataLoader``.
        """
        super().__init__(dataset=dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn, **kwargs)


class LatentDataLoader:
    """Stream on-the-fly manifold-encoded latent batches from a physical ``DataLoader``.

    Duck-types as a standard ``DataLoader`` (exposing ``__iter__``, ``__len__``, and
    ``dataset``) while mapping each physical input batch ``x_batch`` through
    ``jax.vmap(manifold.encode)`` so downstream surrogates train directly in latent
    coordinates without materializing intermediate encoded datasets on disk.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft


    class IdentityManifold:
        def encode(self, x):
            return x[:2]


    raw_loader = ft.utils.data.DataLoader(
        [(jnp.ones(4), jnp.zeros(1)) for _ in range(4)],
        batch_size=2,
    )
    latent_loader = ft.utils.data.LatentDataLoader(
        raw_loader, IdentityManifold()
    )
    z_batch, y_batch = next(iter(latent_loader))
    ```

    Attributes:
        dataloader (Any): Upstream loader yielding ``(x_batch, y_batch)`` physical state pairs.
        manifold (Any): Encoder/manifold object exposing a single-sample ``.encode(x)`` method.
        dataset (Any): Reference to ``dataloader.dataset`` for downstream duck-typing compatibility.

    Args:
        dataloader (Any): Base loader yielding ``(x_batch, y_batch)`` tuples where ``x_batch``
            has leading batch axis ``(B, ...)``.
        manifold (Any): FlowTangent manifold or autoencoder exposing ``encode(x)`` compatible
            with ``jax.vmap``.
    """

    def __init__(self, dataloader, manifold):
        """Bind a physical batch stream to a ``jax.vmap``-compatible manifold encoder.

        Args:
            dataloader (Any): Base loader yielding ``(x_batch, y_batch)`` tuples.
            manifold (Any): FlowTangent manifold or autoencoder exposing ``encode(x)``.
        """
        self.dataloader = dataloader
        self.manifold = manifold
        self.dataset = dataloader.dataset  # Satisfies duck-typing checks

    def __iter__(self):
        """Yield ``(z_batch, y_batch)`` pairs with inputs mapped into latent coordinates.

        Returns:
            Iterator[tuple[jax.Array, Any]]: Stream of encoded latent inputs and unmodified targets.
        """
        for x_batch, y_batch in self.dataloader:
            # Encode physical batch to latent batch
            z_batch = jax.vmap(self.manifold.encode)(x_batch)
            yield z_batch, y_batch

    def __len__(self):
        """Return the number of mini-batches per epoch in the wrapped loader.

        Returns:
            int: Batch count reported by ``len(self.dataloader)``.
        """
        return len(self.dataloader)


class SlicedDataLoader:
    """Lazily partition the trailing feature or target axis of a streaming ``DataLoader``.

    Duck-types as a standard ``DataLoader`` while extracting a single ``jnp.split``
    block along ``axis=-1`` from either inputs ``X`` or targets ``Y``, supporting
    composite or channel-decomposed surrogate training without duplicating buffers.

    ### Usage Example
    ```python
    import numpy as np
    import flowtangent as ft

    base = ft.utils.data.DataLoader(
        [(np.ones(6), np.zeros(2)) for _ in range(4)],
        batch_size=2,
    )
    sliced = ft.utils.data.SlicedDataLoader(
        base, split_indices=3, chunk_idx=1, slice_outputs=False
    )
    x_part, y_batch = next(
        iter(sliced)
    )  # x_part has shape (2, 2)
    ```

    Attributes:
        dataloader (Any): Underlying batch stream yielding ``(x_batch, y_batch)`` pairs or arrays.
        split_indices (int | Sequence[int]): Equal section count or explicit split indices along ``axis=-1``.
        chunk_idx (int): Selected partition index returned on each iteration.
        dataset (Any): Reference to ``dataloader.dataset`` if present, otherwise ``None``.

    Args:
        dataloader (Any): Base loader yielding ``(x_batch, y_batch)`` pairs or standalone ND feature batches.
        split_indices (int | Sequence[int]): Positive section count or sorted 1D split offsets passed to ``jnp.split``.
        chunk_idx (int): Partition index to extract (supports negative Python indexing).
        slice_outputs (bool): Slice ``y_batch`` along ``axis=-1`` when ``True``, or ``x_batch`` when ``False``.
    """

    def __init__(self, dataloader, split_indices, chunk_idx, slice_outputs: bool = False):
        """Initialize the lazy feature- or output-slicing loader wrapper.

        Args:
            dataloader (Any): Base loader yielding ``(x_batch, y_batch)`` pairs or standalone ND feature batches.
            split_indices (int | Sequence[int]): Positive section count or sorted 1D split offsets passed to ``jnp.split``.
            chunk_idx (int): Partition index to extract (supports negative Python indexing).
            slice_outputs (bool): Slice ``y_batch`` along ``axis=-1`` when ``True``, or ``x_batch`` when ``False``.
                Defaults to ``False``.
        """
        self.dataloader = dataloader
        self.split_indices = split_indices
        self.chunk_idx = chunk_idx
        self.dataset = getattr(dataloader, "dataset", None)
        self._slice_outputs = slice_outputs

    def __iter__(self):
        """Yield mini-batches with the selected input or target feature partition extracted.

        Returns:
            Iterator[Any]: ``(x_chunk, y_batch)``, ``(x_batch, y_chunk)``, or ``x_chunk`` depending
                on batch structure and ``slice_outputs``.
        """
        for batch in self.dataloader:
            if isinstance(batch, (tuple, list)):
                x_batch, y_batch = batch
                if self._slice_outputs:
                    y_parts = jnp.split(y_batch, self.split_indices, axis=-1)
                    yield x_batch, y_parts[self.chunk_idx]
                else:
                    x_parts = jnp.split(x_batch, self.split_indices, axis=-1)
                    yield x_parts[self.chunk_idx], y_batch
            else:
                x_parts = jnp.split(batch, self.split_indices, axis=-1)
                yield x_parts[self.chunk_idx]

    def __len__(self):
        """Return the number of mini-batches per epoch in the wrapped loader.

        Returns:
            int: Batch count reported by ``len(self.dataloader)``.
        """
        return len(self.dataloader)


def slice_data(data: Any, split_indices: Union[int, Sequence[int]], chunk_idx: int, slice_output: bool = False) -> Any:
    """Extract a trailing-axis feature partition from arrays or wrap a loader lazily.

    Unifies eager array partitioning and streaming loader partitioning for composite
    surrogates. Objects exposing both ``__iter__`` and ``dataset`` are wrapped in a
    :class:`SlicedDataLoader`; ``(X, Y)`` pairs and raw ND arrays are partitioned
    immediately via ``jnp.split(..., axis=-1)``.

    ### Process Architecture
    1. **Stream detection:** Wrap loader-like inputs (``hasattr(data, "__iter__")`` and ``hasattr(data, "dataset")``) in :class:`SlicedDataLoader`.
    2. **Paired array dispatch:** For ``(X, Y)`` tuples or lists, split ``Y`` along ``axis=-1`` if ``slice_output=True``, otherwise split ``X`` while returning the partner array unchanged.
    3. **Standalone array fallback:** Split raw ND feature arrays along ``axis=-1`` and return partition ``chunk_idx``.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.utils.data import slice_data

    x, y = jnp.ones((4, 6)), jnp.zeros((4, 2))
    x_chunk, targets = slice_data(
        (x, y), split_indices=3, chunk_idx=1
    )
    assert x_chunk.shape == (4, 2)
    assert targets is y
    ```

    Args:
        data (Any): Loader instance, ``(X, Y)`` tuple/list of ND arrays, or standalone
            ND feature array with at least one axis.
        split_indices (Union[int, Sequence[int]]): Positive integer number of equal-width
            sections, or 1D sequence of split positions along ``axis=-1`` as accepted by ``jnp.split``.
        chunk_idx (int): Partition index to select; negative indices count from the final section.
        slice_output (bool): Partition target array ``Y`` instead of input ``X`` when ``True``.
            Defaults to ``False``.

    Returns:
        Any: :class:`SlicedDataLoader` for loader inputs, ``(x_chunk, Y)`` or ``(X, y_chunk)``
            for paired arrays, or ``x_chunk`` (`jax.Array`) for standalone arrays.

    Raises:
        ValueError: If an integer ``split_indices`` does not evenly divide the trailing axis
            (deferred until iteration for loader inputs).
        IndexError: If ``chunk_idx`` is out of bounds or a paired sequence lacks two elements
            (deferred until iteration for loader inputs).
        ZeroDivisionError: If ``split_indices == 0`` (deferred until iteration for loader inputs).
    """
    if hasattr(data, "__iter__") and hasattr(data, "dataset"):
        return SlicedDataLoader(data, split_indices, chunk_idx, slice_output)
    # If it's a raw tuple of (X, Y) or a raw X array
    if isinstance(data, (tuple, list)):
        if slice_output:
            return data[0], jnp.split(data[1], split_indices, axis=-1)[chunk_idx]
        else:
            return jnp.split(data[0], split_indices, axis=-1)[chunk_idx], data[1]
    return jnp.split(data, split_indices, axis=-1)[chunk_idx]


LoaderType = Union[DataLoader, LatentDataLoader, SlicedDataLoader]
"""Union[DataLoader, LatentDataLoader, SlicedDataLoader]: Type alias for standard dataloader structures."""

# ----------------------------------------------------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------------------------------------------------


class Dataset(Module):
    """Immutable Equinox PyTree dataset abstraction with lazy disk proxies and virtual overlays.

    Duck-types as a standard map-style PyTorch ``Dataset`` (implementing ``__len__``
    and ``__getitem__``) while remaining compatible with JAX/Equinox functional trees.
    Delegates disk reads to format-specific proxy objects (Zarr, HDF5, Parquet, NetCDF,
    CSV, MAT, or DataFrame) and supports zero-copy row filtering, derived virtual
    columns, and non-destructive row appends for active-learning loops.

    ### Process Architecture
    1. **Proxy binding:** Discover array-like column names on ``proxy`` during ``__check_init__``.
    2. **Virtual overlay:** Store derived columns in ``_virtual_columns`` and active-learning additions in ``_appended_data`` without mutating on-disk archives.
    3. **View resolution:** Resolve attribute and item lookups through virtual overrides, disk proxies, appended buffers, unraveled virtual stacks, and row transformations.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import pandas as pd
    from flowtangent.utils.data import load_dataset

    ds = load_dataset(
        pd.DataFrame(
            {"alpha": [0.0, 2.0, 4.0], "CL": [0.1, 0.3, 0.5]}
        )
    )
    ds = ds.add_variable("CL_sq", ds.CL**2, quiet=True)
    sub = ds.filter(ds.alpha > 0.0)
    assert len(sub) == 2
    ```

    Attributes:
        source (Any): Underlying file path, directory path, or in-memory DataFrame handle.
        proxy (Any): Format-specific backend proxy managing lazy or eager column reads.
    """

    source: Any = static_field()
    proxy: Any = static_field()
    _proxy_vars: tuple[str, ...] = static_field(())

    _virtual_columns: dict[str, jax.Array] = eqx.field(default_factory=dict)
    _indices: Optional[jax.Array] = None

    _transforms: tuple[Callable, ...] = static_field(())

    _appended_data: dict = eqx.field(default_factory=dict)
    _appended_len: int = 0

    def __check_init__(self):
        """Populate cached proxy variable names after Equinox module initialization."""
        super(Dataset, self).__check_init__()

        if getattr(self, "_proxy_vars", None) == ():
            if self.proxy is not None and self.proxy is not MISSING:
                p_vars = [
                    k for k in dir(self.proxy) if not k.startswith("_") and hasattr(getattr(self.proxy, k), "shape")
                ]
                object.__setattr__(self, "_proxy_vars", tuple(p_vars))

    @property
    def full_vars(self) -> list[str]:
        """Return sorted column names available across the disk proxy and virtual overlay.

        Returns:
            list[str]: Deduplicated, alphabetically sorted variable identifiers.
        """
        virtual_keys = list(self._virtual_columns.keys())
        return sorted(list(set(list(self._proxy_vars) + virtual_keys)))

    def transform_variable(self, transform_fn: Callable):
        """Return a shallow copy of the dataset with a row-level transform appended.

        Transforms are applied sequentially to the row dictionary returned by
        :meth:`__getitem__` and during batch assembly in :class:`StreamingDataset`.

        ### Usage Example
        ```python
        ds_scaled = ds.transform_variable(
            lambda row: {**row, "CL": 2.0 * row["CL"]}
        )
        ```

        Args:
            transform_fn (Callable[[dict[str, Any]], dict[str, Any]]): Mapping from a
                row/batch column dictionary to a transformed dictionary.

        Returns:
            Dataset: Shallow dataset copy carrying the extended transform pipeline.
        """
        new_tfs = self._transforms + (transform_fn,)
        new_ds = copy.copy(self)
        object.__setattr__(new_ds, "_transforms", new_tfs)
        return new_ds

    def add_variable(self, name: str, data: Optional[jax.Array] = None, quiet: bool = False) -> "Dataset":
        """Register a derived or placeholder column in the virtual overlay without disk mutation.

        Aligns ``data`` with the active filtered view when ``_indices`` is set, scattering
        values back into root-length coordinates and padding unselected rows with ``NaN``
        (for floating dtypes) or ``0`` (for integer/boolean dtypes).

        ### Usage Example
        ```python
        import jax.numpy as jnp

        ds_ext = ds.add_variable(
            "log10_Re", jnp.log10(ds.Re), quiet=True
        )
        ```

        Args:
            name (str): Column identifier to register or override in the virtual overlay.
            data (Optional[jax.Array]): 1D or ND array with leading axis matching ``len(self)``.
                When ``None``, allocates a 1D ``NaN`` vector across all root rows. Defaults to ``None``.
            quiet (bool): Suppress the ``UserWarning`` guarding against parameter-name typos.
                Defaults to ``False``.

        Returns:
            Dataset: New ``Dataset`` PyTree containing the virtual column.

        Raises:
            ValueError: If ``data`` is provided and ``len(data) != len(self)``.
        """
        if not quiet:
            warnings.warn(
                f"Creating virtual dataset column for new variable '{name}'. "
                "If this is a typo, check your Parameter names.",
                UserWarning,
                stacklevel=2,
            )

        root_len = self._len

        if data is None:
            full_data = jnp.full((root_len,), jnp.nan)
        else:
            data = jnp.asarray(data)
            if len(data) != len(self):
                raise ValueError(f"Data length {len(data)} != dataset length {len(self)}.")
            if self._indices is None:
                full_data = data
            else:
                full_data = jnp.full(
                    (root_len,) + data.shape[1:],
                    jnp.nan if jnp.issubdtype(data.dtype, jnp.floating) else 0,
                    dtype=data.dtype,
                )
                full_data = full_data.at[self._indices].set(data)  # noqa: PD008

        new_virtuals = {**self._virtual_columns, name: full_data}
        new_ds = eqx.tree_at(lambda d: d._virtual_columns, self, new_virtuals)
        return new_ds

    def compute_variable(
        self, name: str, expr_fn: Callable, chunk_size: int = 1000, quiet: bool = False, **compute_kwargs
    ):
        """Derive and materialize a virtual column via the proxy's out-of-core compute engine.

        Opens an ephemeral chunked compute context (e.g., Dask or Polars) on ``self.proxy``,
        evaluates ``expr_fn``, materializes the resulting array, and attaches it via
        :meth:`add_variable`.

        ### Usage Example
        ```python
        ds_derived = ds.compute_variable(
            "lift_to_drag",
            lambda env: env["CL"] / env["CD"],
            chunk_size=4096,
            quiet=True,
        )
        ```

        Args:
            name (str): Column identifier for the newly derived virtual variable.
            expr_fn (Callable[[Any], Any]): Callback accepting the proxy compute environment
                and returning a lazy or eager 1D/ND array of length ``len(self)``.
            chunk_size (int): Row/block chunk size passed to ``proxy._compute_engine``.
                Defaults to ``1000``.
            quiet (bool): Suppress the virtual-column creation ``UserWarning``. Defaults to ``False``.
            **compute_kwargs (Any): Additional backend-specific keyword arguments forwarded
                to ``proxy._compute_engine``.

        Returns:
            Dataset: New ``Dataset`` PyTree with the evaluated column stored in the virtual overlay.

        Raises:
            ValueError: If the materialized array length does not match ``len(self)``.
        """
        # 1. Ask the backend to spin up a temporary compute engine just for this math
        with self.proxy._compute_engine(chunk_size=chunk_size, **compute_kwargs) as compute_env:
            # 2. Execute the user's graph
            derived_data = expr_fn(compute_env)

            # 3. Force Dask/Polars to evaluate the graph and return a concrete numpy/JAX array
            if hasattr(derived_data, "compute"):
                concrete_array = jnp.asarray(derived_data.compute())
            else:  # For eager engines
                concrete_array = jnp.asarray(derived_data)

        # 4. Attach to the virtual overlay (which returns a new Dataset PyTree)
        return self.add_variable(name, concrete_array, quiet=quiet)

    def append(self, row_dict: dict[str, Any]) -> "Dataset":
        """Append a single observation row to the non-destructive active-learning overlay.

        Matches trailing shapes against existing dataset columns, automatically fills
        any omitted variables in ``full_vars`` with ``NaN``, and extends ``_indices``
        when appending to a filtered view.

        ### Usage Example
        ```python
        ds_next = ds.append({"alpha": 6.0, "CL": 0.72})
        ```

        Args:
            row_dict (dict[str, Any]): Mapping from column names to scalar or ND sample
                values matching each column's trailing dimensions.

        Returns:
            Dataset: New ``Dataset`` PyTree including the appended observation.

        Raises:
            ValueError: If a value in ``row_dict`` cannot be reshaped to ``(1, *trailing_shape)``.
        """
        new_appended = dict(self._appended_data)

        base_columns = {}
        for var in self.full_vars:
            if var in self._virtual_columns:
                base_col = self._virtual_columns[var]
            elif self.proxy is not MISSING:
                try:
                    base_col = getattr(self.proxy, var)
                except AttributeError:
                    continue
            else:
                continue
            if hasattr(base_col, "shape"):
                base_columns[var] = base_col

        for var, base_col in base_columns.items():
            # Extract the new value, defaulting to NaN if the oracle didn't provide it
            trailing_shape = base_col.shape[1:]
            if var in row_dict:
                val = jnp.asarray(row_dict[var]).reshape((1, *trailing_shape))
            else:
                val = jnp.full((1, *trailing_shape), jnp.nan)

            if var in new_appended:
                new_appended[var] = jnp.concatenate([new_appended[var], val], axis=0)
            else:
                new_appended[var] = val

        new = eqx.tree_at(lambda d: (d._appended_data, d._appended_len), self, (new_appended, self._appended_len + 1))
        if self._indices is not None:
            new_idx = object.__getattribute__(self, "_len") + self._appended_len
            new = eqx.tree_at(lambda d: d._indices, new, jnp.append(self._indices, new_idx))
        return new

    def filter(self, mask: jax.Array | np.ndarray) -> "Dataset":
        """Create a zero-copy row-filtered view from a boolean mask or integer index array.

        Composes cleanly across chained ``.filter(...)`` calls by remapping relative
        indices through any active ``_indices`` selection.

        ### Usage Example
        ```python
        import jax.numpy as jnp

        clean = ds.filter((ds.CD >= 1e-3) & (jnp.abs(ds.CM) <= 1.0))
        ```

        Args:
            mask (jax.Array | np.ndarray): 1D boolean mask of length ``len(self)`` or 1D
                integer index array selecting rows from the current view.

        Returns:
            Dataset: New ``Dataset`` PyTree restricted to the selected rows.
        """
        mask = jnp.asarray(mask)

        # Convert boolean mask to integer indices
        if mask.dtype == jnp.bool_:
            new_indices = jnp.where(mask)[0]
        else:
            new_indices = mask

        # If we are already a subset, map the new indices through the existing ones
        if self._indices is not None:
            new_indices = self._indices[new_indices]

        return eqx.tree_at(lambda d: d._indices, self, new_indices)

    def __getattr__(self, name: str) -> Any:
        """Resolve a column array across virtual overrides, disk proxies, and row filters.

        Attribute access concatenates appended active-learning rows and applies any
        active row filter (including multi-dimensional unraveling on virtually stacked
        Xarray datasets).

        ### Usage Example
        ```python
        import jax.numpy as jnp
        import pandas as pd
        from flowtangent.utils.data import DataFrameDataset

        dataset = DataFrameDataset(
            pd.DataFrame({"x": [0.0, 1.0, 2.0]})
        )
        subset = dataset.filter(jnp.array([2]))
        assert subset.x.shape == (1,)
        ```

        Args:
            name (str): Column identifier; names beginning with ``_`` fall back to standard
                object attribute lookup.

        Returns:
            Any: 1D or ND column array aligned with the active filtered view along axis ``0``.

        Raises:
            AttributeError: If ``name`` is not present in virtual columns or ``self.proxy``.
            ValueError: If appended rows have incompatible trailing dimensions for concatenation.
            OSError: If an underlying disk read fails.
        """
        if name.startswith("_"):
            return object.__getattribute__(self, name)

        # 1. Fetch the base column (from virtual columns or the backend proxy)
        base_col = None
        if hasattr(self, "_virtual_columns") and name in self._virtual_columns:
            base_col = self._virtual_columns[name]
        elif hasattr(self, "proxy") and self.proxy is not MISSING:
            try:
                base_col = getattr(self.proxy, name)
            except AttributeError:
                pass

        if base_col is None:
            raise AttributeError(f"Dataset has no variable '{name}'")

        # 2. Concatenate any appended active-learning rows to the end
        if hasattr(self, "_appended_data") and name in self._appended_data:
            base_col = jnp.concatenate([jnp.asarray(base_col), self._appended_data[name]], axis=0)

        if self._indices is not None:
            # 1. Convert JAX array to standard NumPy array
            idx_np = np.asarray(self._indices)

            # 2. Handle Xarray DataArrays specifically
            if hasattr(base_col, "values"):
                arr = base_col.values

                # 3. Handle virtual stacking by unraveling the indices
                if hasattr(self, "proxy") and getattr(self.proxy, "_virtual_stack", None):
                    stack_dims = self.proxy._virtual_stack
                    dim_sizes = tuple(self.proxy.ds.sizes[d] for d in stack_dims)

                    # Unravel the flat index array into N-D coordinate arrays
                    # e.g., returns (array([0, 1, ...]), array([41, 0, ...]))
                    unraveled = np.unravel_index(idx_np, dim_sizes)
                    idx_map = dict(zip(stack_dims, unraveled))

                    # Slice using ONLY the dimensions this specific variable has!
                    # For panel_data: slices (run, alpha). For foil_name: slices just (run).
                    actual_indices = tuple(idx_map[d] for d in base_col.dims if d in idx_map)

                    return arr[actual_indices]

                # Fallback for standard 1D Datasets
                return arr[idx_np]

            # Fallback for standard NumPy/JAX arrays (e.g., appended active-learning data)
            return base_col[idx_np]

        return base_col

    # --- PyTorch DataLoader Compatibility ---
    def __len__(self) -> int:
        """Return the number of accessible rows in the active dataset view.

        Returns:
            int: Filtered index count when filtered, otherwise root length plus appended rows.
        """
        if self._indices is not None:
            return len(self._indices)
        return object.__getattribute__(self, "_len") + self._appended_len

    def __getitem__(self, idx: int | slice) -> dict[str, Any]:
        """Retrieve a single row dictionary or sliced column dictionary from the dataset.

        Resolves negative integer indices against ``len(self)``, routes single-row reads
        through fast-path proxy accessors, and applies registered ``_transforms``.

        ### Usage Example
        ```python
        import pandas as pd
        from flowtangent.utils.data import DataFrameDataset

        dataset = DataFrameDataset(
            pd.DataFrame({"x": [0.0, 1.0, 2.0]})
        )
        assert dataset[-1]["x"] == 2.0
        assert dataset[:2]["x"].shape == (2,)
        ```

        Args:
            idx (int | slice): Integer row offset or ``slice`` along axis ``0`` of the
                active filtered view.

        Returns:
            dict[str, Any]: Mapping from every variable in :attr:`full_vars` to its
                scalar/entry value (for ``int``) or sliced sub-array (for ``slice``).

        Raises:
            IndexError: If an underlying array or proxy rejects an out-of-range index.
            KeyError: If an appended row is missing an expected variable entry.
            AttributeError: If a variable in :attr:`full_vars` cannot be resolved.
            OSError: If an underlying file read fails.
        """
        # Fast-path for single integer indexing (PyTorch DataLoader)
        if isinstance(idx, int):
            row = {}
            total_len = len(self)
            if idx < 0:
                idx += total_len

            actual_idx = idx if self._indices is None else self._indices[idx]
            orig_len = object.__getattribute__(self, "_len")

            for var in self.full_vars:
                # 1. Is it an active-learning row?
                if actual_idx >= orig_len:
                    row[var] = self._appended_data[var][actual_idx - orig_len]

                # 2. Is it a virtual column?
                elif var in self._virtual_columns:
                    row[var] = self._virtual_columns[var][actual_idx]

                # 3. It must be on disk
                else:
                    row[var] = self.proxy.get_row(var, actual_idx)
        else:
            # Fallback for slices
            row = {}
            for var in self.full_vars:
                row[var] = getattr(self, var)[idx]

        for tf in self._transforms:
            row = tf(row)

        return row


class StreamingDataset(IterableDataset):
    """Stream pre-collated ``(X_batch, Y_batch)`` JAX matrices from in-memory or lazy datasets.

    Subclasses PyTorch's ``IterableDataset`` to bypass per-row ``__getitem__`` overhead
    on multi-million-row archives. Automatically detects RAM-resident datasets for direct
    NumPy slicing, and falls back to block-shuffled, bounded-memory (128 MB) slab reads
    through ``proxy._compute_engine`` for out-of-core Zarr/HDF5/Parquet stores.

    ### Process Architecture
    1. **Residency check:** Inspect columns via :func:`_array_in_memory` before opening any Dask/Polars compute context.
    2. **In-memory fast path:** Permute indices globally and slice pre-bound NumPy column buffers directly.
    3. **Out-of-core block shuffle:** Partition sorted indices into contiguous ``io_block`` slabs, shuffle block order, refill a 128 MB host ring buffer above a 50% low-water mark, and permute rows in-buffer before yielding JAX arrays.

    ### Usage Example
    ```python
    import pandas as pd
    from flowtangent.utils.data import (
        load_dataset,
        StreamingDataset,
    )

    ds = load_dataset(
        pd.DataFrame(
            {
                "x1": [1.0, 2.0, 3.0],
                "x2": [4.0, 5.0, 6.0],
                "y": [0.1, 0.2, 0.3],
            }
        )
    )
    stream = StreamingDataset(
        ds,
        in_names=["x1", "x2"],
        out_names=["y"],
        batch_size=2,
        shuffle=False,
    )
    x_batch, y_batch = next(iter(stream))
    assert x_batch.shape == (2, 2)
    ```

    Attributes:
        dataset (Dataset): Underlying FlowTangent dataset supplying base, virtual, and appended columns.
        in_names (list[str]): Ordered feature column names stacked along axis ``1`` into ``X_batch``.
        out_names (list[str]): Ordered target column names stacked along axis ``1`` into ``Y_batch``.
        batch_size (int): Maximum number of rows emitted per yielded ``(X_batch, Y_batch)`` pair.
        shuffle (bool): Whether to permute rows (in-memory) or block-shuffle via host buffer (out-of-core).
        total_rows (int): Cached row count ``len(dataset)`` at stream construction.
        read_cols (list[str]): Subset of dataset columns materialized prior to row transforms and stacking.

    Args:
        dataset (Dataset): Underlying FlowTangent :class:`Dataset` instance.
        in_names (list[str]): Column names stacked into the 2D input matrix ``X_batch``.
        out_names (list[str]): Column names stacked into the 2D target matrix ``Y_batch``.
        batch_size (int): Number of rows yielded per mini-batch. Defaults to ``16384``.
        shuffle (bool): Randomize sample order across each epoch when ``True``. Defaults to ``True``.
        read_cols (Optional[list[str]]): Explicit list of columns to read from storage (useful when
            ``_transforms`` only depend on ``in_names + out_names``); defaults to ``dataset.full_vars``.
    """

    _SHUFFLE_BUFFER_BYTES: int = 128 * (1024**2)  # 128 MB CPU buffer budget

    def __init__(
        self,
        dataset,
        in_names: list[str],
        out_names: list[str],
        batch_size: int = 16384,
        shuffle: bool = True,
        read_cols: Optional[list[str]] = None,
    ):
        """Initialize the streaming batch iterator over ``dataset``.

        Args:
            dataset (Dataset): Underlying FlowTangent :class:`Dataset` instance.
            in_names (list[str]): Column names stacked into the 2D input matrix ``X_batch``.
            out_names (list[str]): Column names stacked into the 2D target matrix ``Y_batch``.
            batch_size (int): Number of rows yielded per mini-batch. Defaults to ``16384``.
            shuffle (bool): Randomize sample order across each epoch when ``True``. Defaults to ``True``.
            read_cols (Optional[list[str]]): Explicit subset of columns to fetch before transforms;
                defaults to ``dataset.full_vars`` when ``None``.
        """
        super().__init__()
        self.dataset = dataset
        self.in_names = in_names
        self.out_names = out_names
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.total_rows = len(dataset)
        self.read_cols = read_cols if read_cols is not None else dataset.full_vars

    def __len__(self) -> int:
        """Return the number of mini-batches yielded per pass over ``dataset``.

        Returns:
            int: Ceiling division ``ceil(total_rows / batch_size)``.
        """
        return math.ceil(self.total_rows / self.batch_size)

    @cached_property
    def _dataset_in_memory(self) -> bool:
        """Determine whether all ``read_cols`` are already resident in host/device RAM.

        Returns:
            bool: ``True`` if every non-virtual proxy column in ``read_cols`` is eager in RAM.
        """
        proxy = getattr(self.dataset, "proxy", None)
        if proxy is None:
            return True
        virtuals = getattr(self.dataset, "_virtual_columns", {})
        for name in self.read_cols:
            if name not in virtuals and hasattr(proxy, name):
                if not _array_in_memory(getattr(proxy, name)):
                    return False
        return True

    @cached_property
    def _mem_columns(self) -> dict[str, tuple[np.ndarray, Optional[tuple[str, ...]]]]:
        """Cache pre-extracted NumPy buffers and dimension tuples for RAM-resident columns.

        Returns:
            dict[str, tuple[np.ndarray, Optional[tuple[str, ...]]]]: Mapping from column name
                to ``(buffer, dims_or_none)`` when :attr:`_dataset_in_memory` is ``True``.
        """
        cols: dict[str, tuple[np.ndarray, Optional[tuple[str, ...]]]] = {}
        proxy = getattr(self.dataset, "proxy", None)
        if proxy is None or not self._dataset_in_memory:
            return cols

        virtuals = getattr(self.dataset, "_virtual_columns", {})
        for name in self.read_cols:
            if name not in virtuals and hasattr(proxy, name):
                col_obj = getattr(proxy, name)
                col_dims = getattr(col_obj, "dims", None)
                col_np = np.asarray(col_obj.values if hasattr(col_obj, "values") else col_obj)
                cols[name] = (
                    col_np,
                    tuple(col_dims) if col_dims is not None else None,
                )
        return cols

    def _extract(self, lazy_arr, indices, actual_dims=None):
        """Extract indexed values from an eager or lazy backend array as a NumPy buffer.

        Routes across direct NumPy indexing, contiguous 1D slices, compact ND Xarray
        bounding-box slabs, Dask ``vindex``, generic fancy indexing, and bounded block
        fetches for strict Zarr/HDF5 handles.

        Args:
            lazy_arr (Any): Eager array or lazy Xarray/Dask/Zarr/HDF5 array handle.
            indices (Any): 1D integer index array or tuple of per-axis index arrays.
            actual_dims (Optional[tuple[str, ...]]): Dimension names corresponding to ``indices``
                when indexing a multi-dimensional Xarray variable. Defaults to ``None``.

        Returns:
            np.ndarray: Materialized NumPy slice corresponding to ``indices``.

        Raises:
            TypeError: If ``indices`` is a multi-dimensional tuple and no supported ND
        """
        # 0. In-Memory Direct NumPy Fast Path (converts PandasIndexingAdapter -> ndarray safely)
        if _array_in_memory(lazy_arr):
            raw_buf = np.asarray(lazy_arr.values if hasattr(lazy_arr, "values") else lazy_arr)
            if not isinstance(indices, tuple):
                return np.asarray(raw_buf[indices])
            if actual_dims is not None and len(indices) == len(actual_dims):
                return np.asarray(raw_buf[indices])

        # 1. Contiguous 1D Slice Fast Path
        if not isinstance(indices, tuple) and len(indices) > 0:
            if indices[-1] - indices[0] == len(indices) - 1:
                res = lazy_arr[indices[0] : indices[-1] + 1]
                if hasattr(res, "compute"):
                    return res.compute()
                if hasattr(res, "values"):
                    return res.values
                return np.asarray(res)

        # Try Xarray Native Selection
        if hasattr(lazy_arr, "isel"):
            if isinstance(indices, tuple) and actual_dims is not None:
                indexed_dims = [d for d in actual_dims if d in getattr(lazy_arr, "dims", actual_dims)]
                if len(indexed_dims) == len(indices) == len(actual_dims) and len(indices[0]) > 0:
                    mins = [int(idx.min()) for idx in indices]
                    spans = [int(idx.max()) - lo + 1 for idx, lo in zip(indices, mins)]
                    # If the ND bounding slab is compact (e.g. contiguous io_block), read one slab
                    # instead of building a pointwise Dask vindex graph
                    if math.prod(spans) <= max(8 * len(indices[0]), 65536):
                        slab_isel = {dim: slice(lo, lo + sp) for dim, lo, sp in zip(indexed_dims, mins, spans)}
                        slab = lazy_arr.isel(**slab_isel)
                        slab_np = (
                            slab.compute().values
                            if hasattr(slab, "compute")
                            else np.asarray(slab.values if hasattr(slab, "values") else slab)
                        )
                        local_idx = tuple(idx - lo for idx, lo in zip(indices, mins))
                        return np.asarray(slab_np[local_idx])

                idx_dict = {dim: xr.DataArray(idx) for dim, idx in zip(actual_dims, indices)}
                res = lazy_arr.isel(**idx_dict)
            else:
                res = lazy_arr.isel({lazy_arr.dims[0]: xr.DataArray(indices)})

            if hasattr(res, "compute"):
                return res.compute()
            if hasattr(res, "values"):
                return res.values
            return np.asarray(res)

        # Try Dask Native Selection
        if hasattr(lazy_arr, "vindex"):
            res = lazy_arr.vindex[indices]
            if hasattr(res, "compute"):
                return res.compute()
            return np.asarray(res)

        # Try Universal Python Fancy Indexing
        try:
            res = lazy_arr[indices]
            if hasattr(res, "compute"):
                return res.compute()
            if hasattr(res, "values"):
                return res.values
            return np.asarray(res)
        except Exception:
            pass  # Backend rejected standard fancy indexing

        # Bounded memory block fetch (for strict Zarr/HDF5)
        if not isinstance(indices, tuple):
            min_idx, max_idx = int(indices.min()), int(indices.max())
            block = lazy_arr[min_idx : max_idx + 1]
            if hasattr(block, "compute"):
                block = block.compute()
            elif hasattr(block, "values"):
                block = block.values
            else:
                block = np.asarray(block)
            return block[indices - min_idx]

        raise TypeError(f"Could not extract ND indices from backend array of type {type(lazy_arr)}")

    def _read_index_slice(
        self,
        batch_indices: np.ndarray,
        *,
        orig_len: int,
        virtuals: dict,
        appended: dict,
        backend_arrays: dict,
        proxy: Any,
        virtual_stack: Any,
        mem_columns: Optional[dict[str, tuple[np.ndarray, Optional[tuple[str, ...]]]]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Materialize and stack ``(X_np, Y_np)`` arrays for a batch of root row indices.

        Merges base/virtual disk slices with appended active-learning rows, unravels
        virtual Xarray stack coordinates when active, applies dataset ``_transforms``,
        and stacks ``in_names`` and ``out_names`` into 2D host matrices.

        Args:
            batch_indices (np.ndarray): 1D integer root indices to fetch.
            orig_len (int): Root dataset length prior to appended active-learning rows.
            virtuals (dict): Virtual column dictionary from ``dataset._virtual_columns``.
            appended (dict): Appended row dictionary from ``dataset._appended_data``.
            backend_arrays (dict): Lazy or compute-engine column handles keyed by name.
            proxy (Any): Dataset backend proxy object.
            virtual_stack (Any): Tuple of stacked dimension names when virtual unraveling is active.
            mem_columns (Optional[dict[str, tuple[np.ndarray, Optional[tuple[str, ...]]]]]): Optional
                pre-extracted NumPy column cache for in-memory fast-path reads. Defaults to ``None``.

        Returns:
            tuple[np.ndarray, np.ndarray]: Tuple ``(X_np, Y_np)`` of 2D host matrices with
                leading dimension ``len(batch_indices)``.
        """
        base_mask = batch_indices < orig_len
        base_idx = batch_indices[base_mask]
        app_idx = batch_indices[~base_mask] - orig_len

        idx_map = None
        if virtual_stack is not None and len(base_idx) > 0:
            xr_ds = getattr(proxy, "ds")
            dim_sizes = tuple(xr_ds.sizes[d] for d in virtual_stack)
            idx_map = dict(zip(virtual_stack, np.unravel_index(base_idx, dim_sizes)))

        raw_dict = {}
        for name in self.read_cols:
            base_data = None
            if name in virtuals:
                if len(base_idx) > 0:
                    base_data = np.asarray(virtuals[name][base_idx])
            elif mem_columns is not None and name in mem_columns:
                if len(base_idx) > 0:
                    col_np, col_dims = mem_columns[name]
                    if idx_map is not None and col_dims is not None:
                        indexer = tuple(idx_map[d] if d in idx_map else slice(None) for d in col_dims)
                        base_data = col_np[indexer]
                    else:
                        base_data = col_np[base_idx]
            else:
                lazy_arr = backend_arrays.get(name)
                if lazy_arr is None and hasattr(proxy, name):
                    lazy_arr = getattr(proxy, name)

                if lazy_arr is not None and len(base_idx) > 0:
                    actual_dims = getattr(lazy_arr, "dims", None)
                    if idx_map is not None and actual_dims is not None:
                        indexed_dims = tuple(d for d in actual_dims if d in idx_map)
                        actual_indices = tuple(idx_map[d] for d in indexed_dims)
                        base_data = np.asarray(self._extract(lazy_arr, actual_indices, indexed_dims))
                    else:
                        base_data = np.asarray(self._extract(lazy_arr, base_idx))

            app_data = np.asarray(appended[name][app_idx]) if (len(app_idx) > 0 and name in appended) else None

            if base_data is not None and app_data is not None:
                raw_dict[name] = np.concatenate([base_data, app_data], axis=0)
            elif base_data is not None:
                raw_dict[name] = base_data
            elif app_data is not None:
                raw_dict[name] = app_data

        for tf in getattr(self.dataset, "_transforms", ()):
            raw_dict = tf(raw_dict)

        X_np = np.column_stack([np.asarray(raw_dict[name]) for name in self.in_names])
        Y_np = np.column_stack([np.asarray(raw_dict[name]) for name in self.out_names])
        return X_np, Y_np

    def __iter__(self):
        """Yield pre-collated ``(X_batch, Y_batch)`` JAX arrays across the dataset.

        Returns:
            Iterator[tuple[jax.Array, jax.Array]]: Stream of 2D input and target batches
                with shapes ``(B, len(in_names))`` and ``(B, len(out_names))`` (or wider
                if individual columns carry trailing dimensions).
        """
        rng = np.random.default_rng(seed=42)

        proxy = getattr(self.dataset, "proxy", None)
        has_proxy = proxy is not None and getattr(proxy, "_compute_engine", None) is not None
        virtual_stack = getattr(proxy, "_virtual_stack", None) if has_proxy else None

        orig_len = getattr(self.dataset, "_len", self.total_rows)
        raw_indices = getattr(self.dataset, "_indices", None)
        base_indices = np.asarray(raw_indices) if raw_indices is not None else np.arange(self.total_rows)

        virtuals = getattr(self.dataset, "_virtual_columns", {})
        appended = getattr(self.dataset, "_appended_data", {})

        # In Memory Path: Already in RAM -> skip _compute_engine, pre-bind NumPy arrays once
        if self._dataset_in_memory:
            read_kw = dict(
                orig_len=orig_len,
                virtuals=virtuals,
                appended=appended,
                backend_arrays={},
                proxy=proxy,
                virtual_stack=virtual_stack,
                mem_columns=self._mem_columns,
            )

            epoch_indices = rng.permutation(base_indices) if self.shuffle else base_indices

            for start in range(0, len(epoch_indices), self.batch_size):
                idx_slice = epoch_indices[start : start + self.batch_size]
                X_np, Y_np = self._read_index_slice(idx_slice, **read_kw)
                yield jnp.asarray(X_np), jnp.asarray(Y_np)
            return

        # OUT-OF-CORE PATH: Enter _compute_engine only when data is actually lazy/on-disk
        bytes_per_row = max(len(self.read_cols), 1) * 8
        buf_target = max(4 * self.batch_size, self._SHUFFLE_BUFFER_BYTES // bytes_per_row)
        io_block = int(np.clip(buf_target // 128, 512, 8192))

        @contextmanager
        def get_backend_arrays():
            if has_proxy:
                with proxy._compute_engine(chunk_size=self.batch_size) as arrs:
                    yield arrs
            elif proxy is not None:
                yield {k: getattr(proxy, k) for k in dir(proxy) if not k.startswith("_")}
            else:
                yield {}

        with get_backend_arrays() as backend_arrays:
            read_kw = dict(
                orig_len=orig_len,
                virtuals=virtuals,
                appended=appended,
                backend_arrays=backend_arrays,
                proxy=proxy,
                virtual_stack=virtual_stack,
            )

            if not self.shuffle:
                for start in range(0, len(base_indices), self.batch_size):
                    idx_slice = base_indices[start : start + self.batch_size]
                    X_np, Y_np = self._read_index_slice(idx_slice, **read_kw)
                    yield jnp.asarray(X_np), jnp.asarray(Y_np)
                return

            sorted_indices = np.sort(base_indices)
            block_starts = np.arange(0, len(sorted_indices), io_block)
            rng.shuffle(block_starts)
            block_ptr = 0
            n_blocks = len(block_starts)

            buf_X: Optional[np.ndarray] = None
            buf_Y: Optional[np.ndarray] = None
            low_water = max(self.batch_size, buf_target // 2)

            while block_ptr < n_blocks or (buf_X is not None and len(buf_X) > 0):
                if block_ptr < n_blocks and (buf_X is None or len(buf_X) < low_water):
                    chunks_X = [buf_X] if (buf_X is not None and len(buf_X) > 0) else []
                    chunks_Y = [buf_Y] if (buf_Y is not None and len(buf_Y) > 0) else []
                    cur_rows = len(buf_X) if buf_X is not None else 0

                    while block_ptr < n_blocks and cur_rows < buf_target:
                        b_start = int(block_starts[block_ptr])
                        block_ptr += 1
                        idx_slice = sorted_indices[b_start : b_start + io_block]
                        xb, yb = self._read_index_slice(idx_slice, **read_kw)
                        chunks_X.append(xb)
                        chunks_Y.append(yb)
                        cur_rows += len(xb)

                    buf_X = np.concatenate(chunks_X, axis=0)
                    buf_Y = np.concatenate(chunks_Y, axis=0)
                    perm = rng.permutation(len(buf_X))
                    buf_X, buf_Y = buf_X[perm], buf_Y[perm]

                assert buf_X is not None and buf_Y is not None
                take = min(self.batch_size, len(buf_X))
                yield jnp.asarray(buf_X[:take]), jnp.asarray(buf_Y[:take])
                buf_X, buf_Y = buf_X[take:], buf_Y[take:]


def load_dataset(source: Union[str, Path, Any], *args, **kwargs) -> Dataset:
    """Detect a storage format or DataFrame handle and instantiate its ``Dataset`` subclass.

    Routes file/directory paths by extension across Zarr (``.zarr``), HDF5 (``.h5``,
    ``.hdf5``), Parquet (``.parquet``), CSV (``.csv``), NetCDF (``.nc``, ``.nc4``,
    ``.netcdf``), and MATLAB (``.mat``) backends, and wraps in-memory Pandas-style
    DataFrames exposing ``.columns`` and ``.iloc`` in :class:`DataFrameDataset`.

    ### Usage Example
    ```python
    import pandas as pd
    import flowtangent as ft

    ds = ft.utils.data.load_dataset(
        pd.DataFrame({"Mach": [0.2, 0.5], "CL": [0.4, 0.45]})
    )
    assert "Mach" in ds.full_vars
    ```

    Args:
        source (Union[str, Path, Any]): Path to an on-disk dataset archive/file, or an
            in-memory DataFrame exposing ``columns`` and ``iloc``.
        *args (Any): Positional arguments forwarded to the resolved :class:`Dataset` subclass.
        **kwargs (Any): Keyword arguments forwarded to the resolved :class:`Dataset` subclass.

    Returns:
        Dataset: Concrete format-specific :class:`Dataset` subclass bound to ``source``.

    Raises:
        ValueError: If ``source`` is ``None`` or carries an unrecognized file extension.
        TypeError: If ``source`` is neither a path-like object nor a supported DataFrame.
    """
    if source is None:
        raise ValueError("ft.Dataset requires a source when instantiated directly.")

    if isinstance(source, (str, Path)):
        src_str = str(source).lower()
        ext = src_str.split(".")[-1]

        ext_dict = {
            "zarr": ZarrDataset,
            "h5": HDF5Dataset,
            "hdf5": HDF5Dataset,
            "parquet": ParquetDataset,
            "csv": CSVDataset,
            "nc": NetCDFDataset,
            "nc4": NetCDFDataset,
            "netcdf": NetCDFDataset,
            "mat": MATDataset,
        }

        if ext in ext_dict:
            # Instantiate manually to bypass Equinox initialization strictness
            return ext_dict[ext](source, *args, **kwargs)
        else:
            raise ValueError(f"Unsupported data format extension: {source}")

    elif hasattr(source, "columns") and hasattr(source, "iloc"):
        return DataFrameDataset(source, *args, **kwargs)

    raise TypeError(f"Unsupported data source type: {type(source)}")


# ----------------------------------------------------------------------------------------------------------------------
# Dataset Proxies
# ----------------------------------------------------------------------------------------------------------------------


class MemoryProxy:
    """In-memory column proxy for eager tabular backends (CSV, MAT, and DataFrames).

    Exposes dictionary-backed column arrays via attribute lookup, single-row
    indexing, and a pass-through compute context so eager datasets share the same
    proxy interface as out-of-core storage backends.

    ### Usage Example
    ```python
    import numpy as np
    from flowtangent.utils.data import MemoryProxy

    proxy = MemoryProxy(
        {
            "Mach": np.array([0.2, 0.4]),
            "CL": np.array([0.5, 0.6]),
        }
    )
    assert proxy.get_row("CL", 1) == 0.6
    ```

    Args:
        data_dict (dict[str, Any]): Mapping from column identifiers to 1D or ND arrays
            aligned along leading row axis ``0``.
    """

    def __init__(self, data_dict: dict):
        """Initialize the in-memory proxy around ``data_dict``.

        Args:
            data_dict (dict[str, Any]): Mapping from column identifiers to in-memory arrays.
        """
        self._data = data_dict

    def __getattr__(self, name: str):
        """Retrieve an in-memory column array by variable name.

        Args:
            name (str): Column identifier; leading-underscore names are rejected.

        Returns:
            Any: Full column buffer stored under ``name``.

        Raises:
            AttributeError: If ``name`` starts with ``_`` or is absent from ``_data``.
        """
        if name.startswith("_"):
            raise AttributeError
        if name in self._data:
            return self._data[name]
        raise AttributeError(f"MemoryProxy has no attribute '{name}'")

    def __dir__(self):
        """List registered column names for attribute discovery in :class:`Dataset`.

        Returns:
            list[str]: Column keys stored in ``_data``.
        """
        return list(self._data.keys())

    def get_row(self, name: str, idx: int):
        """Extract a single row entry from an in-memory column buffer.

        Args:
            name (str): Column identifier to index.
            idx (int): Zero-based row offset along axis ``0``.

        Returns:
            Any: Scalar or sub-array slice at ``_data[name][idx]``.

        Raises:
            AttributeError: If ``name`` is not present in ``_data``.
            IndexError: If ``idx`` is out of bounds for the target column.
        """
        if name not in self._data:
            raise AttributeError(f"MemoryProxy has no attribute '{name}'")
        return self._data[name][idx]

    @contextmanager
    def _compute_engine(self, **kwargs):
        """Yield the raw in-memory column dictionary as an eager compute context.

        Args:
            **kwargs (Any): Unused backend options accepted for interface parity.

        Yields:
            dict[str, Any]: Underlying ``_data`` dictionary of column arrays.
        """
        yield self._data


class ParquetProxy:
    """Lazy column-caching proxy for Apache Parquet tabular archives.

    Defers disk I/O until individual columns are requested via PyArrow, caches
    accessed columns in host memory, and exposes a Polars ``LazyFrame`` scan for
    out-of-core derived-variable expressions.

    ### Usage Example
    ```python
    from flowtangent.utils.data import ParquetProxy

    # proxy = ParquetProxy("runs.parquet", columns=["Re", "CL", "CD"])
    # cl_val = proxy.get_row("CL", 0)
    ```

    Args:
        file_path (str | Path): Path to the on-disk ``.parquet`` file.
        columns (list[str]): Ordered schema column names exposed by the file.
    """

    def __init__(self, file_path: str | Path, columns: list):
        """Bind a Parquet file path and initialize an empty PyArrow column cache.

        Args:
            file_path (str | Path): Path to the on-disk ``.parquet`` file.
            columns (list[str]): Column names available in the Parquet schema.
        """
        self._file_path = file_path
        self._columns = columns
        # Cache to store columns as they are requested
        self._column_cache = {}

    def get_row(self, name: str, idx: int):
        """Read a single Python scalar/value at ``idx``, caching the PyArrow column on first access.

        Args:
            name (str): Parquet column name to query.
            idx (int): Zero-based row index.

        Returns:
            Any: Deserialized Python value via ``pyarrow.Scalar.as_py()``.

        Raises:
            AttributeError: If ``name`` is not listed in ``_columns``.
            IndexError: If ``idx`` falls outside the column bounds.
            OSError: If PyArrow fails to read ``_file_path``.
        """
        if name not in self._columns:
            raise AttributeError(f"ParquetProxy has no column '{name}'")

        # Load the column from disk only if it hasn't been accessed yet
        if name not in self._column_cache:
            table = pq.read_table(self._file_path, columns=[name])
            self._column_cache[name] = table.column(name)

        return self._column_cache[name][idx].as_py()

    def __getattr__(self, name: str):
        """Load (or fetch from cache) a Parquet column as a contiguous NumPy array.

        Args:
            name (str): Parquet column identifier; leading-underscore names are rejected.

        Returns:
            np.ndarray: Materialized 1D or ND NumPy column buffer.

        Raises:
            AttributeError: If ``name`` starts with ``_`` or is not in ``_columns``.
            OSError: If PyArrow fails to read ``_file_path``.
        """
        if name.startswith("_"):
            raise AttributeError
        if name in self._columns:
            if name not in self._column_cache:
                table = pq.read_table(self._file_path, columns=[name])
                self._column_cache[name] = table.column(name)
            return self._column_cache[name].to_numpy()
        raise AttributeError(f"ParquetProxy has no column '{name}'")

    def __dir__(self):
        """Return available Parquet column names for dataset schema discovery.

        Returns:
            list[str]: Registered column names from ``_columns``.
        """
        return self._columns

    @contextmanager
    def _compute_engine(self, **kwargs):
        """Open a lazy Polars Parquet scan for out-of-core column derivations.

        Args:
            **kwargs (Any): Unused backend options accepted for interface parity.

        Yields:
            pl.LazyFrame: Lazy Polars query handle over ``_file_path``.
        """
        df = pl.scan_parquet(self._file_path)
        yield df


class ZarrGroupProxy:
    """Lazy hierarchical proxy for chunked arrays and subgroups inside a Zarr store.

    Resolves nested Zarr groups recursively into child :class:`ZarrGroupProxy` views,
    reads only touched chunks during single-row indexing, and wraps arrays in
    axis-0-chunked Dask handles for out-of-core expressions.

    ### Usage Example
    ```python
    from flowtangent.utils.data import ZarrGroupProxy

    # proxy = ZarrGroupProxy("muiuc_4d.zarr")
    # row0 = proxy.get_row("foil_name", 0)
    ```

    Args:
        zarr_path (str): Root path to the on-disk ``.zarr`` directory store.
        group_path (str): Relative slash-delimited subgroup path inside the store.
            Defaults to ``""`` (root group).
    """

    def __init__(self, zarr_path: str, group_path: str = ""):
        """Bind a read-only Zarr store path and optional subgroup prefix.

        Args:
            zarr_path (str): Root path to the on-disk ``.zarr`` store.
            group_path (str): Relative subgroup path within the store. Defaults to ``""``.
        """
        self._zarr_path = zarr_path
        self._group_path = group_path

    def _get_zarr_obj(self):
        """Open the root Zarr group in read-only mode and navigate to ``_group_path``.

        Returns:
            zarr.Group: Active Zarr group handle.
        """
        root = zarr.open_group(self._zarr_path, mode="r")
        return root[self._group_path] if self._group_path else root

    def __getattr__(self, name: str):
        """Resolve a child Zarr array handle or nested :class:`ZarrGroupProxy`.

        Args:
            name (str): Array or subgroup key within the current Zarr group.

        Returns:
            Any: ``zarr.Array`` leaf handle or nested :class:`ZarrGroupProxy` instance.

        Raises:
            AttributeError: If ``name`` starts with ``_`` or does not exist in the group.
        """
        if name.startswith("_"):
            raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

        obj = self._get_zarr_obj()
        if name not in obj:
            raise AttributeError(f"Zarr group '{self._group_path or 'root'}' has no subgroup or array '{name}'.")

        target = obj[name]
        next_path = f"{self._group_path}/{name}" if self._group_path else name

        if isinstance(target, zarr.Group):
            return ZarrGroupProxy(self._zarr_path, next_path)
        return target

    def __dir__(self):
        """List member array and subgroup keys inside the current Zarr group.

        Returns:
            list[str]: Keys available at ``_group_path``.
        """
        return list(self._get_zarr_obj().keys())

    def get_row(self, name: str, idx: int):
        """Slice a single row ``idx`` from Zarr array ``name``, reading only touched chunks.

        Args:
            name (str): Array key within the current Zarr group.
            idx (int): Zero-based row index along axis ``0``.

        Returns:
            Any: Materialized scalar or ND slice for row ``idx``.

        Raises:
            AttributeError: If ``name`` is not present in the Zarr group.
            IndexError: If ``idx`` is out of bounds for the Zarr array.
        """
        obj = self._get_zarr_obj()
        if name not in obj:
            raise AttributeError(f"Zarr group '{self._group_path or 'root'}' has no array '{name}'.")
        # Slicing the Zarr array object reads only that specific chunk from disk
        return obj[name][idx]

    @contextmanager
    def _compute_engine(self, chunk_size: int = 1000, **kwargs):
        """Yield a dictionary of Dask arrays backed by the group's Zarr arrays.

        Chunks each array along axis ``0`` with ``chunk_size`` while keeping trailing
        dimensions contiguous.

        Args:
            chunk_size (int): Leading-axis Dask chunk length. Defaults to ``1000``.
            **kwargs (Any): Unused backend options accepted for interface parity.

        Yields:
            dict[str, da.Array]: Mapping from Zarr array names to lazy Dask arrays.
        """
        obj = self._get_zarr_obj()
        arrays = {}

        # Build a dictionary of Dask arrays to bypass Xarray metadata requirements
        for key in obj.keys():
            if isinstance(obj[key], zarr.Array):
                # Chunk along the primary axis (0), leaving trailing dimensions whole
                chunks = (chunk_size,) + obj[key].shape[1:]
                arrays[key] = da.from_zarr(obj[key], chunks=chunks)

        yield arrays


class HDF5GroupProxy:
    """Lazy hierarchical proxy for datasets and subgroups within an HDF5 archive.

    Opens ``h5py.File`` handles contextually for metadata discovery, single-row reads,
    and Dask-backed out-of-core compute sessions. Note that accessing a dataset handle
    directly via ``__getattr__`` returns the ``h5py.Dataset`` created inside a short-lived
    context, so downstream consumers should prefer :meth:`get_row` or :meth:`_compute_engine`.

    ### Usage Example
    ```python
    from flowtangent.utils.data import HDF5GroupProxy

    # proxy = HDF5GroupProxy("archive.h5", group_path="polars")
    # sample = proxy.get_row("CL", 0)
    ```

    Args:
        file_path (str | Path): Path to the on-disk ``.h5`` or ``.hdf5`` file.
        group_path (str): Slash-delimited subgroup path inside the HDF5 hierarchy.
            Defaults to ``""`` (root group).
    """

    def __init__(self, file_path: str | Path, group_path: str = ""):
        """Bind an HDF5 file path and optional internal group path.

        Args:
            file_path (str | Path): Path to the ``.h5`` / ``.hdf5`` file.
            group_path (str): Internal subgroup path. Defaults to ``""``.
        """
        self._file_path = str(file_path)
        self._group_path = group_path

    def _get_obj(self, f):
        """Resolve ``_group_path`` inside an open ``h5py.File`` handle.

        Args:
            f (h5py.File): Open read-only HDF5 file handle.

        Returns:
            h5py.Group | h5py.File: Target HDF5 group object.
        """
        return f[self._group_path] if self._group_path else f

    def __getattr__(self, name: str):
        """Resolve a nested :class:`HDF5GroupProxy` or ``h5py.Dataset`` member.

        Args:
            name (str): Subgroup or dataset key inside the current HDF5 group.

        Returns:
            Any: Nested :class:`HDF5GroupProxy` for subgroups or ``h5py.Dataset`` handle.

        Raises:
            AttributeError: If ``name`` starts with ``_`` or is absent from the group.
            OSError: If ``h5py`` cannot open ``_file_path``.
        """
        if name.startswith("_"):
            raise AttributeError

        with h5py.File(self._file_path, "r") as f:
            group = self._get_obj(f)
            if name not in group:
                raise AttributeError

            target = group[name]
            next_path = f"{self._group_path}/{name}" if self._group_path else name

            if isinstance(target, h5py.Group):
                return HDF5GroupProxy(self._file_path, next_path)
            elif isinstance(target, h5py.Dataset):
                return target

    def __dir__(self):
        """List subgroup and dataset keys available in the active HDF5 group.

        Returns:
            list[str]: Member keys inside ``_group_path``.
        """
        with h5py.File(self._file_path, "r") as f:
            group = self._get_obj(f)
            return list(group.keys())

    def get_row(self, name: str, idx: int):
        """Read a single row ``idx`` from HDF5 dataset ``name`` within a scoped file handle.

        Args:
            name (str): Dataset key inside the active HDF5 group.
            idx (int): Zero-based row offset along axis ``0``.

        Returns:
            Any: Materialized NumPy scalar or slice at ``idx``.

        Raises:
            AttributeError: If ``name`` is not present in the active group.
            ValueError: If ``idx`` is invalid for ``h5py`` hyperslab selection.
            OSError: If ``h5py`` fails to read ``_file_path``.
        """
        with h5py.File(self._file_path, "r") as f:
            group = self._get_obj(f)
            if name not in group:
                raise AttributeError
            # Target is an h5py.Dataset, slicing it reads only that index from disk
            return group[name][idx]

    @contextmanager
    def _compute_engine(self, chunk_size: int = 1000, **kwargs):
        """Open ``_file_path`` for the duration of a Dask out-of-core compute block.

        Args:
            chunk_size (int): Leading-axis Dask chunk length. Defaults to ``1000``.
            **kwargs (Any): Unused backend options accepted for interface parity.

        Yields:
            dict[str, da.Array]: Mapping from dataset names to Dask arrays backed by the open HDF5 handle.
        """
        with h5py.File(self._file_path, "r") as f:
            group = self._get_obj(f)
            arrays = {}
            for key in group.keys():
                if isinstance(group[key], h5py.Dataset):
                    chunks = (chunk_size,) + group[key].shape[1:]
                    arrays[key] = da.from_array(group[key], chunks=chunks)
            yield arrays


class NetCDFGroupProxy:
    """Lazy hierarchical proxy for variables and subgroups inside a NetCDF4 archive.

    Scopes ``netCDF4.Dataset`` handles around row reads and Dask compute contexts
    while supporting nested NetCDF4 group traversal via child :class:`NetCDFGroupProxy`
    instances.

    ### Usage Example
    ```python
    from flowtangent.utils.data import NetCDFGroupProxy

    # proxy = NetCDFGroupProxy("atmosphere.nc")
    # temp0 = proxy.get_row("temperature", 0)
    ```

    Args:
        file_path (str | Path): Path to the on-disk ``.nc`` / ``.nc4`` file.
        group_path (str): Slash-delimited subgroup path inside the NetCDF4 file.
            Defaults to ``""`` (root dataset).
    """

    def __init__(self, file_path: str | Path, group_path: str = ""):
        """Bind a NetCDF4 file path and optional internal subgroup path.

        Args:
            file_path (str | Path): Path to the NetCDF4 file.
            group_path (str): Internal subgroup path. Defaults to ``""``.
        """
        self._file_path = file_path
        self._group_path = group_path

    def __getattr__(self, name: str):
        """Resolve a child :class:`NetCDFGroupProxy` or ``netCDF4.Variable`` entry.

        Args:
            name (str): Subgroup or variable name within the active NetCDF4 group.

        Returns:
            Any: Nested :class:`NetCDFGroupProxy` or ``netCDF4.Variable`` handle.

        Raises:
            AttributeError: If ``name`` starts with ``_`` or is neither a group nor a variable.
            OSError: If ``netCDF4`` cannot open ``_file_path``.
        """
        if name.startswith("_"):
            raise AttributeError

        with nc.Dataset(self._file_path, "r") as ds:
            grp = ds[self._group_path] if self._group_path else ds

            if name in grp.groups:
                next_path = f"{self._group_path}/{name}" if self._group_path else name
                return NetCDFGroupProxy(self._file_path, next_path)
            elif name in grp.variables:
                return grp.variables[name]
            raise AttributeError

    def __dir__(self):
        """List subgroup and variable identifiers in the active NetCDF4 group.

        Returns:
            list[str]: Combined subgroup and variable keys.
        """
        with nc.Dataset(self._file_path, "r") as ds:
            grp = ds[self._group_path] if self._group_path else ds
            return list(grp.groups.keys()) + list(grp.variables.keys())

    def get_row(self, name: str, idx: int):
        """Read a single slice ``idx`` from NetCDF4 variable ``name``.

        Args:
            name (str): Variable identifier inside the active NetCDF4 group.
            idx (int): Zero-based row index along axis ``0``.

        Returns:
            Any: Materialized scalar or array slice at ``idx``.

        Raises:
            AttributeError: If ``name`` is not in ``grp.variables``.
            IndexError: If ``idx`` is out of bounds for the NetCDF4 variable.
            OSError: If ``netCDF4`` fails to read ``_file_path``.
        """
        with nc.Dataset(self._file_path, "r") as ds:
            grp = ds[self._group_path] if self._group_path else ds
            if name not in grp.variables:
                raise AttributeError
            # Slicing the netCDF variable reads only that index from disk
            return grp.variables[name][idx]

    @contextmanager
    def _compute_engine(self, chunk_size: int = 1000, **kwargs):
        """Open ``_file_path`` and yield axis-0-chunked Dask arrays over its variables.

        Args:
            chunk_size (int): Leading-axis Dask chunk length. Defaults to ``1000``.
            **kwargs (Any): Unused backend options accepted for interface parity.

        Yields:
            dict[str, da.Array]: Mapping from NetCDF4 variable names to lazy Dask arrays.
        """
        with nc.Dataset(self._file_path, "r") as ds:
            grp = ds[self._group_path] if self._group_path else ds
            arrays = {}
            for key in grp.variables.keys():
                chunks = (chunk_size,) + grp.variables[key].shape[1:]
                arrays[key] = da.from_array(grp.variables[key], chunks=chunks)
            yield arrays


class XArrayProxy:
    """Labeled N-dimensional Xarray proxy with coordinate-label flattening and virtual stacking.

    Exposes both macro ``xarray.Dataset`` data variables (e.g., ``polar_data``,
    ``conditions``, ``bend_data``) and individual string-labeled coordinate slices
    (e.g., ``CL``, ``CD``, ``Re``) as first-class tabular attributes, while supporting
    zero-copy Cartesian unraveling across multiple dimensions via :meth:`create_stacked_view`.

    ### Process Architecture
    1. **Variable & label routing:** Map top-level ``data_vars`` directly and map string-valued coordinate labels ``label -> (array_name, dim_name)`` for automatic ``.sel()`` projection.
    2. **Virtual Cartesian unraveling:** When ``_virtual_stack`` is configured, unravel flat 1D row indices across ``stack_dims`` via ``np.unravel_index`` and slice only the subset of dimensions carried by each target ``DataArray``.
    3. **Ephemeral Dask compute:** Spin up a fresh Dask-chunked ``xarray.Dataset`` inside :meth:`_compute_engine` and close it deterministically on exit.

    ### Usage Example
    ```python
    from flowtangent.utils.data import XArrayProxy

    # proxy = XArrayProxy("mUIUC_4D_final.zarr", engine="zarr")
    # stacked = proxy.create_stacked_view(["run", "alpha"])
    # cl_val = stacked.get_row("CL", 0)
    ```

    Attributes:
        ds (xr.Dataset): Underlying unchunked ``xarray.Dataset`` handle opened with ``chunks=None``.

    Args:
        file_path (str | Path): Path to the Zarr store, NetCDF file, or Xarray-compatible archive.
        engine (str): Xarray I/O backend engine identifier. Defaults to ``"zarr"``.
        **kwargs (Any): Additional keyword arguments forwarded to ``xr.open_dataset``.
    """

    def __init__(self, file_path: str | Path, engine: str = "zarr", **kwargs):
        """Open ``file_path`` via Xarray and build the coordinate-to-variable routing table.

        Args:
            file_path (str | Path): Path to the Zarr store or Xarray-compatible archive.
            engine (str): Xarray backend engine name. Defaults to ``"zarr"``.
            **kwargs (Any): Additional keyword arguments forwarded to ``xr.open_dataset``.
        """
        self._file_path = file_path
        self._engine = engine
        self._kwargs = kwargs

        self.ds = xr.open_dataset(file_path, engine=engine, chunks=None, **kwargs)

        # Build a routing map to flatten dimension coordinates into tabular variables
        self._var_map = {}

        for var_name, d_arr in self.ds.data_vars.items():
            # 1. Always expose the top-level macro array itself (e.g., 'polar_data')
            self._var_map[var_name] = var_name

            # 2. Inspect dimensions to see if they have string coordinate labels
            for dim in d_arr.dims:
                if dim in self.ds.coords:
                    coord_vals = self.ds.coords[dim].values
                    # If the coordinate contains string labels (like 'CL', 'CD', 'Mach')
                    if coord_vals.dtype.kind in ("U", "S", "O"):
                        for label in coord_vals:
                            # Map the label to its parent array and dimension
                            # e.g., 'CL' -> ('polar_data', 'polar_var')
                            self._var_map[str(label)] = (var_name, dim)

    def __getattr__(self, name: str):
        """Resolve a top-level ``DataArray`` or coordinate-selected sub-variable slice.

        Args:
            name (str): Data variable name or string coordinate label (e.g., ``"CL"``).

        Returns:
            xr.DataArray: Matching top-level ``DataArray`` or ``.sel({dim_name: name})`` view.

        Raises:
            AttributeError: If ``name`` starts with ``_`` or is absent from ``_var_map``.
        """
        if name.startswith("_"):
            raise AttributeError

        if name not in self._var_map:
            raise AttributeError(f"XArrayProxy has no variable or coordinate label '{name}'")

        mapping = self._var_map[name]

        # If it's a sub-variable mapped to a dimension label, use Xarray's .sel()
        if isinstance(mapping, tuple):
            array_name, dim_name = mapping
            return self.ds[array_name].sel({dim_name: name})

        # Otherwise, return the top-level macro array
        return self.ds[mapping]

    def __dir__(self):
        """List top-level data variables and flattened coordinate labels.

        Returns:
            list[str]: Discoverable variable and coordinate-slice names.
        """
        return list(self.ds.data_vars.keys()) + list(self._var_map.keys())

    def get_row(self, name: str, idx: int | np.ndarray):
        """Extract scalar or batched values at ``idx``, unraveling virtual stacks when active.

        Supports both 0D scalar row indices and 1D vectorized index arrays, automatically
        projecting unraveled multi-axis coordinates onto the dimensions present on ``name``.

        Args:
            name (str): Data variable or flattened coordinate label in ``_var_map``.
            idx (int | np.ndarray): Scalar integer/0D array index or 1D batch index array.

        Returns:
            Any: Materialized NumPy scalar or array slice extracted from ``target_array``.

        Raises:
            AttributeError: If ``name`` is not registered in ``_var_map``.
            IndexError: If ``idx`` exceeds the stacked or primary dimension size.
        """
        if name not in self._var_map:
            raise AttributeError(f"XArrayProxy has no variable '{name}'")

        mapping = self._var_map[name]

        if isinstance(mapping, tuple):
            array_name, dim_name = mapping
            target_array = self.ds[array_name].sel({dim_name: name})
        else:
            target_array = self.ds[mapping]

        # Use ndim to safely catch ints, np scalars, and 0-D JAX arrays
        is_scalar = np.ndim(idx) == 0

        # --- VIRTUAL STACKING SLICE ---
        if hasattr(self, "_virtual_stack") and self._virtual_stack:
            dim_sizes = tuple(self.ds.sizes[d] for d in self._virtual_stack)
            unraveled_indices = np.unravel_index(idx, dim_sizes)

            isel_kwargs = {}
            for i, dim_name in enumerate(self._virtual_stack):
                if dim_name in target_array.dims:
                    if is_scalar:
                        # Extract the 0-D array as a pure Python integer
                        isel_kwargs[dim_name] = int(np.asarray(unraveled_indices[i]))
                    else:
                        # Vectorized point-wise extraction for arrays
                        import xarray as xr

                        isel_kwargs[dim_name] = xr.DataArray(unraveled_indices[i], dims=["batch"])

            val = target_array.isel(**isel_kwargs).values

        # --- STANDARD 1D SLICE ---
        else:
            first_dim = list(target_array.dims)[0]
            if is_scalar:
                isel_kwargs = {first_dim: int(np.asarray(idx))}
            else:
                import xarray as xr

                isel_kwargs = {first_dim: xr.DataArray(idx, dims=["batch"])}

            val = target_array.isel(**isel_kwargs).values

        if isinstance(val, tuple):
            return np.array(val)
        return val

    @contextmanager
    def _compute_engine(self, chunk_size: int = 1000, **kwargs):
        """Open a temporary Dask-chunked ``xarray.Dataset`` over ``_file_path`` and close on exit.

        Args:
            chunk_size (int): Chunk length applied along the first data variable's primary dimension.
                Defaults to ``1000``.
            **kwargs (Any): Additional keyword arguments merged into ``xr.open_dataset``.

        Yields:
            xr.Dataset: Dask-backed ``xarray.Dataset`` rechunked along the primary axis.
        """
        # 1. Grab the primary dimension name dynamically to use as the chunking axis
        first_var = list(self.ds.data_vars.values())[0]
        primary_dim = list(first_var.dims)[0]

        # 2. Combine base kwargs with any passed specifically to the compute engine
        compute_kwargs = {**self._kwargs, **kwargs}

        # 3. Open a fresh Xarray dataset natively mapped to Dask
        lazy_ds = xr.open_dataset(self._file_path, engine=self._engine, chunks={}, **compute_kwargs).chunk(
            {primary_dim: chunk_size}
        )

        try:
            yield lazy_ds
        finally:
            lazy_ds.close()

    def _build_var_map(self):
        """Rebuild ``_var_map`` across coordinates, ``MultiIndex`` levels, and string-labeled features.

        Maps explicit coordinates and ``pandas.MultiIndex`` level names first, then registers
        ``data_vars`` and string coordinate labels last so physical feature channels win
        any naming collisions against integer dimension indices.
        """
        self._var_map = {}

        # 1. Map explicit dimensions/coordinates first (e.g., the integer indices)
        for coord_name in self.ds.coords:
            self._var_map[coord_name] = coord_name

        # 2. Map MultiIndex levels (e.g., 'run', 'alpha' after stacking)
        for coord_name, index in self.ds.indexes.items():
            if isinstance(index, pd.MultiIndex):
                for level_name in index.names:
                    self._var_map[level_name] = level_name

        # 3. Map Features last so they win any name collisions
        # If polar_data has a feature named "alpha", it overwrites the integer dimension index.
        for var_name, d_arr in self.ds.data_vars.items():
            self._var_map[var_name] = var_name
            for dim in d_arr.dims:
                if dim in self.ds.coords:
                    coord_vals = self.ds.coords[dim].values
                    if coord_vals.dtype.kind in ("U", "S", "O") and not isinstance(
                        self.ds.indexes.get(dim), pd.MultiIndex
                    ):
                        for label in coord_vals:
                            self._var_map[str(label)] = (var_name, dim)

    def create_stacked_view(self, stack_dims: list[str]) -> "XArrayProxy":
        """Return a shallow-copied proxy configured for virtual Cartesian index unraveling.

        Records ``stack_dims`` and precomputes the Cartesian product length
        $\\prod_{d \\in \\text{stack\\_dims}} N_d$ without copying or materializing underlying
        Xarray storage buffers.

        Args:
            stack_dims (list[str]): Ordered dimension names to flatten into a virtual 1D row axis
                (e.g., ``["run", "alpha"]``).

        Returns:
            XArrayProxy: Shallow proxy copy with ``_virtual_stack`` and ``_stacked_len`` populated.

        Raises:
            KeyError: If any dimension name in ``stack_dims`` is not present in ``self.ds.sizes``.
        """
        new_proxy = copy.copy(self)

        # Store the dimensions we are virtually stacking
        new_proxy._virtual_stack = stack_dims

        # Calculate the new total length
        new_proxy._stacked_len = math.prod(self.ds.sizes[d] for d in stack_dims)

        return new_proxy


# ----------------------------------------------------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------------------------------------------------


class ZarrDataset(Dataset):
    """Out-of-core ``Dataset`` subclass backed by a flat or hierarchical ``.zarr`` directory store.

    Binds a :class:`ZarrGroupProxy` to enable chunk-level lazy reads, Dask-backed
    derived-variable evaluation, and zero-copy active-learning overlays without
    loading the full Zarr store into RAM.

    ### Usage Example
    ```python
    from flowtangent.utils.data import ZarrDataset

    # ds = ZarrDataset("muiuc_4d.zarr", primary_array="foil_name")
    # n_runs = len(ds)
    ```

    Attributes:
        source (str | Path): Root path to the on-disk ``.zarr`` directory store.
        proxy (ZarrGroupProxy): Lazy Zarr group proxy managing chunked reads.

    Args:
        source (str | Path): Directory path to the ``.zarr`` store.
        primary_array (str): Root array key used to determine axis-0 dataset length;
            defaults to ``""`` (selects the first key discovered in the Zarr root group).
    """

    _len: int

    def __init__(self, source: str, primary_array: str = ""):
        """Open ``source`` in read-only mode, record root length, and bind :class:`ZarrGroupProxy`.

        Args:
            source (str | Path): Directory path to the ``.zarr`` store.
            primary_array (str): Canonical array key used to derive ``len(self)``.
                Defaults to ``""``.

        Raises:
            KeyError: If ``primary_array`` is specified and absent from the Zarr root.
            IndexError: If ``primary_array`` is empty and the Zarr root contains no keys.
        """
        object.__setattr__(self, "_virtual_columns", {})

        root = zarr.open_group(source, mode="r")
        # Use first array if primary_array isn't specified
        primary_array = primary_array or list(root.keys())[0]
        object.__setattr__(self, "_len", root[primary_array].shape[0])

        super().__init__(source=source, proxy=ZarrGroupProxy(source))


class DataFrameDataset(Dataset):
    """In-memory ``Dataset`` subclass constructed from a numeric Pandas-compatible DataFrame.

    Converts each column of ``df`` into a contiguous ``float32`` NumPy vector inside a
    :class:`MemoryProxy` for low-latency indexing, filtering, and streaming batch assembly.

    ### Usage Example
    ```python
    import pandas as pd
    from flowtangent.utils.data import DataFrameDataset

    df = pd.DataFrame(
        {"alpha": [0.0, 2.0, 4.0], "CL": [0.1, 0.32, 0.54]}
    )
    ds = DataFrameDataset(df)
    assert len(ds) == 3
    ```

    Attributes:
        source (str): Static ``"dataframe"`` provenance tag.
        proxy (MemoryProxy): In-memory column proxy holding ``float32`` column arrays.

    Args:
        df (Any): Tabular DataFrame exposing ``.columns`` and ``.to_numpy(dtype=np.float32)``.
    """

    _len: int

    def __init__(self, df):
        """Extract ``float32`` column buffers from ``df`` and bind :class:`MemoryProxy`.

        Args:
            df (Any): Numeric Pandas-style DataFrame instance.

        Raises:
            ValueError: If ``df`` contains non-numeric columns that cannot cast to ``float32``.
        """
        columns = list(df.columns)
        data_arr = df.to_numpy(dtype=np.float32)

        data_dict = {col: data_arr[:, i] for i, col in enumerate(columns)}

        object.__setattr__(self, "_virtual_columns", {})
        object.__setattr__(self, "_len", len(data_arr))

        super().__init__(source="dataframe", proxy=MemoryProxy(data_dict))


class HDF5Dataset(Dataset):
    """Out-of-core ``Dataset`` subclass backed by an on-disk ``.h5`` or ``.hdf5`` archive.

    Inspects root HDF5 datasets to determine row count at initialization and delegates
    subsequent row reads and chunked Dask evaluations to :class:`HDF5GroupProxy`.

    ### Usage Example
    ```python
    from flowtangent.utils.data import HDF5Dataset

    # ds = HDF5Dataset("polars.h5", primary_key="CL")
    ```

    Attributes:
        source (str | Path): File path to the backing ``.h5`` / ``.hdf5`` archive.
        proxy (HDF5GroupProxy): Lazy HDF5 group proxy handling scoped file reads.

    Args:
        file_path (str | Path): Path to the ``.h5`` or ``.hdf5`` file.
        primary_key (str): Root ``h5py.Dataset`` name used to determine axis-0 row count;
            falls back to the first root dataset if absent. Defaults to ``"data"``.
    """

    _len: int

    def __init__(self, file_path: str | Path, primary_key: str = "data"):
        """Inspect ``file_path`` for axis-0 length and attach :class:`HDF5GroupProxy`.

        Args:
            file_path (str | Path): Path to the ``.h5`` or ``.hdf5`` file.
            primary_key (str): Canonical dataset name used to determine ``len(self)``.
                Defaults to ``"data"``.

        Raises:
            KeyError: If no ``h5py.Dataset`` objects exist at the HDF5 root.
            OSError: If ``file_path`` cannot be opened by ``h5py``.
        """
        with h5py.File(file_path, "r") as f:
            if primary_key not in f:
                datasets = [k for k in f.keys() if isinstance(f[k], h5py.Dataset)]
                if not datasets:
                    raise KeyError(f"No datasets found in HDF5 root: {list(f.keys())}")
                primary_key = datasets[0]
            length = f[primary_key].shape[0]

        object.__setattr__(self, "_virtual_columns", {})
        object.__setattr__(self, "_len", length)

        super().__init__(source=file_path, proxy=HDF5GroupProxy(file_path))


class ParquetDataset(Dataset):
    """Lazy column-cached ``Dataset`` subclass targeting Apache ``.parquet`` files.

    Reads schema metadata and row counts via ``pyarrow.parquet.ParquetFile`` without
    materializing column payloads up front, delegating on-demand column caching and
    Polars lazy scans to :class:`ParquetProxy`.

    ### Usage Example
    ```python
    from flowtangent.utils.data import ParquetDataset

    # ds = ParquetDataset("sweeps.parquet")
    ```

    Attributes:
        source (str | Path): File path to the backing ``.parquet`` archive.
        proxy (ParquetProxy): On-demand column-caching Parquet proxy.

    Args:
        file_path (str | Path): Path to the on-disk ``.parquet`` file.
    """

    _len: int

    def __init__(self, file_path: str | Path):
        """Read Parquet footer metadata and bind :class:`ParquetProxy`.

        Args:
            file_path (str | Path): Path to the ``.parquet`` file.

        Raises:
            OSError: If ``file_path`` cannot be opened or lacks valid Parquet footer metadata.
        """
        pf = pq.ParquetFile(file_path)

        object.__setattr__(self, "_virtual_columns", {})
        object.__setattr__(self, "_len", pf.metadata.num_rows)

        super().__init__(source=file_path, proxy=ParquetProxy(file_path, pf.schema.names))


class ArrayDataset(Dataset):
    """In-memory positional array ``Dataset`` analogous to PyTorch's ``TensorDataset``.

    Wraps a sequence of JAX or NumPy arrays sharing an identical leading sample dimension
    and exposes them under synthetic ``"x_0"``, ``"x_1"``, ... keys for uniform dictionary
    collation and proxy compatibility.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.utils.data import ArrayDataset

    ds = ArrayDataset([jnp.ones((10, 4)), jnp.zeros((10, 1))])
    sample = ds[0]
    assert sample["x_0"].shape == (4,)
    ```

    Attributes:
        arrays (Sequence[jax.Array | np.ndarray]): Sequence of co-indexed sample arrays.
        source (str): Static ``"Arrays"`` provenance identifier.
        proxy (MemoryProxy): In-memory proxy exposing ``x_0``, ``x_1``, ... keys.

    Args:
        arrays (Sequence[jax.Array | np.ndarray]): Non-empty sequence of arrays sharing the
            same axis-0 length.
    """

    arrays: jax.Array

    def __init__(self, arrays):
        """Validate leading-dimension alignment across ``arrays`` and bind :class:`MemoryProxy`.

        Args:
            arrays (Sequence[jax.Array | np.ndarray]): Non-empty sequence of arrays with
                matching ``shape[0]``.

        Raises:
            AssertionError: If any array's leading dimension differs from ``arrays[0].shape[0]``.
            IndexError: If ``arrays`` is empty.
        """
        assert all(arrays[0].shape[0] == array.shape[0] for array in arrays), "Size mismatch"
        self.arrays = arrays
        super().__init__(source="Arrays", proxy=MemoryProxy({"x_" + str(idx): arr for idx, arr in enumerate(arrays)}))

    def __getitem__(self, index: int | slice) -> dict:
        """Slice ``index`` positionally across every wrapped array.

        Args:
            index (int | slice): Sample index or axis-0 slice.

        Returns:
            dict[str, Any]: Dictionary mapping ``"x_0"``, ``"x_1"``, ... to sliced array entries.
        """
        return {"x_" + str(idx): arr[index] for idx, arr in enumerate(self.arrays)}

    def __len__(self) -> int:
        """Return the shared axis-0 sample count across ``arrays``.

        Returns:
            int: Leading dimension ``arrays[0].shape[0]``.
        """
        return self.arrays[0].shape[0]


class CSVDataset(Dataset):
    """In-memory ``Dataset`` subclass for comma-separated (``.csv``) tabular files.

    Uses multi-threaded ``pyarrow.csv.read_csv`` parsing to ingest columns directly
    into contiguous NumPy buffers backed by :class:`MemoryProxy`.

    ### Usage Example
    ```python
    from flowtangent.utils.data import CSVDataset

    # ds = CSVDataset("wind_tunnel_polar.csv")
    ```

    Attributes:
        source (str | Path): File path to the source ``.csv`` file.
        proxy (MemoryProxy): In-memory column proxy populated from the parsed Arrow table.

    Args:
        file_path (str | Path): Path to the on-disk ``.csv`` file.
    """

    _len: int

    def __init__(self, file_path: str | Path):
        """Parse ``file_path`` via PyArrow CSV reader and populate :class:`MemoryProxy`.

        Args:
            file_path (str | Path): Path to the ``.csv`` file.

        Raises:
            OSError: If ``file_path`` cannot be opened or parsed by PyArrow.
        """
        table = pcsv.read_csv(file_path)
        columns = table.column_names
        data_dict = {col: table.column(col).to_numpy() for col in columns}

        object.__setattr__(self, "source", file_path)
        object.__setattr__(self, "proxy", MemoryProxy(data_dict))
        object.__setattr__(self, "_virtual_columns", {})
        object.__setattr__(self, "_len", table.num_rows)

        super().__init__(source=file_path, proxy=MemoryProxy(data_dict))


class NetCDFDataset(Dataset):
    """Out-of-core ``Dataset`` subclass targeting NetCDF (``.nc``, ``.nc4``, ``.netcdf``) files.

    Queries variable dimensions from the root NetCDF4 dataset header and delegates
    lazy single-row reads and Dask chunked computation to :class:`NetCDFGroupProxy`.

    ### Usage Example
    ```python
    from flowtangent.utils.data import NetCDFDataset

    # ds = NetCDFDataset("cfd_sweep.nc", primary_variable="Mach")
    ```

    Attributes:
        source (str | Path): File path to the backing NetCDF archive.
        proxy (NetCDFGroupProxy): Lazy NetCDF4 variable and group proxy.

    Args:
        file_path (str | Path): Path to the ``.nc`` / ``.nc4`` file.
        primary_variable (Optional[str]): Variable name used to derive axis-0 dataset length;
            defaults to ``None`` (uses the first variable in the root group).
    """

    _len: int

    def __init__(self, file_path: str, primary_variable: str = None):
        """Inspect ``file_path`` for axis-0 variable length and attach :class:`NetCDFGroupProxy`.

        Args:
            file_path (str | Path): Path to the NetCDF file.
            primary_variable (Optional[str]): Canonical variable name used to derive ``len(self)``.
                Defaults to ``None``.

        Raises:
            KeyError: If ``primary_variable`` is specified and absent from ``ds.variables``.
            IndexError: If ``primary_variable`` is ``None`` and the root group has no variables.
            OSError: If ``netCDF4`` cannot open ``file_path``.
        """
        with nc.Dataset(file_path, "r") as ds:
            vars_list = list(ds.variables.keys())
            primary_variable = primary_variable or vars_list[0]
            length = ds.variables[primary_variable].shape[0]

        object.__setattr__(self, "_virtual_columns", {})
        object.__setattr__(self, "_len", length)

        super().__init__(source=file_path, proxy=NetCDFGroupProxy(file_path))


class MATDataset(Dataset):
    """In-memory ``Dataset`` subclass supporting MATLAB ``.mat`` archives (v5 through v7.3).

    ### Process Architecture
    1. **Legacy MAT ingestion:** Attempt eager loading via ``scipy.io.loadmat`` while stripping ``__header__`` / ``__globals__`` metadata keys.
    2. **HDF5 v7.3 fallback:** Catch ``NotImplementedError`` on MATLAB v7.3 files and read top-level non-``#`` datasets via ``h5py``.
    3. **Proxy binding:** Wrap extracted NumPy buffers in :class:`MemoryProxy`.

    ### Usage Example
    ```python
    from flowtangent.utils.data import MATDataset

    # ds = MATDataset("flutter_modes.mat", primary_key="q_inf")
    ```

    Attributes:
        source (str | Path): File path to the source ``.mat`` archive.
        proxy (MemoryProxy): In-memory column proxy holding extracted MATLAB arrays.

    Args:
        file_path (str | Path): Path to the ``.mat`` file.
        primary_key (Optional[str]): Variable key used to derive axis-0 row count;
            defaults to ``None`` (selects the first non-metadata variable).
    """

    _len: int

    def __init__(self, file_path: str | Path, primary_key: str = None):
        """Load MATLAB variables via ``scipy.io`` or ``h5py`` fallback into :class:`MemoryProxy`.

        Args:
            file_path (str | Path): Path to the ``.mat`` file.
            primary_key (Optional[str]): Canonical variable key used to derive ``len(self)``.
                Defaults to ``None``.

        Raises:
            ValueError: If no non-metadata variables are found in ``file_path``.
            KeyError: If ``primary_key`` is specified and absent from the loaded variables.
            OSError: If ``file_path`` cannot be read.
        """
        data_dict = {}
        try:
            mat = sio.loadmat(file_path)
            data_dict = {k: v for k, v in mat.items() if not k.startswith("__")}
        except NotImplementedError:
            with h5py.File(file_path, "r") as f:
                for k in f.keys():
                    if not k.startswith("#"):
                        data_dict[k] = f[k][...]  # type: ignore

        if not data_dict:
            raise ValueError(f"No valid variables found in MAT file '{file_path}'")

        keys = list(data_dict.keys())
        primary_key = primary_key or keys[0]

        object.__setattr__(self, "_virtual_columns", {})
        object.__setattr__(self, "_len", len(data_dict[primary_key]))

        super().__init__(source=file_path, proxy=MemoryProxy(data_dict))


class XArrayDataset(Dataset):
    """Labeled N-dimensional ``Dataset`` subclass with virtual Cartesian unraveling and out-of-core hygiene filtering.

    Wraps multi-axis scientific archives (such as ``(run, alpha, polar_var)`` Zarr or
    NetCDF stores) in an :class:`XArrayProxy`, exposing string-labeled coordinate slices
    as flat attributes and enabling zero-copy N-D-to-tabular projection via :meth:`to_tabular`.

    ### Process Architecture
    1. **Labeled store initialization:** Bind :class:`XArrayProxy` using ``engine`` and set initial length from the primary dimension of the first data variable.
    2. **Virtual tabularization:** Configure Cartesian index unraveling across ``stack_dims`` in :meth:`to_tabular` without duplicating or reshaping on-disk chunks.
    3. **Out-of-core NaN hygiene:** Stream Dask-chunked validity masks across mixed-dimensionality tensors in :meth:`dropna`, reducing non-row axes and broadcasting across shared row dimensions before flattening into a zero-copy ``filter`` view.

    ### Usage Example
    ```python
    import flowtangent as ft

    # xfd = ft.utils.data.XArrayDataset(source="mUIUC_4D_final.zarr")
    # tabular = xfd.to_tabular(["run", "alpha"]).dropna(["alpha"])
    ```

    Attributes:
        source (str | Path): Path to the backing Zarr store, NetCDF file, or Xarray archive.
        engine (str): Xarray backend engine name (e.g., ``"zarr"`` or ``"netcdf4"``). Defaults to ``"zarr"``.
        proxy (Optional[XArrayProxy | MemoryProxy]): Active Xarray coordinate-routing proxy.

    Args:
        source (str | Path): Path to the backing Zarr or NetCDF archive.
        engine (str): Xarray storage engine identifier. Defaults to ``"zarr"``.
        proxy (Optional[XArrayProxy | MemoryProxy]): Optional pre-constructed proxy instance.
            Defaults to ``None``.
    """

    source: str | Path
    engine: str = static_field("zarr")

    proxy: Optional[XArrayProxy | MemoryProxy] = None
    _len: int = 0

    def __post_init__(self):
        """Instantiate :class:`XArrayProxy` when omitted and derive initial primary-axis length."""
        if self.proxy is None:
            object.__setattr__(self, "proxy", XArrayProxy(self.source, self.engine))

        first_var = list(self.proxy.ds.data_vars.values())[0]
        first_dim = list(first_var.dims)[0]
        object.__setattr__(self, "_len", self.proxy.ds.sizes[first_dim])

    def to_tabular(self, stack_dims: list[str]) -> "XArrayDataset":
        """Project an N-dimensional archive onto a flat 1D tabular view via virtual index unraveling.

        Configures a stacked :class:`XArrayProxy` over ``stack_dims`` so 1D row indices
        unravel automatically across Cartesian product dimensions (e.g., ``["run", "alpha"]``)
        without materializing an Xarray ``MultiIndex`` or copying chunk buffers.

        ### Usage Example
        ```python
        # flat_ds = xfd.to_tabular(["run", "alpha"])
        ```

        Args:
            stack_dims (list[str]): Ordered dimension names defining the flattened row index.

        Returns:
            XArrayDataset: New ``XArrayDataset`` PyTree with length equal to $\\prod_{d \\in \\text{stack\\_dims}} N_d$.

        Raises:
            KeyError: If any dimension in ``stack_dims`` is missing from ``self.proxy.ds.sizes``.
        """
        stacked_proxy = self.proxy.create_stacked_view(stack_dims)

        new_len = stacked_proxy._stacked_len

        new_ds = replace(self, proxy=stacked_proxy, _indices=jnp.arange(new_len))
        return eqx.tree_at(lambda d: d._len, new_ds, stacked_proxy._stacked_len)

    def dropna(self, columns: list[str], chunk_size: int = 10_000, **compute_kwargs) -> "Dataset":
        """Filter out rows containing ``NaN`` across the parent tensors of ``columns`` out-of-core.

        Evaluates null-checks lazily through ``proxy._compute_engine`` using Dask chunks,
        reduces across any non-row trailing axes (such as feature or panel dimensions when
        a coordinate label maps to a parent macro tensor), broadcasts validity masks across
        shared row dimensions, and returns a zero-copy filtered view.

        ### Usage Example
        ```python
        # clean_ds = xfd.to_tabular(["run", "alpha"]).dropna(["alpha"], chunk_size=16384)
        ```

        Args:
            columns (list[str]): Data-variable names or flattened coordinate labels whose
                backing tensors must be completely finite across non-row dimensions.
            chunk_size (int): Primary-axis Dask chunk size for out-of-core mask evaluation.
                Defaults to ``10000``.
            **compute_kwargs (Any): Additional keyword arguments forwarded to
                ``self.proxy._compute_engine``.

        Returns:
            Dataset: Filtered ``XArrayDataset`` view retaining only finite rows.

        Raises:
            KeyError: If a requested column cannot be resolved in the underlying Xarray dataset.
        """
        with self.proxy._compute_engine(chunk_size=chunk_size, **compute_kwargs) as lazy_ds:
            global_valid_mask = None

            # 1. Identify the axes that define our "rows"
            if hasattr(self.proxy, "_virtual_stack") and self.proxy._virtual_stack:
                row_dims = self.proxy._virtual_stack
            else:
                first_var = list(lazy_ds.data_vars.values())[0]
                row_dims = [list(first_var.dims)[0]]

            for col in columns:
                # 2. Resolve the actual backend variable name from the proxy map
                if hasattr(self.proxy, "_var_map") and col in self.proxy._var_map:
                    mapping = self.proxy._var_map[col]
                    real_name = mapping[0] if isinstance(mapping, tuple) else mapping
                else:
                    real_name = col

                col_data = lazy_ds[real_name]

                # 3. Reduce over any dimension that ISN'T a row dimension (e.g., panels, vars)
                reduce_dims = [d for d in col_data.dims if d not in row_dims]

                if reduce_dims:
                    col_valid = ~col_data.isnull().any(dim=reduce_dims)
                else:
                    col_valid = ~col_data.isnull()

                # Xarray's '&' operator automatically broadcasts mismatched dimensions!
                # (e.g., if one column only has 'run' and another has 'run' + 'alpha')
                if global_valid_mask is None:
                    global_valid_mask = col_valid
                else:
                    global_valid_mask = global_valid_mask & col_valid

            # 4. Compute the mask in its original N-Dimensional shape (e.g., [N_run, N_alpha])
            with TqdmCallback(desc="Dropping NaNs from dataset"):
                concrete_mask = np.asarray(global_valid_mask.compute())

        # 5. Flatten the N-D mask! This perfectly mirrors np.unravel_index in get_row()
        flat_mask = concrete_mask.ravel()

        valid_indices = jnp.array(np.where(flat_mask)[0])
        return self.filter(valid_indices)


# ----------------------------------------------------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------------------------------------------------


def random_split(data: Dataset, lengths: Sequence[int | float], key: jax.Array):
    """Randomly partition a ``Dataset`` into disjoint filtered views using a JAX PRNG key.

    Generates a pseudorandom index permutation over ``range(len(data))`` via
    ``jax.random.permutation`` and wraps contiguous index slices in zero-copy
    :meth:`Dataset.filter` views without duplicating underlying storage buffers.

    ### Process Architecture
    1. **Index permutation:** Split ``key`` and draw a full index permutation of length ``len(data)``.
    2. **Partition sizing:** Interpret ``lengths`` as fractional proportions when ``lengths[0]`` is a ``float`` (assigning any truncation remainder to the final split), or validate exact summation against ``len(data)`` for integer counts.
    3. **View construction:** Slice disjoint index blocks from the permutation and return a tuple of filtered :class:`Dataset` views.

    ### Usage Example
    ```python
    import jax
    import pandas as pd
    from flowtangent.utils.data import (
        DataFrameDataset,
        random_split,
    )

    ds = DataFrameDataset(
        pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0]})
    )
    train_ds, val_ds = random_split(
        ds, [0.8, 0.2], jax.random.PRNGKey(0)
    )
    assert len(train_ds) == 4 and len(val_ds) == 1
    ```

    Args:
        data (Dataset): Source FlowTangent :class:`Dataset` (or filtered view) to partition.
        lengths (Sequence[int | float]): Non-empty sequence of exact integer row counts
            summing to ``len(data)``, or fractional ``float`` proportions in ``[0.0, 1.0]``
            (typically summing to ``1.0``; the final split absorbs ``len(data) - sum(preceding)``).
        key (jax.Array): JAX PRNG key array used to derive the index permutation.

    Returns:
        tuple[Dataset, ...]: Tuple of disjoint row-filtered :class:`Dataset` views matching
            the order and cardinality of ``lengths``.

    Raises:
        IndexError: If ``lengths`` is empty.
        ValueError: If integer ``lengths`` do not sum to ``len(data)``.
    """
    data_length = len(data)
    key, subkey = jax.random.split(key)
    idxs = jax.random.permutation(subkey, data_length)

    if isinstance(lengths[0], float):
        actual_lengths = [int(l * data_length) for l in lengths[:-1]]
        actual_lengths.append(data_length - sum(actual_lengths))
    else:
        actual_lengths = list(lengths)
        if sum(actual_lengths) != data_length:
            raise ValueError("Integer lengths must sum to the total dataset length.")

    split_data = ()
    current_offset = 0

    for length in actual_lengths:
        chunk_idxs = idxs[current_offset : current_offset + length]
        split_data += (data.filter(chunk_idxs),)
        current_offset += length

    return split_data


__all__ = [
    "Dataset",
    "load_dataset",
    "IterableDataset",
    "StreamingDataset",
    "ArrayDataset",
    "StackDataset",
    "ConcatDataset",
    "ChainDataset",
    "Subset",
    "random_split",
    "DataLoader",
    "LatentDataLoader",
    "get_worker_info",
    "slice_data",
    "numpy_collate",
    "Sampler",
    "BatchSampler",
    "RandomSampler",
    "LoaderType",
    "SequentialSampler",
    "SubsetRandomSampler",
    "WeightedRandomSampler",
]
