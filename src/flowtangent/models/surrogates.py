import abc
import math
from itertools import combinations, product
from typing import Any, List, Literal, Optional, TypeAlias, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from beartype.typing import Sequence
from optax import Schedule
from tqdm.auto import tqdm

from ..utils import Module, static_field, update
from ..utils.data import DataLoader, LatentDataLoader, SlicedDataLoader, slice_data
from .kernels import Kernel
from .nn import TransformerBlock, train_model


# --- Base State and Classes ---
def _sum_optional(*leaves: Any) -> Any:
    present = [v for v in leaves if v is not None]
    if not present:
        return None
    return sum(present[1:], present[0])


class SurrogateEvaluation(eqx.Module):
    """The universal, strongly-typed return payload for all surrogates."""

    mean: jax.Array
    variance: Optional[jax.Array] = None
    covariance: Optional[jax.Array] = None
    samples: Optional[jax.Array] = None
    derivative: Optional[jax.Array] = None

    # Static per-output-channel provenance masks (empty tuple => uniform across all channels)
    variance_mask: tuple[bool, ...] = eqx.field(static=True, default=())
    derivative_mask: tuple[bool, ...] = eqx.field(static=True, default=())

    @property
    def is_probabilistic(self) -> bool:
        return self.variance is not None or self.samples is not None

    @property
    def channel_is_probabilistic(self) -> tuple[bool, ...]:
        """Exact per-channel probabilistic flag distinguishing 0.0 variance from deterministic None."""
        out_dim = 1 if self.mean.ndim == 1 else self.mean.shape[1]
        if self.variance_mask:
            return self.variance_mask
        return (self.is_probabilistic,) * out_dim

    @property
    def channel_has_derivative(self) -> tuple[bool, ...]:
        """Per-channel derivative availability flag."""
        out_dim = 1 if self.mean.ndim == 1 else self.mean.shape[1]
        if self.derivative_mask:
            return self.derivative_mask
        return (self.derivative is not None,) * out_dim

    def __add__(self, other: "SurrogateEvaluation") -> "SurrogateEvaluation":
        if not isinstance(other, SurrogateEvaluation):
            return NotImplemented

        # 1. Mean: promote (B,) + (B, 1) cleanly if shapes differ in trailing singleton
        m_self, m_other = self.mean, other.mean
        if m_self.ndim != m_other.ndim:
            m_self = m_self[:, None] if m_self.ndim == 1 else m_self
            m_other = m_other[:, None] if m_other.ndim == 1 else m_other
        mean = m_self + m_other

        # 2. Variance & logical-OR provenance mask (deterministic + probabilistic -> probabilistic)
        variance = _sum_optional(self.variance, other.variance)
        if variance is None:
            var_mask: tuple[bool, ...] = ()
        else:
            vm_a = self.channel_is_probabilistic
            vm_b = other.channel_is_probabilistic
            merged_vm = tuple(a or b for a, b in zip(vm_a, vm_b))
            var_mask = () if all(merged_vm) else merged_vm

        # 3. Covariance: include diagonal variance contribution if one side only carries variance
        if self.covariance is None and other.covariance is None:
            covariance = None
        else:

            def _to_cov(ev: "SurrogateEvaluation") -> Optional[jax.Array]:
                if ev.covariance is not None:
                    return ev.covariance
                if ev.variance is not None:
                    v2d = ev.variance[:, None] if ev.variance.ndim == 1 else ev.variance
                    return jax.vmap(jnp.diag)(v2d)
                return None

            covariance = _sum_optional(_to_cov(self), _to_cov(other))

        # 4. Samples: deterministic branch contributes its mean to probabilistic draws!
        if self.samples is None and other.samples is None:
            samples = None
        elif self.samples is not None and other.samples is not None:
            samples = self.samples + other.samples
        elif self.samples is not None:
            m_b = other.mean.reshape(self.samples.shape[1:])
            samples = self.samples + m_b[None, ...]
        else:
            assert other.samples is not None
            m_a = self.mean.reshape(other.samples.shape[1:])
            samples = m_a[None, ...] + other.samples

        # 5. Derivative & logical-AND provenance mask ((f + g)' requires BOTH f' and g'!)
        if self.derivative is None or other.derivative is None:
            derivative = None
            deriv_mask: tuple[bool, ...] = ()
        else:
            derivative = self.derivative + other.derivative
            dm_a = self.channel_has_derivative
            dm_b = other.channel_has_derivative
            merged_dm = tuple(a and b for a, b in zip(dm_a, dm_b))
            deriv_mask = () if all(merged_dm) else merged_dm

        return SurrogateEvaluation(
            mean=mean,
            variance=variance,
            covariance=covariance,
            samples=samples,
            derivative=derivative,
            variance_mask=var_mask,
            derivative_mask=deriv_mask,
        )


# --- Residual Loader for AdditiveSurrogate ---
class _ResidualLoader:
    """Re-iterable loader proxy that subtracts frozen prior surrogates per batch
    while preserving `loader.dataset` and custom FlowTangent loader attributes.
    """

    def __init__(self, base_loader: Any, fitted_stages: Sequence["Surrogate"]):
        self._base_loader = base_loader
        frozen = tuple(fitted_stages)

        @eqx.filter_jit
        def compute_residual(x_b: jax.Array, y_b: jax.Array) -> jax.Array:
            pred_sum = jnp.zeros_like(y_b)
            for stage in frozen:
                pred_sum = pred_sum + stage.predict(x_b, compute_derivatives=False).mean
            return jax.lax.stop_gradient(y_b - pred_sum)

        self._compute_residual = compute_residual

    def __iter__(self):
        for x_b, y_b in self._base_loader:
            x_arr, y_arr = jnp.asarray(x_b), jnp.asarray(y_b)
            if y_arr.ndim == 1:
                y_arr = y_arr[:, None]
            yield x_arr, self._compute_residual(x_arr, y_arr)

    def __len__(self) -> int:
        return len(self._base_loader)

    def __getattr__(self, name: str) -> Any:
        # Delegates .dataset, batch_size, sharding/device metadata, etc.
        return getattr(self._base_loader, name)


# --- DataLoader Compatibility Helper ---

_loader: TypeAlias = DataLoader | LatentDataLoader | SlicedDataLoader | _ResidualLoader


def _resolve_num_samples(loader: _loader) -> int:
    """Return total sample count (never batch count) across nested FT loaders."""
    cur = loader
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if hasattr(cur, "total_rows"):
            return int(cur.total_rows)
        if hasattr(cur, "full_vars"):  # Reached an underlying FT Dataset
            return len(cur)
        for attr in ("dataset", "loader", "_loader", "base_loader", "dl"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and id(nxt) not in visited:
                cur = nxt
                break
        else:
            break
    return len(cur)


def _get_full_XY(data: _loader | tuple) -> tuple[jax.Array, jax.Array]:
    r"""Collect feature and target arrays from paired training data.

    A loader is consumed for one iteration and its batches are concatenated in
    yielded order. Directly supplied pairs retain their original arrays.

    ### Mathematical Formulation
    $X = concat_0(X_1, \ldots, X_b)$ and $Y = concat_0(Y_1, \ldots, Y_b)$.

    ### Process Architecture
    Collect each batch's features and targets, then concatenate each along axis zero.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.models.surrogates import _get_full_XY

    x, y = _get_full_XY((jnp.ones((2, 3)), jnp.zeros((2, 1))))
    ```

    Args:
        data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
            An `(X, Y)` pair, normally with 2D arrays `(N, D)` and `(N, O)`, or
            a loader yielding pairs with compatible non-batch dimensions.

    Returns:
        tuple[jax.Array, jax.Array]: Features and targets. Loader data is
            materialized in memory; direct pairs are returned without conversion.

    Raises:
        IndexError: If data or a loader batch lacks a target item.
        ValueError: If the loader yields no batches.
        TypeError: If batch array shapes are incompatible for concatenation.
    """
    X_list, Y_list = [], []
    for batch in data:
        X_list.append(batch[0])
        Y_list.append(batch[1])
    return jnp.concatenate(X_list, axis=0), jnp.concatenate(Y_list, axis=0)


# ==========================================
# Surrogate Base Classes
# ==========================================
class Surrogate(Module):
    input_dim: int
    output_dim: int

    @abc.abstractmethod
    def predict(self, x: jax.Array, compute_derivatives: bool = False) -> SurrogateEvaluation:
        pass

    @abc.abstractmethod
    def fit(self, data: _loader, **kwargs) -> "Surrogate":
        r"""Define the fitting interface for surrogate implementations.

        Subclasses provide the training rule; this abstract body performs no fitting.

        ### Mathematical Formulation
        Concrete implementations determine the map $(M, X, Y) \mapsto M'$.

        ### Usage Example
        ```python
        import jax.numpy as jnp
        from flowtangent.models.surrogates import (
            InverseDistanceWeighting,
        )

        model = InverseDistanceWeighting(1, 1)
        fitted = model.fit((jnp.zeros((2, 1)), jnp.ones((2, 1))))
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                Feature and target arrays, conventionally 2D `(N, D)` and `(N, O)`,
                or a loader yielding corresponding batches.
            **kwargs (Any): Training options interpreted by the concrete implementation.

        Returns:
            Surrogate: The fitted model supplied by the concrete implementation.
        """
        pass

    def freeze(self) -> "Surrogate":
        """Returns a 'frozen' version of the surrogate with cached attributes for fast inference."""
        return self

    def __add__(self, other: "Surrogate") -> "Surrogate":
        if not isinstance(other, Surrogate):
            return NotImplemented
        left = self.surrogates if isinstance(self, AdditiveSurrogate) else [self]
        right = other.surrogates if isinstance(other, AdditiveSurrogate) else [other]
        return AdditiveSurrogate(left + right)

    def __or__(self, other: "Surrogate") -> "Surrogate":
        if not isinstance(other, Surrogate):
            return NotImplemented
        left = self.surrogates if isinstance(self, CompositeSurrogate) else [self]
        right = other.surrogates if isinstance(other, CompositeSurrogate) else [other]

        return CompositeSurrogate(left + right)

    def __call__(self, x: jax.Array, compute_derivatives: bool = False) -> SurrogateEvaluation:
        return self.predict(x, compute_derivatives)


class FrozenSurrogate(Surrogate):
    def fit(self, data: _loader, **kwargs) -> "Surrogate":
        raise ValueError("Cannot fit a frozen surrogate.")


class CompositeSurrogate(Surrogate):
    surrogates: list[Surrogate]

    input_dim: int
    output_dim: int

    _output_splits: tuple[int, ...] = static_field(())
    target_names: tuple[str, ...] = static_field(())

    def __init__(
        self,
        surrogates: list[Surrogate],
        target_names: Sequence[str] | None = None,
        **kwargs,
    ):
        if not surrogates:
            raise ValueError("CompositeSurrogate requires at least one sub-surrogate.")
        in_dim = surrogates[0].input_dim
        if any(s.input_dim != in_dim for s in surrogates):
            raise ValueError("All sub-surrogates in CompositeSurrogate must share input_dim.")

        self.surrogates = list(surrogates)
        self.input_dim = in_dim
        self.output_dim = sum(s.output_dim for s in surrogates)

        out_sizes = [s.output_dim for s in surrogates[:-1]]
        self._output_splits = tuple(int(v) for v in np.cumsum(out_sizes))
        self.target_names = (
            tuple(target_names) if target_names is not None else tuple(f"y_{i}" for i in range(self.output_dim))
        )
        super().__init__(input_dim=self.input_dim, output_dim=self.output_dim, **kwargs)

    def predict(self, x: jax.Array, compute_derivatives: bool = False) -> SurrogateEvaluation:
        x_2d = jnp.atleast_2d(x)
        B, D = x_2d.shape
        evals = [s.predict(x_2d, compute_derivatives=compute_derivatives) for s in self.surrogates]
        out_dims = [s.output_dim for s in self.surrogates]
        dtype = evals[0].mean.dtype

        def _as_2d(arr: jax.Array, o_dim: int) -> jax.Array:
            return arr.reshape(B, o_dim) if arr.ndim == 1 else arr

        # 1. Mean (always present): (B, O_total)
        mean = jnp.concatenate([_as_2d(ev.mean, o) for ev, o in zip(evals, out_dims)], axis=1)

        # 2. Variance: None if all deterministic, else 0.0-padded + exact static variance_mask
        if all(ev.variance is None for ev in evals):
            variance = None
            var_mask: tuple[bool, ...] = ()
        else:
            var_parts = []
            mask_bits: list[bool] = []
            for ev, o in zip(evals, out_dims):
                if ev.variance is None:
                    var_parts.append(jnp.zeros((B, o), dtype=dtype))
                    mask_bits.extend([False] * o)
                else:
                    var_parts.append(_as_2d(ev.variance, o))
                    mask_bits.extend(ev.channel_is_probabilistic)
            variance = jnp.concatenate(var_parts, axis=1)
            var_mask = tuple(mask_bits)

        # 3. Covariance: None if all None, else block-diagonal (B, O_total, O_total)
        #    (Falls back to diag(ev.variance) for probabilistic sub-models that omit full covariance)
        if all(ev.covariance is None for ev in evals):
            covariance = None
        else:
            O_tot = sum(out_dims)
            covariance = jnp.zeros((B, O_tot, O_tot), dtype=dtype)
            offset = 0
            for ev, o in zip(evals, out_dims):
                if ev.covariance is not None:
                    block = ev.covariance.reshape(B, o, o)
                    covariance = covariance.at[:, offset : offset + o, offset : offset + o].set(block)
                elif ev.variance is not None:
                    v_block = _as_2d(ev.variance, o)
                    diag_block = jax.vmap(jnp.diag)(v_block)
                    covariance = covariance.at[:, offset : offset + o, offset : offset + o].set(diag_block)
                offset += o

        # 4. Samples: None if all None; broadcast deterministic channels as constant mean across S draws
        if all(ev.samples is None for ev in evals):
            samples = None
        else:
            first_s = next(ev.samples for ev in evals if ev.samples is not None)
            # Supports (S, B, O_i) leading-sample convention
            S = first_s.shape[0]
            samp_parts = []
            for ev, o in zip(evals, out_dims):
                if ev.samples is None:
                    m_2d = _as_2d(ev.mean, o)
                    samp_parts.append(jnp.broadcast_to(m_2d[None, :, :], (S, B, o)))
                else:
                    s_3d = ev.samples[:, :, None] if ev.samples.ndim == 2 else ev.samples
                    samp_parts.append(s_3d)
            samples = jnp.concatenate(samp_parts, axis=-1)

        # 5. Derivative (Jacobian): (B, O_total, D) + static derivative_mask
        if all(ev.derivative is None for ev in evals):
            derivative = None
            deriv_mask: tuple[bool, ...] = ()
        else:
            d_parts = []
            d_bits: list[bool] = []
            for ev, o in zip(evals, out_dims):
                if ev.derivative is None:
                    d_parts.append(jnp.zeros((B, o, D), dtype=dtype))
                    d_bits.extend([False] * o)
                else:
                    d_3d = ev.derivative[:, None, :] if ev.derivative.ndim == 2 else ev.derivative
                    d_parts.append(d_3d)
                    d_bits.extend([True] * o)
            derivative = jnp.concatenate(d_parts, axis=1)
            deriv_mask = tuple(d_bits)

        return SurrogateEvaluation(
            mean=mean,
            variance=variance,
            covariance=covariance,
            samples=samples,
            derivative=derivative,
            variance_mask=var_mask,
            derivative_mask=deriv_mask,
        )

    def eval_means_only(self, x: jax.Array) -> jax.Array:
        """Evaluate underlying mean_surrogate (e.g. frozen PCE) trends across channels: (B, O)."""
        x_2d = jnp.atleast_2d(x)
        parts = []
        for s in self.surrogates:
            m = s._eval_mean(x_2d) if getattr(s, "mean_surrogate", None) is not None else s.predict(x_2d).mean
            parts.append(m[:, None] if m.ndim == 1 else m)
        return jnp.concatenate(parts, axis=1)

    def fit(self, data: _loader, **kwargs) -> "CompositeSurrogate":
        new_surrogates = []
        for i, s in enumerate(self.surrogates):
            sliced_data = slice_data(data, self._output_splits, i, True)
            new_surrogates.append(s.fit(sliced_data, **kwargs))
        return update(self, "surrogates", new_surrogates)

    def freeze(self) -> "CompositeSurrogate":
        """Returns a shallow CompositeSurrogate wrapping frozen sub-surrogates."""
        frozen_children = tuple(s.freeze() if hasattr(s, "freeze") else s for s in self.surrogates)
        return eqx.tree_at(lambda c: c.surrogates, self, frozen_children)


def _make_residual_data(data: "_loader", fitted_stages: list["Surrogate"]) -> _loader:
    """Return residual (X, R) tuple for array inputs or _ResidualLoader for loaders."""
    if not fitted_stages:
        return data
    return _ResidualLoader(data, fitted_stages)


def _compute_target_stats(data: _loader, output_dim: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Streaming Welford pass to compute (mean, std) of residual targets."""
    mean = jnp.zeros(output_dim)
    m2 = jnp.zeros(output_dim)
    n_seen = 0.0

    for _, y_b in tqdm(data, desc="Computing Residual Stats"):
        y_arr = jnp.asarray(y_b)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, None]
        b_sz = float(y_arr.shape[0])
        n_new = n_seen + b_sz
        b_mean = jnp.mean(y_arr, axis=0)
        b_m2 = jnp.sum((y_arr - b_mean) ** 2, axis=0)
        delta = b_mean - mean
        mean = mean + delta * (b_sz / n_new)
        m2 = m2 + b_m2 + (delta**2) * (n_seen * b_sz / n_new)
        n_seen = n_new

    std = jnp.sqrt(m2 / jnp.maximum(n_seen, 1.0))
    std = jnp.where(std > 1e-12, std, 1.0)
    return tuple(np.asarray(mean).tolist()), tuple(np.asarray(std).tolist())


class AdditiveSurrogate(Surrogate):
    surrogates: list[Surrogate]

    def __init__(self, surrogates: list[Surrogate], **kwargs):
        if not surrogates:
            raise ValueError("AdditiveSurrogate requires at least one surrogate.")

        in_dim = surrogates[0].input_dim
        out_dim = surrogates[0].output_dim
        for s in surrogates[1:]:
            if s.input_dim != in_dim or s.output_dim != out_dim:
                raise ValueError(
                    f"All surrogates in AdditiveSurrogate must match shape ({in_dim} -> {out_dim}), "
                    f"got ({s.input_dim} -> {s.output_dim})."
                )

        self.surrogates = surrogates
        self.input_dim = in_dim
        self.output_dim = out_dim

    def predict(self, x: jax.Array, compute_derivatives: bool = False) -> "SurrogateEvaluation":
        y_parts = [s.predict(x, compute_derivatives=compute_derivatives) for s in self.surrogates]
        return sum(y_parts)

    def fit(
        self,
        data: "_loader",
        stage_kwargs: Sequence[dict[str, Any]] | None = None,
        auto_scale_residuals: bool = True,
        **kwargs,
    ) -> "AdditiveSurrogate":
        """Fit surrogates sequentially, with stage k fitting y - sum_{j < k} s_j(x).

        Args:
            data: Base training loader or (X, Y) tuple.
            stage_kwargs: Optional per-surrogate kwargs list overriding shared `kwargs`.
            auto_scale_residuals: If True, updates `scale_mean` and `scale_std` on
                later stages (such as SVGPR) to match the residual variance.
            **kwargs: Shared training kwargs forwarded to every stage's `.fit()`.
        """
        if stage_kwargs is not None and len(stage_kwargs) != len(self.surrogates):
            raise ValueError("Length of stage_kwargs must match number of surrogates.")

        fitted_surrogates: list[Surrogate] = []
        base_test_data = kwargs.pop("test_data", None)

        for idx, s in enumerate(self.surrogates):
            stage_data = _make_residual_data(data, fitted_surrogates)
            stage_kw = dict(stage_kwargs[idx]) if stage_kwargs is not None else {}

            # Transform either per-stage test_data or shared test_data into stage residuals
            raw_val = stage_kw.pop("test_data", base_test_data)
            stage_val = _make_residual_data(raw_val, fitted_surrogates) if raw_val is not None else None

            if idx > 0 and auto_scale_residuals and hasattr(s, "scale_mean") and hasattr(s, "scale_std"):
                r_mean, r_std = _compute_target_stats(stage_data, self.output_dim)
                mean_tuple = tuple(float(v) for v in np.asarray(r_mean).reshape(-1))
                std_tuple = tuple(float(v) for v in np.asarray(r_std).reshape(-1))
                s = update(
                    s,
                    (("scale_mean", mean_tuple), ("scale_std", std_tuple)),
                    update_static=True,
                )

            merged_kw = {**kwargs, **stage_kw}
            if stage_val is not None:
                merged_kw["test_data"] = stage_val

            fitted_surrogates.append(s.fit(stage_data, **merged_kw))  # type: ignore

        return update(self, "surrogates", fitted_surrogates)

    def freeze(self) -> "AdditiveSurrogate":
        """Returns a shallow AdditiveSurrogate wrapping frozen  sub-surrogates."""
        frozen_children = tuple(s.freeze() if hasattr(s, "freeze") else s for s in self.surrogates)
        return eqx.tree_at(lambda c: c.surrogates, self, frozen_children)


# ==========================================
# Classical & Statistical Surrogates
# ==========================================

# Type hint for PCE basis
PolyKind = Literal["hermite", "legendre", "algebraic_legendre"]


@eqx.filter_jit
def _eval_PCE_basis_batch(model: "PolynomialChaos", z_b: jax.Array) -> jax.Array:
    return jax.vmap(model._eval_basis_single)(z_b)


@eqx.filter_jit
def _update_PCE_gram_step(
    G: jax.Array,
    R: jax.Array,
    y_sq: jax.Array,
    n_seen: jax.Array,
    psi_b: jax.Array,
    y_b: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:

    b_sz = jnp.asarray(psi_b.shape[0], dtype=G.dtype)
    n_new = n_seen + b_sz
    weight = b_sz / n_new

    G_next = G + weight * ((psi_b.T @ psi_b) / b_sz - G)
    R_next = R + weight * ((psi_b.T @ y_b) / b_sz - R)
    y_sq_next = y_sq + weight * (jnp.mean(y_b**2, axis=0) - y_sq)
    return G_next, R_next, y_sq_next, n_new


class PolynomialChaos(Surrogate):
    name: str | None = static_field("PolynomicalChaos")
    max_degree: int = static_field(3)
    q_norm: float = static_field(1.0)
    poly_type: PolyKind | tuple[PolyKind, ...] = static_field("hermite")

    _coefficients: jax.Array
    _multi_indices: jax.Array
    _factor_slots: jax.Array

    _gram: jax.Array
    _gram_chol_inv: jax.Array
    _poly_mse: jax.Array
    _n_samples: jax.Array

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        max_degree: int = 3,
        q_norm: float = 1.0,
        poly_type: PolyKind | Sequence[PolyKind] = "hermite",
        name: str = "PolynomialChaos",
    ):
        self.name = name

        if isinstance(poly_type, str):
            poly_tuple = tuple([poly_type] * input_dim)
        else:
            poly_tuple = tuple(poly_type)
            if len(poly_tuple) != input_dim:
                raise ValueError(f"Expected {input_dim} poly_type entries, got {len(poly_tuple)}.")

        self.input_dim = input_dim
        self.output_dim = output_dim

        self.max_degree = max_degree
        self.q_norm = q_norm
        self.poly_type = poly_tuple  # type: ignore

        multi_idx_np, slots_np = self._truncate_basis(input_dim, max_degree, q_norm)
        n_basis = multi_idx_np.shape[0]

        self._multi_indices = jnp.asarray(multi_idx_np, dtype=jnp.int32)
        self._factor_slots = jnp.asarray(slots_np, dtype=jnp.int32)
        self._coefficients = jnp.zeros((n_basis, output_dim))

        self._gram = jnp.zeros((n_basis, n_basis))
        self._gram_chol_inv = jnp.zeros((n_basis, n_basis))
        self._poly_mse = jnp.zeros((output_dim,))
        self._n_samples = jnp.asarray(0.0)

    @property
    def n_basis(self) -> int:
        return self._coefficients.shape[0]

    @property
    def parameter_variance(self) -> jax.Array:
        diag_inv_G = jnp.sum(self._gram_chol_inv**2, axis=0)
        eff_n = jnp.maximum(self._n_samples, 1.0)
        return diag_inv_G[:, None] * (self._poly_mse[None, :] / eff_n)

    def epistemic_variance(self, x: jax.Array):
        z_2d = x[None, :] if x.ndim == 1 else x
        psi = jax.vmap(self._eval_basis_single)(z_2d)
        v = psi @ self._gram_chol_inv.T
        leverage = jnp.sum(v**2, axis=0)

        eff_n = jnp.maximum(self._n_samples, 1.0)
        var = leverage[:, None] * (self._poly_mse[None, :] / eff_n)
        return var

    @staticmethod
    def _truncate_basis(
        input_dim: int,
        max_degree: int,
        q_norm: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Determines which feature combinations to keep based on hyberbolic truncation with max degree
        $p$ and truncation factor $q$.

        ### Mathematical Formulation
        $\left(\sum_{i=1}^{d}{\alpha_i^q}\right)^{1/q}\leq p \quad \text{for}\; 0 < q \leq 1 $.

        Returns:
            tuple[np.ndarray, np.ndarray]:
                Multi-indices (p, d) and compressed flat gather slots (p, max(p, 1)).
        """
        n_slots = max(max_degree, 1)
        stride = max_degree + 1
        q_limit = (max_degree**q_norm) + 1e-9

        multi_indices = [np.zeros(input_dim, dtype=np.int32)]
        factor_slots = [np.zeros(n_slots, dtype=np.int32)]  # Slot 0 -> uni_polys[0, 0] == 1.0

        max_active = min(max_degree, input_dim)
        for k in range(1, max_active + 1):
            # Find valid positive degree tuples of length k before iterating over dimensions
            valid_degs = [
                degs
                for degs in product(range(1, max_degree + 1), repeat=k)
                if sum(degs) <= max_degree and sum(d**q_norm for d in degs) <= q_limit
            ]
            if not valid_degs:
                continue

            for dims in combinations(range(input_dim), k):
                for degs in valid_degs:
                    alpha = np.zeros(input_dim, dtype=np.int32)
                    slots = np.zeros(n_slots, dtype=np.int32)
                    for slot_idx, (dim, deg) in enumerate(zip(dims, degs)):
                        alpha[dim] = deg
                        slots[slot_idx] = dim * stride + deg
                    multi_indices.append(alpha)
                    factor_slots.append(slots)

        return np.stack(multi_indices, axis=0), np.stack(factor_slots, axis=0)

    def _orthonormal_1d(self, z: jax.Array) -> jax.Array:
        """Evaluate 1D basis on latent z of shape (D,); unrolled at trace time."""
        uses_hermite = set(self.poly_type) == {"hermite"}
        uses_legendre_only = set(self.poly_type).issubset({"legendre", "algebraic_legendre"})

        # Map algebraic_bounded latent coords back to (-1, 1) where configured
        alg_mask = jnp.array([pt == "algebraic_legendre" for pt in self.poly_type])
        u = jnp.where(alg_mask, z / jnp.sqrt(1.0 + z**2), z)

        def eval_legendre(arg: jax.Array) -> jax.Array:
            polys = [jnp.ones_like(arg)]
            if self.max_degree >= 1:
                p_prev2, p_prev1 = jnp.ones_like(arg), arg
                polys.append(math.sqrt(3.0) * p_prev1)
                for n in range(2, self.max_degree + 1):
                    p_curr = ((2 * n - 1) * arg * p_prev1 - (n - 1) * p_prev2) / n
                    polys.append(math.sqrt(2.0 * n + 1.0) * p_curr)
                    p_prev2, p_prev1 = p_prev1, p_curr
            return jnp.stack(polys, axis=-1)

        def eval_hermite(arg: jax.Array) -> jax.Array:
            polys = [jnp.ones_like(arg)]
            if self.max_degree >= 1:
                h_prev2, h_prev1 = jnp.ones_like(arg), arg
                polys.append(h_prev1)
                for n in range(2, self.max_degree + 1):
                    h_curr = arg * h_prev1 - (n - 1) * h_prev2
                    polys.append(h_curr / math.sqrt(math.factorial(n)))
                    h_prev2, h_prev1 = h_prev1, h_curr
            return jnp.stack(polys, axis=-1)

        if uses_hermite:
            return eval_hermite(z)
        if uses_legendre_only:
            return eval_legendre(u)

        # Mixed ScalingManifold encodings across dimensions (resolved statically in mask)
        herm_mask = jnp.array([pt == "hermite" for pt in self.poly_type])[:, None]
        return jnp.where(herm_mask, eval_hermite(z), eval_legendre(u))

    def _eval_basis_single(self, z: jax.Array) -> jax.Array:
        flat_uni = self._orthonormal_1d(z).reshape(-1)
        psi = flat_uni[self._factor_slots[:, 0]]
        for slot in range(1, self._factor_slots.shape[1]):
            psi = psi * flat_uni[self._factor_slots[:, slot]]
        return psi

    def _predict_single(self, z: jax.Array) -> jax.Array:
        return self._eval_basis_single(z) @ self._coefficients

    def predict(
        self, x: jax.Array, compute_derivatives: bool = False, compute_variance: bool = False
    ) -> "SurrogateEvaluation":

        mean = jax.vmap(self._predict_single)(x)
        var = self.epistemic_variance(x) if compute_variance else None
        derivatives = jax.vmap(jax.jacrev(self._predict_single))(x) if compute_derivatives else None

        return SurrogateEvaluation(mean=mean, variance=var, derivative=derivatives)

    def fit(
        self,
        data: "_loader",
        ridge: float = 1e-6,
        **kwargs,
    ) -> "PolynomialChaos":

        P = self.n_basis
        G = jnp.zeros((P, P))
        R = jnp.zeros((P, self.output_dim))
        y_sq = jnp.zeros((self.output_dim,))
        n_seen = jnp.asarray(0.0)

        for z_b, y_b in tqdm(data, desc="Fitting PCE Surrogate"):
            psi_b = _eval_PCE_basis_batch(self, z_b)
            G, R, y_sq, n_seen = _update_PCE_gram_step(G, R, y_sq, n_seen, psi_b, y_b)

        G_reg = G + ridge * jnp.eye(P, dtype=G.dtype)
        L = jax.scipy.linalg.cholesky(G_reg, lower=True)
        coeffs = jax.scipy.linalg.cho_solve((L, True), R)
        chol_inv = jax.scipy.linalg.solve_triangular(L, jnp.eye(P, dtype=G.dtype), lower=True)

        mse_biased = y_sq - 2.0 * jnp.einsum("po,po->o", coeffs, R) + jnp.einsum("po,pq,qo->o", coeffs, G, coeffs)
        mse = jnp.maximum(mse_biased * (n_seen / jnp.maximum(n_seen - P, 1.0)), 0.0)

        return eqx.tree_at(
            lambda m: (m._coefficients, m._gram, m._gram_chol_inv, m._poly_mse, m._n_samples),
            self,
            (coeffs, G, chol_inv, mse, n_seen),
        )


class InverseDistanceWeighting(Surrogate):
    X_fit: jax.Array
    Y_fit: jax.Array
    power: float

    def __init__(self, input_dim: int, output_dim: int, power: float = 2.0):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_fit = jnp.zeros((1, input_dim))
        self.Y_fit = jnp.zeros((1, output_dim))
        self.power = power

    def _internal_predict(self, x):
        distances = jnp.linalg.norm(self.X_fit - x, axis=-1)
        weights = 1.0 / (distances**self.power + 1e-8)
        weights /= jnp.sum(weights)
        return jnp.sum(weights[:, None] * self.Y_fit, axis=0)

    def predict(self, x, compute_derivatives=False):
        means = self._internal_predict(x)
        preds = SurrogateEvaluation(mean=means)
        if compute_derivatives:
            preds = eqx.tree_at(
                lambda p: p.derivatives, preds, jax.jacrev(self._internal_predict)(x), is_leaf=lambda x: x is None
            )
        return preds

    def fit(self, data: Union[tuple[jax.Array, jax.Array], _loader], **kwargs) -> "InverseDistanceWeighting":
        """Store training samples for inverse-distance interpolation.

        Fitting replaces the reference features and targets without optimizing parameters.
        Loaders are materialized in their yielded order.

        ### Mathematical Formulation
        $X_{fit} = X$ and $Y_{fit} = Y$; the distance-weighting power is unchanged.

        ### Process Architecture
        Collect paired arrays and replace the reference data in a new model.

        ### Usage Example
        ```python
        import jax.numpy as jnp
        from flowtangent.models.surrogates import (
            InverseDistanceWeighting,
        )

        fitted = InverseDistanceWeighting(1, 1).fit(
            (jnp.zeros((2, 1)), jnp.ones((2, 1)))
        )
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                2D features `(N, D)` and targets `(N, O)`, or a loader yielding pairs.
            **kwargs (Any): Ignored.

        Returns:
            InverseDistanceWeighting: A new model containing the training arrays.

        Raises:
            jaxtyping.TypeCheckError: If arguments violate the method annotations.
            IndexError: If a loader batch lacks a target item.
            ValueError: If the loader yields no batches.
            TypeError: If loader batch shapes are incompatible for concatenation.
        """
        X_full, Y_full = _get_full_XY(data)

        return eqx.tree_at(lambda m: (m.X_fit, m.Y_fit), self, (X_full, Y_full))


class RadialBasisFunction(Surrogate):
    centers: jax.Array
    weights: jax.Array
    lengthscale: float

    def __init__(self, input_dim: int, output_dim: int, lengthscale: float = 1.0):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.centers = jnp.zeros((1, input_dim))
        self.weights = jnp.zeros((1, output_dim))
        self.lengthscale = lengthscale

    def _internal_predict(self, x):
        r = jnp.linalg.norm(self.centers - x, axis=-1)
        phi = jnp.exp(-0.5 * (r / self.lengthscale) ** 2)
        return self.weights.T @ phi

    def predict(self, x, compute_derivatives=False):
        means = self._internal_predict(x)
        preds = SurrogateEvaluation(mean=means)
        if compute_derivatives:
            preds = eqx.tree_at(
                lambda p: p.derivatives, preds, jax.jacrev(self._internal_predict)(x), is_leaf=lambda x: x is None
            )
        return preds

    def fit(self, data: Union[tuple[jax.Array, jax.Array], _loader], **kwargs) -> "RadialBasisFunction":
        r"""Fit Gaussian radial-basis weights to paired training data.

        Each training feature becomes a center. A fixed diagonal ridge regularizes
        the interpolation system, and the original model is unchanged.

        ### Mathematical Formulation
        $\Phi_{ij} = \exp(-\|X_i-X_j\|^2/(2\ell^2))$ and
        $W = (\Phi + 10^{-6}I)^{-1}Y$, using the current lengthscale $\ell$.

        ### Process Architecture
        Materialize pairs, form the regularized kernel matrix, and solve for weights.

        ### Usage Example
        ```python
        import jax.numpy as jnp
        from flowtangent.models.surrogates import (
            RadialBasisFunction,
        )

        fitted = RadialBasisFunction(1, 1).fit(
            (jnp.array([[0.0], [1.0]]), jnp.ones((2, 1)))
        )
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                2D features `(N, D)` and targets `(N, O)`, or a loader yielding pairs.
            **kwargs (Any): Ignored.

        Returns:
            RadialBasisFunction: A new model with training centers and solved weights.

        Raises:
            jaxtyping.TypeCheckError: If arguments violate the method annotations.
            IndexError: If a loader batch lacks a target item.
            ValueError: If the loader yields no batches or targets have an incompatible
                leading dimension for the linear solve.
            TypeError: If loader batch shapes are incompatible for concatenation.
        """
        X_full, Y_full = _get_full_XY(data)

        def phi_fn(x1, x2):
            return jnp.exp(-0.5 * jnp.sum((x1 - x2) ** 2) / self.lengthscale**2)

        Phi = jax.vmap(lambda x1: jax.vmap(lambda x2: phi_fn(x1, x2))(X_full))(X_full)
        Phi_ridge = Phi + 1e-6 * jnp.eye(X_full.shape[0])
        W = jnp.linalg.solve(Phi_ridge, Y_full)

        return eqx.tree_at(lambda m: (m.centers, m.weights), self, (X_full, W))


class FrozenSVGPR(FrozenSurrogate):
    """Read-only O(M^2) inference view of a trained SVGPR. Never serialized."""

    inducing_points: jax.Array
    kernel: Any
    mean_surrogate: Any
    L_zz_inv_T: jax.Array  # (M, M) lower Cholesky of K_zz
    alpha_mean: jax.Array  # (M, Q) = L_zz^{-T} @ m_u
    W_cov: jax.Array  # (M, M) = L_zz^{-T} @ L_var
    noise_var: jax.Array  # (Q,)
    scale_mean: tuple[float, ...] = static_field(())
    scale_std: tuple[float, ...] = static_field(())

    def _predict_mean_var(self, x_2d: jax.Array) -> tuple[jax.Array, jax.Array]:
        K_xz = self.kernel(x_2d, self.inducing_points)  # (B, M)

        # 1. Predictive mean: O(B * M * Q)
        mu_norm = K_xz @ self.alpha_mean  # (B, Q)

        # 2. Predictive variance via pure parallel GEMV/GEMM (zero solve_triangular in inner loops!)
        v_proj = K_xz @ self.L_zz_inv_T  # (B, M)
        w_proj = K_xz @ self.W_cov  # (B, M)

        if hasattr(self.kernel, "diag"):
            k_xx = self.kernel.diag(x_2d)
        else:
            k_xx = jax.vmap(lambda row: self.kernel(row[None, :], row[None, :])[0, 0])(x_2d)

        var_norm = jnp.maximum(
            k_xx[:, None]
            - jnp.sum(v_proj**2, axis=1, keepdims=True)
            + jnp.sum(w_proj**2, axis=1, keepdims=True)
            + self.noise_var[None, :],
            1e-12,
        )

        # 3. Unscale & add frozen PCE mean trend
        s_mean = jnp.asarray(self.scale_mean, dtype=x_2d.dtype)[None, :]
        s_std = jnp.asarray(self.scale_std, dtype=x_2d.dtype)[None, :]
        mu = mu_norm * s_std + s_mean
        if self.mean_surrogate is not None:
            mu0 = self.mean_surrogate.predict(x_2d, compute_derivatives=False).mean
            mu = mu + (mu0[:, None] if mu0.ndim == 1 else mu0)

        return mu, var_norm * (s_std**2)

    def predict(self, x: jax.Array, compute_derivatives: bool = False) -> SurrogateEvaluation:
        x_2d = jnp.atleast_2d(x)
        mu, var = self._predict_mean_var(x_2d)

        deriv = None
        if compute_derivatives:
            deriv = jax.vmap(jax.jacrev(lambda xi: self._predict_mean_var(xi[None, :])[0][0]))(x_2d)

        return SurrogateEvaluation(mean=mu, variance=var, derivative=deriv)


class SVGPR(Surrogate):
    name: str | None = "SVGPR"
    kernel: Kernel
    mean_surrogate: Optional[Surrogate]

    input_dim: int
    output_dim: int

    jitter: float = static_field(1e-5)
    complexity_weight: float = static_field(1.0)

    scale_mean: tuple[float, ...] = static_field((0.0,))
    scale_std: tuple[float, ...] = static_field((1.0,))

    _inducing_points: jax.Array
    _variational_mean: jax.Array
    _variational_cov: jax.Array
    _noise_variance: jax.Array

    def __init__(
        self,
        key: jax.Array,
        input_dim: int,
        output_dim: int,
        kernel: Kernel,
        mean_surrogate: Optional[Surrogate] = None,
        num_inducing: int = 128,
        initial_inducing_points: Optional[jax.Array] = None,
        jitter: float = 1e-5,
        complexity_weight: float = 1.0,
        scale_mean: Optional[tuple] = None,
        scale_std: Optional[tuple] = None,
        name: str | None = "SVGPR",
    ):

        self.name = name
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.kernel = kernel
        self.jitter = jitter
        self.complexity_weight = complexity_weight

        self.mean_surrogate = mean_surrogate

        k1, k2 = jax.random.split(key)

        if initial_inducing_points is None:
            self._inducing_points = jax.random.uniform(k1, (num_inducing, input_dim))
            M = num_inducing
        else:
            self._inducing_points = jnp.asarray(initial_inducing_points)
            M = self._inducing_points.shape[0]

        self._variational_mean = jax.random.normal(k2, (M, output_dim)) * 1e-5
        self._variational_cov = jnp.eye(M) * -5.0
        self._noise_variance = jnp.zeros(output_dim)

        self.scale_mean = tuple(scale_mean) if scale_mean is not None else tuple([0.0] * output_dim)
        self.scale_std = tuple(scale_std) if scale_std is not None else tuple([1.0] * output_dim)

    def _get_L_var(self):
        """Constructs the lower-triangular L_var matrix."""
        off_diag = jnp.tril(self._variational_cov, k=-1)
        diag = jnp.diag(jnp.exp(jnp.diag(self._variational_cov)))
        return off_diag + diag

    def _predict_normalized(self, x):
        """Mixed-Precision (preserves f64 K_zz for Cholesky calculation) Normalized Prediction."""
        Z = self._inducing_points
        M = Z.shape[0]

        K_zz = self.kernel(Z, Z)
        diag_scale = jax.lax.stop_gradient(jnp.mean(jnp.diag(K_zz)))
        jitter_val = self.jitter * jnp.maximum(diag_scale, 1e-6)
        K_zz = K_zz + jitter_val * jnp.eye(M, dtype=K_zz.dtype)
        L_64 = jax.scipy.linalg.cholesky(K_zz, lower=True)

        K_zx_32 = self.kernel(Z, x).astype(jnp.float32)
        L_32 = L_64.astype(jnp.float32)

        V_32 = jax.scipy.linalg.solve_triangular(L_32, K_zx_32, lower=True)
        m_u_32 = self._variational_mean.astype(jnp.float32)
        means = (V_32.T @ m_u_32).astype(x.dtype)

        L_var_32 = self._get_L_var().astype(jnp.float32)
        if L_var_32.ndim == 2:
            LV_32 = jnp.matmul(L_var_32.T, V_32, precision=jax.lax.Precision.HIGHEST)
            var_ind = jnp.sum(LV_32.astype(x.dtype) ** 2, axis=0)
        else:
            LV_32 = jnp.einsum("qij,ib->qjb", L_var_32, V_32, precision=jax.lax.Precision.HIGHEST)
            var_ind = jnp.sum(LV_32.astype(x.dtype) ** 2, axis=1).T

        v_norm_sq = jnp.sum(V_32.astype(x.dtype) ** 2, axis=0)
        k_xx = jnp.broadcast_to(jnp.exp(jnp.atleast_1d(self.kernel.variance)[0]), (x.shape[0],))
        noise_var = jnp.exp(self._noise_variance)

        if var_ind.ndim == 2:
            base_diff = jnp.maximum(k_xx - v_norm_sq, 0.0)[:, None]
            var = base_diff + var_ind + noise_var
        else:
            var = jnp.maximum(k_xx - v_norm_sq, 0.0) + var_ind + noise_var
            if means.ndim == 2 and noise_var.ndim >= 1 and var.ndim == 1:
                var = (
                    var[:, None]
                    if (self._noise_variance.ndim >= 1 and self._noise_variance.shape[0] == means.shape[1])
                    else var
                )

        return means, var

    def _eval_mean(self, x: jax.Array) -> jax.Array:
        """Evaluate mean_surrogate safely for either 1D (D,) or 2D (B, D) inputs."""
        if self.mean_surrogate is None:
            return jnp.zeros(x.shape[:-1] + (self.output_dim,), dtype=x.dtype)
        if x.ndim == 1:
            return self.mean_surrogate.predict(x[None, :]).mean[0]
        return self.mean_surrogate.predict(x).mean

    def predict(self, x, compute_derivatives=False):
        mu_norm, var_norm = self._predict_normalized(x)
        var_norm = var_norm.reshape(mu_norm.shape)

        mu = jnp.asarray(self.scale_mean) + jnp.asarray(self.scale_std) * mu_norm
        var = (jnp.asarray(self.scale_std) ** 2) * var_norm

        if self.mean_surrogate is not None:
            mu = mu + self._eval_mean(x).reshape(mu.shape)

        return SurrogateEvaluation(mean=mu, variance=var)

    def fit(
        self,
        data: _loader,
        learning_rate: float | Schedule = 1e-2,
        epochs: int = 100,
        freeze_mean: bool = True,
        **kwargs,
    ):

        N = _resolve_num_samples(data)

        def loss_fn(model: "SVGPR", batch: jax.Array):
            sig_scl = jnp.asarray(model.scale_std)
            mu_scl = jnp.asarray(model.scale_mean)

            x_train, y_train = batch
            B = x_train.shape[0]

            if model.mean_surrogate is not None:
                mean_pred = model._eval_mean(x_train).reshape(y_train.shape)
                if freeze_mean:
                    mean_pred = jax.lax.stop_gradient(mean_pred)
                y_res = y_train - mean_pred
            else:
                y_res = y_train

            y_norm = (y_res - mu_scl) / sig_scl
            self_mu, sigma = model._predict_normalized(x_train)
            sigma = sigma.reshape(self_mu.shape)

            # Compute NLL
            diff = y_norm - self_mu
            batch_data_fit = 0.5 * jnp.sum(jnp.log(2 * jnp.pi * sigma)) + 0.5 * jnp.sum((diff**2) / sigma)
            data_fit = batch_data_fit * (N / B)

            # Compute KL Div (K_zz calc fused with _predict_normalized call via XLA CSE)
            M = model._inducing_points.shape[0]
            L_var = model._get_L_var()

            # Mathematical terms for KL(q(u) || p(u))
            trace_term = jnp.sum(L_var**2)
            mean_term = jnp.sum(model._variational_mean**2)
            log_det_S = 2.0 * jnp.sum(jnp.diag(model._variational_cov))

            kl_div = 0.5 * (trace_term + mean_term - M - log_det_S)

            complexity_penalty = model.complexity_weight * kl_div
            mae_phys = jnp.mean(jnp.abs(diff) * sig_scl, axis=0)

            return data_fit + complexity_penalty, {
                f"{model.name} NLL": batch_data_fit / B,
                f"{model.name} MAE": mae_phys,
                f"{model.name} KL": kl_div,
            }

        return train_model(self, train_data=data, loss_fn=loss_fn, learning_rate=learning_rate, epochs=epochs, **kwargs)

    def fit_closed_form(
        self,
        data,
        noise_std_norm: float = 0.20,
    ):
        """
        Single-pass streaming Titsias closed-form variational solve for fixed Z and kernel.
        Returns a new SVGPR instance as a fast accuracy benchmark (do NOT use to warm-start SGD).
        """
        M = self._inducing_points.shape[0]
        Q = self._variational_mean.shape[1]

        @eqx.filter_jit
        def _batch_res(xb, yb):
            yb_2d = yb[:, None] if yb.ndim == 1 else yb
            if self.mean_surrogate is not None:
                mu0 = self._eval_mean(xb)
                mu0_2d = mu0[:, None] if mu0.ndim == 1 else mu0
                return (yb_2d - mu0_2d).astype(jnp.float64)
            return yb_2d.astype(jnp.float64)

        # 1. Stream residual moments for static scale_mean / scale_std tuples
        n_tot = 0
        res_sum = jnp.zeros((Q,), dtype=jnp.float64)
        res_sq_sum = jnp.zeros((Q,), dtype=jnp.float64)

        for xb, yb in tqdm(data, desc="Calculating residual stats"):
            r_b = _batch_res(jnp.asarray(xb), jnp.asarray(yb))
            n_tot += r_b.shape[0]
            res_sum = res_sum + jnp.sum(r_b, axis=0)
            res_sq_sum = res_sq_sum + jnp.sum(r_b**2, axis=0)

        s_mean = res_sum / max(n_tot, 1)
        s_std = jnp.sqrt(jnp.maximum(res_sq_sum / max(n_tot, 1) - s_mean**2, 1e-12))

        # 2. Pre-factor K_zz once in float64
        Z = self._inducing_points.astype(jnp.float64)
        K_zz = self.kernel(Z, Z).astype(jnp.float64)
        diag_scale = jnp.mean(jnp.diag(K_zz))
        jitter_val = self.jitter * jnp.maximum(diag_scale, 1e-6)
        K_zz = K_zz + jitter_val * jnp.eye(M, dtype=jnp.float64)
        L_zz = jax.scipy.linalg.cholesky(K_zz, lower=True)

        # 3. Stream V_b = L_zz^{-1} K_{z, X_b} to accumulate (M, M) Gram G and (M, Q) rhs
        @eqx.filter_jit
        def _accum_step(G_acc, rhs_acc, xb, yb):
            r_b = _batch_res(xb, yb)
            y_norm = (r_b - s_mean[None, :]) / s_std[None, :]

            K_zx = self.kernel(Z, xb.astype(jnp.float64)).astype(jnp.float64)
            V_b = jax.scipy.linalg.solve_triangular(L_zz, K_zx, lower=True)

            return G_acc + (V_b @ V_b.T), rhs_acc + (V_b @ y_norm)

        G = jnp.zeros((M, M), dtype=jnp.float64)
        rhs = jnp.zeros((M, Q), dtype=jnp.float64)
        for xb, yb in tqdm(data, desc="Streaming Batches"):
            G, rhs = _accum_step(G, rhs, jnp.asarray(xb), jnp.asarray(yb))

        # 4. Solve Titsias collapsed posterior: A = I + sigma_n^{-2} G
        sig2 = max(float(noise_std_norm) ** 2, 1e-8)
        inv_sig2 = 1.0 / sig2
        A = jnp.eye(M, dtype=jnp.float64) + inv_sig2 * G
        L_A = jax.scipy.linalg.cholesky(A, lower=True)

        m_u_star = inv_sig2 * jax.scipy.linalg.cho_solve((L_A, True), rhs)

        # Exact lower-triangular Cholesky factor of A^{-1} -> invert exp() on diagonal for _variational_cov
        A_inv = jax.scipy.linalg.cho_solve((L_A, True), jnp.eye(M, dtype=jnp.float64))
        A_inv = 0.5 * (A_inv + A_inv.T) + 1e-12 * jnp.eye(M, dtype=jnp.float64)
        L_var_star = jax.scipy.linalg.cholesky(A_inv, lower=True)
        var_cov_param = jnp.tril(L_var_star, k=-1) + jnp.diag(jnp.log(jnp.maximum(jnp.diag(L_var_star), 1e-12)))

        log_noise_var = jnp.full_like(self._noise_variance, jnp.log(sig2))

        return update(
            self,
            (
                ("_variational_mean", m_u_star.astype(self._variational_mean.dtype)),
                ("_variational_cov", var_cov_param.astype(self._variational_cov.dtype)),
                ("_noise_variance", log_noise_var),
                ("scale_mean", tuple(float(v) for v in np.asarray(s_mean).ravel())),
                ("scale_std", tuple(float(v) for v in np.asarray(s_std).ravel())),
            ),
            update_static=True,
        )

    def freeze(self) -> FrozenSVGPR:
        """Pre-inverts L_zz once on GPU so single-point NUTS/BFGS steps run as pure BLAS GEMVs."""
        Z = self._inducing_points
        M = Z.shape[0]
        K_zz = self.kernel(Z, Z)
        diag_scale = jnp.mean(jnp.diag(K_zz))
        K_zz = K_zz + (self.jitter * jnp.maximum(diag_scale, 1e-6)) * jnp.eye(M, dtype=K_zz.dtype)
        L_zz = jax.scipy.linalg.cholesky(K_zz, lower=True)

        # Invert L_zz once -> reuse L_zz^{-T} to compute alpha_mean and W_cov via fast matmuls
        L_zz_inv = jax.scipy.linalg.solve_triangular(L_zz, jnp.eye(M, dtype=L_zz.dtype), lower=True)
        L_zz_inv_T = L_zz_inv.T

        alpha_mean = L_zz_inv_T @ self._variational_mean
        W_cov = L_zz_inv_T @ self._get_L_var()
        noise_var = jnp.exp(self._noise_variance).reshape(-1)
        frozen_mean = (
            self.mean_surrogate.freeze()
            if (self.mean_surrogate is not None and hasattr(self.mean_surrogate, "freeze"))
            else self.mean_surrogate
        )

        return FrozenSVGPR(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            inducing_points=Z,
            kernel=self.kernel,
            mean_surrogate=frozen_mean,
            L_zz_inv_T=L_zz_inv_T,
            alpha_mean=alpha_mean,
            W_cov=W_cov,
            noise_var=noise_var,
            scale_mean=self.scale_mean,
            scale_std=self.scale_std,
        )


class MAPSGPR(Surrogate):
    name: str | None = "MAPSGPR"
    kernel: Kernel

    input_dim: int
    output_dim: int

    jitter: float = static_field(1e-5)
    complexity_weight: float = static_field(0.5)

    scale_mean: Optional[tuple] = static_field(())
    scale_std: Optional[tuple] = static_field(())

    _inducing_points: jax.Array
    _variational_mean: jax.Array
    _noise_variance: jax.Array

    def __init__(
        self,
        key: jax.Array,
        input_dim: int,
        output_dim: int,
        kernel: Kernel,
        num_inducing: int = 128,
        initial_inducing_points: Optional[jax.Array] = None,
        jitter: float = 1e-5,
        complexity_weight: float = 0.5,
        scale_mean: Optional[tuple] = None,
        scale_std: Optional[tuple] = None,
        name: str | None = "SGPR",
    ):

        self.name = name
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.kernel = kernel
        self.jitter = jitter
        self.complexity_weight = complexity_weight

        k1, k2 = jax.random.split(key)
        if not initial_inducing_points:
            self._inducing_points = jax.random.uniform(k1, (num_inducing, input_dim))
            M = num_inducing
        else:
            self._inducing_points = jnp.asarray(initial_inducing_points)
            M = self._inducing_points.shape[0]
        self._variational_mean = jax.random.normal(k2, (M, output_dim)) * 1e-5
        self._noise_variance = jnp.zeros(output_dim)

        self.scale_mean = tuple(scale_mean) if scale_mean is not None else tuple([0.0] * output_dim)
        self.scale_std = tuple(scale_std) if scale_std is not None else tuple([1.0] * output_dim)

    def _predict_normalized(self, x):
        """Internal forward pass for the training loss function."""
        K_xz = jax.vmap(lambda z: self.kernel(x, z))(self._inducing_points)

        K_zz = jax.vmap(lambda z1: jax.vmap(lambda z2: self.kernel(z1, z2))(self._inducing_points))(
            self._inducing_points
        )
        diag_scale = jax.lax.stop_gradient(jnp.mean(jnp.diag(K_zz)))
        jitter_val = self.jitter * jnp.maximum(diag_scale, 1e-6)
        K_zz = K_zz + jitter_val * jnp.eye(self._inducing_points.shape[0])

        L = jax.scipy.linalg.cholesky(K_zz, lower=True)
        v = jax.scipy.linalg.solve_triangular(L, K_xz, lower=True)

        m_scaled = jax.scipy.linalg.solve_triangular(L, self._variational_mean, lower=True)
        means = v.T @ m_scaled

        k_xx = self.kernel(x, x)
        var = k_xx - jnp.sum(v**2) + jnp.exp(self._noise_variance)

        return means, var

    def predict(self, x, compute_derivatives=False):
        """External forward pass for active learning and MCMC."""
        norm_means, norm_var = self._predict_normalized(x)

        # Inverse transform back to physical units
        phys_means = (norm_means * jnp.asarray(self.scale_std)) + jnp.asarray(self.scale_mean)
        phys_var = norm_var * (jnp.asarray(self.scale_std) ** 2)

        return SurrogateEvaluation(mean=phys_means, variance=phys_var)

    def fit(
        self,
        data: _loader,
        learning_rate: float | Schedule = 1e-2,
        epochs: int = 500,
        **kwargs,
    ):
        r"""Fit inducing-point predictions with a Gaussian likelihood objective.

        The current parameters provide the starting point for Adam training.
        Training returns a fitted model without modifying this instance.

        ### Mathematical Formulation
        $L = \frac12\sum\log V + \frac12\sum (Y-\mu)^2/V
        + \frac12\sum A^2$, where $A$ is the variational mean and $V$ is the
        predictive variance.

        ### Process Architecture
        Apply Adam updates once per loader batch per epoch, or once per epoch for array pairs.

        ### Usage Example
        ```python
        import jax
        import jax.numpy as jnp
        from flowtangent.models.kernels import RBFKernel
        from flowtangent.models.surrogates import (
            SVGPSurrogate,
        )

        model = SVGPSurrogate(
            jax.random.PRNGKey(0),
            1,
            1,
            RBFKernel(1),
            num_inducing=2,
        )
        fitted = model.fit(
            (jnp.zeros((2, 1)), jnp.ones((2, 1))), epochs=1
        )
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                2D feature and target arrays `(N, D)` and `(N, O)`, or a loader yielding
                such batches.
            learning_rate (float): Adam step size. Defaults to `1e-2`.
            epochs (int): Number of passes over the data. Defaults to `500`;
                a nonpositive count performs no updates.
            **kwargs (Any): Ignored.

        Returns:
            SVGPSurrogate: Model after training; returns the original instance if
                no updates run. Loader and training errors propagate.

        Raises:
            TypeError: If target and prediction shapes cannot broadcast in the loss.
            ValueError: If incompatible loss shapes have different numbers of dimensions.
            jaxtyping.TypeCheckError: If arguments violate the method annotations.
        """
        N = len(data)

        def loss_fn(model, batch):

            sig_scl = jnp.asarray(model.scale_std)
            mu_scl = jnp.asarray(model.scale_mean)

            x_train, y_train = batch
            y_train = (y_train - mu_scl) / sig_scl

            B = x_train.shape[0]

            mu, sigma = jax.vmap(model._predict_normalized)(x_train)

            # Compute the Negative Log Likelihood (NLL)
            diff = y_train - mu
            batch_data_fit = 0.5 * jnp.sum(jnp.log(2 * jnp.pi * sigma)) + 0.5 * jnp.sum((diff**2) / sigma)
            data_fit = batch_data_fit * (N / B)

            # Add a complexity penalty (KL divergence proxy) for the variational mean.
            # This prevents the sparse weights from exploding during SGD.
            complexity_penalty = self.complexity_weight * jnp.sum(model._variational_mean**2)

            diff_phys = diff * sig_scl

            return data_fit + complexity_penalty, {
                f"{model.name} NLPD": data_fit,
                f"{model.name} MAE": jnp.mean(jnp.abs(diff_phys), axis=0),
            }

        return train_model(self, train_data=data, loss_fn=loss_fn, learning_rate=learning_rate, epochs=epochs, **kwargs)


# ==========================================
# 2. Deep Learning Surrogates
# ==========================================


class MLPSurrogate(Surrogate):
    network: eqx.nn.MLP

    def __init__(self, key, input_dim: int, output_dim: int, width: int = 256, depth: int = 4):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.network = eqx.nn.MLP(input_dim, output_dim, width, depth, activation=jax.nn.silu, key=key)

    def _internal_predict(self, x):
        return self.network(x)

    def predict(self, x, compute_derivatives=False):
        means = self._internal_predict(x)
        preds = SurrogateEvaluation(mean=means)
        if compute_derivatives:
            preds = eqx.tree_at(
                lambda p: p.derivatives, preds, jax.jacrev(self._internal_predict)(x), is_leaf=lambda x: x is None
            )
        return preds

    def fit(
        self,
        data: Union[tuple[jax.Array, jax.Array], _loader],
        learning_rate: float = 1e-3,
        epochs: int = 1000,
        **kwargs,
    ) -> "MLPSurrogate":
        r"""Fit the neural network by minimizing mean squared error.

        The current parameters provide the starting point for Adam training.
        Training returns a fitted model without modifying this instance.

        ### Mathematical Formulation
        $L = mean((Y-f_\theta(X))^2)$.

        ### Process Architecture
        Apply Adam updates once per loader batch per epoch, or once per epoch for array pairs.

        ### Usage Example
        ```python
        import jax
        import jax.numpy as jnp
        from flowtangent.models.surrogates import MLPSurrogate

        model = MLPSurrogate(
            jax.random.PRNGKey(0), 1, 1, width=4, depth=1
        )
        fitted = model.fit(
            (jnp.zeros((2, 1)), jnp.ones((2, 1))), epochs=1
        )
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                2D feature and target arrays `(N, D)` and `(N, O)`, or a loader yielding
                such batches.
            learning_rate (float): Adam step size. Defaults to `1e-3`.
            epochs (int): Number of passes over the data. Defaults to `1000`;
                a nonpositive count performs no updates.
            **kwargs (Any): Ignored.

        Returns:
            MLPSurrogate: Model after training; returns the original instance if
                no updates run. Loader and training errors propagate.

        Raises:
            TypeError: If target and prediction shapes cannot broadcast in the loss.
            ValueError: If incompatible loss shapes have different numbers of dimensions.
            jaxtyping.TypeCheckError: If arguments violate the method annotations.
        """

        def loss_fn(model, batch):
            x_batch, y_batch = batch
            preds = jax.vmap(model._internal_predict)(x_batch)
            return jnp.mean((y_batch - preds) ** 2), {}

        return train_model(self, data, loss_fn, learning_rate=learning_rate, epochs=epochs)


class TransformerSurrogate(Surrogate):
    input_dim: int
    latent_embed: eqx.nn.Linear
    context_embed: eqx.nn.Linear
    blocks: List[TransformerBlock]
    head: eqx.nn.Linear

    def __init__(self, key, input_dim: int, context_dim: int, output_dim: int, hidden_size: int = 128):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.latent_embed = eqx.nn.Linear(input_dim, hidden_size, key=k1)
        self.context_embed = eqx.nn.Linear(context_dim, hidden_size, key=k2)

        block_keys = jax.random.split(k3, 4)
        self.blocks = [TransformerBlock(hidden_size, 4, bk) for bk in block_keys]
        self.head = eqx.nn.Linear(hidden_size, output_dim, key=k4)

    def _internal_predict(self, x):
        z, c = jnp.split(x, [self.input_dim], axis=-1)
        z_tok = self.latent_embed(z)
        c_tok = self.context_embed(c)
        seq = jnp.stack([z_tok, c_tok], axis=0)

        for block in self.blocks:
            seq = block(seq)

        pooled = jnp.mean(seq, axis=0)
        return self.head(pooled)

    def predict(self, x, compute_derivatives=False):
        means = self._internal_predict(x)
        preds = SurrogateEvaluation(mean=means)
        if compute_derivatives:
            preds = eqx.tree_at(
                lambda p: p.derivatives, preds, jax.jacrev(self._internal_predict)(x), is_leaf=lambda x: x is None
            )
        return preds

    def fit(
        self,
        data: Union[tuple[jax.Array, jax.Array], _loader],
        learning_rate: float = 1e-3,
        epochs: int = 500,
        **kwargs,
    ) -> "TransformerSurrogate":
        r"""Fit latent-and-context predictions by minimizing mean squared error.

        The current parameters provide the starting point for Adam training.
        Training returns a fitted model without modifying this instance.

        ### Mathematical Formulation
        $L = mean((Y-f_\theta(X))^2)$; each feature row concatenates latent
        coordinates followed by context coordinates.

        ### Process Architecture
        Apply Adam updates once per loader batch per epoch, or once per epoch for array pairs.

        ### Usage Example
        ```python
        import jax
        import jax.numpy as jnp
        from flowtangent.models.surrogates import (
            TransformerSurrogate,
        )

        model = TransformerSurrogate(
            jax.random.PRNGKey(0), 1, 1, 1, hidden_size=4
        )
        fitted = model.fit(
            (jnp.zeros((2, 2)), jnp.ones((2, 1))), epochs=1
        )
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                2D feature and target arrays `(N, D)` and `(N, O)`, or a loader yielding
                such batches. Feature rows concatenate latent and context coordinates.
            learning_rate (float): Adam step size. Defaults to `1e-3`.
            epochs (int): Number of passes over the data. Defaults to `500`;
                a nonpositive count performs no updates.
            **kwargs (Any): Ignored.

        Returns:
            TransformerSurrogate: Model after training; returns the original instance if
                no updates run. Loader and training errors propagate.

        Raises:
            TypeError: If target and prediction shapes cannot broadcast in the loss.
            ValueError: If incompatible loss shapes have different numbers of dimensions.
            jaxtyping.TypeCheckError: If arguments violate the method annotations.
        """

        def loss_fn(model, batch):
            x_batch, y_batch = batch

            preds = jax.vmap(model._internal_predict)(x_batch)
            return jnp.mean((y_batch - preds) ** 2), {}

        return train_model(self, data, loss_fn, learning_rate=learning_rate, epochs=epochs)


class DeepEnsembleSurrogate(Surrogate):
    models: eqx.nn.MLP

    def __init__(self, key, input_dim: int, output_dim: int, num_models: int = 3):
        self.input_dim = input_dim
        self.output_dim = output_dim
        keys = jax.random.split(key, num_models)
        self.models = eqx.filter_vmap(lambda k: eqx.nn.MLP(input_dim, output_dim, 128, 3, key=k))(keys)

    def _internal_predict(self, x):
        return eqx.filter_vmap(lambda m: m(x))(self.models)

    def predict(self, x, compute_derivatives=False):
        samples = self._internal_predict(x)
        means = jnp.mean(samples, axis=0)
        variances = jnp.var(samples, axis=0)

        preds = SurrogateEvaluation(mean=means, variance=variances, samples=samples)
        if compute_derivatives:
            mean_fn = lambda x_in: jnp.mean(self._internal_predict(x_in), axis=0)
            preds = eqx.tree_at(lambda p: p.derivatives, preds, jax.jacrev(mean_fn)(x), is_leaf=lambda x: x is None)
        return preds

    def fit(
        self,
        data: Union[tuple[jax.Array, jax.Array], _loader],
        learning_rate: float = 1e-3,
        epochs: int = 500,
        **kwargs,
    ) -> "DeepEnsembleSurrogate":
        r"""Fit all ensemble members against the same target batches.

        The current parameters provide the starting point for Adam training.
        Training returns a fitted model without modifying this instance.

        ### Mathematical Formulation
        $L = mean_{n,m,o}((Y_{no}-f_{\theta_m}(X_n)_o)^2)$; every member
        receives the same samples rather than a separate bootstrap sample.

        ### Process Architecture
        Apply Adam updates once per loader batch per epoch, or once per epoch for array pairs.

        ### Usage Example
        ```python
        import jax
        import jax.numpy as jnp
        from flowtangent.models.surrogates import (
            DeepEnsembleSurrogate,
        )

        model = DeepEnsembleSurrogate(
            jax.random.PRNGKey(0), 2, 1, 1
        )
        fitted = model.fit(
            (jnp.zeros((2, 1)), jnp.ones((2, 1))), epochs=1
        )
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                2D feature and target arrays `(N, D)` and `(N, O)`, or a loader yielding
                such batches.
            learning_rate (float): Adam step size. Defaults to `1e-3`.
            epochs (int): Number of passes over the data. Defaults to `500`;
                a nonpositive count performs no updates.
            **kwargs (Any): Ignored.

        Returns:
            DeepEnsembleSurrogate: Model after training; returns the original instance if
                no updates run. Loader and training errors propagate.

        Raises:
            TypeError: If target and prediction shapes cannot broadcast in the loss.
            ValueError: If incompatible loss shapes have different numbers of dimensions.
            jaxtyping.TypeCheckError: If arguments violate the method annotations.
        """

        def loss_fn(model, batch):
            x_batch, y_batch = batch

            all_preds = jax.vmap(model._internal_predict)(x_batch)
            return jnp.mean((jnp.expand_dims(y_batch, 1) - all_preds) ** 2), {}

        return train_model(self, data, loss_fn, learning_rate=learning_rate, epochs=epochs)


class MixtureOfExperts(Surrogate):
    gating_network: eqx.nn.Linear
    experts: eqx.nn.MLP

    def __init__(self, key, input_dim: int, output_dim: int, num_experts: int = 3):
        self.input_dim = input_dim
        self.output_dim = output_dim
        k1, k2 = jax.random.split(key)
        self.gating_network = eqx.nn.Linear(input_dim, num_experts, key=k1)
        keys = jax.random.split(k2, num_experts)
        self.experts = eqx.filter_vmap(lambda k: eqx.nn.MLP(input_dim, output_dim, 64, 2, key=k))(keys)

    def _internal_predict(self, x):
        gate_logits = self.gating_network(x)
        routing_weights = jax.nn.softmax(gate_logits)
        expert_outputs = eqx.filter_vmap(lambda m: m(x))(self.experts)
        return jnp.sum(routing_weights[:, None] * expert_outputs, axis=0)

    def predict(self, x, compute_derivatives=False):
        means = self._internal_predict(x)
        preds = SurrogateEvaluation(mean=means)
        if compute_derivatives:
            preds = eqx.tree_at(
                lambda p: p.derivatives, preds, jax.jacrev(self._internal_predict)(x), is_leaf=lambda x: x is None
            )
        return preds

    def fit(
        self,
        data: Union[tuple[jax.Array, jax.Array], _loader],
        learning_rate: float = 1e-3,
        epochs: int = 500,
        **kwargs,
    ) -> "MixtureOfExperts":
        r"""Fit the gating network and experts using mean squared error.

        The current parameters provide the starting point for Adam training.
        Training returns a fitted model without modifying this instance.

        ### Mathematical Formulation
        $L = mean((Y-\sum_m g_m(X)f_m(X))^2)$, where $g$ is the
        softmax routing distribution.

        ### Process Architecture
        Apply Adam updates once per loader batch per epoch, or once per epoch for array pairs.

        ### Usage Example
        ```python
        import jax
        import jax.numpy as jnp
        from flowtangent.models.surrogates import MixtureOfExperts

        model = MixtureOfExperts(jax.random.PRNGKey(0), 2, 1, 1)
        fitted = model.fit(
            (jnp.zeros((2, 1)), jnp.ones((2, 1))), epochs=1
        )
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                2D feature and target arrays `(N, D)` and `(N, O)`, or a loader yielding
                such batches.
            learning_rate (float): Adam step size. Defaults to `1e-3`.
            epochs (int): Number of passes over the data. Defaults to `500`;
                a nonpositive count performs no updates.
            **kwargs (Any): Ignored.

        Returns:
            MixtureOfExperts: Model after training; returns the original instance if
                no updates run. Loader and training errors propagate.

        Raises:
            TypeError: If target and prediction shapes cannot broadcast in the loss.
            ValueError: If incompatible loss shapes have different numbers of dimensions.
            jaxtyping.TypeCheckError: If arguments violate the method annotations.
        """

        def loss_fn(model, batch):
            x_batch, y_batch = batch

            preds = jax.vmap(model._internal_predict)(x_batch)
            return jnp.mean((y_batch - preds) ** 2), {}

        return train_model(self, data, loss_fn, learning_rate=learning_rate, epochs=epochs)


class SpectralConv1d(Module):
    weights_real: jax.Array
    weights_imag: jax.Array
    modes: int

    def __init__(self, key, input_dim, output_dim, modes, **kwargs):
        k1, k2 = jax.random.split(key)
        self.modes = modes
        scale = 1.0 / (input_dim * output_dim)
        self.weights_real = jax.random.normal(k1, (input_dim, output_dim, modes)) * scale
        self.weights_imag = jax.random.normal(k2, (input_dim, output_dim, modes)) * scale

    def __call__(self, x):
        x_ft = jnp.fft.rfft(x)
        complex_weights = self.weights_real + 1j * self.weights_imag
        out_ft = jnp.zeros((complex_weights.shape[1], x_ft.shape[-1]), dtype=jnp.complex64)
        out_ft_modes = jnp.einsum("im,iom->om", x_ft[:, : self.modes], complex_weights)
        out_ft = out_ft.at[:, : self.modes].set(out_ft_modes)
        return jnp.fft.irfft(out_ft, n=x.shape[-1])


class FourierNeuralOperator(Surrogate):
    lifting: eqx.nn.Linear
    spectral_conv: SpectralConv1d
    projection: eqx.nn.Linear
    grid: int
    width: int

    def __init__(
        self,
        key,
        input_dim: int,
        output_dim: int,
        modes: int = 16,
        width: int = 64,
        grid: int = 64,
    ):

        self.input_dim = input_dim
        self.output_dim = output_dim

        # Enforce the Nyquist limit: modes cannot exceed half the grid size plus one
        if modes > grid // 2 + 1:
            raise ValueError(f"modes ({modes}) must be <= grid // 2 + 1 ({grid // 2 + 1})")

        k1, k2, k3 = jax.random.split(key, 3)
        self.grid = grid
        self.width = width

        # Lift the input into a full 2D space: (channels * grid_points)
        self.lifting = eqx.nn.Linear(input_dim, width * grid, key=k1)

        # The Spectral Convolution now correctly processes `width` channels over a spatial `grid`
        self.spectral_conv = SpectralConv1d(k2, width, width, modes)

        # Project the flattened 2D space back into the output dimension
        self.projection = eqx.nn.Linear(width * grid, output_dim, key=k3)

    def _internal_predict(self, x):
        # 1. Lift and unflatten into (channels, grid_points)
        lifted = self.lifting(x).reshape(self.width, self.grid)

        # 2. Convolve in the frequency domain, returning (channels, grid_points)
        conv_out = jax.nn.gelu(self.spectral_conv(lifted))

        # 3. Flatten back to 1D and project down to the exact output_dim
        return self.projection(conv_out.flatten())

    def predict(self, x, compute_derivatives=False):
        means = self._internal_predict(x)
        preds = SurrogateEvaluation(mean=means)
        if compute_derivatives:
            preds = eqx.tree_at(
                lambda p: p.derivatives, preds, jax.jacrev(self._internal_predict)(x), is_leaf=lambda n: n is None
            )
        return preds

    def fit(
        self,
        data: Union[tuple[jax.Array, jax.Array], "_loader"],
        learning_rate: float = 1e-3,
        epochs: int = 500,
        **kwargs,
    ) -> "FourierNeuralOperator":
        r"""Fit spectral predictions by minimizing mean squared error.

        The current parameters provide the starting point for Adam training.
        Training returns a fitted model without modifying this instance.

        ### Mathematical Formulation
        $L = mean((Y-f_\theta(X))^2)$.

        ### Process Architecture
        Apply Adam updates once per loader batch per epoch, or once per epoch for array pairs.

        ### Usage Example
        ```python
        import jax
        import jax.numpy as jnp
        from flowtangent.models.surrogates import (
            FourierNeuralOperator,
        )

        model = FourierNeuralOperator(
            jax.random.PRNGKey(0), 1, 1, modes=2, width=2, grid=4
        )
        fitted = model.fit(
            (jnp.zeros((2, 1)), jnp.ones((2, 1))), epochs=1
        )
        ```

        Args:
            data (tuple[jax.Array, jax.Array] | DataLoader | LatentDataLoader):
                2D feature and target arrays `(N, D)` and `(N, O)`, or a loader yielding
                such batches.
            learning_rate (float): Adam step size. Defaults to `1e-3`.
            epochs (int): Number of passes over the data. Defaults to `500`;
                a nonpositive count performs no updates.
            **kwargs (Any): Ignored.

        Returns:
            FourierNeuralOperator: Model after training; returns the original instance if
                no updates run. Loader and training errors propagate.

        Raises:
            TypeError: If target and prediction shapes cannot broadcast in the loss.
            ValueError: If incompatible loss shapes have different numbers of dimensions.
            jaxtyping.TypeCheckError: If arguments violate the method annotations.
        """

        def loss_fn(model, batch):
            x_batch, y_batch = batch
            preds = jax.vmap(model._internal_predict)(x_batch)
            return jnp.mean((y_batch - preds) ** 2), {}

        return train_model(self, data, loss_fn, learning_rate=learning_rate, epochs=epochs)


__all__ = [
    "Surrogate",
    "SurrogateEvaluation",
    "PolynomialChaos",
    "InverseDistanceWeighting",
    "RadialBasisFunction",
    "MAPSGPR",
    "SVGPR",
    "MLPSurrogate",
    "TransformerSurrogate",
    "DeepEnsembleSurrogate",
    "MixtureOfExperts",
    "SpectralConv1d",
    "FourierNeuralOperator",
]
