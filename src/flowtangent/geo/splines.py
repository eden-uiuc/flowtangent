import abc

import equinox as eqx
import jax
import jax.numpy as jnp

from .. import Module
from ..utils.typing import _


def _safe_div(num: jax.Array, den: jax.Array) -> jax.Array:
    """Computes num / den, returning 0.0 with NaN-free gradients where den <= 0."""
    valid = den > 0.0
    safe_den = jnp.where(valid, den, 1.0)
    return jnp.where(valid, num / safe_den, 0.0)


class _Spline(Module):
    control_points: jax.Array = _
    dim: int = eqx.field(init=False, static=True)

    def __post_init__(self):
        object.__setattr__(self, "dim", int(self.control_points.shape[-1]))

    def __check_init__(self):
        if self.control_points.ndim != 2:
            raise ValueError(f"Expected 2D control_points (n_ctrl, dim), got shape {self.control_points.shape}")
        return super().__check_init__()

    @abc.abstractmethod
    def evaluate_points(self, s: float | jax.Array) -> jax.Array:
        raise NotImplementedError

    def get_spline_pts(self, n_points: int = 100) -> jax.Array:
        s = jnp.linspace(0.0, 1.0, n_points, dtype=self.control_points.dtype)
        return self.evaluate_points(s)

    @property
    def n_ctrl(self) -> int:
        return self.control_points.shape[0]


class BezierSpline(_Spline):
    @eqx.filter_jit
    def evaluate_points(self, s: float | jax.Array) -> jax.Array:
        coeff = self.basis_function(s)
        return coeff @ self.control_points

    @eqx.filter_jit
    def basis_function(self, s: float | jax.Array) -> jax.Array:
        """Stable Bernstein recurrence via lax.scan.

        Returns shape (n_ctrl,) for scalar s, or (*s.shape, n_ctrl) for array s.
        """
        dtype = jnp.result_type(self.control_points, s, 0.0)
        s_arr = jnp.asarray(s, dtype=dtype)

        def _single_s(s_val: jax.Array) -> jax.Array:
            b0 = jnp.zeros(self.n_ctrl, dtype=dtype).at[0].set(1.0)
            if self.n_ctrl == 1:
                return b0

            def step(b: jax.Array, _) -> tuple[jax.Array, None]:
                b_shifted = jnp.pad(b[:-1], (1, 0))
                return (1.0 - s_val) * b + s_val * b_shifted, None

            b_final, _ = jax.lax.scan(step, b0, None, length=self.n_ctrl - 1)
            return b_final

        if s_arr.ndim == 0:
            return _single_s(s_arr)

        flat_b = jax.vmap(_single_s)(s_arr.reshape(-1))
        return flat_b.reshape(*s_arr.shape, self.n_ctrl)


class BSpline(_Spline):
    degree: int = eqx.field(default=3, static=True)

    def __check_init__(self):
        super().__check_init__()
        if self.degree < 0:
            raise ValueError(f"degree must be >= 0, got {self.degree}")
        if self.n_ctrl < self.degree + 1:
            raise ValueError(f"n_ctrl ({self.n_ctrl}) must be >= degree + 1 ({self.degree + 1})")

    @property
    def knot_vector(self) -> jax.Array:
        p = self.degree
        dtype = jnp.result_type(self.control_points, 0.0)
        return jnp.concatenate(
            [
                jnp.zeros(p, dtype=dtype),
                jnp.linspace(0.0, 1.0, self.n_ctrl - p + 1, dtype=dtype),
                jnp.ones(p, dtype=dtype),
            ]
        )

    @property
    def n_intervals(self) -> int:
        return self.n_ctrl + self.degree

    def _local_basis(self, s_val: jax.Array, t: jax.Array, uniform_knots: bool = False) -> tuple[jax.Array, jax.Array]:
        """Returns (mu, b_local) where b_local has the (degree + 1) active basis weights."""
        p = self.degree
        dtype = t.dtype

        if uniform_knots:
            # O(1) direct span index calculation for uniform clamped knots on [0, 1]
            n_spans = self.n_ctrl - p
            span_offset = jnp.floor(s_val * n_spans).astype(jnp.int32)
            mu = jnp.clip(p + span_offset, p, self.n_ctrl - 1)
        else:
            # O(log N) span lookup if an arbitrary custom knot vector `t` is passed
            mu = jnp.searchsorted(t, s_val, side="right") - 1
            mu = jnp.clip(mu, p, self.n_ctrl - 1)

        if p == 0:
            return mu, jnp.ones((1,), dtype=dtype)

        # Slice only the 2*p local knots around mu: [t_{mu - p + 1}, ..., t_{mu + p}]
        local_knots = jax.lax.dynamic_slice_in_dim(t, mu - p + 1, 2 * p)
        b0 = jnp.zeros(p + 1, dtype=dtype).at[0].set(1.0)

        def step(b: jax.Array, k: jax.Array) -> tuple[jax.Array, None]:
            t_left = jax.lax.dynamic_slice_in_dim(local_knots, p - k, p)
            t_right = jax.lax.dynamic_slice_in_dim(local_knots, p, p)

            active = jnp.arange(p) < k
            alpha = jnp.where(active, _safe_div(s_val - t_left, t_right - t_left), 0.0)

            term_keep = jnp.pad((1.0 - alpha) * b[:-1], (0, 1))
            term_shift = jnp.pad(alpha * b[:-1], (1, 0))
            return term_keep + term_shift, None

        ks = jnp.arange(1, p + 1)
        # unroll=min(p, 4) keeps XLA runtime zero-overhead for cubic/quadratic splines
        # while avoiding graph bloat if degree is ever large.
        b_local, _ = jax.lax.scan(step, b0, ks, unroll=min(p, 4))
        return mu, b_local

    @eqx.filter_jit
    def evaluate_points(self, s: float | jax.Array) -> jax.Array:
        """Evaluates the B-spline in O(degree^2) per query point (scalar or batched s)."""
        p = self.degree
        dtype = jnp.result_type(self.control_points, s, 0.0)
        s_arr = jnp.asarray(s, dtype=dtype)
        pts = jnp.asarray(self.control_points, dtype=dtype)
        t = self.knot_vector.astype(dtype)

        def _single_s(s_val: jax.Array) -> jax.Array:
            mu, b_local = self._local_basis(s_val, t, uniform_knots=True)
            local_pts = jax.lax.dynamic_slice_in_dim(pts, mu - p, p + 1, axis=0)
            return b_local @ local_pts

        if s_arr.ndim == 0:
            return _single_s(s_arr)

        flat_pts = jax.vmap(_single_s)(s_arr.reshape(-1))
        return flat_pts.reshape(*s_arr.shape, self.dim)

    @eqx.filter_jit
    def basis_function(self, s: float | jax.Array, t: jax.Array | None = None) -> jax.Array:
        """Backwards-compatible full basis vector evaluation of shape (..., n_ctrl)."""
        p = self.degree
        is_default_t = t is None
        dtype = jnp.result_type(self.control_points, s, 0.0 if is_default_t else t)
        t_arr = self.knot_vector.astype(dtype) if is_default_t else jnp.asarray(t, dtype=dtype)
        s_arr = jnp.asarray(s, dtype=dtype)

        def _single_s(s_val: jax.Array) -> jax.Array:
            mu, b_local = self._local_basis(s_val, t_arr, uniform_knots=is_default_t)
            full_b = jnp.zeros(self.n_ctrl, dtype=dtype)
            return jax.lax.dynamic_update_slice_in_dim(full_b, b_local, mu - p, axis=0)

        if s_arr.ndim == 0:
            return _single_s(s_arr)

        flat_b = jax.vmap(_single_s)(s_arr.reshape(-1))
        return flat_b.reshape(*s_arr.shape, self.n_ctrl)


__all__ = [
    "BSpline",
    "BezierSpline",
]
