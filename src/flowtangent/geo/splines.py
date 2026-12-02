import abc

from .. import Module
from ..utils.typing import _

import jax
import jax.numpy as jnp
from jax.scipy.special import factorial
from functools import cached_property
import equinox as eqx


class _Spline(Module):
    control_points: jax.Array = _
    dim: int = 3

    def __check_init__(self):
        assert self.control_points.ndim == 2
        object.__setattr__(self, "dim", self.control_points.shape[-1])
        return super().__check_init__()

    @abc.abstractmethod
    def evaluate_points(self):
        pass

    def evaluate(self, s: float, n_points: int = 100):
        s = jnp.linspace(0, 1, n_points)
        return jax.vmap(self.evaluate_points)(s)

    @cached_property
    def n_ctrl(self):
        return self.control_points.shape[0]


class BSpline(_Spline):
    degree: int = 3

    def evaluate_points(self, s: float | jax.Array):
        t = self.knot_vector
        N = self.basis_function(s, t)

        C = N @ self.control_points
        return jnp.where(s == 1.0, self.control_points[-1], C)

    @cached_property
    def knot_vector(self):
        p = self.degree
        t = jnp.concatenate(
            [
                jnp.zeros(p),
                jnp.linspace(0, 1, self.n_ctrl - p + 1),
                jnp.ones(p),
            ]
        )
        return t

    @cached_property
    def n_intervals(self):
        return self.n_ctrl + self.degree

    @eqx.filter_jit
    def basis_function(self, s, t):
        dtype = t.dtype

        left = t[: self.n_intervals]
        right = t[1 : self.n_intervals + 1]
        N = jnp.where(
            (left <= s) & (s < right),
            jnp.ones(self.n_intervals, dtype=dtype),
            jnp.zeros(self.n_intervals, dtype=dtype),
        )

        for k in range(1, self.degree + 1):
            valid_len = self.n_intervals - k
            N_prev = N[:valid_len]
            N_next = N[1 : valid_len + 1]

            t_i = t[:valid_len]
            t_ik = t[k : valid_len + k]
            t_i1 = t[1 : valid_len + 1]
            t_ik1 = t[k + 1 : valid_len + k + 1]

            denom1 = t_ik - t_i
            denom2 = t_ik1 - t_i1

            w1 = jnp.where(denom1 > 0, (s - t_i) / jnp.where(denom1 > 0, denom1, 1.0), 0.0)
            w2 = jnp.where(denom2 > 0, (t_ik1 - s) / jnp.where(denom2 > 0, denom2, 1.0), 0.0)

            N = w1 * N_prev + w2 * N_next

        return N[: self.n_ctrl]


class BezierSpline(_Spline):
    def evaluate_points(self, s: float | jax.Array):
        n = self.n_ctrl - 1
        i = jnp.arange(self.n_ctrl)
        coeff = jax.vmap(self.basis_function, in_axes=(0, None, None))(i, n, s)
        single_point = coeff @ self.control_points
        return single_point

    @eqx.filter_jit
    def basis_function(self, i, n, s):
        comb = factorial(n) / (factorial(i) * factorial(n - i))
        return comb * (1 - s) ** (n - i) * s**i


__all__ = [
    "BSpline",
    "BezierSpline",
]
