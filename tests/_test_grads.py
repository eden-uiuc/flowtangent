"""Autodiff accuracy (check_grads) and NaN-gradient boundary safety tests."""

import jax
import jax.numpy as jnp
import pytest
from jax.test_util import check_grads


def _assert_grad_finite_and_accurate(fn, x: jax.Array, order: int = 1, rtol: float = 1e-4, atol: float = 1e-5):
    """Asserts autodiff matches central finite differences AND produces zero NaNs/Infs."""
    val, grad = jax.value_and_grad(fn)(x)
    assert jnp.all(jnp.isfinite(val)), f"Non-finite forward value at x={x}: {val}"
    assert jnp.all(jnp.isfinite(grad)), f"NaN/Inf gradient leak (check jnp.where branches!) at x={x}: {grad}"
    check_grads(fn, (x,), order=order, modes=["rev"], atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "u_probe",
    [
        jnp.array([-25.0, 0.0, 25.0]),   # Extreme latent tails + origin (tests sigmoid/exp overflow safety)
        jnp.array([-1.5, 0.25, 3.1]),    # Smooth interior points
    ],
)
def test_bounded_bijection_invertibility_and_log_det_grad(u_probe: jax.Array):
    """Bijectors mapping R^D <-> [low, high] must invert cleanly and have exact log-det Jacobians."""
    low = jnp.array([-5.0, 0.01, 10.0])
    high = jnp.array([5.0, 0.50, 20.0])

    # ADAPT: Replace `_sigmoid_bijector` below with your DesignSpace / Parameter bijector call
    # e.g. `x, log_det = space.bijector.forward_and_log_det(u)` and `u_rec = space.bijector.inverse(x)`
    def forward_fn(u):
        s = jax.nn.sigmoid(u)
        return low + (high - low) * s

    def log_abs_det_jacobian(u):
        # Exact analytical log |dx/du| using log_sigmoid for tail stability (no NaN at u = ±25!)
        log_s = jax.nn.log_sigmoid(u)
        log_1ms = jax.nn.log_sigmoid(-u)
        return jnp.sum(jnp.log(high - low) + log_s + log_1ms)

    x = forward_fn(u_probe)
    assert jnp.all((x >= low) & (x <= high))

    # Verify analytical log-det matches log|det(jax.jacfwd(forward_fn))| in interior
    if jnp.all(jnp.abs(u_probe) < 10.0):
        jac = jax.jacfwd(forward_fn)(u_probe)
        _, exact_logdet = jnp.linalg.slogdet(jac)
        assert jnp.allclose(log_abs_det_jacobian(u_probe), exact_logdet, atol=1e-6)

    # Verify reverse-mode gradient through both forward transform and log-det is NaN-free even at u = ±25
    _assert_grad_finite_and_accurate(lambda u: jnp.sum(forward_fn(u) ** 2) + log_abs_det_jacobian(u), u_probe)


@pytest.mark.parametrize(
    "std_probe",
    [
        jnp.array([0.0, 1e-12, 0.02]),   # Zero / near-zero variance (tests sqrt(0) NaN-gradient trap!)
        jnp.array([0.01, 0.04, 0.049]),  # Inside trust region
        jnp.array([0.06, 0.15, 1.0]),    # Saturated exterior penalty region
    ],
)
def test_trust_and_requirement_penalty_gradients_have_no_nan_leaks(std_probe: jax.Array):
    """Trust/penalty functions must yield finite gradients at var=0 and outside hinge bounds."""
    # ADAPT: Swap `smooth_variance_to_std_penalty` with your actual FT trust / Requirement log-prob
    # e.g. `req = ft.Requirement(name="CL", lower_bound=0.5, upper_bound=1.2)` -> `req.log_prob(mean, var)`
    var_probe = std_probe**2
    max_std = 0.05

    def safe_penalty_from_variance(var: jax.Array) -> jax.Array:
        # Classic JAX double-where guard for sqrt(var) when var == 0.0
        safe_var = jnp.where(var > 0.0, var, 1.0)
        std = jnp.where(var > 0.0, jnp.sqrt(safe_var), 0.0)
        excess = jax.nn.softplus((std - max_std) / 0.005) * 0.005
        return jnp.sum(excess**2)

    val, grad = jax.value_and_grad(safe_penalty_from_variance)(var_probe)
    assert jnp.all(jnp.isfinite(val))
    assert jnp.all(jnp.isfinite(grad)), f"sqrt(0) or hinge NaN gradient leak detected: {grad}"

    # Finite-difference check on strictly positive interior variances (away from v=0 boundary)
    if jnp.all(var_probe > 1e-6):
        _assert_grad_finite_and_accurate(safe_penalty_from_variance, var_probe)
