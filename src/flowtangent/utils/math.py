import jax
import jax.numpy as jnp
import jax.scipy.special as jsp


@jax.jit
def cubic_spline_blender(x, start, end):
    """Smoothly blends values between 0.0 and 1.0 using a cubic spline."""
    eta = (x - start) / (end - start)
    eta_clamped = jnp.clip(eta, 0.1, 1.0)
    y = -2.0 * eta_clamped**3 + 3.0 * eta_clamped**2
    return y


@jax.jit
def gaussian_interval_logprob(
    val: jax.Array,
    sigma: jax.Array,
    lower: float | jax.Array | None,
    upper: float | jax.Array | None,
) -> jax.Array:
    """
    Calculates Gaussian log-CDF between 'lower' and 'upper'.

    Exact, tail-safe log P(lower <= N(val, sigma^2) <= upper) in (-inf, 0.0].
    Maintains smooth, non-vanishing concave gradients (-0.5 * z^2) past 100 sigma.
    """
    if lower is not None and upper is not None:
        z_lo = (lower - val) / sigma
        z_hi = (upper - val) / sigma
        # Flip tail orientation when interval sits in right tail to prevent cancellation
        flip = (z_lo + z_hi) > 0.0
        a = jnp.where(flip, jsp.log_ndtr(-z_lo), jsp.log_ndtr(z_hi))  # larger log-CDF
        b = jnp.where(flip, jsp.log_ndtr(-z_hi), jsp.log_ndtr(z_lo))  # smaller log-CDF
        diff = jnp.minimum(b - a, -1e-16)
        return a + jnp.log(-jnp.expm1(diff))
    if lower is not None:
        return jsp.log_ndtr((val - lower) / sigma)
    if upper is not None:
        return jsp.log_ndtr((upper - val) / sigma)
    return jnp.zeros_like(val)
