import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

# --- Registries ---
_PENALTY_REGISTRY = {}
_ACQUISITION_REGISTRY = {}
_PROBABILITY_ACQ_REGISTRY = {}
_TRUST_REGISTRY = {}


def register_penalty(name: str):
    def decorator(fn):
        _PENALTY_REGISTRY[name.lower()] = fn
        return fn

    return decorator


def register_acquisition(name: str):
    def decorator(fn):
        _ACQUISITION_REGISTRY[name.lower()] = fn
        return fn

    return decorator


def register_trust(name: str):
    def decorator(fn):
        _TRUST_REGISTRY[name.lower()] = fn
        return fn

    return decorator


def register_probability_acq(name: str):
    def decorator(fn):
        _PROBABILITY_ACQ_REGISTRY[name.lower()] = fn
        return fn

    return decorator


# ==========================================
# Module-Level Import Routing (PEP 562)
# ==========================================
def __getattr__(name: str):
    name_lower = name.lower()
    if name_lower in _PENALTY_REGISTRY:
        return _PENALTY_REGISTRY[name_lower]
    if name_lower in _ACQUISITION_REGISTRY:
        return _ACQUISITION_REGISTRY[name_lower]
    if name_lower in _TRUST_REGISTRY:
        return _TRUST_REGISTRY[name_lower]
    if name_lower in _PROBABILITY_ACQ_REGISTRY:
        return _PROBABILITY_ACQ_REGISTRY[name_lower]
    raise AttributeError(f"module '{__name__}' has no registered function '{name}'")


def __dir__():
    return (
        list(_PENALTY_REGISTRY.keys())
        + list(_ACQUISITION_REGISTRY.keys())
        + list(_TRUST_REGISTRY.keys())
        + list(_PROBABILITY_ACQ_REGISTRY.keys())
    )


# ==========================================
# 1. Penalty Functions
# ==========================================


@register_penalty("quadratic_penalty")
def quadratic_penalty(x: jax.Array, bounds: tuple[jax.Array, jax.Array], **kwargs) -> jax.Array:
    r"""Sum squared violations of lower and upper bounds.

    Zero for values within inclusive bounds; otherwise in squared input units.

    ### Mathematical Formulation
    $$P(x) = \sum_i [\max(0,l_i-x_i)^2 + \max(0,x_i-u_i)^2].$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.opt._funcs import quadratic_penalty

    value = quadratic_penalty(
        jnp.array([0.5]), (jnp.zeros(1), jnp.ones(1))
    )
    ```

    Args:
        x (jax.Array): Values as a 1D or ND array; all broadcast entries are reduced.
        bounds (tuple[jax.Array, jax.Array]): Lower and upper bounds in the same
            units as `x`, with shapes broadcast-compatible with it. Bound ordering
            is not validated.
        **kwargs (Any): Ignored.

    Returns:
        jax.Array: Scalar penalty reduced over all broadcast dimensions.

    Raises:
        TypeError: If the values and bounds cannot be broadcast together.
        ValueError: If incompatible shapes have different numbers of dimensions.
    """
    viol_lower = jnp.maximum(0.0, bounds[0] - x)
    viol_upper = jnp.maximum(0.0, x - bounds[1])
    return jnp.sum(viol_lower**2 + viol_upper**2)


@register_penalty("linear_penalty")
def linear_penalty(x: jax.Array, bounds: tuple[jax.Array, jax.Array], **kwargs) -> jax.Array:
    r"""Sum absolute violations of lower and upper bounds.

    Zero for values within inclusive bounds; otherwise in input units.

    ### Mathematical Formulation
    $$P(x) = \sum_i [\max(0,l_i-x_i) + \max(0,x_i-u_i)].$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.opt._funcs import linear_penalty

    value = linear_penalty(
        jnp.array([0.5]), (jnp.zeros(1), jnp.ones(1))
    )
    ```

    Args:
        x (jax.Array): Values as a 1D or ND array; all broadcast entries are reduced.
        bounds (tuple[jax.Array, jax.Array]): Lower and upper bounds in the same
            units as `x`, with shapes broadcast-compatible with it. Bound ordering
            is not validated.
        **kwargs (Any): Ignored.

    Returns:
        jax.Array: Scalar penalty reduced over all broadcast dimensions.

    Raises:
        TypeError: If the values and bounds cannot be broadcast together.
        ValueError: If incompatible shapes have different numbers of dimensions.
    """
    viol_lower = jnp.maximum(0.0, bounds[0] - x)
    viol_upper = jnp.maximum(0.0, x - bounds[1])
    return jnp.sum(viol_lower + viol_upper)


@register_penalty("log_barrier")
def log_barrier(x: jax.Array, bounds: tuple[jax.Array, jax.Array], **kwargs) -> jax.Array:
    r"""Sum negative logarithms of clipped distances to the bounds.

    Distances at or beyond either bound are clipped to `1e-8` instead of rejecting
    points outside the interval. The total can be negative when distances exceed
    one in the supplied units.

    ### Mathematical Formulation
    $$P(x) = -\sum_i\log\max(x_i-l_i,10^{-8})
    -\sum_i\log\max(u_i-x_i,10^{-8}).$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.opt._funcs import log_barrier

    value = log_barrier(
        jnp.array([0.5]), (jnp.zeros(1), jnp.ones(1))
    )
    ```

    Args:
        x (jax.Array): Values as a 1D or ND array; all broadcast entries are reduced.
        bounds (tuple[jax.Array, jax.Array]): Lower and upper bounds in the same
            units as `x`, with shapes broadcast-compatible with it. Bound ordering
            is not validated.
        **kwargs (Any): Ignored.

    Returns:
        jax.Array: Scalar penalty reduced over all broadcast dimensions.

    Raises:
        TypeError: If the values and bounds cannot be broadcast together.
        ValueError: If incompatible shapes have different numbers of dimensions.
    """
    lo_term = jnp.where(jnp.isfinite(bounds[0]), -jnp.log(jnp.maximum(x - bounds[0], 1e-8)), 0.0)
    hi_term = jnp.where(jnp.isfinite(bounds[1]), -jnp.log(jnp.maximum(bounds[1] - x, 1e-8)), 0.0)
    return jnp.sum(lo_term + hi_term)


@register_penalty("inverse_barrier")
def inverse_barrier(x: jax.Array, bounds: tuple[jax.Array, jax.Array], **kwargs) -> jax.Array:
    r"""Sum reciprocals of clipped distances to the bounds.

    Distances at or beyond either bound are clipped to `1e-8`; their reciprocal
    contributions saturate at `1e8` in inverse input units.

    ### Mathematical Formulation
    $$P(x) = \sum_i [1/\max(x_i-l_i,10^{-8})
    +1/\max(u_i-x_i,10^{-8})].$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.opt._funcs import inverse_barrier

    value = inverse_barrier(
        jnp.array([0.5]), (jnp.zeros(1), jnp.ones(1))
    )
    ```

    Args:
        x (jax.Array): Values as a 1D or ND array; all broadcast entries are reduced.
        bounds (tuple[jax.Array, jax.Array]): Lower and upper bounds in the same
            units as `x`, with shapes broadcast-compatible with it. Bound ordering
            is not validated.
        **kwargs (Any): Ignored.

    Returns:
        jax.Array: Scalar penalty reduced over all broadcast dimensions.

    Raises:
        TypeError: If the values and bounds cannot be broadcast together.
        ValueError: If incompatible shapes have different numbers of dimensions.
    """
    d_lower = jnp.maximum(x - bounds[0], 1e-8)
    d_upper = jnp.maximum(bounds[1] - x, 1e-8)
    return jnp.sum(1.0 / d_lower + 1.0 / d_upper)


@register_penalty("exponential_penalty")
def exponential_penalty(x: jax.Array, bounds: tuple[jax.Array, jax.Array], k: float = 10.0, **kwargs) -> jax.Array:
    r"""Sum exponentially scaled violations of lower and upper bounds.

    For positive `k`, values within inclusive bounds contribute zero and violations
    grow exponentially; sufficiently large exponents can overflow to infinity.

    ### Mathematical Formulation
    $$P(x) = \sum_i [e^{k\max(0,l_i-x_i)}-1
    +e^{k\max(0,x_i-u_i)}-1].$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.opt._funcs import exponential_penalty

    value = exponential_penalty(
        jnp.array([0.5]), (jnp.zeros(1), jnp.ones(1))
    )
    ```

    Args:
        x (jax.Array): Values as a 1D or ND array; all broadcast entries are reduced.
        bounds (tuple[jax.Array, jax.Array]): Lower and upper bounds in the same
            units as `x`, with shapes broadcast-compatible with it. Bound ordering
            is not validated.
        k (float): Exponential scale in inverse input units; defaults to `10.0`.
        **kwargs (Any): Ignored.

    Returns:
        jax.Array: Scalar penalty reduced over all broadcast dimensions.

    Raises:
        TypeError: If the values and bounds cannot be broadcast together.
        ValueError: If incompatible shapes have different numbers of dimensions.
    """
    viol_lower = jnp.maximum(0.0, bounds[0] - x)
    viol_upper = jnp.maximum(0.0, x - bounds[1])
    return jnp.sum((jnp.exp(k * viol_lower) - 1.0) + (jnp.exp(k * viol_upper) - 1.0))


@register_penalty("infinite_penalty")
def infinite_penalty(x: jax.Array, bounds: tuple[jax.Array, jax.Array], **kwargs) -> jax.Array:
    r"""Return zero only when every value satisfies its inclusive bounds.

    An empty input with compatible bounds yields zero. A NaN in a compared value
    or bound makes the all-in-bounds condition false.

    ### Mathematical Formulation
    $$P(x) = 0\ \text{if all }l_i\le x_i\le u_i;\quad P(x)=+\infty\ \text{otherwise}.$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    from flowtangent.opt._funcs import infinite_penalty

    value = infinite_penalty(
        jnp.array([0.5]), (jnp.zeros(1), jnp.ones(1))
    )
    ```

    Args:
        x (jax.Array): Values as a 1D or ND array; all broadcast entries are reduced.
        bounds (tuple[jax.Array, jax.Array]): Lower and upper bounds in the same
            units as `x`, with shapes broadcast-compatible with it. Bound ordering
            is not validated.
        **kwargs (Any): Ignored.

    Returns:
        jax.Array: Scalar penalty reduced over all broadcast dimensions.

    Raises:
        TypeError: If the values and bounds cannot be broadcast together.
        ValueError: If incompatible shapes have different numbers of dimensions.
    """
    in_bounds = jnp.all((x >= bounds[0]) & (x <= bounds[1]))
    return jnp.where(in_bounds, 0.0, jnp.inf)


# ==========================================
# 2. Acquisition Functions
# ==========================================


@register_acquisition("ucb")
def upper_confidence_bound(
    mu: jax.Array, sigma: jax.Array, best_val: float, maximize: bool = True, kappa: float = 2.0, **kwargs
) -> jax.Array:
    sign = 1.0 if maximize else -1.0
    return mu * sign + kappa * sigma


@register_acquisition("ei")
def expected_improvement(
    mu: jax.Array, sigma: jax.Array, best_val: float, maximize: bool = True, xi: float = 0.01, **kwargs
) -> jax.Array:
    sign = 1.0 if maximize else -1.0
    improvement = (mu - best_val) * sign - xi
    sigma_safe = jnp.maximum(sigma, 1e-9)
    Z = improvement / sigma_safe
    ei = improvement * norm.cdf(Z) + sigma_safe * norm.pdf(Z)
    return jnp.where(sigma > 1e-9, ei, 0.0)


@register_acquisition("pi")
def probability_of_improvement(
    mu: jax.Array, sigma: jax.Array, best_val: float, maximize: bool = True, xi: float = 0.01, **kwargs
) -> jax.Array:
    sign = 1.0 if maximize else -1.0
    improvement = (mu - best_val) * sign - xi
    sigma_safe = jnp.maximum(sigma, 1e-9)
    Z = improvement / sigma_safe
    return jnp.where(sigma > 1e-9, norm.cdf(Z), 0.0)


@register_acquisition("greedy")
def greedy_exploitation(mu: jax.Array, sigma: jax.Array, best_val: float, maximize: bool = True, **kwargs) -> jax.Array:
    sign = 1.0 if maximize else -1.0
    return mu * sign


# ==========================================
# 3. Trust Functions
# ==========================================


@register_trust("exponential_trust")
def exponential_trust(variances: jax.Array, k: float = 1.0, **kwargs) -> jax.Array:
    return jnp.exp(-k * jnp.mean(variances))


@register_trust("inverse_trust")
def inverse_trust(variances: jax.Array, k: float = 1.0, **kwargs) -> jax.Array:
    return 1.0 / (1.0 + k * jnp.mean(variances))


@register_trust("threshold_trust")
def threshold_trust(variances: jax.Array, max_variance: float = 0.1, **kwargs) -> jax.Array:
    return jnp.where(jnp.mean(variances) < max_variance, 1.0, 0.0)


@register_trust("entropy_trust")
def entropy_trust(variances: jax.Array, max_variance: float = 1.0, **kwargs) -> jax.Array:
    mean_var = jnp.maximum(jnp.mean(variances), 1e-12)
    entropy = 0.5 * jnp.log(2 * jnp.pi * jnp.e * mean_var)
    max_entropy = 0.5 * jnp.log(2 * jnp.pi * jnp.e * max_variance)
    return jnp.clip(1.0 - (entropy / max_entropy), 0.0, 1.0)


@register_trust("wall_trust")
def wall_trust(
    variances: jax.Array,
    max_variance: float = 0.01,
    margin: float = 0.25,
    k: float = 5.0,
    **kwargs,
) -> jax.Array:
    """
    Asymptote-proof epistemic trust barrier in [0.0, 1.0] operating directly on raw `variances`:
      - Equals 1.0 throughout the dead-zone `sigma <= sigma_max` (`v <= max_variance`).
      - Smoothly decays to strict 0.0 (`log_trust -> -inf`) at `sigma = (1 + margin) * sigma_max`,
        creating an infinite restoring barrier BEFORE stationary GP variance plateaus at its prior sill.
    """
    sigma = jnp.sqrt(jnp.maximum(variances, 1e-12))
    sigma_max = jnp.sqrt(jnp.maximum(max_variance, 1e-12))

    # Dimensionless excess above dead-zone: 0 inside hull, reaches 1.0 at the outer wall
    wall_width = jnp.maximum(margin * sigma_max, 1e-12)
    u = jnp.maximum(0.0, sigma - sigma_max) / wall_width

    # Mean or worst-case across channels if vector `variances` is passed via ActiveSpace.domain_trust
    u_eff = jnp.max(u)
    denom = jnp.maximum(1.0 - u_eff**2, 1e-12)
    log_t = -k * (u_eff**2) / denom

    return jnp.where(u_eff >= 1.0, 0.0, jnp.exp(jnp.clip(log_t, -80.0, 0.0)))


@register_trust("hinge_trust")
def hinge_trust(
    variances: jax.Array,
    max_variance: float = 0.01,
    margin: float = 0.20,
    power: float = 4.0,
    **kwargs,
) -> jax.Array:
    """
    Dead-zone smooth epistemic barrier in (0.0, 1.0]:
      - Equals exact 1.0 (`log_trust == 0.0`) inside `sigma <= sqrt(max_variance)`.
      - Decays as exp(-(excess / (margin * sigma_max))^power) outside:
        power=4 gives steep quartic pushback for BFGS while staying C^2 finite everywhere for NUTS!
    """
    sigma = jnp.sqrt(jnp.maximum(variances, 1e-12))
    sigma_max = jnp.sqrt(jnp.maximum(max_variance, 1e-12))
    band = jnp.maximum(margin * sigma_max, 1e-12)

    u = jnp.max(jnp.maximum(0.0, sigma - sigma_max) / band)
    return jnp.exp(-(u**power))


# ==========================================
# 4. Probability Acquisition Functions (for Boundaries)
# ==========================================


@register_probability_acq("binary_entropy")
def binary_entropy(p: jax.Array, **kwargs) -> jax.Array:
    """
    Seeks maximum confusion. Peaks at p = 0.5, drops to 0 at p = 0.0 or 1.0.
    """
    # Safe clipping prevents NaNs from log(0)
    p_safe = jnp.clip(p, 1e-12, 1.0 - 1e-12)
    return -p_safe * jnp.log(p_safe) - (1.0 - p_safe) * jnp.log(1.0 - p_safe)


@register_probability_acq("margin_seeking")
def margin_seeking(p: jax.Array, target_p: float = 0.95, **kwargs) -> jax.Array:
    """
    Seeks a specific probability threshold (e.g., finding the exact 95% confidence boundary).
    """
    # Negative squared error (maximizing this drives p towards target_p)
    return -((p - target_p) ** 2)
