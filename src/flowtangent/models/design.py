import warnings
from typing import Any, Literal, Optional

import blackjax
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from beartype.typing import Callable, Sequence
from jax.flatten_util import ravel_pytree

from .. import utils as ftu
from ..opt import _funcs as opt_funcs
from ..utils import Module, TreePath, TreePathLike, method_field, static_field
from ..utils.data import DataLoader, Dataset, LatentDataLoader, RandomSampler, StreamingDataset, random_split
from ..utils.math import gaussian_interval_logprob
from .manifolds import Manifold
from .surrogates import Surrogate, SurrogateEvaluation


class Parameter(Module):
    r"""Declarative PyTree binding between a dataset column, model tree leaf, and UQ trust policy.

    Subclasses ``Module`` to connect named variables in a :class:`Dataset` or
    ``DesignSpace`` to target leaves inside an Equinox model PyTree (via :class:`TreePath`
    or custom extract/update closures), while optionally configuring predictive-uncertainty
    trust attenuation for active-subspace or surrogate-assisted optimization.

    ### Process Architecture
    1. **Path & accessor resolution:** Cast ``path`` to a :class:`TreePath` during ``__post_init__``, infer ``name`` when unset, and synthesize default ``extract_func`` and ``update_func`` closures if not explicitly supplied.
    2. **Role classification:** Tag variables as inputs, surrogate outputs (``is_output=True``), or derived feature transforms (``is_transform=True`` reading ``transform_sources``).
    3. **UQ trust evaluation:** Map predictive posterior variances $\sigma^2$ to bounded trust weights in $[0, 1]$ (or exact log-trust values in $(-\infty, 0]$ without ``float32`` exponential underflow) when ``max_std`` is configured.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    alpha_in = ft.Parameter(name="alpha")
    cl_out = ft.Parameter(
        name="CL",
        is_output=True,
        max_std=0.05,
        trust_fn="exponential_trust",
    )
    log_t = cl_out.evaluate_log_trust(jnp.array([1e-4]))
    ```

    Attributes:
        name (str | None): Variable identifier matching a column in the backing :class:`Dataset`.
            Defaults to ``"Parameter"`` (inferred from ``path.name`` when available).
        path (Optional[TreePathLike]): Target :class:`TreePath` (or castable path specification)
            locating the parameter inside a PyTree. Defaults to ``None``.
        extract_func (Optional[Callable[[Any], Any]]): Static callable extracting the parameter value
            from a PyTree; auto-populated from ``path`` when ``None``. Defaults to ``None``.
        update_func (Optional[Callable[[Any, Any], Any]]): Static callable returning an updated PyTree
            with a new parameter value applied; auto-populated from ``path`` when ``None``.
            Defaults to ``None``.
        is_output (bool): Marks the parameter as a predicted target/response channel rather than
            an input feature when ``True``. Defaults to ``False``.
        is_transform (bool): Marks the parameter as a derived transformation computed from
            ``transform_sources`` when ``True``. Defaults to ``False``.
        max_std (Optional[float]): Maximum admissible predictive standard deviation $\sigma_{\max}$
            controlling trust attenuation; disables attenuation when ``None``. Defaults to ``None``.
        trust_fn (str | Callable): Name of a trust kernel in ``opt_funcs`` (e.g., ``"hinge_trust"``,
            ``"exponential_trust"``, ``"inverse_trust"``, ``"wall_trust"``) or a custom callable.
            Defaults to ``"hinge_trust"``.
        trust_kwargs (dict[str, Any]): Additional keyword overrides forwarded to ``trust_fn``.
            Defaults to ``{}``.
        prior_scale (float): Characteristic physical or prior scale factor for normalization and
            regularization. Defaults to ``1.0``.
        transform_sources (tuple[str, ...]): Upstream dataset column names required when
            ``is_transform=True``. Defaults to ``()``.
    """

    name: str | None = static_field("Parameter")
    path: Optional[TreePathLike] = None

    extract_func: Optional[Callable] = method_field(None)
    update_func: Optional[Callable] = method_field(None)

    is_output: bool = static_field(False)
    is_transform: bool = static_field(False)

    max_std: Optional[float] = static_field(None)
    trust_fn: str | Callable = static_field("hinge_trust")
    trust_kwargs: dict[str, Any] = static_field(dict)
    prior_scale: float = static_field(1.0)

    transform_sources: tuple[str, ...] = static_field(())

    def __post_init__(self):
        """Normalize ``path`` into a :class:`TreePath`, synthesize accessors, and warn on misconfiguration."""
        has_path = self.path is not None
        has_extract = self.extract_func is not None
        has_update = self.update_func is not None

        if has_path:
            tree_path = TreePath.cast(self.path)
            object.__setattr__(self, "path", tree_path)

            if self.name == "Parameter" and tree_path.name is not None:
                object.__setattr__(self, "name", tree_path.name)

            if has_extract and has_update:
                warnings.warn(
                    f"Parameter {self.name} has a path specified along with extract and update functions. "
                    "This is not the intended usage and may lead to unexpected behavior."
                )

            if not self.extract_func:
                object.__setattr__(self, "extract_func", lambda tree: ftu.get_target(tree, tree_path))
            if not self.update_func:
                object.__setattr__(
                    self, "update_func", lambda tree, value: ftu.update(tree, ftu.update(tree_path, "value", value))
                )
        else:
            object.__setattr__(self, "path", TreePath(path="", name=self.name))

        if self.name == "Parameter":
            warnings.warn("Parameters must be given a name matching a value in the design space dataset.")

    @property
    def value(self):
        """Return the current value stored on ``self.path``, or an empty 1D JAX array.

        Returns:
            Any: Leaf payload from ``TreePath.cast(self.path).value``, or ``jnp.empty(0)``
                if ``self.path`` is ``None``.
        """
        if self.path is not None:
            return TreePath.cast(self.path).value
        else:
            return jnp.empty(0)

    def _effective_trust_kwargs(self) -> dict[str, Any]:
        r"""Build resolved keyword parameters for ``trust_fn`` from ``max_std`` and ``trust_kwargs``.

        Converts ``max_std`` into variance scale $v_{\\max} = \\sigma_{\\max}^2$, sets default
        ``max_variance``, ``threshold``, and decay rate ``k = 1 / v_max`` (for exponential/inverse
        kernels), and applies user overrides from ``self.trust_kwargs``.

        Returns:
            dict[str, Any]: Merged keyword dictionary ready for ``trust_fn``.

        Raises:
            AssertionError: If called when ``self.max_std`` is ``None``.
        """
        assert self.max_std is not None
        v_max = float(self.max_std) ** 2
        defaults = {
            "max_variance": v_max,
            "threshold": v_max,
        }
        if self.trust_fn in ("exponential_trust", "inverse_trust") and "k" not in self.trust_kwargs:
            defaults["k"] = 1.0 / max(v_max, 1e-12)
        defaults.update(self.trust_kwargs)
        return defaults

    def evaluate_trust(self, variance: jax.Array) -> jax.Array:
        """Evaluate the multiplicative predictive-uncertainty trust weight in $[0, 1]$.

        Returns unit trust (``1.0``) when ``max_std`` is ``None``; otherwise dispatches
        ``variance`` to ``self.trust_fn`` with :meth:`_effective_trust_kwargs`.

        ### Usage Example
        ```python
        import jax.numpy as jnp
        import flowtangent as ft

        p = ft.Parameter(name="CD", is_output=True, max_std=0.01)
        w = p.evaluate_trust(jnp.array([2.5e-5]))
        ```

        Args:
            variance (jax.Array): Predictive posterior variance array (0D scalar or 1D/ND tensor).

        Returns:
            jax.Array: Trust weight scalar or array matching the floating dtype of ``variance``.

        Raises:
            AttributeError: If ``trust_fn`` is a string not found in ``opt_funcs``.
        """
        dtype = jnp.asarray(variance).dtype
        if self.max_std is None:
            return jnp.array(1.0, dtype=dtype)
        fn = getattr(opt_funcs, self.trust_fn) if isinstance(self.trust_fn, str) else self.trust_fn
        return fn(variance, **self._effective_trust_kwargs())

    def evaluate_log_trust(self, variance: jax.Array) -> jax.Array:
        r"""Evaluate log-trust in $(-\infty, 0]$ directly without ``float32`` ``exp -> log`` underflow.

        Computes closed-form analytical log-attenuation for ``"wall_trust"`` barrier kernels
        and ``"exponential_trust"`` kernels so gradient-based optimizers retain non-zero
        sensitivities far into high-variance regions, falling back to a safeguarded
        $\log(\max(T, 10^{-30}))$ evaluation for arbitrary trust callables.

        ### Usage Example
        ```python
        import jax.numpy as jnp
        import flowtangent as ft

        p = ft.Parameter(
            name="CM",
            is_output=True,
            max_std=0.02,
            trust_fn="wall_trust",
        )
        log_w = p.evaluate_log_trust(jnp.array([1e-4]))
        ```

        Args:
            variance (jax.Array): Predictive posterior variance array (0D scalar or 1D/ND tensor).

        Returns:
            jax.Array: Scalar log-trust penalty in $(-\infty, 0.0]$ matching ``variance.dtype``.
        """
        dtype = jnp.asarray(variance).dtype
        if self.max_std is None:
            return jnp.array(0.0, dtype=dtype)

        kw = self._effective_trust_kwargs()
        if self.trust_fn == "wall_trust":
            sigma = jnp.sqrt(jnp.maximum(variance, 1e-12))
            sigma_max = float(self.max_std)
            margin = float(kw.get("margin", 0.25))
            k = float(kw.get("k", 5.0))
            u = jnp.max(jnp.maximum(0.0, sigma - sigma_max) / max(margin * sigma_max, 1e-12))
            return jnp.where(u >= 1.0, -jnp.inf, -k * (u**2) / jnp.maximum(1.0 - u**2, 1e-12))

        if self.trust_fn == "exponential_trust":
            return -float(kw["k"]) * jnp.mean(variance)

        t_val = self.evaluate_trust(variance)
        return jnp.where(t_val > 0.0, jnp.log(jnp.maximum(t_val, 1e-30)), -jnp.inf)


class RequirementEvaluation(Module):
    r"""Structured Equinox PyTree payload returned by :meth:`Requirement.evaluate`.

    Bundles deterministic constraint margins and penalty costs alongside optional
    probabilistic feasibility probabilities, log-likelihoods, and solver log-potentials
    for deterministic and UQ-aware design optimization.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    req = ft.Requirement(name="CL", lower_bound=0.5)
    ev = req.evaluate({"CL": jnp.array(0.62)})
    assert bool(ev.met)
    ```

    Attributes:
        met (jax.Array): Scalar boolean array indicating whether the risk-shifted
            worst-case residual satisfies ``residual >= 0.0``.
        residual (jax.Array): Scalar signed safety margin (positive inside feasible bounds,
            negative when violated).
        penalty (jax.Array): Non-negative weighted deterministic penalty cost in $[0, +\infty)$.
        log_potential (jax.Array): Unified solver log-potential in $(-\infty, 0]$, equal to
            ``-penalty`` for deterministic quantities or weighted log-feasibility under UQ.
        probability (Optional[jax.Array]): Estimated feasibility probability in $[0, 1]$ when
            predictive variances are supplied, otherwise ``None``. Defaults to ``None``.
        log_likelihood (Optional[jax.Array]): Summed log-feasibility (or Gaussian equality
            observation log-likelihood) under predictive uncertainty, otherwise ``None``.
            Defaults to ``None``.
        derivatives (Optional[jax.Array]): Optional gradient or Jacobian of the deterministic
            residual/penalty when populated by downstream solvers. Defaults to ``None``.
        derivatives_ll (Optional[jax.Array]): Optional gradient or Jacobian of ``log_likelihood``
            when populated by downstream solvers. Defaults to ``None``.
    """

    met: jax.Array
    residual: jax.Array  # Positive = margin of safety, Negative = violation
    penalty: jax.Array  # Non-negative cost in [0, +inf) from penalty function
    log_potential: jax.Array  # Solver potential function in (-inf, 0] (-penalty or weight * log_ll)

    probability: Optional[jax.Array] = None
    log_likelihood: Optional[jax.Array] = None

    derivatives: Optional[jax.Array] = None
    derivatives_ll: Optional[jax.Array] = None


class Requirement(Parameter):
    r"""Declarative equality or inequality design constraint with delta-method UQ propagation.

    Subclasses :class:`Parameter` to evaluate physical, geometric, or operating-state
    bounds against deterministic or probabilistic surrogate evaluations. Setting
    ``penalty_fn="infinite_penalty"`` marks the constraint as strictly hard, enabling
    downstream ``LatentBijector`` box-bound or coordinate-elimination compilation when
    applied to separable 1-to-1 inputs.

    ### Mathematical Formulation
    Given effective tolerance-expanded bounds $[l_{\mathrm{eff}}, u_{\mathrm{eff}}]$,
    first-order variance propagation over uncertain inputs $\mathbf{u}$ yields:

    $$\sigma_g^2 = \sum_{k} \left(\frac{\partial g}{\partial u_k}\right)^2 \sigma_{u_k}^2, \quad \Delta_{\mathrm{risk}} = \kappa_{\mathrm{risk}}\,\sigma_g$$

    The deterministic worst-case margin and penalty are:

    $$r = \min_{j}\!\left(\min\!\left((g_j - \Delta_{\mathrm{risk},j}) - l_{\mathrm{eff}}, \; u_{\mathrm{eff}} - (g_j + \Delta_{\mathrm{risk},j})\right)\right), \quad P = w\,\phi\!\left(g; [l_{\mathrm{eff}} + \Delta_{\mathrm{risk}}, u_{\mathrm{eff}} - \Delta_{\mathrm{risk}}]\right)$$

    When predictive uncertainty is active ($\sigma_g^2 > 0$), feasibility log-likelihood
    integrates the Gaussian predictive density over $[l_{\mathrm{eff}}, u_{\mathrm{eff}}]$
    (or evaluates a smooth Gaussian observation kernel around ``eq_bound`` for soft equalities).

    ### Process Architecture
    1. **Bound validation & extractor setup:** Reject conflicting ``eq_bound`` vs. interval bounds in ``__post_init__`` and detect whether a custom ``extract_func`` is supplied.
    2. **Target extraction & delta-method UQ:** Evaluate the target quantity from ``vals_dict`` and propagate variances strictly across uncertain keys in ``vars_dict`` via ``jax.grad`` (scalar) or ``jax.jacrev`` (vector/ND).
    3. **Deterministic margin & penalty:** Apply optional ``risk_factor`` standard-deviation shifts and evaluate the registered ``opt_funcs`` penalty kernel.
    4. **Probabilistic log-potential:** Compute tail-safe Gaussian interval log-probabilities (or custom ``error_cdf`` differences) and fall back cleanly to deterministic ``-penalty`` whenever propagated variance vanishes.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    req = ft.Requirement(
        name="CD",
        upper_bound=0.015,
        penalty_fn="quadratic_penalty",
        penalty_weight=10.0,
    )
    res = req.evaluate(
        vals_dict={"CD": jnp.array(0.012)},
        vars_dict={"CD": jnp.array(1e-6)},
    )
    assert bool(res.met)
    ```

    Attributes:
        name (str | None): Target variable identifier in ``vals_dict`` (or label for custom
            ``extract_func`` constraints). Defaults to ``"Parameter"``.
        eq_bound (Optional[float | jax.Array]): Target equality value; mutually exclusive with
            ``lower_bound`` and ``upper_bound``. Defaults to ``None``.
        lower_bound (Optional[float | jax.Array]): Minimum admissible value for one- or two-sided
            inequality constraints. Defaults to ``None``.
        upper_bound (Optional[float | jax.Array]): Maximum admissible value for one- or two-sided
            inequality constraints. Defaults to ``None``.
        tolerance (float): Half-width numerical slack expanding effective bounds (and smoothing
            soft equality variance). Defaults to ``1e-5``.
        penalty_fn (str | Callable): Name of a registered penalty kernel in ``opt_funcs`` (e.g.,
            ``"quadratic_penalty"``, ``"infinite_penalty"``) or a custom callable.
            Defaults to ``"quadratic_penalty"``.
        penalty_weight (float): Non-negative multiplier scaling deterministic penalties and
            probabilistic log-potentials. Defaults to ``1.0``.
        penalty_kwargs (dict[str, Any]): Additional keyword parameters forwarded to ``penalty_fn``.
            Defaults to ``{}``.
        risk_factor (float): Conservative safety-margin multiplier $\kappa_{\mathrm{risk}}$
            shifting bounds inward by ``risk_factor * sigma``. Defaults to ``0.0``.
        error_cdf (Optional[Callable]): Optional custom cumulative distribution callable
            ``cdf(x, loc=..., scale=...)`` overriding ``gaussian_interval_logprob``.
            Defaults to ``None``.

    References:
        1. Nocedal, J. & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer.
        2. Oehlert, G. W. (1992). A note on the delta method. *The American Statistician*, 46(1), 27–29.
    """

    name: str | None = static_field("Parameter")
    eq_bound: Optional[float | jax.Array] = None
    lower_bound: Optional[float | jax.Array] = None
    upper_bound: Optional[float | jax.Array] = None
    tolerance: float = 1e-5

    penalty_fn: str | Callable = static_field("quadratic_penalty")
    penalty_weight: float = static_field(1.0)
    penalty_kwargs: dict[str, Any] = static_field(dict)
    risk_factor: float = static_field(0.0)  # Number of std's to shift evaluated value down

    # Optional custom CDF override; defaults to tail-safe `gaussian_interval_logprob` when None
    error_cdf: Optional[Callable] = method_field(None)

    _is_custom_extractor: bool = False

    def __post_init__(self):
        """Validate bound consistency, record custom-extractor status, and initialize :class:`Parameter`."""
        if self.eq_bound is not None and (self.lower_bound is not None or self.upper_bound is not None):
            raise ValueError(
                f"Requirement '{self.name}' cannot specify `eq_bound` alongside `lower_bound`/`upper_bound`."
            )
        if self.lower_bound is not None and self.upper_bound is not None and self.lower_bound > self.upper_bound:
            raise ValueError(
                f"Requirement '{self.name}' has lower_bound ({self.lower_bound}) > upper_bound ({self.upper_bound})."
            )

        has_custom = self.extract_func is not None
        object.__setattr__(self, "_is_custom_extractor", has_custom)

        if self.path is None and not has_custom:
            object.__setattr__(self, "path", TreePath(path="", name=self.name))
            object.__setattr__(self, "update_func", lambda tree, val: tree)

        super().__post_init__()

    @property
    def is_equality(self) -> bool:
        """Return ``True`` when the requirement enforces an equality target (``eq_bound is not None``).

        Returns:
            bool: ``True`` for equality constraints, ``False`` for interval/one-sided bounds.
        """
        return self.eq_bound is not None

    @property
    def is_hard(self) -> bool:
        """Return ``True`` when ``penalty_fn`` is configured as ``infinite_penalty``.

        Returns:
            bool: ``True`` if the constraint enforces a hard barrier/bijector bound.
        """
        return self.penalty_fn == "infinite_penalty" or self.penalty_fn is getattr(opt_funcs, "infinite_penalty", None)

    def _effective_bounds(self, dtype) -> tuple[jax.Array, jax.Array]:
        r"""Construct tolerance-expanded ``(lower, upper)`` bound arrays cast to ``dtype``.

        Args:
            dtype (Any): Target JAX floating-point dtype for the returned bound arrays.

        Returns:
            tuple[jax.Array, jax.Array]: Pair ``(lo_eff, hi_eff)`` with $\\pm\\infty$ fill
                on unconstrained sides.
        """
        if self.eq_bound is not None:
            lo = jnp.array(self.eq_bound - self.tolerance, dtype=dtype)
            hi = jnp.array(self.eq_bound + self.tolerance, dtype=dtype)
        else:
            lo = (
                jnp.array(self.lower_bound - self.tolerance, dtype=dtype)
                if self.lower_bound is not None
                else jnp.array(-jnp.inf, dtype=dtype)
            )
            hi = (
                jnp.array(self.upper_bound + self.tolerance, dtype=dtype)
                if self.upper_bound is not None
                else jnp.array(jnp.inf, dtype=dtype)
            )
        return lo, hi

    def _resolve_penalty_fn(self) -> Callable:
        """Resolve ``self.penalty_fn`` from ``opt_funcs`` when specified by string name.

        Returns:
            Callable: Penalty callable accepting ``(value, (lower, upper), **penalty_kwargs)``.

        Raises:
            AttributeError: If ``penalty_fn`` is a string identifier absent from ``opt_funcs``.
        """
        return getattr(opt_funcs, self.penalty_fn) if isinstance(self.penalty_fn, str) else self.penalty_fn

    def evaluate(
        self,
        vals_dict: dict[str, jax.Array],
        vars_dict: Optional[dict[str, jax.Array]] = None,
    ) -> RequirementEvaluation:
        """Evaluate deterministic margins, penalties, and UQ feasibility potentials on ``vals_dict``.

        Propagates predictive variances from ``vars_dict`` automatically through custom
        ``extract_func`` callables via ``jax.grad`` / ``jax.jacrev``, applies optional
        ``risk_factor`` inward bound shifts, and computes tail-safe log-potentials.

        ### Usage Example
        ```python
        import jax.numpy as jnp
        import flowtangent as ft

        ld_req = ft.Requirement(
            name="L_over_D",
            lower_bound=40.0,
            extract_func=lambda d: d["CL"] / d["CD"],
        )
        out = ld_req.evaluate(
            vals_dict={
                "CL": jnp.array(0.8),
                "CD": jnp.array(0.015),
            },
            vars_dict={
                "CL": jnp.array(1e-4),
                "CD": jnp.array(1e-7),
            },
        )
        ```

        Args:
            vals_dict (dict[str, jax.Array]): Mapping from variable names to deterministic
                values or predictive posterior means (0D scalars or 1D/ND arrays).
            vars_dict (Optional[dict[str, jax.Array]]): Optional mapping from uncertain
                variable names to predictive posterior variances matching ``vals_dict`` shapes.
                Defaults to ``None``.

        Returns:
            RequirementEvaluation: Populated evaluation PyTree containing ``met``, ``residual``,
                ``penalty``, ``log_potential``, and optional UQ probability/log-likelihood fields.

        Raises:
            KeyError: If ``self.name`` is absent from ``vals_dict`` when ``extract_func`` is not custom.
            AttributeError: If ``self.penalty_fn`` cannot be resolved in ``opt_funcs``.
        """
        # 1. Extract target quantity (scalar or 1D/ND array)
        if not self._is_custom_extractor:
            val = jnp.asarray(vals_dict[str(self.name)])
        else:
            val = jnp.asarray(self.extract_func(vals_dict))  # type: ignore
        if val.size == 1:
            val = jnp.reshape(val, ())

        dtype = val.dtype
        lo_eff, hi_eff = self._effective_bounds(dtype)

        # 2. Propagate variance ONLY w.r.t. uncertain keys in `vars_dict`
        has_uq = False
        val_var = jnp.zeros_like(val)
        if vars_dict is not None and len(vars_dict) > 0:
            if not self._is_custom_extractor:
                key = str(self.name)
                if key in vars_dict:
                    val_var = jnp.asarray(vars_dict[key], dtype=dtype)
                    has_uq = True
            else:
                unc_keys = tuple(k for k in vars_dict.keys() if k in vals_dict)
                if unc_keys:
                    unc_sub = {k: vals_dict[k] for k in unc_keys}
                    det_sub = {k: v for k, v in vals_dict.items() if k not in vars_dict}

                    def _unc_only_fn(u_dict: dict[str, jax.Array]) -> jax.Array:
                        return jnp.asarray(self.extract_func({**det_sub, **u_dict}))  # type: ignore

                    if val.ndim == 0:
                        grads = jax.grad(_unc_only_fn)(unc_sub)
                        val_var = sum((grads[k] ** 2) * vars_dict[k] for k in unc_keys).reshape(())
                    else:
                        jacs = jax.jacrev(_unc_only_fn)(unc_sub)
                        val_var = sum((jacs[k] ** 2) * vars_dict[k] for k in unc_keys)
                    has_uq = True

        sigma = jnp.sqrt(jnp.maximum(val_var, 1e-12)) if has_uq else jnp.zeros_like(val)
        risk_shift = self.risk_factor * sigma if (has_uq and self.risk_factor != 0.0) else 0.0

        # 3. Deterministic Margin & `@register_penalty` Evaluation
        raw_res = jnp.minimum((val - risk_shift) - lo_eff, hi_eff - (val + risk_shift))
        residual = jnp.min(raw_res) if raw_res.ndim > 0 else raw_res
        met = residual >= 0.0

        # Pass risk-shifted bounds `(lo_eff + risk_shift, hi_eff - risk_shift)` directly into FT's penalty_fn!
        pen_fn = self._resolve_penalty_fn()
        penalty = self.penalty_weight * pen_fn(val, (lo_eff + risk_shift, hi_eff - risk_shift), **self.penalty_kwargs)
        det_log_potential = -penalty

        # 4. Probabilistic Evaluation (when uncertain outputs participate)
        prob: Optional[jax.Array] = None
        log_ll: Optional[jax.Array] = None

        if has_uq:
            if self.eq_bound is not None and not self.is_hard:
                # Smooth Gaussian observation likelihood around eq_bound
                eff_var = jnp.maximum(val_var + self.tolerance**2, 1e-12)
                log_ll = jnp.sum(-0.5 * ((val - self.eq_bound) ** 2) / eff_var)
                prob = jnp.exp(jnp.clip(log_ll, -80.0, 0.0))
            elif self.error_cdf is None:
                lo_arg = (self.lower_bound - self.tolerance) if self.lower_bound is not None else None
                hi_arg = (self.upper_bound + self.tolerance) if self.upper_bound is not None else None
                if self.eq_bound is not None:  # Hard equality evaluated probabilistically
                    lo_arg, hi_arg = float(lo_eff), float(hi_eff)
                log_ll = jnp.sum(gaussian_interval_logprob(val, sigma, lo_arg, hi_arg))
                prob = jnp.exp(jnp.clip(log_ll, -80.0, 0.0))
            else:
                p_hi = self.error_cdf(hi_eff, loc=val, scale=sigma) if jnp.isfinite(hi_eff) else jnp.ones_like(val)
                p_lo = self.error_cdf(lo_eff, loc=val, scale=sigma) if jnp.isfinite(lo_eff) else jnp.zeros_like(val)
                p_elem = jnp.clip(p_hi - p_lo, 1e-30, 1.0)
                log_ll = jnp.sum(jnp.log(p_elem))
                prob = jnp.exp(jnp.clip(log_ll, -80.0, 0.0))

            # If a custom Requirement only touches deterministic geometry (val_var == 0), use det_log_potential
            is_random = jnp.any(val_var > 1e-11)
            prob_pot = jnp.where(self.is_hard & ~met, -jnp.inf, self.penalty_weight * log_ll)
            log_potential = jnp.where(is_random, prob_pot, det_log_potential)
            log_ll = jnp.where(is_random, log_ll, det_log_potential)
            prob = jnp.where(is_random, prob, jnp.where(met, 1.0, 0.0))
        else:
            log_potential = det_log_potential

        return RequirementEvaluation(
            met=met,
            residual=residual,
            penalty=penalty,
            log_potential=log_potential,
            probability=prob,
            log_likelihood=log_ll,
        )


class LatentBijector(Module):
    r"""Smooth $C^{\infty}$ coordinate diffeomorphism between unconstrained solver space and constrained latent space.

    Eliminates hard-clamped equality coordinates and maps unconstrained solver variables
    $\mathbf{u} \in \mathbb{R}^{D_{\mathrm{free}}}$ onto box-, half-line-, or unbounded
    latent coordinates $\mathbf{x} \in \mathbb{R}^{D}$ using double-``where``-safe sigmoid
    and softplus bijections, while supplying exact log-Jacobian determinants for MCMC
    and variational change-of-variables.

    ### Mathematical Formulation
    For each free coordinate $k \in \mathcal{I}_{\mathrm{free}}$ with lower/upper bounds
    $(l_k, h_k)$, the componentwise forward map $x_k = T_k(u_j)$ is:

    $$T_k(u_j) = \begin{cases} l_k + (h_k - l_k)\,\sigma(u_j), & -\infty < l_k < h_k < +\infty \\ l_k + \operatorname{softplus}(u_j), & -\infty < l_k,\; h_k = +\infty \\ h_k - \operatorname{softplus}(u_j), & l_k = -\infty,\; h_k < +\infty \\ u_j, & l_k = -\infty,\; h_k = +\infty \end{cases}$$

    where $\sigma(u) = (1 + e^{-u})^{-1}$ and $\operatorname{softplus}(u) = \log(1 + e^{u})$.
    Because $T$ is diagonal across free coordinates, the log-Jacobian determinant sums analytically:

    $$\log \left|\det \frac{\partial \mathbf{x}_{\mathrm{free}}}{\partial \mathbf{u}}\right| = \sum_{j=1}^{D_{\mathrm{free}}} \log \left|\frac{\mathrm{d} T_{k_j}(u_j)}{\mathrm{d} u_j}\right|$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    bij = ft.LatentBijector(
        latent_dim=3,
        free_indices=(0, 2),
        fixed_indices=(1,),
        soft_requirement_names=(),
        fixed_values=jnp.array([0.0, 0.25, 0.0]),
        lower=jnp.array([-1.0, -jnp.inf, 0.0]),
        upper=jnp.array([1.0, jnp.inf, jnp.inf]),
    )
    x, log_det = bij.forward_and_log_det(jnp.zeros(2))
    u_rec = bij.inverse(x)
    ```

    Attributes:
        latent_dim (int): Full ambient dimension $D$ of the manifold latent space. Defaults to ``0``.
        free_indices (tuple[int, ...]): Sorted latent axis indices actively varied by the solver.
            Defaults to ``()``.
        fixed_indices (tuple[int, ...]): Sorted latent axis indices clamped by hard equalities or
            ``opt_vars`` subspace restrictions. Defaults to ``()``.
        soft_requirement_names (tuple[str, ...]): Names of remaining non-separable, coupled, or
            output :class:`Requirement` objects evaluated inside the objective/log-potential.
            Defaults to ``()``.
        fixed_values (jax.Array): Template latent vector carrying clamped values at ``fixed_indices``,
            1D array of shape ``(D,)``.
        lower (jax.Array): Componentwise latent lower bounds (``-inf`` where unbounded below),
            1D array of shape ``(D,)``.
        upper (jax.Array): Componentwise latent upper bounds (``+inf`` where unbounded above),
            1D array of shape ``(D,)``.

    References:
        1. Carpenter, B., Gelman, A., Hoffman, M. D., Lee, D., Goodrich, B., Betancourt, M., Brubaker, M., Guo, J., Li, P., & Riddell, A. (2017). Stan: A probabilistic programming language. *Journal of Statistical Software*, 76(1), 1–32.
        2. Papamakarios, G., Nalisnick, E., Rezende, D. J., Mohamed, S., & Lakshminarayanan, B. (2021). Normalizing flows for probabilistic modeling and inference. *Journal of Machine Learning Research*, 22(57), 1–64.
    """

    latent_dim: int = static_field(0)
    free_indices: tuple[int, ...] = static_field(())
    fixed_indices: tuple[int, ...] = static_field(())
    soft_requirement_names: tuple[str, ...] = static_field(())

    fixed_values: jax.Array  # (D,) template carrying clamped values at fixed_indices
    lower: jax.Array  # (D,) -inf where unbounded below
    upper: jax.Array  # (D,) +inf where unbounded above

    @property
    def free_dim(self) -> int:
        r"""Return the number of unconstrained solver degrees of freedom $D_{\\mathrm{free}}$.

        Returns:
            int: Cardinality ``len(self.free_indices)``.
        """
        return len(self.free_indices)

    def forward_and_log_det(self, u: jax.Array) -> tuple[jax.Array, jax.Array]:
        r"""Map unconstrained coordinates $\mathbf{u}$ to latent vector $\mathbf{x}$ and log-Jacobian determinant.

        Uses double-``where`` operand masking so reverse-mode JAX gradients remain ``NaN``-free
        even when ``lower`` or ``upper`` entries carry $\pm\infty$.

        Args:
            u (jax.Array): Unconstrained solver coordinate vector, 1D array of shape ``(free_dim,)``.

        Returns:
            tuple[jax.Array, jax.Array]: Pair ``(x, log_abs_det_jacobian)`` where ``x`` has shape
                ``(latent_dim,)`` and ``log_abs_det_jacobian`` is a 0D scalar JAX array.
        """
        if self.free_dim == 0:
            return self.fixed_values, jnp.array(0.0, dtype=self.fixed_values.dtype)

        idx = jnp.array(self.free_indices, dtype=jnp.int32)
        lo = self.lower[idx]
        hi = self.upper[idx]

        has_both = jnp.isfinite(lo) & jnp.isfinite(hi)
        only_lo = jnp.isfinite(lo) & ~jnp.isfinite(hi)
        only_hi = ~jnp.isfinite(lo) & jnp.isfinite(hi)

        sig = jax.nn.sigmoid(u)
        span = jnp.where(has_both, hi - lo, 1.0)
        lo_safe = jnp.where(jnp.isfinite(lo), lo, 0.0)
        hi_safe = jnp.where(jnp.isfinite(hi), hi, 0.0)

        # Double-where safe smooth bijection on each coordinate type
        z_free = jnp.where(
            has_both,
            lo_safe + span * sig,
            jnp.where(
                only_lo,
                lo_safe + jax.nn.softplus(u),
                jnp.where(only_hi, hi_safe - jax.nn.softplus(u), u),
            ),
        )

        # Exact log |dz_i / du_i| for MCMC change-of-variables
        log_det_vec = jnp.where(
            has_both,
            jnp.log(jnp.maximum(span, 1e-12)) + jax.nn.log_sigmoid(u) + jax.nn.log_sigmoid(-u),
            jnp.where(only_lo | only_hi, jax.nn.log_sigmoid(u), 0.0),
        )

        x = self.fixed_values.at[idx].set(z_free)
        return x, jnp.sum(log_det_vec)

    def forward(self, u: jax.Array) -> jax.Array:
        """Map unconstrained solver coordinates ``u`` into constrained latent coordinates ``x``.

        Args:
            u (jax.Array): Unconstrained solver vector, 1D array of shape ``(free_dim,)``.

        Returns:
            jax.Array: Full latent coordinate vector, 1D array of shape ``(latent_dim,)``.
        """
        x, _ = self.forward_and_log_det(u)
        return x

    def inverse(self, x: jax.Array, eps: float = 1e-6) -> jax.Array:
        r"""Map a feasible latent vector ``x`` back into unconstrained solver coordinates ``u``.

        Applies clipped logit and overflow-safe inverse-softplus transforms so boundary-adjacent
        initial guesses map to finite solver coordinates without ``±inf`` singularities.

        Args:
            x (jax.Array): Feasible latent coordinate vector, 1D array of shape ``(latent_dim,)``.
            eps (float): Interior boundary clamp margin avoiding $\\log(0)$ at hard box limits.
                Defaults to ``1e-6``.

        Returns:
            jax.Array: Unconstrained solver vector, 1D array of shape ``(free_dim,)``.
        """
        if self.free_dim == 0:
            return jnp.empty((0,), dtype=x.dtype)

        idx = jnp.array(self.free_indices, dtype=jnp.int32)
        z = x[idx]
        lo = self.lower[idx]
        hi = self.upper[idx]

        has_both = jnp.isfinite(lo) & jnp.isfinite(hi)
        only_lo = jnp.isfinite(lo) & ~jnp.isfinite(hi)
        only_hi = ~jnp.isfinite(lo) & jnp.isfinite(hi)

        span = jnp.where(has_both, jnp.maximum(hi - lo, 1e-12), 1.0)
        lo_safe = jnp.where(jnp.isfinite(lo), lo, 0.0)
        hi_safe = jnp.where(jnp.isfinite(hi), hi, 0.0)

        # Inverse sigmoid (logit) on (lo, hi); inverse softplus log(expm1(d)) on one-sided bounds
        p = jnp.clip((z - lo_safe) / span, eps, 1.0 - eps)
        u_both = jnp.log(p) - jnp.log1p(-p)

        d_lo = jnp.maximum(z - lo_safe, eps)
        u_lo = jnp.where(d_lo > 20.0, d_lo, jnp.log(jnp.expm1(d_lo)))

        d_hi = jnp.maximum(hi_safe - z, eps)
        u_hi = jnp.where(d_hi > 20.0, d_hi, jnp.log(jnp.expm1(d_hi)))

        return jnp.where(has_both, u_both, jnp.where(only_lo, u_lo, jnp.where(only_hi, u_hi, z)))


class DesignSpace(Module):
    r"""Deterministic MDO orchestrator coupling datasets, manifolds, surrogates, and constraints.

    Provides a unified Equinox PyTree interface for schema validation, PyTree-to-vector
    packing, out-of-core batch streaming, primal-to-latent projection, requirement
    Jacobian evaluation, and unconstrained gradient-based optimization via
    :class:`LatentBijector` and ``optimistix``.

    ### Mathematical Formulation
    Given a manifold encoder/decoder pair $(\mathcal{E}, \mathcal{D})$, a frozen surrogate
    $\hat{\mathbf{f}}(\mathbf{x})$, and a compiled :class:`LatentBijector` $\mathbf{x} = T(\mathbf{u})$
    absorbing separable hard constraints, :meth:`optimize` solves the unconstrained problem:

    $$\min_{\mathbf{u} \in \mathbb{R}^{D_{\mathrm{free}}}} \; \mathcal{J}\!\left(\hat{\mathbf{f}}(T(\mathbf{u})),\, T(\mathbf{u}),\, \mathcal{D}(T(\mathbf{u}))\right) + \tau \sum_{r \in \mathcal{R}_{\mathrm{soft}}} P_r(T(\mathbf{u})) + \frac{\lambda_2}{2}\|T(\mathbf{u})\|_2^2$$

    ### Process Architecture
    1. **Schema & PyTree binding:** Infer missing :class:`Parameter` shapes/dtypes from row ``0`` of ``dataset`` in ``__post_init__``, register absent user-initialized variables in the virtual overlay, and cache a deterministic ``ravel_pytree`` unravel closure.
    2. **Separable axis discovery:** Probe ``jax.jacfwd`` of scalar primal inputs against ``project`` to identify 1-to-1 affine latent axes automatically.
    3. **Bijector compilation & optimization:** Partition hard separable constraints into :class:`LatentBijector` coordinate eliminations/box bounds, freeze surrogate precomputations via ``surrogate.freeze()``, and minimize the penalized objective with ``optimistix``.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import pandas as pd
    import flowtangent as ft
    from flowtangent.utils.data import DataFrameDataset

    # ds = DataFrameDataset(pd.DataFrame({"alpha": [0.0, 2.0, 4.0], "CL": [0.1, 0.3, 0.5]}))
    # space = ft.DesignSpace(
    #     dataset=ds,
    #     parameters=(ft.Parameter(name="alpha"), ft.Parameter(name="CL", is_output=True)),
    #     manifold=manifold_model,
    #     surrogate=surrogate_model,
    # )
    # res = space.optimize(lambda preds, x, d: -d["CL"])
    ```

    Attributes:
        dataset (Dataset): Backing FlowTangent :class:`Dataset` supplying primal inputs and targets.
        strict_dataset (bool): Emit a warning when a user-initialized :class:`Parameter` is absent
            from ``dataset`` and backed by a ``NaN`` virtual column. Defaults to ``True``.
        parameters (tuple[Parameter, ...]): Ordered input and output :class:`Parameter` descriptors.
        requirements (tuple[Requirement, ...]): Engineering equality/inequality constraints enforced
            during feasibility screening and optimization. Defaults to ``()``.
        manifold (Manifold): Invertible or autoencoding manifold mapping flattened primal inputs to
            latent coordinates $\mathbf{x} \in \mathbb{R}^D$.
        surrogate (Surrogate): Deterministic or probabilistic surrogate predicting ``outputs`` from
            latent coordinates.
        solver (Any): Optimistix nonlinear solver class or configured solver instance used in
            :meth:`optimize`. Defaults to ``optx.BFGS``.
        latent_bounds (Optional[float | jax.Array | tuple[jax.Array, jax.Array]]): Optional baseline
            symmetric radius or ``(lower, upper)`` latent box applied to coordinates without explicit
            hard :class:`Requirement` bounds. Defaults to ``None``.

    References:
        1. Nocedal, J. & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer.
        2. Rader, J. et al. (2024). Optimistix: modular nonlinear optimisation in JAX and Equinox. https://github.com/patrick-kidger/optimistix
    """

    dataset: Dataset
    strict_dataset: bool = static_field(True)

    parameters: tuple[Parameter, ...]
    requirements: tuple[Requirement, ...] = ()

    manifold: Manifold
    surrogate: Surrogate

    solver: Any = optx.BFGS
    latent_bounds: Optional[float | jax.Array | tuple[jax.Array, jax.Array]] = None

    _unravel: Callable = method_field(ftu.null_step)

    @property
    def _param_map(self):
        """Build a name-keyed lookup dictionary over ``self.parameters``.

        Returns:
            dict[str, Parameter]: Mapping from ``str(p.name)`` to its :class:`Parameter` instance.
        """
        return {str(p.name): p for p in self.parameters}

    @property
    def inputs(self):
        """Return ordered input parameters (``is_output == False``).

        Returns:
            tuple[Parameter, ...]: Input :class:`Parameter` descriptors in declaration order.
        """
        return tuple(p for p in self.parameters if not p.is_output)

    @property
    def outputs(self):
        """Return ordered target output parameters (``is_output == True``).

        Returns:
            tuple[Parameter, ...]: Output :class:`Parameter` descriptors in declaration order.
        """
        return tuple(p for p in self.parameters if p.is_output)

    @property
    def X(self) -> jax.Array:
        """Extract all physical input columns from ``dataset`` as a packed 2D matrix.

        Preserves the exact declaration ordering of :attr:`inputs` to match ``ravel_pytree``
        packing inside :meth:`project`.

        Returns:
            jax.Array: Packed physical input matrix of shape ``(N, D_in)``.
        """
        # Because self.inputs is sorted, this guarantees the exact same
        # packing order as ravel_pytree
        cols = [jnp.atleast_1d(getattr(self.dataset, str(p.name))) for p in self.inputs]
        return jnp.column_stack(cols)

    @property
    def Y(self) -> jax.Array:
        """Extract all target output columns from ``dataset`` as a packed 2D matrix.

        Returns:
            jax.Array: Packed target output matrix of shape ``(N, D_out)``.
        """
        cols = [jnp.atleast_1d(getattr(self.dataset, str(p.name))) for p in self.outputs]
        return jnp.column_stack(cols)

    def __getattr__(self, name):
        """Allow direct attribute lookup of registered :class:`Parameter` descriptors by name.

        Args:
            name (str): Parameter name or standard attribute identifier.

        Returns:
            Any: Matching :class:`Parameter` instance or standard attribute value.

        Raises:
            AttributeError: If ``name`` is neither a registered parameter nor a module attribute.
        """
        if name in self._param_map:
            return self._param_map[name]
        return object.__getattribute__(self, name)

    def __post_init__(self):
        """Infer parameter shapes/dtypes against ``dataset[0]`` and build the PyTree unraveler.

        Raises:
            ValueError: If ``dataset`` is empty, an uninitialized parameter is missing from
                ``dataset``, or a user-supplied default shape disagrees with ``dataset[0]``.
        """
        if len(self.dataset) == 0:
            raise ValueError("Dataset must have at least one row to infer Parameter shapes.")

        sample_row = self.dataset[0]
        initialized_params = []

        for p in self.parameters:
            in_dataset = str(p.name) in self.dataset.full_vars

            # CASE 1: User did NOT provide a value
            if p.value is None or jnp.size(p.value) == 0:
                try:
                    dataset_val = jnp.atleast_1d(sample_row[str(p.name)])
                except Exception as e:
                    raise ValueError(f"Could not resolve Parameter '{p.name}' from dataset: {e}")
                tp = TreePath.cast(p.path)
                new_p = eqx.tree_at(lambda x: x.path, p, TreePath(tp.path, dataset_val, tp.path_slice, tp.name))
                initialized_params.append(new_p)

            # CASE 2: User DID provide a value
            else:
                user_val = jnp.atleast_1d(p.value)

                if in_dataset:
                    dataset_val = jnp.atleast_1d(sample_row[str(p.name)])
                    if user_val.shape != dataset_val.shape:
                        raise ValueError(
                            f"Shape mismatch for Parameter '{p.name}'. User: {user_val.shape}, Dataset: {dataset_val.shape}."  # noqa: E501
                        )
                    if user_val.dtype != dataset_val.dtype:
                        user_val = user_val.astype(dataset_val.dtype)
                else:
                    # New derived variable! Pass the strict_dataset flag as the quiet toggle
                    nan_overlay = jnp.full((len(self.dataset), *user_val.shape), jnp.nan, dtype=user_val.dtype)
                    object.__setattr__(
                        self,
                        "dataset",
                        self.dataset.add_variable(str(p.name), nan_overlay, quiet=not self.strict_dataset),
                    )

                tp = TreePath.cast(p.path)
                new_p = eqx.tree_at(lambda x: x.path, p, TreePath(tp.path, user_val, tp.path_slice, tp.name))
                initialized_params.append(new_p)

        object.__setattr__(self, "parameters", tuple(initialized_params))
        ordered_defaults = tuple(p.value for p in self.inputs)
        _, unravel_fn = ravel_pytree(ordered_defaults)
        object.__setattr__(self, "_unravel", unravel_fn)

    def get_dataloaders(
        self,
        batch_size: int = 16384,
        shuffle: bool = True,
        test_split: Optional[float] = None,
        split_key: Optional[jax.Array] = None,
        **kwargs,
    ) -> tuple[DataLoader, Optional[DataLoader]]:
        """Construct streaming ``(train_dl, test_dl)`` loaders yielding pre-stacked ``(X, Y)`` batches.

        Wraps ``self.dataset`` (or disjoint :func:`random_split` views when ``test_split`` is
        set) in :class:`StreamingDataset` with ``batch_size=None`` on the outer
        :class:`DataLoader` so chunked disk backends stream pre-collated matrices directly.

        Args:
            batch_size (int): Number of rows sliced per streamed mini-batch. Defaults to ``16384``.
            shuffle (bool): Permute rows or block-shuffle out-of-core slabs when ``True``.
                Defaults to ``True``.
            test_split (Optional[float]): Optional validation/test fraction in ``(0.0, 1.0)``;
                returns ``test_dl = None`` when ``None``. Defaults to ``None``.
            split_key (Optional[jax.Array]): JAX PRNG key required whenever ``test_split`` is
                not ``None``. Defaults to ``None``.
            **kwargs (Any): Additional keyword arguments forwarded to :class:`DataLoader`.

        Returns:
            tuple[DataLoader, Optional[DataLoader]]: Pair ``(train_dl, test_dl)`` where ``test_dl``
                is ``None`` if ``test_split`` is omitted.

        Raises:
            AssertionError: If ``test_split`` is provided without a ``split_key``.
        """
        if test_split is not None:
            assert split_key is not None, "Creating a test dataloader requires a split_key."
            train_data, test_data = random_split(self.dataset, [1.0 - test_split, test_split], split_key)  # type: ignore
        else:
            train_data = self.dataset

            # 1. Extract parameter string names
        read_cols = [str(p.name) for p in self.parameters if not p.is_transform]

        tf_cols = [p for p in self.parameters if p.is_transform]
        if len(tf_cols) > 0:
            for inp in tf_cols:
                read_cols.extend(inp.transform_sources)

        in_names = [str(p.name) for p in self.inputs]
        out_names = [str(p.name) for p in self.outputs]

        # 2. Instantiate the standalone Iterable wrapper
        train_ds = StreamingDataset(
            dataset=train_data,
            in_names=in_names,
            out_names=out_names,
            batch_size=batch_size,
            shuffle=shuffle,
            read_cols=read_cols,
        )

        train_dl = DataLoader(
            dataset=train_ds,
            batch_size=None,  # type: ignore
            collate_fn=lambda x: x,
            **kwargs,
        )

        if test_split is not None:
            test_ds = StreamingDataset(
                dataset=test_data,  # type: ignore
                in_names=in_names,
                out_names=out_names,
                batch_size=batch_size,
                shuffle=shuffle,
                read_cols=read_cols,
            )

            test_dl = DataLoader(
                dataset=test_ds,
                batch_size=None,  # type: ignore
                collate_fn=lambda x: x,
                **kwargs,
            )
        else:
            test_dl = None

        # 3. Pass to the FT DataLoader facade.
        # batch_size=None disables PyTorch's native batching, allowing our
        # iterator to yield the pre-stacked matrices directly.
        return (train_dl, test_dl)

    def project(self, physical_inputs: dict) -> jax.Array:
        """Flatten ordered physical input variables and encode them into manifold coordinates.

        Args:
            physical_inputs (dict[str, Any]): Mapping containing every parameter name in
                :attr:`inputs` with leaf shapes matching ``Parameter.value``.

        Returns:
            jax.Array: Encoded latent coordinate vector returned by ``self.manifold.encode``.

        Raises:
            KeyError: If any parameter in :attr:`inputs` is missing from ``physical_inputs``.
        """
        try:
            # Extract into a Tuple (strictly ordered by self.inputs)
            ordered_vals = tuple(physical_inputs[p.name] for p in self.inputs)
        except KeyError as e:
            raise KeyError(f"Missing required input parameter: {e}")

        # Ravel the tuple into a flat 1D array
        flat_x, _ = ravel_pytree(ordered_vals)

        return self.manifold.encode(flat_x)

    def reconstruct(self, z: jax.Array) -> dict[str, jax.Array]:
        """Decode a latent vector ``z`` back into a named dictionary of physical input arrays.

        Args:
            z (jax.Array): Latent coordinate vector, 1D array of shape ``(latent_dim,)``.

        Returns:
            dict[str, jax.Array]: Mapping from each input parameter name to its unraveled
                physical array leaf.
        """
        # Decode returns the flat 1D array
        flat_x = self.manifold.decode(z)

        # Unravel exactly back into the structured Tuple
        structured_tuple = self._unravel(flat_x)

        # Zip it back together with the parameter names
        return {str(p.name): val for p, val in zip(self.inputs, structured_tuple)}

    def evaluate(self, x: Optional[jax.Array] = None, compute_derivatives: bool = False) -> SurrogateEvaluation:
        """Evaluate the surrogate at latent vector ``x`` (or the projected live ``Parameter`` state).

        Args:
            x (Optional[jax.Array]): 1D or 2D latent coordinate array; when ``None``, projects
                current ``Parameter.value`` defaults via :meth:`project`. Defaults to ``None``.
            compute_derivatives (bool): Request surrogate sensitivities with respect to ``x``
                when ``True``. Defaults to ``False``.

        Returns:
            SurrogateEvaluation: Surrogate prediction payload carrying posterior means (and
                optional variances/derivatives).
        """
        if x is None:
            # Grab current state directly from the Parameter objects
            current_inputs = {p.name: p.value for p in self.inputs}
            x = self.project(current_inputs)

        return self.surrogate.predict(x, compute_derivatives)

    def evaluate_requirements(self, z: jax.Array, compute_derivatives: bool = False) -> dict[str, Any]:
        """Evaluate all registered :class:`Requirement` objects at latent coordinate ``x``.

        Merges decoded physical inputs with predicted surrogate mean outputs and optionally
        populates ``RequirementEvaluation.derivatives`` via ``jax.jacrev`` with respect to ``x``.

        Args:
            z (jax.Array): Latent coordinate vector, 1D array of shape ``(latent_dim,)``.
            compute_derivatives (bool): Populate exact reverse-mode residual Jacobians with
                respect to ``x`` when ``True``. Defaults to ``False``.

        Returns:
            dict[str, RequirementEvaluation]: Mapping from requirement name to its deterministic
                :class:`RequirementEvaluation` payload.
        """

        def _get_residuals(z_in):
            preds = self.evaluate(z_in)

            # Combine physical inputs and predicted outputs into a single dictionary
            full_dict = self.reconstruct(z_in)
            for i, p in enumerate(self.outputs):
                full_dict[p.name] = jnp.squeeze(preds.mean, axis=0)[i]  # type: ignore

            residuals = {}
            for req in self.requirements:
                req_eval = req.evaluate(vals_dict=full_dict)
                residuals[req.name] = req_eval.residual
            return residuals

        # Execute standard evaluation
        preds = self.evaluate(z)
        full_dict = self.reconstruct(z)
        for i, p in enumerate(self.outputs):
            full_dict[p.name] = jnp.squeeze(preds.mean, axis=0)[i]  # type: ignore

        jacobians = jax.jacrev(_get_residuals)(z) if compute_derivatives else {}

        results = {}
        for req in self.requirements:
            req_eval = req.evaluate(vals_dict=full_dict)
            if compute_derivatives:
                req_eval = eqx.tree_at(
                    lambda e: e.derivatives, req_eval, jacobians[req.name], is_leaf=lambda x: x is None
                )
            results[req.name] = req_eval

        return results

    def sample_feasible(
        self,
        num_samples: int = 1000,
        domain: Literal["latent", "primal"] = "latent",
        extra_requirements: Sequence[Requirement] = (),
        *,
        sampler: Optional[Any] = None,
        batch_size: int = 256,
    ) -> jax.Array:
        """Scan ``self.dataset`` in batches to collect points satisfying registered requirements.

        Args:
            num_samples (int): Maximum number of feasible samples to return. Defaults to ``1000``.
            domain (str): Coordinate representation to return: ``"latent"`` or ``"primal"``.
                Defaults to ``"latent"``.
            sampler (Optional[Any]): Optional sampler forwarded to :meth:`get_dataloaders`;
                defaults to ``RandomSampler(self.dataset)`` when ``None``.
            extra_requirements (Optional[list[str]]): Subset of requirement names that must
                be satisfied; checks all ``self.requirements`` when ``None``.
            batch_size (int): Batch size used while streaming candidate samples. Defaults to ``256``.

        Returns:
            jax.Array: Concatenated 2D matrix of feasible points with up to ``num_samples`` rows.

        Raises:
            ValueError: If ``domain`` is not ``"latent"`` or ``"primal"``, or if zero feasible
                points are found across the dataset.
        """
        req_names = tuple(extra_requirements) + tuple([r.name for r in self.requirements])

        if sampler is None:
            # Default to scanning the dataset in random order
            sampler = RandomSampler(self.dataset)

        dataloader = self.get_dataloaders(batch_size=batch_size, sampler=sampler, shuffle=False)[0]

        feasible_points = []
        collected = 0

        # Create a vmap-able function to check feasibility across a batch
        def check_batch_feasible(x_batch_point):
            req_evals = self.evaluate_requirements(x_batch_point)
            return jnp.all(jnp.array([req_evals[name].met for name in req_names]))  # type: ignore

        check_batch_vmap = jax.vmap(check_batch_feasible)

        for x_batch, __ in dataloader:
            eval_batch = jax.vmap(self.manifold.encode)(x_batch)

            # Mask out the points that violate physics/requirements
            mask = check_batch_vmap(eval_batch)
            if domain == "latent":
                valid_points = eval_batch[mask]
            elif domain == "primal":
                valid_points = x_batch[mask]
            else:
                raise ValueError(f"Unrecognized domain: {domain}")

            if len(valid_points) > 0:
                feasible_points.append(valid_points)
                collected += len(valid_points)

            if collected >= num_samples:
                break

        if not feasible_points:
            raise ValueError("No feasible points found in the sampled dataset.")

        return jnp.concatenate(feasible_points, axis=0)[:num_samples]

    def estimate_feasible_bounds(self, padding: float = 0.05, **kwargs) -> tuple[jax.Array, jax.Array]:
        """Estimate axis-aligned ``(lower, upper)`` bounding vectors around sampled feasible points.

        Args:
            padding (float): Additive margin applied outward to minimum and maximum bounds.
                Defaults to ``0.05``.
            **kwargs (Any): Keyword arguments forwarded to :meth:`sample_feasible`.

        Returns:
            tuple[jax.Array, jax.Array]: Pair ``(lower_bound, upper_bound)`` of 1D arrays matching
                the requested domain dimension.
        """
        valid_points = self.sample_feasible(**kwargs)
        lower_bound = jnp.min(valid_points, axis=0) - padding
        upper_bound = jnp.max(valid_points, axis=0) + padding
        return lower_bound, upper_bound

    def _unpack_single_eval(
        self,
        z: jax.Array,
        surrogate_view: Optional[Surrogate] = None,
    ) -> tuple[SurrogateEvaluation, dict[str, jax.Array], Optional[dict[str, jax.Array]]]:
        """Evaluate a 1D latent point ``z`` and assemble merged primal-plus-output mean and variance dicts.

        Args:
            z (jax.Array): Latent coordinate vector, 1D array of shape ``(latent_dim,)``.
            surrogate_view (Optional[Surrogate]): Optional pre-frozen surrogate view overriding
                ``self.surrogate``. Defaults to ``None``.

        Returns:
            tuple[SurrogateEvaluation, dict[str, jax.Array], Optional[dict[str, jax.Array]]]:
                Tuple ``(preds, full_means, full_vars)`` where ``full_vars`` is ``None`` for
                purely deterministic surrogates.
        """
        s_model = self.surrogate if surrogate_view is None else surrogate_view
        preds = s_model.predict(z, compute_derivatives=False)

        mean_1d = jnp.squeeze(preds.mean, axis=0) if preds.mean.ndim == 2 else preds.mean
        full_means = self.reconstruct(z)
        for i, p in enumerate(self.outputs):
            full_means[str(p.name)] = mean_1d if mean_1d.ndim == 0 else mean_1d[i]

        full_vars: Optional[dict[str, jax.Array]] = None
        if preds.is_probabilistic and preds.variance is not None:
            var_1d = jnp.squeeze(preds.variance, axis=0) if preds.variance.ndim == 2 else preds.variance
            ch_prob = preds.channel_is_probabilistic
            full_vars = {}
            for i, p in enumerate(self.outputs):
                if ch_prob[i]:
                    full_vars[str(p.name)] = var_1d if var_1d.ndim == 0 else var_1d[i]

        return preds, full_means, full_vars

    def _optimization_penalty_cost(
        self,
        preds: SurrogateEvaluation,
        full_means: dict[str, jax.Array],
        full_vars: Optional[dict[str, jax.Array]],
        soft_req_names: Sequence[str],
    ) -> jax.Array:
        """Sum deterministic soft-requirement penalties for :meth:`optimize` (overridden in ``ActiveSpace``).

        Args:
            preds (SurrogateEvaluation): Surrogate prediction payload at the candidate point.
            full_means (dict[str, jax.Array]): Merged dictionary of decoded inputs and output means.
            full_vars (Optional[dict[str, jax.Array]]): Optional predictive variance dictionary
                (unused in deterministic :class:`DesignSpace`).
            soft_req_names (Sequence[str]): Names of requirements not absorbed into :class:`LatentBijector`.

        Returns:
            jax.Array: Non-negative scalar deterministic penalty sum.
        """
        wanted = set(soft_req_names)
        cost = jnp.array(0.0, dtype=preds.mean.dtype)
        for req in self.requirements:
            if str(req.name) in wanted:
                ev = req.evaluate(vals_dict=full_means, vars_dict=None)
                cost = cost + ev.penalty
        return cost

    def optimize(
        self,
        objective_fn: Callable[[SurrogateEvaluation, jax.Array, dict[str, jax.Array]], jax.Array],
        opt_vars: Optional[Sequence[str]] = None,
        initial_values: Optional[dict[str, jax.Array] | jax.Array] = None,
        extra_requirements: Sequence[Requirement] = (),
        penalty_temperature: float = 1.0,
        l2_prior_weight: float = 0.0,
        opt_kwargs: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        r"""Minimize ``objective_fn`` in unconstrained coordinates via :class:`LatentBijector` and ``optimistix``.

        Resolves initial latent coordinates from ``initial_values`` (supporting latent arrays,
        partial primal override dictionaries, or live ``Parameter.value`` defaults), clamps
        non-optimized separable axes when ``opt_vars`` is specified, compiles hard constraints
        into a smooth :class:`LatentBijector`, freezes surrogate state via ``surrogate.freeze()``,
        and runs ``optx.minimise``.

        Args:
            objective_fn (Callable[[SurrogateEvaluation, jax.Array, dict[str, jax.Array]], jax.Array]):
                Scalar objective callable accepting ``(preds, x_latent, full_means_dict)``.
            opt_vars (Optional[Sequence[str]]): Optional subset of primal input names or ``"z_k"``
                latent labels to optimize while clamping remaining separable axes at ``x0``.
                Defaults to ``None`` (all free axes active).
            initial_values (Optional[dict[str, jax.Array] | jax.Array]): Starting point supplied
                as a 1D latent ``jax.Array`` of shape ``(D,)``, a partial primal input dictionary,
                or ``None`` (uses ``Parameter.value`` defaults or the latent origin). Defaults to ``None``.
            extra_requirements (Sequence[Requirement]): Additional one-off :class:`Requirement`
                constraints merged with ``self.requirements`` for this solve. Defaults to ``()``.
            penalty_temperature (float): Multiplier $\tau$ scaling soft constraint penalties.
                Defaults to ``1.0``.
            l2_prior_weight (float): Quadratic latent prior regularization weight $\lambda_2$
                penalizing $\frac{1}{2}\lambda_2\|\mathbf{x}\|_2^2$. Defaults to ``0.0``.
            opt_kwargs (Optional[dict[str, Any]]): Solver configuration overrides (such as
                ``rtol``, ``atol``, and ``max_steps``) passed to ``self.solver`` / ``optx.minimise``.
                Defaults to ``None``.

        Returns:
            dict[str, Any]: Result dictionary containing ``"latent"`` (`jax.Array`),
                ``"parameters"`` (`dict[str, jax.Array]`), ``"evaluation"`` (`SurrogateEvaluation`),
                ``"requirements"`` (`dict[str, RequirementEvaluation]`), and ``"solver_result"``
                (`optx.Solution`).

        Raises:
            KeyError: If ``initial_values`` is a dictionary containing an unrecognized input key.
            ValueError: If a primal override size mismatches its parameter leaf, or if zero free
                latent coordinates remain after applying ``opt_vars`` and hard equalities.
            TypeError: If ``initial_values`` is not a ``jax.Array``, ``dict``, or ``None``.
        """
        D = self.manifold.latent_dim

        # 1. Resolve initial latent point x0
        if isinstance(initial_values, jax.Array):
            x0 = jnp.asarray(initial_values).reshape((D,))
        elif initial_values is None:
            raw_inputs = {str(p.name): p.value for p in self.inputs}
            has_empty = any(jnp.asarray(v).size == 0 for v in raw_inputs.values())
            x0 = jnp.zeros((D,)) if has_empty else jnp.reshape(self.project(raw_inputs), (D,))
        elif isinstance(initial_values, dict):
            # Build canonical primal dictionary (with exact expected shapes, e.g. (256,) and (1,))
            # Use live Parameter.value leaves if populated; otherwise decode latent origin zeros(D)
            primal_template = self.reconstruct(jnp.zeros((D,)))
            live_inputs = {str(p.name): p.value for p in self.inputs}
            if not any(jnp.asarray(v).size == 0 for v in live_inputs.values()):
                base_inputs = live_inputs
            else:
                base_inputs = {str(p.name): primal_template[str(p.name)] for p in self.inputs}

            # Apply user dict overrides, coercing scalars/lists to each key's canonical leaf shape & dtype
            init_inputs = dict(base_inputs)
            for k, v in initial_values.items():
                if k not in init_inputs:
                    raise KeyError(
                        f"Unknown input parameter '{k}' in `initial_values`. Valid inputs: {list(init_inputs.keys())}"
                    )
                ref_leaf = jnp.asarray(init_inputs[k])
                v_arr = jnp.asarray(v, dtype=ref_leaf.dtype)
                if v_arr.size != ref_leaf.size:
                    raise ValueError(
                        f"`initial_values['{k}']` has size {v_arr.size} (shape {v_arr.shape}), "
                        f"expected size {ref_leaf.size} (shape {ref_leaf.shape})."
                    )
                init_inputs[k] = jnp.reshape(v_arr, ref_leaf.shape)

            x0 = jnp.reshape(self.project(init_inputs), (D,))
        else:
            raise TypeError(
                f"`initial_values` must be a latent jax.Array, a primal dict, or None; got {type(initial_values)}."
            )

        # 2. If `opt_vars` is passed, clamp any separable axes NOT listed in `opt_vars` at x0
        fixed_latent: dict[int, float] = {}
        if opt_vars is not None:
            opt_set = set(opt_vars)
            axis_map = self._discover_separable_axis_map()
            # Allow passing either primal input names ("alpha"), "z_0", or wildcard "geometry"
            free_axes: set[int] = set()
            for name in opt_set:
                if name in axis_map:
                    free_axes.add(axis_map[name][0])
            # If user passed a coupled primal block name (e.g. "y_upper" / "airfoil"), free non-separable PCA axes
            separable_axes = {v[0] for k, v in axis_map.items() if not k.startswith("z_")}
            non_sep_input_names = {str(p.name) for p in self.inputs if str(p.name) not in axis_map}
            if opt_set & non_sep_input_names:
                free_axes.update(set(range(D)) - separable_axes)
            fixed_latent = {k: float(x0[k]) for k in range(D) if k not in free_axes}

        # 3. Compile subspace bijector & freeze surrogate once before entering solver loop
        bijector = self._compile_bijector(
            extra_requirements=extra_requirements,
            fixed_latent=fixed_latent,
        )
        if bijector.free_dim == 0:
            raise ValueError("All latent coordinates are clamped; zero free variables remain to optimize.")

        fast_surrogate = self.surrogate.freeze()
        all_reqs = tuple(self.requirements) + tuple(extra_requirements)
        active_space = eqx.tree_at(lambda s: s.requirements, self, all_reqs)
        u0 = bijector.inverse(x0)

        solver_cfg = {"rtol": 1e-5, "atol": 1e-5, "max_steps": 256}
        if opt_kwargs:
            solver_cfg.update(opt_kwargs)
        max_steps = solver_cfg.pop("max_steps", 256)
        solver_inst = self.solver(**solver_cfg) if isinstance(self.solver, type) else self.solver

        def _loss_u(u: jax.Array, _args: Any) -> jax.Array:
            x, _ = bijector.forward_and_log_det(u)
            preds, full_means, full_vars = active_space._unpack_single_eval(x, surrogate_view=fast_surrogate)
            obj_val = jnp.squeeze(objective_fn(preds, x, full_means))
            pen_val = active_space._optimization_penalty_cost(
                preds, full_means, full_vars, bijector.soft_requirement_names
            )
            prior_reg = 0.5 * l2_prior_weight * jnp.sum(x**2) if l2_prior_weight > 0.0 else 0.0
            return obj_val + penalty_temperature * pen_val + prior_reg

        sol = optx.minimise(_loss_u, solver_inst, u0, max_steps=max_steps, throw=False)
        x_opt = bijector.forward(sol.value)
        preds_opt, full_opt, _ = active_space._unpack_single_eval(x_opt, surrogate_view=fast_surrogate)

        return {
            "latent": x_opt,
            "parameters": full_opt,
            "evaluation": preds_opt,
            "requirements": active_space.evaluate_requirements(x_opt),
            "solver_result": sol,
        }

    def augment_data(
        self,
        augment_fn: Callable,
        new_latents: jax.Array,
        fixed_values: Optional[dict[str, jax.Array]] = None,
    ) -> "DesignSpace":
        """Query an external oracle at ``new_latents`` and append the observation to ``dataset``.

        Decodes ``new_latents`` into primal parameters, merges optional ``fixed_values``,
        evaluates ``augment_fn``, and returns a new :class:`DesignSpace` PyTree carrying
        the non-destructively appended dataset without refitting ``manifold`` or ``surrogate``.

        Args:
            new_latents (jax.Array): Candidate latent coordinate vector, 1D array of shape ``(D,)``.
            augment_fn (Callable[[dict[str, Any]], dict[str, Any]]): Oracle callback accepting
                the physical input dictionary and returning observed output values.
            fixed_values (Optional[dict[str, jax.Array]]): Optional dictionary of fixed parameter
                overrides applied prior to reconstructed ``new_latents`` values. Defaults to ``None``.

        Returns:
            DesignSpace: Updated ``DesignSpace`` PyTree with the new observation appended to
                ``dataset._appended_data``.
        """
        # 1. Reconstruct physical geometry
        opt_dict = self.reconstruct(new_latents)

        # 2. Gather base variables and apply fixed overrides
        full_input_dict = {p.name: p.value for p in self.inputs}
        if fixed_values is not None:
            full_input_dict.update(fixed_values)

        full_input_dict.update(opt_dict)

        # 3. Query the augmentation function
        ground_truth_dict = augment_fn(full_input_dict)

        # 4. Append to the Dataset's virtual overlay
        new_row = {**full_input_dict, **ground_truth_dict}
        new_dataset = self.dataset.append(new_row)

        # 5. Return functionally updated DesignSpace
        return eqx.tree_at(lambda s: s.dataset, self, new_dataset)

    def fit_models(
        self,
        batch_size: int = 256,
        manifold_epochs: int = 0,
        surrogate_epochs: int = 0,
        manifold_stop_fn: Optional[Callable] = None,
        surrogate_stop_fn: Optional[Callable] = None,
        test_split: Optional[float] = 0.0,
        **dataloader_kwargs,
    ) -> "DesignSpace":
        """Fine-tune ``self.manifold`` and/or ``self.surrogate`` on streaming batches from ``dataset``.

        Fits the manifold first when ``manifold_epochs > 0``, wraps the resulting physical
        streams in :class:`LatentDataLoader` instances using the updated manifold, and fits
        the surrogate when ``surrogate_epochs > 0``.

        Args:
            batch_size (int): Streaming mini-batch size passed to :meth:`get_dataloaders`.
                Defaults to ``256``.
            manifold_epochs (int): Number of manifold training epochs (skipped when ``0``).
                Defaults to ``0``.
            surrogate_epochs (int): Number of surrogate training epochs (skipped when ``0``).
                Defaults to ``0``.
            manifold_stop_fn (Optional[Callable]): Optional early-stopping callback forwarded
                to ``manifold.fit``. Defaults to ``None``.
            surrogate_stop_fn (Optional[Callable]): Optional early-stopping callback forwarded
                to ``surrogate.fit``. Defaults to ``None``.
            test_split (Optional[float]): Reserved validation split fraction parameter.
                Defaults to ``0.0``.
            **dataloader_kwargs (Any): Additional keyword arguments forwarded to
                :meth:`get_dataloaders` (such as ``split_key``).

        Returns:
            DesignSpace: Updated ``DesignSpace`` PyTree carrying the refitted manifold and surrogate.
        """
        train_dl, test_dl = self.get_dataloaders(batch_size=batch_size, test_split=test_split, **dataloader_kwargs)

        if manifold_epochs > 0:
            new_manifold = self.manifold.fit(train_dl, epochs=manifold_epochs, stop_fn=manifold_stop_fn)
        else:
            new_manifold = self.manifold

        if surrogate_epochs > 0:
            z_train_dl = LatentDataLoader(train_dl, new_manifold)
            if test_split > 0.0 and test_dl is not None:  # type: ignore
                z_test_dl = LatentDataLoader(test_dl, new_manifold)
                new_surrogate = self.surrogate.fit(
                    z_train_dl, test_data=z_test_dl, epochs=surrogate_epochs, stop_fn=surrogate_stop_fn
                )
            else:
                new_surrogate = self.surrogate.fit(z_train_dl, epochs=surrogate_epochs, stop_fn=surrogate_stop_fn)
        else:
            new_surrogate = self.surrogate

        return eqx.tree_at(lambda s: (s.manifold, s.surrogate), self, (new_manifold, new_surrogate))

    def _discover_separable_axis_map(self) -> dict[str, tuple[int, float, float]]:
        """Identify scalar primal inputs that map 1-to-1 onto a single latent axis via ``jax.jacfwd``.

        Evaluates the Jacobian of :meth:`project` with respect to all scalar inputs around the
        decoded latent origin and registers inputs whose off-axis sensitivity leakage is at most
        ``1e-5`` of their dominant diagonal sensitivity and free of axis collisions.

        Returns:
            dict[str, tuple[int, float, float]]: Mapping from ``"z_k"`` and separable scalar
                input names to ``(latent_axis_idx, primal_origin_offset, dz_dprimal_slope)``.
        """
        D = self.manifold.latent_dim
        axis_map: dict[str, tuple[int, float, float]] = {f"z_{k}": (k, 0.0, 1.0) for k in range(D)}

        z_ref = jnp.zeros((D,))
        primal_ref = self.reconstruct(z_ref)

        scalar_names = [
            str(p.name)
            for p in self.inputs
            if str(p.name) in primal_ref and jnp.asarray(primal_ref[str(p.name)]).size == 1
        ]
        if not scalar_names:
            return axis_map

        orig_shapes = {n: jnp.asarray(primal_ref[n]).shape for n in scalar_names}

        def _probe_scalar_proj(s_vec_1d: jax.Array) -> jax.Array:
            patched = dict(primal_ref)
            for idx_s, name in enumerate(scalar_names):
                # Reshape scalar back to exact original shape — () or (1,) — before self.project!
                patched[name] = jnp.reshape(s_vec_1d[idx_s], orig_shapes[name])
            return jnp.reshape(self.project(patched), (D,))

        s_ref = jnp.stack([jnp.reshape(jnp.asarray(primal_ref[n], dtype=z_ref.dtype), ()) for n in scalar_names])
        z_at_ref = _probe_scalar_proj(s_ref)
        J = jax.jacfwd(_probe_scalar_proj)(s_ref)  # guaranteed 2D: (D, len(scalar_names))

        used_axes: set[int] = set()
        candidates: list[tuple[str, int, float, float]] = []
        conflict_axes: set[int] = set()

        for col_j, name in enumerate(scalar_names):
            col = J[:, col_j]
            abs_col = jnp.abs(col)
            k_dom = int(jnp.argmax(abs_col))
            dom_val = float(abs_col[k_dom])
            off_axis_leak = float(jnp.sum(abs_col) - dom_val)

            if dom_val > 1e-8 and off_axis_leak <= 1e-5 * dom_val:
                if k_dom in used_axes:
                    conflict_axes.add(k_dom)
                used_axes.add(k_dom)
                slope = float(col[k_dom])
                val0 = float(s_ref[col_j]) - float(z_at_ref[k_dom]) / slope
                candidates.append((name, k_dom, val0, slope))

        for name, k_dom, val0, slope in candidates:
            if k_dom not in conflict_axes:
                axis_map[name] = (k_dom, val0, slope)

        return axis_map

    def _compile_bijector(
        self,
        extra_requirements: Sequence[Requirement] = (),
        fixed_latent: Optional[dict[int, float]] = None,
        latent_bounds: Optional[float | jax.Array | tuple[jax.Array, jax.Array]] = None,
    ) -> LatentBijector:
        """Partition active requirements into hard :class:`LatentBijector` bounds and soft penalties.

        Compiles hard separable input equalities into clamped coordinate eliminations and hard
        separable input inequalities into smooth box/half-line bijections, while routing
        output, coupled, or custom-extractor requirements into ``soft_requirement_names``.

        Args:
            extra_requirements (Sequence[Requirement]): Additional requirements combined with
                ``self.requirements``. Defaults to ``()``.
            fixed_latent (Optional[dict[int, float]]): Pre-clamped latent axis values ``{axis: z_val}``
                from ``opt_vars`` subspace selection. Defaults to ``None``.
            latent_bounds (Optional[float | jax.Array | tuple[jax.Array, jax.Array]]): Optional
                override for ``self.latent_bounds`` applied to otherwise unbounded coordinates.
                Defaults to ``None``.

        Returns:
            LatentBijector: Compiled bijector ready for unconstrained optimization or MCMC sampling.

        Raises:
            ValueError: If conflicting hard equalities or empty/inverted hard box intervals are
                detected on any separable latent axis.
        """
        D = self.manifold.latent_dim
        all_reqs = tuple(self.requirements) + tuple(extra_requirements)
        output_names = {str(p.name) for p in self.outputs}
        axis_map = self._discover_separable_axis_map()

        fixed_dict: dict[int, float] = dict(fixed_latent or {})
        lo_arr = jnp.full((D,), -jnp.inf)
        hi_arr = jnp.full((D,), jnp.inf)
        soft_names: list[str] = []

        for req in all_reqs:
            r_name = str(req.name)
            can_harden = (
                req.is_hard and not req._is_custom_extractor and r_name not in output_names and r_name in axis_map
            )

            if not can_harden:
                if req.is_hard:
                    warnings.warn(
                        f"Requirement '{r_name}' has an infinite penalty applied but targets an output, coupled "
                        "coordinate, or custom extractor; falling back to smooth 'soft' log-potential.",
                        UserWarning,
                    )
                soft_names.append(r_name)
                continue

            k_ax, origin_val, slope = axis_map[r_name]

            def _to_z(v_primal: float) -> float:
                return (v_primal - origin_val) * slope

            if req.is_equality:
                assert req.eq_bound is not None
                z_eq = _to_z(float(req.eq_bound))
                if k_ax in fixed_dict and abs(fixed_dict[k_ax] - z_eq) > 1e-5:
                    raise ValueError(f"Conflicting hard equality bounds on latent axis {k_ax} ('{r_name}').")
                fixed_dict[k_ax] = z_eq
            else:
                z_b1 = (
                    _to_z(float(req.lower_bound))
                    if req.lower_bound is not None
                    else (-jnp.inf if slope > 0 else jnp.inf)
                )
                z_b2 = (
                    _to_z(float(req.upper_bound))
                    if req.upper_bound is not None
                    else (jnp.inf if slope > 0 else -jnp.inf)
                )
                z_lo, z_hi = (z_b1, z_b2) if slope > 0 else (z_b2, z_b1)

                lo_arr = lo_arr.at[k_ax].set(jnp.maximum(lo_arr[k_ax], z_lo))
                hi_arr = hi_arr.at[k_ax].set(jnp.minimum(hi_arr[k_ax], z_hi))
                if float(lo_arr[k_ax]) >= float(hi_arr[k_ax]):
                    raise ValueError(
                        f"Infeasible hard box bounds on '{r_name}' (latent z[{k_ax}] in [{lo_arr[k_ax]}, {hi_arr[k_ax]}])."  # noqa: E501
                    )

        bounds_spec = latent_bounds if latent_bounds is not None else self.latent_bounds
        if bounds_spec is not None:
            if isinstance(bounds_spec, tuple):
                b_lo = jnp.broadcast_to(jnp.asarray(bounds_spec[0], dtype=lo_arr.dtype), (D,))
                b_hi = jnp.broadcast_to(jnp.asarray(bounds_spec[1], dtype=hi_arr.dtype), (D,))
            else:
                rad = jnp.broadcast_to(jnp.asarray(bounds_spec, dtype=lo_arr.dtype), (D,))
                b_lo, b_hi = -rad, rad

            # Only apply baseline latent box to coordinates not already bounded by a hard Requirement
            lo_arr = jnp.where(jnp.isfinite(lo_arr), lo_arr, b_lo)
            hi_arr = jnp.where(jnp.isfinite(hi_arr), hi_arr, b_hi)

        fixed_idx = tuple(sorted(fixed_dict.keys()))
        free_idx = tuple(i for i in range(D) if i not in fixed_dict)

        fixed_vals = jnp.zeros((D,))
        if fixed_idx:
            fixed_vals = fixed_vals.at[jnp.array(fixed_idx, dtype=jnp.int32)].set(
                jnp.array([fixed_dict[i] for i in fixed_idx], dtype=fixed_vals.dtype)
            )

        return LatentBijector(
            latent_dim=D,
            free_indices=free_idx,
            fixed_indices=fixed_idx,
            soft_requirement_names=tuple(soft_names),
            fixed_values=fixed_vals,
            lower=lo_arr,
            upper=hi_arr,
        )


class ActiveSpace(DesignSpace):
    r"""Probabilistic MDO, Bayesian active-learning, and MCMC inverse-design orchestrator.

    Subclasses :class:`DesignSpace` for variance-aware surrogates (e.g., SVGP, Deep
    Ensembles, or hybrid PCE+GP composites) to unlock epistemic domain-trust barriers,
    reliability-based and log-feasibility constraint potentials, acquisition-driven
    active learning, and warm-started BlackJAX No-U-Turn Sampling (NUTS).

    ### Mathematical Formulation
    In unconstrained solver/sampler coordinates $\mathbf{u} \in \mathbb{R}^{D_{\mathrm{free}}}$
    mapped through a compiled :class:`LatentBijector` $\mathbf{x} = T(\mathbf{u})$, the
    unnormalized target log-posterior combines the free-coordinate prior, bijector
    change-of-variables Jacobian, epistemic output trust, and soft requirement potentials:

    $$\log \pi(\mathbf{u}) = \log p_0(T(\mathbf{u})) + \log \left\vert{}\det \frac{\partial T(\mathbf{u})}{\partial \mathbf{u}}\right\vert{} + \sum_{m \in \mathcal{O}} \log \mathcal{T}_m\!\left(\sigma_m^2(T(\mathbf{u}))\right) + \sum_{r \in \mathcal{R}_{\mathrm{soft}}} \Psi_r(T(\mathbf{u}))$$

    where $\log \mathcal{T}_m \le 0$ attenuates high-variance extrapolation regions via
    :meth:`Parameter.evaluate_log_trust` and $\Psi_r \le 0$ denotes each soft constraint's
    ``RequirementEvaluation.log_potential``.

    ### Process Architecture
    1. **Probabilistic verification:** Enforce ``preds.is_probabilistic`` in :meth:`evaluate` so downstream acquisition and UQ routines always receive posterior variances.
    2. **Differentiable UQ requirements:** Propagate predictive means and variances simultaneously through registered :class:`Requirement` objects in :meth:`evaluate_requirements`, optionally computing reverse-mode Jacobians of both deterministic residuals and log-likelihoods in a single ``jax.jacrev(..., has_aux=True)`` pass.
    3. **Acquisition & active learning:** Optimize registered ``opt_funcs`` acquisition criteria (e.g., Expected Improvement or binary entropy contour search) via :meth:`explore`, :meth:`explore_boundaries`, and closed-loop :meth:`augment_data`.
    4. **Bayesian inverse-design sampling:** Pre-screen unconstrained prior proposals in batched GPU chunks of 4,096 and draw feasible posterior ensembles via exact self-normalized importance resampling or multi-chain BlackJAX NUTS.

    ### Usage Example
    ```python
    import jax
    import flowtangent as ft

    # active = ft.ActiveSpace(
    #     dataset=ds,
    #     parameters=(ft.Parameter(name="alpha"), ft.Parameter(name="CL", is_output=True, max_std=0.05)),
    #     requirements=(ft.Requirement(name="CL", lower_bound=0.8),),
    #     manifold=pca_manifold,
    #     surrogate=svgp_surrogate,
    # )
    # samples = active.sample_feasible(num_samples=256, method="importance", key=jax.random.PRNGKey(0))
    ```

    Attributes:
        dataset (Dataset): Backing FlowTangent :class:`Dataset` supplying primal inputs and targets.
        strict_dataset (bool): Emit a warning when user-initialized parameters are absent from ``dataset``.
            Defaults to ``True``.
        parameters (tuple[Parameter, ...]): Ordered input and probabilistic output :class:`Parameter` descriptors.
        requirements (tuple[Requirement, ...]): Deterministic and probabilistic :class:`Requirement` constraints.
            Defaults to ``()``.
        manifold (Manifold): Encoder/decoder mapping flattened primal inputs to latent coordinates $\mathbf{x} \in \mathbb{R}^D$.
        surrogate (Surrogate): Probabilistic surrogate returning posterior means and variances.
        solver (Any): Optimistix nonlinear solver class or instance used during optimization and acquisition maximization.
            Defaults to ``optx.BFGS``.
        latent_bounds (Optional[float | jax.Array | tuple[jax.Array, jax.Array]]): Optional baseline latent bounding box
            applied to unconstrained axes. Defaults to ``None``.

    References:
        1. Jones, D. R., Schonlau, M., & Welch, W. J. (1998). Efficient global optimization of expensive black-box functions. *Journal of Global Optimization*, 13(4), 455–492.
        2. Hoffman, M. D. & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(47), 1593–1623.
        3. Cabezas, A., Corenflos, A., Lao, J., & Louf, R. (2024). BlackJAX: Composable Bayesian inference in JAX. https://github.com/blackjax-devs/blackjax
    """

    def evaluate(self, x: Optional[jax.Array] = None, compute_derivatives: bool = False) -> SurrogateEvaluation:
        """Evaluate the probabilistic surrogate and verify that posterior variances are present.

        Args:
            x (Optional[jax.Array]): 1D or 2D latent coordinate array; projects live
                ``Parameter.value`` defaults when ``None``. Defaults to ``None``.
            compute_derivatives (bool): Compute surrogate sensitivities with respect to ``x``
                when ``True``. Defaults to ``False``.

        Returns:
            SurrogateEvaluation: Probabilistic prediction payload carrying ``mean`` and ``variance``.

        Raises:
            TypeError: If ``self.surrogate`` returns a non-probabilistic evaluation without variances.
        """
        preds = super().evaluate(x, compute_derivatives)
        if not preds.is_probabilistic:
            raise TypeError(f"Surrogate {type(self.surrogate).__name__} does not return variances.")
        return preds

    def domain_trust(self, z: Optional[jax.Array] = None, method: str = "exponential_trust", **kwargs) -> jax.Array:
        r"""Evaluate an epistemic trust weight over the surrogate's predictive variances at ``x``.

        Args:
            z (Optional[jax.Array]): Latent coordinate vector or batch; uses live parameter
                defaults when ``None``. Defaults to ``None``.
            method (str): Registered trust kernel name in ``opt_funcs``.
                Defaults to ``"exponential_trust"``.
            **kwargs (Any): Additional keyword parameters forwarded to the trust kernel.

        Returns:
            jax.Array: Trust weight scalar or array evaluated on ``preds.variance``.

        Raises:
            TypeError: If ``self.surrogate`` does not provide predictive variances.
            AttributeError: If ``method`` is not registered in ``opt_funcs``.
        """
        preds = self.evaluate(z)
        trust_fn = getattr(opt_funcs, method)
        return trust_fn(preds.variance, **kwargs)

    def evaluate_requirements(
        self, z: jax.Array, compute_derivatives: bool = False
    ) -> dict[str, RequirementEvaluation]:
        """Evaluate all registered requirements with predictive uncertainty propagation at ``x``.

        Passes both posterior means and posterior variances into each :class:`Requirement`
        and, when ``compute_derivatives=True``, computes reverse-mode Jacobians for both
        deterministic ``residual`` and probabilistic ``log_likelihood`` fields simultaneously.

        Args:
            z (jax.Array): Latent coordinate vector, 1D array of shape ``(latent_dim,)``.
            compute_derivatives (bool): Populate ``derivatives`` and ``derivatives_ll`` on each
                returned :class:`RequirementEvaluation` via ``jax.jacrev`` when ``True``.
                Defaults to ``False``.

        Returns:
            dict[str, RequirementEvaluation]: Mapping from requirement name to its UQ-aware
                :class:`RequirementEvaluation` payload.

        Raises:
            TypeError: If ``self.surrogate`` is deterministic and omits variances.
        """

        def _forward(z_in):
            preds = self.evaluate(z_in, compute_derivatives=False)

            full_means = self.reconstruct(z_in)
            full_vars = {}
            for i, p in enumerate(self.outputs):
                full_means[p.name] = jnp.squeeze(preds.mean, axis=0)[i]
                full_vars[p.name] = jnp.squeeze(preds.variance, axis=0)[i]

            res_dict = {}
            ll_dict = {}
            results_dict = {}

            for req in self.requirements:
                req_eval = req.evaluate(vals_dict=full_means, vars_dict=full_vars)
                results_dict[req.name] = req_eval
                res_dict[req.name] = req_eval.residual
                ll_dict[req.name] = req_eval.log_likelihood

            primals = (res_dict, ll_dict)

            # Return primals as the differentiable target,
            # and pack them into the aux so we get them back for free
            return primals, (primals, results_dict)

        if compute_derivatives:
            # jacrev returns (Jacobians, Aux)
            (jac_res, jac_ll), (primals, results) = jax.jacrev(_forward, has_aux=True)(z)

            for req_name, req_eval in results.items():
                req_eval = eqx.tree_at(
                    lambda e: e.derivatives, req_eval, jac_res[req_name], is_leaf=lambda x: x is None
                )
                req_eval = eqx.tree_at(
                    lambda e: e.derivatives_ll, req_eval, jac_ll[req_name], is_leaf=lambda x: x is None
                )
                results[req_name] = req_eval
        else:
            # Standard call returns (Primals, Aux)
            _, (primals, results) = _forward(z)

        return results

    def _get_explore_objective(self, target_quantity: str, method: str, maximize: bool, method_kwargs: dict):
        """Build a negated Bayesian optimization acquisition objective for :meth:`optimize`.

        Extracts the incumbent best observed value ``y_best`` from ``self.Y`` for
        ``target_quantity`` and wraps ``getattr(opt_funcs, method)`` for minimization.

        Args:
            target_quantity (str): Output parameter name in :attr:`outputs` to target.
            method (str): Acquisition function identifier in ``opt_funcs`` (e.g., ``"ei"``, ``"ucb"``).
            maximize (bool): Search for improvements above ``max(y_known)`` when ``True``,
                or below ``min(y_known)`` when ``False``.
            method_kwargs (dict[str, Any]): Keyword hyperparameters forwarded to the acquisition callable.

        Returns:
            Callable[[SurrogateEvaluation, jax.Array, dict[str, jax.Array]], jax.Array]:
                Negated scalar acquisition objective compatible with :meth:`optimize`.

        Raises:
            AttributeError: If ``method`` is not found in ``opt_funcs``.
            ValueError: If ``target_quantity`` is not among :attr:`outputs`.
        """
        acq_fn = getattr(opt_funcs, method)
        out_names = [p.name for p in self.outputs]
        target_idx = out_names.index(target_quantity)

        y_known = self.Y[:, target_idx]
        y_best = float(jnp.max(y_known) if maximize else jnp.min(y_known))

        def acq_objective(preds, x, full_dict):
            mu = jnp.squeeze(preds.mean)[target_idx]
            sigma = jnp.sqrt(jnp.maximum(jnp.squeeze(preds.variance)[target_idx], 0.0))
            acq_value = acq_fn(mu, sigma, y_best, maximize, **method_kwargs)
            return -acq_value  # Minimizer assumes negative acquisition

        return acq_objective

    def explore(
        self,
        target_quantity: str,
        opt_vars: list[str],
        initial_values: Optional[dict[str, jax.Array]] = None,
        method: str = "ei",
        maximize: bool = True,
        method_kwargs: Optional[dict[str, Any]] = None,
        opt_kwargs: Optional[dict[str, Any]] = None,
    ) -> dict[str, jax.Array]:
        """Maximize an active-learning acquisition criterion over ``opt_vars`` via :meth:`optimize`.

        Args:
            target_quantity (str): Name of the output channel in :attr:`outputs` to optimize.
            opt_vars (list[str]): Subset of primal input or ``"z_k"`` latent coordinates to vary.
            initial_values (Optional[dict[str, jax.Array]]): Optional starting parameter overrides
                forwarded to :meth:`optimize`. Defaults to ``None``.
            method (str): Registered acquisition function name in ``opt_funcs``. Defaults to ``"ei"``.
            maximize (bool): Maximize ``target_quantity`` when ``True``, minimize when ``False``.
                Defaults to ``True``.
            method_kwargs (Optional[dict[str, Any]]): Optional hyperparameters forwarded to ``method``.
                Defaults to ``None``.
            opt_kwargs (Optional[dict[str, Any]]): Optional solver tolerances/step limits forwarded
                to :meth:`optimize`. Defaults to ``None``.

        Returns:
            dict[str, Any]: Optimization result bundle returned by :meth:`optimize`.
        """
        if method_kwargs is None:
            method_kwargs = {}

        # Build the objective, then route it right back through our own optimizer!
        obj_fn = self._get_explore_objective(target_quantity, method, maximize, method_kwargs)
        return self.optimize(obj_fn, opt_vars, initial_values, opt_kwargs=opt_kwargs)

    def explore_boundaries(
        self,
        target_requirement: str,
        opt_vars: list[str],
        initial_values: Optional[dict[str, jax.Array]] = None,
        method: str = "binary_entropy",
        method_kwargs: Optional[dict] = None,
        opt_kwargs: Optional[dict] = None,
    ) -> dict[str, jax.Array]:
        """Locate maximally informative constraint-boundary points (e.g., $P = 0.5$ contours).

        Maximizes a probability-based boundary acquisition kernel (such as Shannon binary
        entropy) applied to ``RequirementEvaluation.probability`` for ``target_requirement``.

        Args:
            target_requirement (str): Name of the registered :class:`Requirement` whose
                feasibility boundary is mapped.
            opt_vars (list[str]): Subset of primal input or ``"z_k"`` latent coordinates to vary.
            initial_values (Optional[dict[str, jax.Array]]): Optional starting parameter overrides.
                Defaults to ``None``.
            method (str): Registered boundary-acquisition function in ``opt_funcs``.
                Defaults to ``"binary_entropy"``.
            method_kwargs (Optional[dict]): Optional keyword arguments forwarded to ``method``.
                Defaults to ``None``.
            opt_kwargs (Optional[dict]): Optional solver tolerances forwarded to :meth:`optimize`.
                Defaults to ``None`` (uses ``{"rtol": 1e-5, "atol": 1e-5}``).

        Returns:
            dict[str, Any]: Optimization result bundle returned by :meth:`optimize`.

        Raises:
            ValueError: If ``target_requirement`` is not present in ``self.requirements``.
            AttributeError: If ``method`` is not found in ``opt_funcs``.
        """
        if method_kwargs is None:
            method_kwargs = {}
        if opt_kwargs is None:
            opt_kwargs = {"rtol": 1e-5, "atol": 1e-5}

        # Dynamically fetch from the new registry
        acq_fn = getattr(opt_funcs, method)

        req_names = [r.name for r in self.requirements]
        if target_requirement not in req_names:
            raise ValueError(f"Requirement '{target_requirement}' not found. Available: {req_names}")

        def boundary_objective(preds, x, full_dict):
            req_evals = self.evaluate_requirements(x)
            p = req_evals[target_requirement].probability

            acq_value = acq_fn(p, **method_kwargs)

            # optimistix minimizes, so we return negative acquisition to maximize it
            return -acq_value

        return self.optimize(boundary_objective, opt_vars, initial_values, opt_kwargs=opt_kwargs)

    def augment_data(
        self,
        augment_fn: Callable,
        new_latents: Optional[jax.Array] = None,
        fixed_values: Optional[dict[str, jax.Array]] = None,
        target_quantity: Optional[str] = None,
        opt_vars: Optional[list[str]] = None,
        method: str = "ei",
        maximize: bool = True,
        refit: bool = True,
        explore_kwargs: Optional[dict] = None,
        refit_kwargs: Optional[dict] = None,
    ) -> "ActiveSpace":
        """Execute a closed-loop active-learning step: acquire, query oracle, append, and refit.

        Automatically runs :meth:`explore` to select ``new_latents`` when omitted, queries
        ``augment_fn`` to append the new ground-truth observation via :meth:`DesignSpace.augment_data`,
        and optionally fine-tunes ``manifold`` / ``surrogate`` via :meth:`fit_models`.

        Args:
            augment_fn (Callable[[dict[str, Any]], dict[str, Any]]): Ground-truth oracle callable
                mapping physical inputs to observed outputs.
            new_latents (Optional[jax.Array]): Explicit 1D latent point to query; triggers
                acquisition search via :meth:`explore` when ``None``. Defaults to ``None``.
            target_quantity (Optional[str]): Target output name required when ``new_latents``
                is ``None``. Defaults to ``None``.
            opt_vars (Optional[list[str]]): Active optimization variable names required when
                ``new_latents`` is ``None``. Defaults to ``None``.
            method (str): Acquisition criterion forwarded to :meth:`explore`. Defaults to ``"ei"``.
            maximize (bool): Maximize ``target_quantity`` during acquisition when ``True``.
                Defaults to ``True``.
            fixed_values (Optional[dict[str, jax.Array]]): Fixed parameter overrides applied
                during acquisition and oracle evaluation. Defaults to ``None``.
            refit (bool): Immediately invoke :meth:`fit_models` on the augmented dataset when
                ``True``. Defaults to ``True``.
            explore_kwargs (Optional[dict]): Additional keyword arguments forwarded to
                :meth:`explore`. Defaults to ``None``.
            refit_kwargs (Optional[dict]): Additional keyword arguments forwarded to
                :meth:`fit_models`. Defaults to ``None``.

        Returns:
            ActiveSpace: Updated ``ActiveSpace`` PyTree containing the appended observation
                (and refitted models when ``refit=True``).

        Raises:
            ValueError: If ``new_latents`` is ``None`` and either ``target_quantity`` or
                ``opt_vars`` is omitted.
        """
        if new_latents is None:
            if target_quantity is None or opt_vars is None:
                raise ValueError("Must provide target_quantity and opt_vars if new_latents is None.")

            explore_kwargs = explore_kwargs or {}

            # Run the acquisition optimizer
            acq_opt = self.explore(
                target_quantity=target_quantity,
                opt_vars=opt_vars,
                initial_values=fixed_values,
                method=method,
                maximize=maximize,
                **explore_kwargs,
            )

            new_latents = acq_opt["latent"]

        # Route through the base class for Oracle evaluation and dataset appending
        new_space = super().augment_data(new_latents, augment_fn, fixed_values)

        # 4. Automatically close the loop by refitting the models on the newly appended data
        if refit:
            refit_kwargs = refit_kwargs or {}
            return new_space.fit_models(**refit_kwargs)  # type: ignore

        return new_space  # type: ignore

    def evaluate_log_potential(
        self,
        x: jax.Array,
        surrogate_view: Optional[Surrogate] = None,
        soft_req_names: Optional[Sequence[str]] = None,
    ) -> jax.Array:
        r"""Evaluate the combined epistemic-trust and soft-requirement log-potential in $(-\infty, 0]$.

        Sums :meth:`Parameter.evaluate_log_trust` across probabilistic outputs and
        ``RequirementEvaluation.log_potential`` across ``soft_req_names`` for MCMC and
        importance-sampling posteriors.

        Args:
            x (jax.Array): Latent coordinate vector, 1D array of shape ``(latent_dim,)``.
            surrogate_view (Optional[Surrogate]): Optional pre-frozen surrogate instance
                overriding ``self.surrogate``. Defaults to ``None``.
            soft_req_names (Optional[Sequence[str]]): Subset of requirement names to include;
                evaluates all ``self.requirements`` when ``None``. Defaults to ``None``.

        Returns:
            jax.Array: Non-positive scalar log-potential value.

        Raises:
            TypeError: If the evaluated surrogate does not return posterior variances.
        """
        preds, full_means, full_vars = self._unpack_single_eval(x, surrogate_view=surrogate_view)
        if not preds.is_probabilistic or full_vars is None:
            raise TypeError(f"Surrogate {type(self.surrogate).__name__} does not return variances.")

        log_trust = jnp.array(0.0, dtype=preds.mean.dtype)
        for p in self.outputs:
            p_name = str(p.name)
            if p_name in full_vars:
                log_trust = log_trust + p.evaluate_log_trust(full_vars[p_name])

        wanted = set(soft_req_names) if soft_req_names is not None else {str(r.name) for r in self.requirements}
        log_reqs = jnp.array(0.0, dtype=preds.mean.dtype)
        for req in self.requirements:
            if str(req.name) in wanted:
                ev = req.evaluate(vals_dict=full_means, vars_dict=full_vars)
                log_reqs = log_reqs + ev.log_potential

        return log_trust + log_reqs

    def _optimization_penalty_cost(
        self,
        preds: SurrogateEvaluation,
        full_means: dict[str, jax.Array],
        full_vars: Optional[dict[str, jax.Array]],
        soft_req_names: Sequence[str],
    ) -> jax.Array:
        """Compute non-negative UQ-aware penalty + epistemic-trust cost for :meth:`optimize`.

        Uses RBDO risk-shifted deterministic penalties for requirements with ``risk_factor > 0.0``
        and negated probabilistic ``log_potential`` values otherwise, adding negated output
        log-trust barriers across ``full_vars``.

        Args:
            preds (SurrogateEvaluation): Surrogate prediction payload at the candidate point.
            full_means (dict[str, jax.Array]): Merged dictionary of decoded inputs and output means.
            full_vars (Optional[dict[str, jax.Array]]): Predictive variance dictionary keyed by output
                name, or ``None`` (falls back to :meth:`DesignSpace._optimization_penalty_cost`).
            soft_req_names (Sequence[str]): Names of soft requirements excluded from :class:`LatentBijector`.

        Returns:
            jax.Array: Non-negative scalar combined penalty cost.
        """
        if full_vars is None:
            return super()._optimization_penalty_cost(preds, full_means, None, soft_req_names)

        neg_log_trust = jnp.array(0.0, dtype=preds.mean.dtype)
        for p in self.outputs:
            p_name = str(p.name)
            if p_name in full_vars:
                neg_log_trust = neg_log_trust - p.evaluate_log_trust(full_vars[p_name])

        wanted = set(soft_req_names)
        neg_log_reqs = jnp.array(0.0, dtype=preds.mean.dtype)
        for req in self.requirements:
            if str(req.name) in wanted:
                ev = req.evaluate(vals_dict=full_means, vars_dict=full_vars)
                # Use RBDO deterministic penalty if risk_factor > 0, else negative smooth log_potential
                cost_i = ev.penalty if req.risk_factor > 0.0 else -ev.log_potential
                neg_log_reqs = neg_log_reqs + cost_i

        return neg_log_trust + neg_log_reqs

    def sample_feasible(
        self,
        num_samples: int = 1000,
        domain: Literal["latent", "primal"] = "latent",
        extra_requirements: Sequence[Requirement] = (),
        *,
        method: Literal["dataset", "importance", "mcmc"] = "dataset",
        key: Optional[jax.Array] = None,
        fixed_latent: Optional[dict[int, float]] = None,
        prior_scales: Optional[jax.Array] = None,
        num_warmup: int = 300,
        num_chains: int = 4,
        init_pool_size: int = 16_384,
        **kwargs,
    ) -> jax.Array:
        """Draw feasible design ensembles via dataset filtering, GPU importance resampling, or BlackJAX NUTS.

        Compiles hard separable constraints into a :class:`LatentBijector`, freezes surrogate
        state, screens ``init_pool_size`` unconstrained prior draws in memory-safe 4,096-point
        ``vmap`` batches, and samples from the resulting feasibility-and-trust posterior.

        ### Usage Example
        ```python
        import jax

        # z_ens = active.sample_feasible(
        #     num_samples=500,
        #     method="mcmc",
        #     domain="latent",
        #     key=jax.random.PRNGKey(42),
        #     num_warmup=200,
        #     num_chains=4,
        # )
        ```

        Args:
            num_samples (int): Number of posterior or dataset samples to draw. Defaults to ``1000``.
            method (Literal["dataset", "importance", "mcmc"]): Sampling strategy:
                ``"dataset"`` delegates to :meth:`DesignSpace.sample_feasible`;
                ``"importance"`` performs exact self-normalized importance resampling over ``init_pool_size``;
                ``"mcmc"`` runs multi-chain warm-started BlackJAX NUTS. Defaults to ``"dataset"``.
            domain (Literal["latent", "primal"]): Output coordinate representation: ``"latent"``
                returns a 2D array ``(num_samples, D)``, whereas ``"primal"`` decodes samples into
                a batched dictionary of physical parameter arrays (for ``"importance"``/``"mcmc"``)
                or packed primal matrix (for ``"dataset"``). Defaults to ``"latent"``.
            key (Optional[jax.Array]): Explicit JAX PRNG key required when ``method != "dataset"``.
                Defaults to ``None``.
            extra_requirements (Sequence[Requirement]): Additional hard or soft constraints merged
                with ``self.requirements`` for this posterior draw. Defaults to ``()``.
            fixed_latent (Optional[dict[int, float]]): Optional dictionary ``{axis_idx: z_val}``
                clamping selected latent dimensions. Defaults to ``None``.
            prior_scales (Optional[jax.Array]): Per-dimension Gaussian prior standard deviations
                on unbounded latent coordinates, shape ``(D,)``; defaults to unit scales ``1.0``.
                Defaults to ``None``.
            num_warmup (int): Window-adaptation warmup steps for BlackJAX NUTS mass-matrix and
                step-size tuning. Defaults to ``300``.
            num_chains (int): Number of parallel NUTS chains seeded from the highest-posterior
                pre-screened pool candidates. Defaults to ``4``.
            init_pool_size (int): Number of unconstrained proposal draws evaluated during GPU
                pre-screening / importance resampling. Defaults to ``16384``.
            **kwargs (Any): Additional keyword arguments forwarded to
                :meth:`DesignSpace.sample_feasible` when ``method == "dataset"``.

        Returns:
            jax.Array | dict[str, jax.Array]: 2D latent sample matrix of shape ``(num_samples, D)``
                when ``domain == "latent"``, or decoded primal parameter dictionary / array when
                ``domain == "primal"``.

        Raises:
            ValueError: If ``key`` is ``None`` for ``"importance"``/``"mcmc"``, or if all latent
                dimensions are clamped (``bijector.free_dim == 0``).
            RuntimeError: If every initial draw in ``init_pool_size`` evaluates to ``-inf``
                log-posterior under hard constraints or ``max_std`` barriers.
        """
        if method == "dataset":
            return super().sample_feasible(num_samples=num_samples, domain=domain, **kwargs)

        if key is None:
            raise ValueError(f"An explicit JAX PRNG `key` is required for method='{method}'.")

        D = self.manifold.latent_dim
        scales_full = jnp.ones((D,)) if prior_scales is None else jnp.asarray(prior_scales).reshape((D,))

        # 1. Compile hard Requirements (`penalty_fn="infinite_penalty"`) into unconstrained LatentBijector
        all_reqs = tuple(self.requirements) + tuple(extra_requirements)
        active_space = eqx.tree_at(lambda s: s.requirements, self, all_reqs)
        bijector = active_space._compile_bijector(fixed_latent=fixed_latent)
        if bijector.free_dim == 0:
            raise ValueError("All latent coordinates are clamped; zero free dimensions remain to sample.")

        fast_surrogate = active_space.surrogate.freeze()
        free_idx = jnp.array(bijector.free_indices, dtype=jnp.int32)
        free_scales = scales_full[free_idx]
        soft_names = bijector.soft_requirement_names

        # Check which free coordinates are unbounded vs box-bounded so prior proposal matches support
        is_unbounded = ~jnp.isfinite(bijector.lower[free_idx]) & ~jnp.isfinite(bijector.upper[free_idx])
        proposal_u_scales = jnp.where(is_unbounded, free_scales, 1.35)  # logistic std ~1.35 spans box smoothly

        def _log_prior_free(x_full: jax.Array) -> jax.Array:
            z_f = x_full[free_idx]
            # Standard Gaussian prior on unbounded PCA/state modes; flat uniform inside hard box bounds
            lp_gauss = -0.5 * ((z_f / free_scales) ** 2) - jnp.log(free_scales * jnp.sqrt(2.0 * jnp.pi))
            return jnp.sum(jnp.where(is_unbounded, lp_gauss, 0.0))

        def _target_logprob_u(u: jax.Array) -> jax.Array:
            x_full, log_det = bijector.forward_and_log_det(u)
            log_p = _log_prior_free(x_full)
            log_pot = active_space.evaluate_log_potential(
                x_full, surrogate_view=fast_surrogate, soft_req_names=soft_names
            )
            return log_p + log_det + log_pot

        # 2. Fast batched GPU pre-screen across `init_pool_size` unconstrained draws
        pool_key, warmup_key, sample_key = jax.random.split(key, 3)
        u_pool = jax.random.normal(pool_key, (init_pool_size, bijector.free_dim)) * proposal_u_scales[None, :]

        # Evaluate pool in memory-safe chunks of 4,096 via JIT-compiled vmap
        batched_lp_fn = jax.jit(jax.vmap(_target_logprob_u))
        lp_chunks = [batched_lp_fn(u_pool[s : s + 4096]) for s in range(0, init_pool_size, 4096)]
        pool_target_lp = jnp.concatenate(lp_chunks, axis=0)

        if not bool(jnp.any(jnp.isfinite(pool_target_lp))):
            raise RuntimeError(
                "All initial prior pool draws evaluated to -inf log-posterior; relax hard constraints or `max_std`."
            )

        # 3A. Fast Exact Importance Resampling (`w_i = pi(u_i) / q(u_i)`)
        if method == "importance":
            prop_lp = jnp.sum(
                -0.5 * ((u_pool / proposal_u_scales[None, :]) ** 2)
                - jnp.log(proposal_u_scales[None, :] * jnp.sqrt(2.0 * jnp.pi)),
                axis=-1,
            )
            log_weights = jnp.where(jnp.isfinite(pool_target_lp), pool_target_lp - prop_lp, -jnp.inf)
            weights = jax.nn.softmax(log_weights)
            chosen = jax.random.choice(sample_key, init_pool_size, shape=(num_samples,), replace=True, p=weights)
            z_samples = jax.vmap(bijector.forward)(u_pool[chosen])
            return jax.vmap(active_space.reconstruct)(z_samples) if domain == "primal" else z_samples

        # 3B. Warm-Started Multi-Chain BlackJAX NUTS (`method="mcmc"`)
        # Select `num_chains` diverse high-posterior seeds so multimodal airfoil families are explored in parallel
        sorted_idx = jnp.argsort(jnp.where(jnp.isfinite(pool_target_lp), pool_target_lp, -1e30))[::-1]
        top_u_seeds = u_pool[sorted_idx[:num_chains]]
        steps_per_chain = max(1, (num_samples + num_chains - 1) // num_chains)

        adapt = blackjax.window_adaptation(blackjax.nuts, _target_logprob_u)
        (_, tuned_params), _ = adapt.run(warmup_key, top_u_seeds[0], num_steps=num_warmup)  # type: ignore
        nuts_step = blackjax.nuts(_target_logprob_u, **tuned_params).step
        init_states = jax.vmap(lambda u_init: blackjax.nuts.init(u_init, _target_logprob_u))(top_u_seeds)

        burn_steps = max(25, num_warmup // 3)

        @jax.jit
        def _run_single_chain(chain_rng: jax.Array, state0):
            def _one_step(carry, _):
                rk, st = carry
                rk, sk = jax.random.split(rk)
                nxt_st, _ = nuts_step(sk, st)
                return (rk, nxt_st), bijector.forward(nxt_st.position)

            (chain_rng, burned_st), _ = jax.lax.scan(_one_step, (chain_rng, state0), None, length=burn_steps)
            _, chain_x = jax.lax.scan(_one_step, (chain_rng, burned_st), None, length=steps_per_chain)
            return chain_x

        chain_keys = jax.random.split(sample_key, num_chains)
        traces = jax.vmap(_run_single_chain)(chain_keys, init_states)  # (num_chains, steps_per_chain, D)
        z_samples = traces.reshape(-1, D)[:num_samples]

        return jax.vmap(active_space.reconstruct)(z_samples) if domain == "primal" else z_samples


__all__ = ["Parameter", "Requirement", "DesignSpace", "ActiveSpace"]
