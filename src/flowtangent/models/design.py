import warnings
from functools import partial
from typing import Any, Optional, Sequence, Literal

import blackjax
import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from beartype.typing import Callable
from blackjax.mcmc.hmc import HMCState
from jax.flatten_util import ravel_pytree
from jax.scipy.stats import norm

from .. import utils as ftu
from ..opt import _funcs as opt_funcs
from ..utils import Module, TreePath, TreePathLike, field, method_field, static_field
from ..utils.data import DataLoader, Dataset, LatentDataLoader, RandomSampler, StreamingDataset, random_split
from ..utils.math import gaussian_interval_logprob
from .manifolds import Manifold
from .surrogates import Surrogate, SurrogateEvaluation


class Parameter(Module):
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
            raise ValueError("Parameters must be given a name matching a value in the design space dataset.")

    @property
    def value(self):
        if self.path is not None:
            return TreePath.cast(self.path).value
        else:
            return jnp.empty(0)
    
    def _effective_trust_kwargs(self) -> dict[str, Any]:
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
        dtype = jnp.asarray(variance).dtype
        if self.max_std is None:
            return jnp.array(1.0, dtype=dtype)
        fn = getattr(opt_funcs, self.trust_fn) if isinstance(self.trust_fn, str) else self.trust_fn
        return fn(variance, **self._effective_trust_kwargs())

    def evaluate_log_trust(self, variance: jax.Array) -> jax.Array:
        """Exact log-trust in (-inf, 0.0] without float32 exp->log underflow."""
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
    """Payload returned by a Requirement's evaluate method."""

    met: jax.Array
    residual: jax.Array         # Positive = margin of safety, Negative = violation
    penalty: jax.Array          # Non-negative cost in [0, +inf) from penalty function
    log_potential: jax.Array    # Solver potential function in (-inf, 0] (-penalty or weight * log_ll)
    
    probability: Optional[jax.Array] = None
    log_likelihood: Optional[jax.Array] = None

    derivatives: Optional[jax.Array] = None
    derivatives_ll: Optional[jax.Array] = None

class Requirement(Parameter):
    """
    Evaluates physical, geometric, or operating-state constraints using FT's `opt_funcs` penalty registry.
    Setting `penalty_fn="infinite_penalty"` marks the requirement as strictly hard (compiled into
    `LatentBijector` coordinate reduction/box bounds when applied to a separable 1-to-1 input).
    """

    name: str | None = static_field("Parameter")
    eq_bound: Optional[float | jax.Array] = None
    lower_bound: Optional[float | jax.Array] = None
    upper_bound: Optional[float | jax.Array] = None
    tolerance: float = 1e-5

    penalty_fn: str | Callable = static_field("quadratic_penalty")
    penalty_weight: float = static_field(1.0)
    penalty_kwargs: dict[str, Any] = static_field(dict)
    risk_factor: float = static_field(0.0)      # Number of std's to shift evaluated value down

    # Optional custom CDF override; defaults to tail-safe `gaussian_interval_logprob` when None
    error_cdf: Optional[Callable] = method_field(None)

    _is_custom_extractor: bool = False

    def __post_init__(self):
        if self.eq_bound is not None and (self.lower_bound is not None or self.upper_bound is not None):
            raise ValueError(
                f"Requirement '{self.name}' cannot specify `eq_bound` alongside `lower_bound`/`upper_bound`."
            )
        if (
            self.lower_bound is not None
            and self.upper_bound is not None
            and self.lower_bound > self.upper_bound
        ):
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
        return self.eq_bound is not None

    @property
    def is_hard(self) -> bool:
        return self.penalty_fn == "infinite_penalty" or self.penalty_fn is getattr(
            opt_funcs, "infinite_penalty", None
        )

    def _effective_bounds(self, dtype) -> tuple[jax.Array, jax.Array]:
        """Constructs (lower, upper) tuple expanded by tolerance for `@register_penalty` functions."""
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
        return getattr(opt_funcs, self.penalty_fn) if isinstance(self.penalty_fn, str) else self.penalty_fn

    def evaluate(
        self,
        vals_dict: dict[str, jax.Array],
        vars_dict: Optional[dict[str, jax.Array]] = None,
    ) -> RequirementEvaluation:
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
        penalty = self.penalty_weight * pen_fn(
            val, (lo_eff + risk_shift, hi_eff - risk_shift), **self.penalty_kwargs
        )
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
    r"""
    Applies requirement constraints to condition design spaces
    
    Smooth $C^{\infty}$ diffeomorphism between unconstrained solver coordinates u in $R^{D_{free}}$
    and constrained latent coordinates $x \in R^D$.
    """

    latent_dim: int = static_field(0)
    free_indices: tuple[int, ...] = static_field(())
    fixed_indices: tuple[int, ...] = static_field(())
    soft_requirement_names: tuple[str, ...] = static_field(())

    fixed_values: jax.Array   # (D,) template carrying clamped values at fixed_indices
    lower: jax.Array          # (D,) -inf where unbounded below
    upper: jax.Array          # (D,) +inf where unbounded above

    @property
    def free_dim(self) -> int:
        return len(self.free_indices)

    def forward_and_log_det(self, u: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Maps u (D_free,) -> (x (D,), log |det dx/du|)."""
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
        x, _ = self.forward_and_log_det(u)
        return x

    def inverse(self, x: jax.Array, eps: float = 1e-6) -> jax.Array:
        """Maps a feasible latent vector x (D,) -> unconstrained u (D_free,) for solver initialization."""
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
    """
    Deterministic interface for dataset translation, manifold projection,
    and standard gradient-based optimization.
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
        return {str(p.name): p for p in self.parameters}

    @property
    def inputs(self):
        return tuple(p for p in self.parameters if not p.is_output)

    @property
    def outputs(self):
        return tuple(p for p in self.parameters if p.is_output)

    @property
    def X(self) -> jax.Array:
        """Extracts all physical inputs from the dataset as a packed [N, D] array."""
        # Because self.inputs is sorted, this guarantees the exact same
        # packing order as ravel_pytree
        cols = [jnp.atleast_1d(getattr(self.dataset, str(p.name))) for p in self.inputs]
        return jnp.column_stack(cols)

    @property
    def Y(self) -> jax.Array:
        """Extracts all targets from the dataset as a packed [N, D_out] array."""
        cols = [jnp.atleast_1d(getattr(self.dataset, str(p.name))) for p in self.outputs]
        return jnp.column_stack(cols)

    def __getattr__(self, name):
        if name in self._param_map:
            return self._param_map[name]
        return object.__getattribute__(self, name)

    def __post_init__(self):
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
        """
        Creates an out-of-core Iterable DataLoader that streams [X_batch, Y_batch]
        matrices on the fly, optimized for chunked storage backends.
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
                dataset=test_data,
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
        """
        Maps a dictionary of physical variables to the latent space.
        Guarantees topological ordering and flattens multi-dimensional parameters.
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
        """
        Maps a latent vector back to a dictionary of physical variables.
        """
        # Decode returns the flat 1D array
        flat_x = self.manifold.decode(z)

        # Unravel exactly back into the structured Tuple
        structured_tuple = self._unravel(flat_x)

        # Zip it back together with the parameter names
        return {str(p.name): val for p, val in zip(self.inputs, structured_tuple)}

    def evaluate(self, x: Optional[jax.Array] = None, compute_derivatives: bool = False) -> SurrogateEvaluation:
        """
        Evaluates the surrogate.
        If 'x' is omitted, projects the current Parameter values into the latent space.
        """
        if x is None:
            # Grab current state directly from the Parameter objects
            current_inputs = {p.name: p.value for p in self.inputs}
            x = self.project(current_inputs)

        return self.surrogate.predict(x, compute_derivatives)

    def evaluate_requirements(self, x: jax.Array, compute_derivatives: bool = False) -> dict[str, Any]:
        """
        Evaluates all registered requirements against a latent vector x.
        If compute_derivatives=True, JAX calculates the Jacobian of the residuals w.r.t x.
        """

        def _get_residuals(x_in):
            preds = self.evaluate(x_in)

            # Combine physical inputs and predicted outputs into a single dictionary
            full_dict = self.reconstruct(x_in)
            for i, p in enumerate(self.outputs):
                full_dict[p.name] = jnp.squeeze(preds.mean, axis=0)[i]  # type: ignore

            residuals = {}
            for req in self.requirements:
                req_eval = req.evaluate(vals_dict=full_dict)
                residuals[req.name] = req_eval.residual
            return residuals

        # Execute standard evaluation
        preds = self.evaluate(x)
        full_dict = self.reconstruct(x)
        for i, p in enumerate(self.outputs):
            full_dict[p.name] = jnp.squeeze(preds.mean, axis=0)[i]  # type: ignore

        jacobians = jax.jacrev(_get_residuals)(x) if compute_derivatives else {}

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
        domain: str = "latent",
        sampler: Optional[Any] = None,
        target_requirements: Optional[list[str]] = None,
        batch_size: int = 256,
    ) -> jax.Array:
        """
        Filters the dataset to find points that satisfy engineering requirements.
        Uses RandomSampler by default if none is provided.
        """
        req_names = target_requirements or [r.name for r in self.requirements]

        if sampler is None:
            # Default to scanning the dataset in random order
            sampler = RandomSampler(self.dataset)

        dataloader = self.get_dataloaders(batch_size=batch_size, sampler=sampler, shuffle=False)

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
        """Calculates a tight bounding box around the feasible points."""
        valid_points = self.sample_feasible(**kwargs)
        lower_bound = jnp.min(valid_points, axis=0) - padding
        upper_bound = jnp.max(valid_points, axis=0) + padding
        return lower_bound, upper_bound

    def _unpack_single_eval(
        self,
        x: jax.Array,
        surrogate_view: Optional[Surrogate] = None,
    ) -> tuple[SurrogateEvaluation, dict[str, jax.Array], Optional[dict[str, jax.Array]]]:
        """Evaluates a 1D latent point x and builds merged `full_means` and `full_vars` dicts."""
        s_model = self.surrogate if surrogate_view is None else surrogate_view
        preds = s_model.predict(x, compute_derivatives=False)

        mean_1d = jnp.squeeze(preds.mean, axis=0) if preds.mean.ndim == 2 else preds.mean
        full_means = self.reconstruct(x)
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
        """Non-negative deterministic penalty cost for DesignSpace.optimize (overridden in ActiveSpace)."""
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
        """
        Minimizes `objective_fn(preds, x, full_dict)` in unconstrained coordinates u in R^{D_free}
        via `LatentBijector` and `surrogate.freeze()`.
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
                        f"Unknown input parameter '{k}' in `initial_values`. "
                        f"Valid inputs: {list(init_inputs.keys())}"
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
            non_sep_input_names = {
                str(p.name) for p in self.inputs if str(p.name) not in axis_map
            }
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
        new_latents: jax.Array,
        augment_fn: Callable,
        fixed_values: Optional[dict[str, jax.Array]] = None,
    ) -> "DesignSpace":
        """
        Gathers ground truth data from the Oracle and appends it to the dataset's virtual overlay.
        Does NOT refit the models automatically.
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
        """
        Streams the current dataset to fine-tune the models.
        """
        train_dl, test_dl = self.get_dataloaders(batch_size=batch_size, **dataloader_kwargs)

        if manifold_epochs > 0:
            new_manifold = self.manifold.fit(train_dl, epochs=manifold_epochs, stop_fn=manifold_stop_fn)
        else:
            new_manifold = self.manifold

        if surrogate_epochs > 0:
            z_train_dl = LatentDataLoader(train_dl, new_manifold)
            z_test_dl = LatentDataLoader(test_dl, new_manifold)
            new_surrogate = self.surrogate.fit(
                z_train_dl, test_data=z_test_dl, epochs=surrogate_epochs, stop_fn=surrogate_stop_fn
            )
        else:
            new_surrogate = self.surrogate

        return eqx.tree_at(lambda s: (s.manifold, s.surrogate), self, (new_manifold, new_surrogate))

    def _discover_separable_axis_map(self) -> dict[str, tuple[int, float, float]]:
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
        latent_bounds: Optional[float | jax.Array | tuple[jax.Array, jax.Array]] = None
    ) -> LatentBijector:
        """
        Partitions active Requirements into:
        1. Hard coordinate eliminations & smooth box bijections (`LatentBijector`).
        2. Remaining soft / coupled / output `Requirements` evaluated inside the log-potential.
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
                req.is_hard
                and not req._is_custom_extractor
                and r_name not in output_names
                and r_name in axis_map
            )

            if not can_harden:
                if req.is_hard:
                    warnings.warn(
                        f"Requirement '{r_name}' has an infinte penalty applied but targets an output, coupled "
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
                z_b1 = _to_z(float(req.lower_bound)) if req.lower_bound is not None else (-jnp.inf if slope > 0 else jnp.inf)
                z_b2 = _to_z(float(req.upper_bound)) if req.upper_bound is not None else (jnp.inf if slope > 0 else -jnp.inf)
                z_lo, z_hi = (z_b1, z_b2) if slope > 0 else (z_b2, z_b1)

                lo_arr = lo_arr.at[k_ax].set(jnp.maximum(lo_arr[k_ax], z_lo))
                hi_arr = hi_arr.at[k_ax].set(jnp.minimum(hi_arr[k_ax], z_hi))
                if float(lo_arr[k_ax]) >= float(hi_arr[k_ax]):
                    raise ValueError(
                        f"Infeasible hard box bounds on '{r_name}' (latent z[{k_ax}] in [{lo_arr[k_ax]}, {hi_arr[k_ax]}])."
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
    """
    The advanced tier. Requires a probabilistic surrogate (e.g., SVGP, Deep Ensemble).
    Unlocks uncertainty quantification, Active Learning, and MCMC.
    """

    def evaluate(self, x: Optional[jax.Array] = None, compute_derivatives: bool = False) -> SurrogateEvaluation:
        preds = super().evaluate(x, compute_derivatives)
        if not preds.is_probabilistic:
            raise TypeError(f"Surrogate {type(self.surrogate).__name__} does not return variances.")
        return preds

    def domain_trust(self, x: Optional[jax.Array] = None, method: str = "exponential_trust", **kwargs) -> jax.Array:
        preds = self.evaluate(x)
        trust_fn = getattr(opt_funcs, method)
        return trust_fn(preds.variance, **kwargs)

    def evaluate_requirements(
        self, x: jax.Array, compute_derivatives: bool = False
    ) -> dict[str, RequirementEvaluation]:

        def _forward(x_in):
            preds = self.evaluate(x_in, compute_derivatives=False)

            full_means = self.reconstruct(x_in)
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
            (jac_res, jac_ll), (primals, results) = jax.jacrev(_forward, has_aux=True)(x)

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
            _, (primals, results) = _forward(x)

        return results

    def _get_explore_objective(self, target_quantity: str, method: str, maximize: bool, method_kwargs: dict):
        """Helper to construct the Active Learning objective without executing it."""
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
        """Active Learning execution via standard optimize loop."""
        if method_kwargs is None:
            method_kwargs = {}

        # Build the objective, then route it right back through our own optimizer!
        obj_fn = self._get_explore_objective(target_quantity, method, maximize, method_kwargs)
        return self.optimize(obj_fn, opt_vars, initial_values, opt_kwargs)

    def explore_boundaries(
        self,
        target_requirement: str,
        opt_vars: list[str],
        initial_values: Optional[dict[str, jax.Array]] = None,
        method: str = "binary_entropy",
        method_kwargs: Optional[dict] = None,
        opt_kwargs: Optional[dict] = None,
    ) -> dict[str, jax.Array]:
        """
        Active Learning for Constraint Mapping.
        Searches for specific probability contours (like maximum confusion at P=0.5).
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

        return self.optimize(boundary_objective, opt_vars, initial_values, opt_kwargs)

    def augment_data(
        self,
        augment_fn: Callable,
        new_latents: Optional[jax.Array] = None,
        target_quantity: Optional[str] = None,
        opt_vars: Optional[list[str]] = None,
        method: str = "ei",
        maximize: bool = True,
        fixed_values: Optional[dict[str, jax.Array]] = None,
        refit: bool = True,
        explore_kwargs: Optional[dict] = None,
        refit_kwargs: Optional[dict] = None,
    ) -> "ActiveSpace":
        """
        Closed-loop Active Learning step.
        If new_latents is None, automatically explores to find the optimal next point.
        """
        if new_latents is None:
            if target_quantity is None or opt_vars is None:
                raise ValueError("Must provide target_quantity and opt_vars if new_latents is None.")

            explore_kwargs = explore_kwargs or {}

            # 1. Run the Active Learning acquisition optimizer
            proposed_dict = self.explore(
                target_quantity=target_quantity,
                opt_vars=opt_vars,
                initial_values=fixed_values,
                method=method,
                maximize=maximize,
                **explore_kwargs,
            )

            # 2. Project the optimal physical parameters back into the latent space
            full_dict = {p.name: p.value for p in self.inputs}
            if fixed_values is not None:
                full_dict.update(fixed_values)
            full_dict.update(proposed_dict)
            new_latents = self.project(full_dict)

        # 3. Route through the base class for Oracle evaluation and dataset appending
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
        """
        Smooth solver log-potential <= 0 combining:
          1. Epistemic hull trust barriers (`Parameter.evaluate_log_trust`)
          2. Soft probabilistic & deterministic `Requirement` log-potentials
        """
        preds, full_means, full_vars = self._unpack_single_eval(x, surrogate_view=surrogate_view)
        if not preds.is_probabilistic or full_vars is None:
            raise TypeError(f"Surrogate {type(self.surrogate).__name__} does not return variances.")

        log_trust = jnp.array(0.0, dtype=preds.mean.dtype)
        for p in self.outputs:
            p_name = str(p.name)
            if p_name in full_vars:
                log_trust = log_trust + p.evaluate_log_trust(full_vars[p_name])

        wanted = (
            set(soft_req_names)
            if soft_req_names is not None
            else {str(r.name) for r in self.requirements}
        )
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
        """Probabilistic + epistemic-trust penalty cost (>= 0) for ActiveSpace.optimize / explore."""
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
        method: Literal["dataset", "importance", "mcmc"] = "dataset",
        domain: Literal["latent", "primal"] = "latent",
        key: Optional[jax.Array] = None,
        extra_requirements: Sequence[Requirement] = (),
        fixed_latent: Optional[dict[int, float]] = None,
        prior_scales: Optional[jax.Array] = None,
        num_warmup: int = 300,
        num_chains: int = 4,
        init_pool_size: int = 16_384,
        **kwargs,
    ) -> jax.Array | dict[str, jax.Array]:
        """
        Bayesian inverse-design sampler over feasible latent/primal geometries & operating states:
          - `method="dataset"`: Filters empirical dataset rows via `DesignSpace.sample_feasible`.
          - `method="importance"`: Vectorized GPU prior/bijector screen + exact log-weight resampling (~50 ms).
          - `method="mcmc"`: Warm-started multi-chain BlackJAX NUTS over `LatentBijector` + `FrozenSVGPR`.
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
        lp_chunks = [
            batched_lp_fn(u_pool[s : s + 4096]) for s in range(0, init_pool_size, 4096)
        ]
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
        (_, tuned_params), _ = adapt.run(warmup_key, top_u_seeds[0], num_steps=num_warmup)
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
