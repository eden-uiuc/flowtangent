import warnings
from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

try:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=SyntaxWarning,
            module=r"uncertainty_toolbox(\..*)?",
        )
        import uncertainty_toolbox as uct
    _HAS_UCT = True
except ImportError:
    _HAS_UCT = False

# --- Helper Classes ---

@dataclass
class ManifoldComplexityReport:
    bin_centers: np.ndarray
    semivariance: dict[str, np.ndarray]
    lipschitz_values: dict[str, np.ndarray]
    lipschitz_p95: dict[str, float]
    k_neighbors: int
    n_bins: int

@dataclass
class CliffPair:

    idx_a: int
    idx_b: int
    z_a: np.ndarray
    z_b: np.ndarray
    y_a: float
    y_b: float
    delta_z: float
    delta_y: float
    gradient: float

@dataclass
class CliffReport:
    cliffs: dict[str, list[CliffPair]]
    min_dist: float

@dataclass
class OutputCalibration:
    mae: float
    rmse: float
    nrmse: float
    r2: float
    # None when evaluating deterministic surrogates (e.g. standalone PCESurrogate)
    z_score_variance: float | None = None
    rms_cal: float | None = None
    ma_cal: float | None = None
    miscal_area: float | None = None
    sharpness: float | None = None
    nll: float | None = None
    crps: float | None = None
    interval_score: float | None = None
    expected_props: np.ndarray | None = None
    observed_props: np.ndarray | None = None

@dataclass
class CalibrationReport:
    outputs: dict[str, OutputCalibration]
    backend: str

ErrorMetric = Literal["nrmse", "mae", "rmse", "rel_rmse"]

@dataclass
class BinnedSlice:
    edges: np.ndarray                     # (n_bins + 1,)
    centers: np.ndarray                   # (n_bins,) arithmetic or geometric
    counts: np.ndarray                    # (n_bins,) sample count per bin
    is_log: bool
    metrics: dict[ErrorMetric, np.ndarray]  # metric -> (output_dim, n_bins)


@dataclass
class SlicingReport:
    target_names: list[str]
    slices: dict[str, BinnedSlice]
    calibration: CalibrationReport

# --- Diagnostic Functions ---

def compute_manifold_complexity(
    Z: jax.Array,
    targets: jax.Array | dict[str, jax.Array],
    num_bins: int = 50,
    k_neighbors: int = 5,
    max_samples: int = 8192,
    key: jax.Array | None = None,
) -> ManifoldComplexityReport:
    """Empirical variogram and k-NN local Lipschitz calculator."""
    Z = jnp.atleast_2d(Z)
    if not isinstance(targets, dict):
        targets = {"target": targets}

    # Subsample automatically if N exceeds pairwise memory budget
    N = Z.shape[0]
    if N > max_samples:
        rng = jax.random.PRNGKey(0) if key is None else key
        idx = jax.random.choice(rng, N, shape=(max_samples,), replace=False)
        Z = Z[idx]
        targets = {name: jnp.asarray(y)[idx] for name, y in targets.items()}
        N = max_samples

    Z_sq = jnp.sum(Z**2, axis=1)
    dist_sq = Z_sq[:, None] + Z_sq[None, :] - 2.0 * (Z @ Z.T)
    Z_dist = jnp.sqrt(jnp.clip(dist_sq, min=1e-12))

    triu_i, triu_j = jnp.triu_indices(N, k=1)
    dists_flat = Z_dist[triu_i, triu_j]

    max_dist = jnp.percentile(dists_flat, 98.0)
    bins = jnp.linspace(0.0, max_dist, num_bins + 1)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])

    # Vectorized bin assignment via bincount (replaces Python for-loop)
    bin_idx = jnp.digitize(dists_flat, bins) - 1  # 0 .. num_bins-1 in-range
    valid_mask = (bin_idx >= 0) & (bin_idx < num_bins)
    valid_w = valid_mask.astype(dists_flat.dtype)
    safe_idx = jnp.where(valid_mask, bin_idx, 0)
    bin_counts = jnp.bincount(safe_idx, weights=valid_w, length=num_bins)

    # Nearest neighbors computed once in latent space for all target series
    Z_dist_no_self = jnp.where(jnp.eye(N, dtype=bool), jnp.inf, Z_dist)
    nn_indices = jnp.argsort(Z_dist_no_self, axis=1)[:, :k_neighbors]
    row_idx = jnp.arange(N)[:, None]
    local_dz = Z_dist[row_idx, nn_indices]

    semivariance, lip_vals, lip_p95 = {}, {}, {}
    for name, y_raw in targets.items():
        y = jnp.asarray(y_raw).ravel()
        gamma_flat = 0.5 * (y[triu_i] - y[triu_j]) ** 2
        gamma_sums = jnp.bincount(safe_idx, weights=gamma_flat * valid_mask, length=num_bins)
        semivariance[name] = np.asarray(
            jnp.where(bin_counts > 0, gamma_sums / bin_counts, jnp.nan)
        )

        local_dy = jnp.abs(y[:, None] - y[nn_indices])
        grads = np.asarray((local_dy / local_dz).ravel())
        lip_vals[name] = grads
        lip_p95[name] = float(np.percentile(grads, 95.0))

    return ManifoldComplexityReport(
        bin_centers=np.asarray(bin_centers),
        semivariance=semivariance,
        lipschitz_values=lip_vals,
        lipschitz_p95=lip_p95,
        k_neighbors=k_neighbors,
        n_bins=num_bins,
    )

def find_top_cliffs(
    Z: jax.Array,
    targets: jax.Array | dict[str, jax.Array],
    top_n: int = 3,
    min_dist: float = 1e-5,
    max_samples: int = 8192,
    key: jax.Array | None = None,
) -> CliffReport:
    """Find point pairs with the steepest secant slopes |y_i - y_j| / ||z_i - z_j||_2."""
    Z = jnp.atleast_2d(Z)
    if not isinstance(targets, dict):
        targets = {"target": targets}

    n_orig = Z.shape[0]
    if n_orig > max_samples:
        rng = jax.random.PRNGKey(0) if key is None else key
        sub_idx = jax.random.choice(rng, n_orig, shape=(max_samples,), replace=False)
        Z_sub = Z[sub_idx]
        targets_sub = {k: jnp.asarray(v).ravel()[sub_idx] for k, v in targets.items()}
        orig_indices = np.asarray(sub_idx)
    else:
        Z_sub = Z
        targets_sub = {k: jnp.asarray(v).ravel() for k, v in targets.items()}
        orig_indices = np.arange(n_orig)

    z_sq = jnp.sum(Z_sub**2, axis=1)
    dist_sq = z_sq[:, None] + z_sq[None, :] - 2.0 * (Z_sub @ Z_sub.T)
    z_dist = jnp.sqrt(jnp.clip(dist_sq, min=0.0))

    # Upper triangle only, excluding duplicate/coincident coordinates below min_dist
    valid_mask = jnp.triu(z_dist >= min_dist, k=1)
    n_valid = int(jnp.sum(valid_mask))
    if n_valid == 0:
        raise ValueError(f"No point pairs found with latent distance >= {min_dist}.")

    k_eff = min(top_n, n_valid)
    z_np = np.asarray(Z_sub)
    dist_np = np.asarray(z_dist)

    cliffs_by_target: dict[str, list[CliffPair]] = {}
    for name, y_arr in targets_sub.items():
        y_diff_abs = jnp.abs(y_arr[:, None] - y_arr[None, :])
        safe_dist = jnp.where(valid_mask, z_dist, 1.0)
        grads = jnp.where(valid_mask, y_diff_abs / safe_dist, -jnp.inf)

        # Linear-time top-k selection instead of full O(N^2 log N^2) argsort
        top_grads, flat_idx = jax.lax.top_k(grads.ravel(), k_eff)
        rows, cols = jnp.unravel_index(flat_idx, grads.shape)

        y_np = np.asarray(y_arr)
        pairs: list[CliffPair] = []
        for r, c, g in zip(np.asarray(rows), np.asarray(cols), np.asarray(top_grads)):
            r_i, c_i = int(r), int(c)
            pairs.append(
                CliffPair(
                    idx_a=int(orig_indices[r_i]),
                    idx_b=int(orig_indices[c_i]),
                    z_a=z_np[r_i],
                    z_b=z_np[c_i],
                    y_a=float(y_np[r_i]),
                    y_b=float(y_np[c_i]),
                    delta_z=float(dist_np[r_i, c_i]),
                    delta_y=float(y_np[c_i] - y_np[r_i]),
                    gradient=float(g),
                )
            )
        cliffs_by_target[name] = pairs

    return CliffReport(cliffs=cliffs_by_target, min_dist=min_dist)

def _unpack_eval(preds) -> tuple[jax.Array, jax.Array]:
    """Handle both singular (mean/variance) and plural (means/variances) evaluation fields."""
    mean = getattr(preds, "mean", getattr(preds, "means", None))
    var = getattr(preds, "variance", getattr(preds, "variances", None))
    if mean is None or var is None:
        raise TypeError("Expected SurrogateEvaluation with mean(s) and variance(s) fields.")
    mean_2d = mean[:, None] if mean.ndim == 1 else mean
    var_2d = var[:, None] if var.ndim == 1 else var
    return mean_2d, var_2d

def evaluate_calibration(
    preds_or_surrogate,
    test_y: jax.Array,
    test_x: jax.Array | None = None,
    target_names: Sequence[str] | None = None,
    num_cal_bins: int = 100,
    max_scoring_samples: int = 25_000,
) -> CalibrationReport:
    """Compute accuracy and UQ calibration metrics per output channel."""
    if hasattr(preds_or_surrogate, "predict"):
        if test_x is None:
            raise ValueError("test_x is required when passing a Surrogate instance.")
        preds = preds_or_surrogate.predict(test_x, compute_derivatives=False)
    else:
        preds = preds_or_surrogate

    mean_2d, var_2d = _unpack_eval(preds)
    y_2d = jnp.asarray(test_y)
    if y_2d.ndim == 1:
        y_2d = y_2d[:, None]

    n_samples, out_dim = y_2d.shape
    names = list(target_names) if target_names is not None else [f"y_{i}" for i in range(out_dim)]
    if len(names) != out_dim:
        raise ValueError(f"Expected {out_dim} target_names, got {len(names)}.")

    mean_np = np.asarray(mean_2d, dtype=np.float64)
    std_np = np.sqrt(np.maximum(np.asarray(var_2d, dtype=np.float64), 0.0))
    y_np = np.asarray(y_2d, dtype=np.float64)

    # Subsample index for O(N * resolution) quantile scoring rules on large test sets
    rng = np.random.default_rng(0)
    score_idx = (
        rng.choice(n_samples, size=max_scoring_samples, replace=False)
        if n_samples > max_scoring_samples
        else slice(None)
    )

    results: dict[str, OutputCalibration] = {}
    for i, name in enumerate(names):
        yp, ys, yt = mean_np[:, i], std_np[:, i], y_np[:, i]
        resid = yp - yt
        mae = float(np.mean(np.abs(resid)))
        rmse = float(np.sqrt(np.mean(resid**2)))
        y_std_global = max(float(np.std(yt)), 1e-12)
        nrmse = rmse / y_std_global
        r2 = float(1.0 - np.sum(resid**2) / max(np.sum((yt - np.mean(yt)) ** 2), 1e-16))

        # Guard against zero-variance deterministic surrogates
        if not np.any(ys > 1e-12):
            results[name] = OutputCalibration(mae=mae, rmse=rmse, nrmse=nrmse, r2=r2)
            continue

        safe_std = np.maximum(ys, 1e-12)
        z_var = float(np.var(resid / safe_std))

        if _HAS_UCT:
            cal = uct.metrics.get_all_average_calibration(
                yp, safe_std, yt, num_bins=num_cal_bins, verbose=False
            )
            sharp = uct.metrics.get_all_sharpness_metrics(safe_std, verbose=False)
            scores = uct.metrics.get_all_scoring_rule_metrics(
                yp[score_idx], safe_std[score_idx], yt[score_idx],
                resolution=99, scaled=True, verbose=False,
            )
            exp_p, obs_p = uct.metrics_calibration.get_proportion_lists_vectorized(
                yp, safe_std, yt, num_bins=num_cal_bins, prop_type="interval"
            )
            results[name] = OutputCalibration(
                mae=mae, rmse=rmse, nrmse=nrmse, r2=r2,
                z_score_variance=z_var,
                rms_cal=float(cal["rms_cal"]),
                ma_cal=float(cal["ma_cal"]),
                miscal_area=float(cal["miscal_area"]),
                sharpness=float(sharp["sharp"]),
                nll=float(scores["nll"]),
                crps=float(scores["crps"]),
                interval_score=float(scores["interval"]),
                expected_props=np.asarray(exp_p),
                observed_props=np.asarray(obs_p),
            )
        else:
            # Native JAX/NumPy fallback for centered Gaussian intervals
            exp_p = np.linspace(0.0, 1.0, num_cal_bins)
            # Centered interval p corresponds to |z| <= sqrt(2) * erfinv(p)
            z_crit = np.asarray(
                jnp.sqrt(2.0) * jax.lax.erf_inv(jnp.clip(exp_p, 0.0, 1.0 - 1e-7))
            )
            abs_z = np.abs(resid / safe_std)[:, None]
            obs_p = np.mean(abs_z <= z_crit[None, :], axis=0)
            obs_p[0], obs_p[-1] = 0.0, 1.0

            diff_p = np.abs(exp_p - obs_p)
            nll = float(np.mean(0.5 * np.log(2.0 * np.pi * safe_std**2) + 0.5 * (resid / safe_std) ** 2))
            results[name] = OutputCalibration(
                mae=mae, rmse=rmse, nrmse=nrmse, r2=r2,
                z_score_variance=z_var,
                rms_cal=float(np.sqrt(np.mean(diff_p**2))),
                ma_cal=float(np.mean(diff_p)),
                miscal_area=float(np.trapezoid(diff_p, exp_p)),
                sharpness=float(np.sqrt(np.mean(safe_std**2))),
                nll=nll,
                expected_props=exp_p,
                observed_props=obs_p,
            )

    return CalibrationReport(
        outputs=results,
        backend="uncertainty-toolbox" if _HAS_UCT else "native",
    )

def evaluate_sliced_errors(
    preds_or_surrogate,
    test_x: jax.Array,
    test_y: jax.Array,
    slice_features: Mapping[str, jax.Array] | None = None,
    slice_bins: Mapping[str, jax.Array | np.ndarray] | None = None,
    target_names: Sequence[str] | None = None,
    log_features: set[str] | Sequence[str] = (),
    n_bins: int = 20,
    rel_eps: float = 1e-3,
) -> SlicingReport:
    """Compute binned NRMSE, MAE, RMSE, and Relative RMSE across arbitrary slice variables."""
    if hasattr(preds_or_surrogate, "predict"):
        preds = preds_or_surrogate.predict(test_x, compute_derivatives=False)
    else:
        preds = preds_or_surrogate

    mean_2d, var_2d = _unpack_eval(preds)
    x_2d = jnp.atleast_2d(test_x)
    y_2d = jnp.asarray(test_y)
    if y_2d.ndim == 1:
        y_2d = y_2d[:, None]

    n_pts, out_dim = y_2d.shape
    t_names = list(target_names) if target_names is not None else [f"y_{i}" for i in range(out_dim)]
    log_set = set(log_features)

    if slice_features is None:
        slice_features = {f"x_{j}": x_2d[:, j] for j in range(x_2d.shape[1])}

    # Precompute pointwise error arrays once: shape (O, N)
    resid_T = (mean_2d - y_2d).T
    abs_err_T = jnp.abs(resid_T)
    sq_err_T = resid_T**2
    safe_denom_T = jnp.maximum(jnp.abs(y_2d.T), rel_eps)
    sq_rel_T = (resid_T / safe_denom_T) ** 2
    y_global_std = jnp.maximum(jnp.std(y_2d, axis=0), 1e-12)[:, None]  # (O, 1)

    slices_out: dict[str, BinnedSlice] = {}
    for feat_name, f_raw in slice_features.items():
        f = jnp.asarray(f_raw).ravel()
        if f.shape[0] != n_pts:
            raise ValueError(f"Feature '{feat_name}' has length {f.shape[0]}, expected {n_pts}.")

        is_log = feat_name in log_set
        if slice_bins is not None and feat_name in slice_bins:
            edges = jnp.asarray(slice_bins[feat_name])
        elif is_log:
            f_pos = jnp.where(f > 0, f, jnp.inf)
            f_min = jnp.min(f_pos)
            f_max = jnp.max(jnp.where(jnp.isfinite(f), f, -jnp.inf))
            edges = jnp.logspace(jnp.log10(f_min), jnp.log10(f_max), n_bins + 1)
        else:
            edges = jnp.linspace(jnp.min(f), jnp.max(f), n_bins + 1)

        k_intervals = edges.shape[0] - 1
        # Closed interval [edges[0], edges[-1]] so exact lower-bound points are never dropped
        in_range = (f >= edges[0]) & (f <= edges[-1])
        in_range_w = in_range.astype(mean_2d.dtype)
        raw_idx = jnp.searchsorted(edges, f, side="right") - 1
        bin_idx = jnp.where(in_range, jnp.clip(raw_idx, 0, k_intervals - 1), 0)

        counts = jnp.bincount(bin_idx, weights=in_range_w, length=k_intervals)  # (K,)
        safe_counts = jnp.where(counts > 0, counts, 1.0)

        def _bin_mean(vals_on: jax.Array) -> jax.Array:
            sums = jax.vmap(
                lambda row: jnp.bincount(bin_idx, weights=row * in_range_w, length=k_intervals)
            )(vals_on)
            return jnp.where(counts[None, :] > 0, sums / safe_counts[None, :], jnp.nan)

        mae_bins = _bin_mean(abs_err_T)
        rmse_bins = jnp.sqrt(_bin_mean(sq_err_T))
        nrmse_bins = rmse_bins / y_global_std
        rel_rmse_bins = jnp.sqrt(_bin_mean(sq_rel_T))

        edges_np = np.asarray(edges)
        centers_np = (
            np.sqrt(edges_np[:-1] * edges_np[1:])
            if is_log
            else 0.5 * (edges_np[:-1] + edges_np[1:])
        )

        slices_out[feat_name] = BinnedSlice(
            edges=edges_np,
            centers=centers_np,
            counts=np.asarray(counts),
            is_log=is_log,
            metrics={
                "nrmse": np.asarray(nrmse_bins),
                "mae": np.asarray(mae_bins),
                "rmse": np.asarray(rmse_bins),
                "rel_rmse": np.asarray(rel_rmse_bins),
            },
        )

    cal_report = evaluate_calibration(preds, y_2d, target_names=t_names)
    return SlicingReport(target_names=t_names, slices=slices_out, calibration=cal_report)

__all__ = [
    "compute_manifold_complexity",
    "find_top_cliffs",
    "evaluate_calibration",
    "evaluate_sliced_errors",
]
