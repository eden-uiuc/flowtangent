from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Mapping, Sequence

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
from scipy.interpolate import CubicSpline, make_smoothing_spline

try:
    with np.errstate(all="ignore"):
        import warnings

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

ErrorMetric = Literal["nrmse", "mae", "rmse", "rel_rmse"]


# --- Helper / Report Classes ---


@dataclass
class SweepC2Metrics:
    odd_even_mae: float | None
    odd_even_p50: float | None
    odd_even_p90: float | None
    smoothing_mae: dict[float, float]
    smoothing_med_d2: dict[float, float]
    smoothing_p95_d2: dict[float, float]
    n_trajectories: int


@dataclass
class ManifoldComplexityReport:
    bin_centers: np.ndarray
    semivariance: dict[str, np.ndarray]
    lipschitz_values: dict[str, np.ndarray]
    lipschitz_p95: dict[str, float]
    k_neighbors: int
    n_bins: int
    sweep_c2: dict[str, SweepC2Metrics] | None = None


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


@dataclass
class BinnedSlice:
    edges: np.ndarray  # (n_bins + 1,)
    centers: np.ndarray  # (n_bins,) arithmetic or geometric
    counts: np.ndarray  # (n_bins,) sample count per bin
    is_log: bool
    metrics: dict[ErrorMetric, np.ndarray]  # metric -> (output_dim, n_bins)


@dataclass
class SlicingReport:
    target_names: list[str]
    slices: dict[str, BinnedSlice]
    calibration: CalibrationReport


# --- Internal Sweep C^2 Helper ---


def _compute_sweep_c2_for_target(
    sweep_np: np.ndarray,
    group_np: np.ndarray,
    y_np: np.ndarray,
    lams: Sequence[float],
    min_pts: int = 12,
    max_trajectories: int = 2_000,
) -> SweepC2Metrics:
    """Along-sweep C^2 odd-from-even spline & smoothing-spline curvature diagnostics."""
    order_g = np.argsort(group_np, kind="mergesort")
    g_sorted = group_np[order_g]
    s_sorted = sweep_np[order_g]
    y_sorted = y_np[order_g]

    splits = np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(y_sorted)]])

    spans = [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_pts]
    if len(spans) > max_trajectories:
        step = len(spans) // max_trajectories
        spans = spans[::step][:max_trajectories]

    odd_errs: list[np.ndarray] = []
    lam_errs: dict[float, list[np.ndarray]] = {float(lam): [] for lam in lams}
    lam_curvs: dict[float, list[float]] = {float(lam): [] for lam in lams}
    used_traj = 0

    for s, e in spans:
        xs = s_sorted[s:e]
        ys = y_sorted[s:e]
        t_ord = np.argsort(xs)
        xs, ys = xs[t_ord], ys[t_ord]
        xs_u, u_idx = np.unique(np.round(xs, 6), return_index=True)
        if len(xs_u) < min_pts:
            continue
        xs, ys = xs[u_idx], ys[u_idx]
        used_traj += 1

        # 1. Held-out odd points predicted by C^2 natural cubic spline on even points
        even_x, even_y = xs[::2], ys[::2]
        odd_x, odd_y = xs[1::2], ys[1::2]
        in_bounds = (odd_x > even_x[0]) & (odd_x < even_x[-1])
        if len(even_x) >= 6 and np.any(in_bounds):
            cs = CubicSpline(even_x, even_y, bc_type="natural")
            odd_errs.append(np.abs(odd_y[in_bounds] - cs(odd_x[in_bounds])))

        # 2. Penalized C^2 smoothing spline across lambda values
        for lam in lams:
            lam_f = float(lam)
            sp = make_smoothing_spline(xs, ys, lam=lam_f)
            lam_errs[lam_f].append(np.abs(ys - sp(xs)))
            lam_curvs[lam_f].append(float(np.max(np.abs(sp(xs, nu=2)))))

    if odd_errs:
        oe_cat = np.concatenate(odd_errs)
        oe_mae = float(np.mean(oe_cat))
        oe_p50, oe_p90 = [float(v) for v in np.percentile(oe_cat, [50, 90])]
    else:
        oe_mae = oe_p50 = oe_p90 = None

    s_mae: dict[float, float] = {}
    s_med_d2: dict[float, float] = {}
    s_p95_d2: dict[float, float] = {}
    for lam in lams:
        lam_f = float(lam)
        if lam_errs[lam_f]:
            err_cat = np.concatenate(lam_errs[lam_f])
            s_mae[lam_f] = float(np.mean(err_cat))
            med_c, p95_c = np.percentile(lam_curvs[lam_f], [50, 95])
            s_med_d2[lam_f] = float(med_c)
            s_p95_d2[lam_f] = float(p95_c)
        else:
            s_mae[lam_f] = np.nan
            s_med_d2[lam_f] = np.nan
            s_p95_d2[lam_f] = np.nan

    return SweepC2Metrics(
        odd_even_mae=oe_mae,
        odd_even_p50=oe_p50,
        odd_even_p90=oe_p90,
        smoothing_mae=s_mae,
        smoothing_med_d2=s_med_d2,
        smoothing_p95_d2=s_p95_d2,
        n_trajectories=used_traj,
    )


# --- Diagnostic Functions ---


def compute_manifold_complexity(
    Z: jax.Array,
    targets: jax.Array | dict[str, jax.Array],
    num_bins: int = 50,
    k_neighbors: int = 5,
    max_samples: int = 8192,
    key: jax.Array | None = None,
    sweep_values: jax.Array | np.ndarray | None = None,
    sweep_group_ids: jax.Array | np.ndarray | None = None,
    c2_lambdas: Sequence[float] = (1e-6, 1e-4, 1e-2),
) -> ManifoldComplexityReport:
    """Empirical variogram, k-NN local Lipschitz, and optional 1D along-sweep C^2 check."""
    Z = jnp.atleast_2d(Z)
    if not isinstance(targets, dict):
        targets = {"target": targets}
    targets_jax = {name: jnp.asarray(y).ravel() for name, y in targets.items()}

    N = Z.shape[0]
    sub_idx_np: np.ndarray | None = None
    if N > max_samples:
        rng = jax.random.PRNGKey(0) if key is None else key
        idx = jax.random.choice(rng, N, shape=(max_samples,), replace=False)
        sub_idx_np = np.asarray(idx)
        Z = Z[idx]
        targets_jax = {name: y[idx] for name, y in targets_jax.items()}
        N = max_samples

    Z_sq = jnp.sum(Z**2, axis=1)
    dist_sq = Z_sq[:, None] + Z_sq[None, :] - 2.0 * (Z @ Z.T)
    Z_dist = jnp.sqrt(jnp.clip(dist_sq, min=1e-12))

    triu_i, triu_j = jnp.triu_indices(N, k=1)
    dists_flat = Z_dist[triu_i, triu_j]

    max_dist = jnp.percentile(dists_flat, 98.0)
    bins = jnp.linspace(0.0, max_dist, num_bins + 1)
    bin_centers = 0.5 * (bins[1:] + bins[:-1])

    bin_idx = jnp.digitize(dists_flat, bins) - 1
    valid_mask = (bin_idx >= 0) & (bin_idx < num_bins)
    valid_w = valid_mask.astype(dists_flat.dtype)
    safe_idx = jnp.where(valid_mask, bin_idx, 0)
    bin_counts = jnp.bincount(safe_idx, weights=valid_w, length=num_bins)

    Z_dist_no_self = jnp.where(jnp.eye(N, dtype=bool), jnp.inf, Z_dist)
    nn_indices = jnp.argsort(Z_dist_no_self, axis=1)[:, :k_neighbors]
    row_idx = jnp.arange(N)[:, None]
    local_dz = Z_dist[row_idx, nn_indices]

    semivariance: dict[str, np.ndarray] = {}
    lip_vals: dict[str, np.ndarray] = {}
    lip_p95: dict[str, float] = {}

    for name, y in targets_jax.items():
        gamma_flat = 0.5 * (y[triu_i] - y[triu_j]) ** 2
        gamma_sums = jnp.bincount(safe_idx, weights=gamma_flat * valid_w, length=num_bins)
        semivariance[name] = np.asarray(jnp.where(bin_counts > 0, gamma_sums / bin_counts, jnp.nan))

        local_dy = jnp.abs(y[:, None] - y[nn_indices])
        grads = np.asarray((local_dy / local_dz).ravel())
        lip_vals[name] = grads
        lip_p95[name] = float(np.percentile(grads, 95.0))

    sweep_c2: dict[str, SweepC2Metrics] | None = None
    if sweep_values is not None and sweep_group_ids is not None:
        s_np = np.asarray(sweep_values, dtype=np.float64).ravel()
        g_np = np.asarray(sweep_group_ids).ravel()
        sweep_c2 = {
            name: _compute_sweep_c2_for_target(
                s_np, g_np, np.asarray(y_full, dtype=np.float64).ravel(), c2_lambdas
            )
            for name, y_full in targets.items()
        }

    return ManifoldComplexityReport(
        bin_centers=np.asarray(bin_centers),
        semivariance=semivariance,
        lipschitz_values=lip_vals,
        lipschitz_p95=lip_p95,
        k_neighbors=k_neighbors,
        n_bins=num_bins,
        sweep_c2=sweep_c2,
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


def _unpack_eval(preds) -> tuple[jax.Array, jax.Array | None]:
    """Unpack mean (required) and variance (optional for deterministic models) as 2D arrays."""
    if isinstance(preds, (jax.Array, np.ndarray)):
        mean, var = preds, None
    else:
        mean = getattr(preds, "mean", getattr(preds, "means", None))
        var = getattr(preds, "variance", getattr(preds, "variances", None))

    if mean is None:
        raise TypeError("Expected SurrogateEvaluation (or array) with a non-None mean(s) field.")

    mean_arr = jnp.asarray(mean)
    mean_2d = mean_arr[:, None] if mean_arr.ndim == 1 else mean_arr

    if var is None:
        return mean_2d, None

    var_arr = jnp.asarray(var)
    var_2d = var_arr[:, None] if var_arr.ndim == 1 else var_arr
    return mean_2d, var_2d


def evaluate_calibration(
    preds_or_surrogate,
    test_y: jax.Array,
    test_x: jax.Array | None = None,
    target_names: Sequence[str] | None = None,
    num_cal_bins: int = 100,
    max_scoring_samples: int = 25_000,
) -> CalibrationReport:
    """Compute accuracy and (when probabilistic) UQ calibration metrics per output channel."""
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
    std_np = (
        np.sqrt(np.maximum(np.asarray(var_2d, dtype=np.float64), 0.0))
        if var_2d is not None
        else None
    )
    y_np = np.asarray(y_2d, dtype=np.float64)

    rng = np.random.default_rng(0)
    score_idx = (
        rng.choice(n_samples, size=max_scoring_samples, replace=False)
        if n_samples > max_scoring_samples
        else slice(None)
    )

    results: dict[str, OutputCalibration] = {}
    ch_prob = getattr(preds, "channel_is_probabilistic", None)

    for i, name in enumerate(names):
        yp, yt = mean_np[:, i], y_np[:, i]

        # 1. Always compute deterministic accuracy metrics first
        resid = yp - yt
        mae = float(np.mean(np.abs(resid)))
        rmse = float(np.sqrt(np.mean(resid**2)))
        y_std_global = max(float(np.std(yt)), 1e-12)
        nrmse = rmse / y_std_global
        r2 = float(1.0 - np.sum(resid**2) / max(np.sum((yt - np.mean(yt)) ** 2), 1e-16))

        # 2. Short-circuit UQ metrics if model or channel is deterministic
        ys = std_np[:, i] if std_np is not None else None
        is_det_channel = (
            ys is None
            or (ch_prob is not None and not ch_prob[i])
            or (not np.any(ys > 1e-12))
        )
        if is_det_channel:
            results[name] = OutputCalibration(mae=mae, rmse=rmse, nrmse=nrmse, r2=r2)
            continue

        # 3. Probabilistic UQ calibration & proper scoring rules
        safe_std = np.maximum(ys, 1e-12)
        z_var = float(np.var(resid / safe_std))

        if _HAS_UCT:
            cal = uct.metrics.get_all_average_calibration(yp, safe_std, yt, num_bins=num_cal_bins, verbose=False)
            sharp = uct.metrics.get_all_sharpness_metrics(safe_std, verbose=False)
            scores = uct.metrics.get_all_scoring_rule_metrics(
                yp[score_idx],
                safe_std[score_idx],
                yt[score_idx],
                resolution=99,
                scaled=True,
                verbose=False,
            )
            exp_p, obs_p = uct.metrics_calibration.get_proportion_lists_vectorized(
                yp, safe_std, yt, num_bins=num_cal_bins, prop_type="interval"
            )
            results[name] = OutputCalibration(
                mae=mae,
                rmse=rmse,
                nrmse=nrmse,
                r2=r2,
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
            exp_p = np.linspace(0.0, 1.0, num_cal_bins)
            z_crit = np.asarray(jnp.sqrt(2.0) * jsp.erfinv(jnp.clip(exp_p, 0.0, 1.0 - 1e-7)))
            abs_z = np.abs(resid / safe_std)[:, None]
            obs_p = np.mean(abs_z <= z_crit[None, :], axis=0)
            obs_p[0], obs_p[-1] = 0.0, 1.0

            diff_p = np.abs(exp_p - obs_p)
            nll = float(
                np.mean(0.5 * np.log(2.0 * np.pi * safe_std**2) + 0.5 * (resid / safe_std) ** 2)
            )
            results[name] = OutputCalibration(
                mae=mae,
                rmse=rmse,
                nrmse=nrmse,
                r2=r2,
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

    mean_2d, _ = _unpack_eval(preds)
    x_2d = jnp.atleast_2d(test_x)
    y_2d = jnp.asarray(test_y)
    if y_2d.ndim == 1:
        y_2d = y_2d[:, None]

    n_pts, out_dim = y_2d.shape
    t_names = list(target_names) if target_names is not None else [f"y_{i}" for i in range(out_dim)]
    log_set = set(log_features)

    if slice_features is None:
        slice_features = {f"x_{j}": x_2d[:, j] for j in range(x_2d.shape[1])}

    resid_T = (mean_2d - y_2d).T
    abs_err_T = jnp.abs(resid_T)
    sq_err_T = resid_T**2
    safe_denom_T = jnp.maximum(jnp.abs(y_2d.T), rel_eps)
    sq_rel_T = (resid_T / safe_denom_T) ** 2
    y_global_std = jnp.maximum(jnp.std(y_2d, axis=0), 1e-12)[:, None]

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
        in_range = (f >= edges[0]) & (f <= edges[-1])
        in_range_w = in_range.astype(mean_2d.dtype)
        raw_idx = jnp.searchsorted(edges, f, side="right") - 1
        bin_idx = jnp.where(in_range, jnp.clip(raw_idx, 0, k_intervals - 1), 0)

        counts = jnp.bincount(bin_idx, weights=in_range_w, length=k_intervals)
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
    "SweepC2Metrics",
    "ManifoldComplexityReport",
    "CliffPair",
    "CliffReport",
    "OutputCalibration",
    "CalibrationReport",
    "BinnedSlice",
    "SlicingReport",
    "compute_manifold_complexity",
    "find_top_cliffs",
    "evaluate_calibration",
    "evaluate_sliced_errors",
]