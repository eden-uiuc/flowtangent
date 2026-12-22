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
    r"""Sweep-level second-derivative and odd-even regularity metrics for diagnostic reporting.

    Captures finite-difference trajectory smoothness across angle-of-attack or
    parameter sweeps to flag numerical noise, stall transitions, and grid-step
    artifacts before surrogate training.

    ### Mathematical Formulation
    For consecutive sweep samples $y_k$, the odd-even residual measures local
    alternation, while discrete second differences approximate curvature:

    $$\Delta^2 y_k = y_{k+1} - 2y_k + y_{k-1}$$

    ### Usage Example
    ```python
    metrics = SweepC2Metrics(
        odd_even_mae=1.2e-3,
        odd_even_p50=9.0e-4,
        odd_even_p90=2.8e-3,
        smoothing_mae={0.1: 8.0e-4},
        smoothing_med_d2={0.1: 1.5e-4},
        smoothing_p95_d2={0.1: 1.1e-3},
        n_trajectories=1400,
    )
    ```

    Attributes:
        odd_even_mae (float | None): Mean absolute odd-even sweep residual, or ``None`` if unavailable.
        odd_even_p50 (float | None): Median (50th percentile) odd-even residual, or ``None``.
        odd_even_p90 (float | None): 90th percentile odd-even residual, or ``None``.
        smoothing_mae (dict[float, float]): Mapping from smoothing weight to post-smoothing MAE.
        smoothing_med_d2 (dict[float, float]): Mapping from smoothing weight to median second difference.
        smoothing_p95_d2 (dict[float, float]): Mapping from smoothing weight to 95th-percentile second difference.
        n_trajectories (int): Number of sweep trajectories aggregated into the metrics.
    """

    odd_even_mae: float | None
    odd_even_p50: float | None
    odd_even_p90: float | None
    smoothing_mae: dict[float, float]
    smoothing_med_d2: dict[float, float]
    smoothing_p95_d2: dict[float, float]
    n_trajectories: int


@dataclass
class ManifoldComplexityReport:
    r"""Spatial roughness, local linearity, and anisotropy diagnostics on a parameter manifold.

    Aggregates $k$-nearest-neighbor semivariograms, empirical Lipschitz bounds,
    local surrogate fits, and optional $C^2$ sweep metrics to guide sampling,
    kernel selection, and coordinate reduction.

    ### Mathematical Formulation
    Pairwise semivariance over lag bins estimates spatial dispersion:

    $$\gamma(h) = \frac{1}{2}\mathbb{E}\!\left[\left(y(\mathbf{z} + \mathbf{h}) - y(\mathbf{z})\right)^2\right]$$

    ### Usage Example
    ```python
    import numpy as np

    report = ManifoldComplexityReport(
        bin_centers=np.linspace(0.1, 1.0, 5),
        semivariance={"CL": np.ones(5)},
        lipschitz_values={"CL": np.ones(10)},
        lipschitz_p95={"CL": 1.4},
        k_neighbors=8,
        n_bins=5,
    )
    ```

    Attributes:
        bin_centers (np.ndarray): Lag-bin centers in manifold distance units, shape ``(n_bins,)``.
        semivariance (dict[str, np.ndarray]): Per-target semivariogram curves, each of shape ``(n_bins,)``.
        lipschitz_values (dict[str, np.ndarray]): Per-target local Lipschitz ratios across samples.
        lipschitz_p95 (dict[str, float]): 95th-percentile Lipschitz bound per target output.
        k_neighbors (int): Neighbor count used for local Lipschitz and graph estimates.
        n_bins (int): Number of distance bins in ``bin_centers``.
        sweep_c2 (dict[str, SweepC2Metrics] | None): Optional per-target sweep regularity summaries. Defaults to ``None``.
        local_r2 (dict[str, np.ndarray] | None): Optional per-target local linear/polynomial $R^2$ scores. Defaults to ``None``.
        local_r2_p05 (dict[str, float] | None): Optional 5th-percentile ``local_r2`` per target. Defaults to ``None``.
        gradient_sensitivity (dict[str, np.ndarray] | None): Optional per-target directional gradient norms. Defaults to ``None``.
        anisotropy_ratio (dict[str, float] | None): Optional per-target directional variance ratio. Defaults to ``None``.
        k_plane_neighbors (int): Neighbor count used for local tangent-plane estimates. Defaults to ``0``.
    """

    bin_centers: np.ndarray
    semivariance: dict[str, np.ndarray]
    lipschitz_values: dict[str, np.ndarray]
    lipschitz_p95: dict[str, float]
    k_neighbors: int
    n_bins: int
    sweep_c2: dict[str, SweepC2Metrics] | None = None
    local_r2: dict[str, np.ndarray] | None = None
    local_r2_p05: dict[str, float] | None = None
    gradient_sensitivity: dict[str, np.ndarray] | None = None
    anisotropy_ratio: dict[str, float] | None = None
    k_plane_neighbors: int = 0


@dataclass
class CliffPair:
    r"""Neighboring sample pair exhibiting a sharp output jump across manifold coordinates.

    Stores index provenance, coordinate vectors, response values, and finite-difference
    slopes for inspecting shock boundaries, stall onset, or regime transitions.

    ### Mathematical Formulation
    $$\text{gradient} = \frac{y_b - y_a}{\Vert{}\mathbf{z}_b - \mathbf{z}_a\Vert{}_2}$$

    ### Usage Example
    ```python
    import numpy as np

    pair = CliffPair(
        idx_a=0,
        idx_b=1,
        z_a=np.zeros(4),
        z_b=np.ones(4),
        y_a=0.5,
        y_b=1.2,
        delta_z=1.0,
        delta_y=0.7,
        gradient=0.7,
    )
    ```

    Attributes:
        idx_a (int): Dataset index of the first sample in the pair.
        idx_b (int): Dataset index of the second sample in the pair.
        z_a (np.ndarray): Manifold coordinate vector at ``idx_a``, shape ``(D,)``.
        z_b (np.ndarray): Manifold coordinate vector at ``idx_b``, shape ``(D,)``.
        y_a (float): Target output value at ``idx_a``.
        y_b (float): Target output value at ``idx_b``.
        delta_z (float): Separation distance $\Vert{}\mathbf{z}_b - \mathbf{z}_a\Vert{}_2$ between samples.
        delta_y (float): Signed target difference $y_b - y_a$.
        gradient (float): Finite-difference slope across the pair.
    """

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
class CliffGeometrySummary:
    r"""Geometric alignment and clustering summary for detected manifold cliff pairs.

    Summarizes where sharp transitions concentrate in coordinate space and which
    latent dimensions dominate their normal directions.

    ### Usage Example
    ```python
    import numpy as np

    summary = CliffGeometrySummary(
        midpoints=np.zeros((10, 4)),
        direction_alignment=np.array([0.7, 0.2, 0.1, 0.0]),
        principal_normal=np.array([1.0, 0.0, 0.0, 0.0]),
        collinearity=0.85,
        spatial_clustering_ratio=2.4,
        dominant_dim=0,
    )
    ```

    Attributes:
        midpoints (np.ndarray): Pairwise midpoint coordinates in latent space, shape ``(M, D)``.
        direction_alignment (np.ndarray): Per-dimension alignment weights for cliff normals, shape ``(D,)``.
        principal_normal (np.ndarray): Leading unit normal vector of the cliff set, shape ``(D,)``.
        collinearity (float): Alignment coherence across cliff transition vectors in $[0, 1]$.
        spatial_clustering_ratio (float): Ratio of background-to-cliff dispersion measuring localization.
        dominant_dim (int): Index into coordinate axes with the largest cliff alignment.
    """

    midpoints: np.ndarray
    direction_alignment: np.ndarray
    principal_normal: np.ndarray
    collinearity: float
    spatial_clustering_ratio: float
    dominant_dim: int


@dataclass
class CliffReport:
    r"""Aggregated discontinuity detection results and optional geometry summaries.

    Groups detected :class:`CliffPair` records by target name and records the
    minimum neighbor separation enforced during screening.

    ### Usage Example
    ```python
    report = CliffReport(cliffs={"CL": []}, min_dist=1e-3)
    ```

    Attributes:
        cliffs (dict[str, list[CliffPair]]): Detected discontinuity pairs keyed by target name.
        min_dist (float): Minimum coordinate separation threshold used when filtering pairs.
        geometry (dict[str, CliffGeometrySummary] | None): Optional per-target cliff geometry summaries. Defaults to ``None``.
    """

    cliffs: dict[str, list[CliffPair]]
    min_dist: float
    geometry: dict[str, CliffGeometrySummary] | None = None


@dataclass
class OutputCalibration:
    r"""Accuracy and probabilistic calibration metrics for a single surrogate output.

    Combines point-error statistics with optional proper scoring rules and
    reliability-curve arrays so deterministic and Bayesian surrogates share one schema.

    ### Mathematical Formulation
    Standardized z-score residual and normalized root-mean-square error:

    $$z_i = \frac{y_i - \mu_i}{\sigma_i}, \quad \mathrm{NRMSE} = \frac{\mathrm{RMSE}}{\mathrm{scale}(y)}$$

    ### Usage Example
    ```python
    cal = OutputCalibration(
        mae=0.01, rmse=0.02, nrmse=0.05, r2=0.99
    )
    ```

    Attributes:
        mae (float): Mean absolute prediction error.
        rmse (float): Root-mean-square prediction error.
        nrmse (float): Normalized root-mean-square error.
        r2 (float): Coefficient of determination ($R^2$).
        z_score_variance (float | None): Variance of standardized residuals, or ``None`` for deterministic models. Defaults to ``None``.
        rms_cal (float | None): Root-mean-square calibration error, or ``None``. Defaults to ``None``.
        ma_cal (float | None): Mean-absolute calibration error, or ``None``. Defaults to ``None``.
        miscal_area (float | None): Integrated miscalibration area, or ``None``. Defaults to ``None``.
        sharpness (float | None): Predictive dispersion/width summary, or ``None``. Defaults to ``None``.
        nll (float | None): Negative log-likelihood under predictive distribution, or ``None``. Defaults to ``None``.
        crps (float | None): Continuous ranked probability score, or ``None``. Defaults to ``None``.
        interval_score (float | None): Proper interval score for nominal coverage, or ``None``. Defaults to ``None``.
        expected_props (np.ndarray | None): Nominal quantile/coverage levels, 1D array or ``None``. Defaults to ``None``.
        observed_props (np.ndarray | None): Empirical coverage proportions, 1D array or ``None``. Defaults to ``None``.
    """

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
    r"""Surrogate calibration bundle across all evaluated output channels.

    Pairs per-output :class:`OutputCalibration` records with the backend identifier
    that produced the predictions.

    ### Usage Example
    ```python
    report = CalibrationReport(outputs={}, backend="uct")
    ```

    Attributes:
        outputs (dict[str, OutputCalibration]): Calibration summaries keyed by output name.
        backend (str): Identifier for the inference backend evaluated.
    """

    outputs: dict[str, OutputCalibration]
    backend: str


@dataclass
class BinnedSlice:
    r"""Error metrics aggregated across 1D bins of a conditioning or latent variable.

    Supports both linear and logarithmic bin spacing to expose regime-dependent
    surrogate accuracy across orders of magnitude.

    ### Usage Example
    ```python
    import numpy as np

    sl = BinnedSlice(
        edges=np.array([0.0, 0.5, 1.0]),
        centers=np.array([0.25, 0.75]),
        counts=np.array([50, 50]),
        is_log=False,
        metrics={},
    )
    ```

    Attributes:
        edges (np.ndarray): Bin boundary values, shape ``(n_bins + 1,)``.
        centers (np.ndarray): Arithmetic or geometric bin centers, shape ``(n_bins,)``.
        counts (np.ndarray): Sample counts per bin, shape ``(n_bins,)``.
        is_log (bool): ``True`` if bins are logarithmically spaced, ``False`` if linear.
        metrics (dict[ErrorMetric, np.ndarray]): Metric arrays keyed by :class:`ErrorMetric`, each of shape ``(output_dim, n_bins)``.
    """

    edges: np.ndarray  # (n_bins + 1,)
    centers: np.ndarray  # (n_bins,) arithmetic or geometric
    counts: np.ndarray  # (n_bins,) sample count per bin
    is_log: bool
    metrics: dict[ErrorMetric, np.ndarray]  # metric -> (output_dim, n_bins)


@dataclass
class SlicingReport:
    r"""Multi-slice accuracy report paired with global surrogate calibration metrics.

    Collects binned error slices across conditioning variables alongside the
    corresponding :class:`CalibrationReport`.

    ### Usage Example
    ```python
    report = SlicingReport(
        target_names=["CL"],
        slices={},
        calibration=CalibrationReport(
            outputs={}, backend="pce"
        ),
    )
    ```

    Attributes:
        target_names (list[str]): Ordered names of evaluated target channels.
        slices (dict[str, BinnedSlice]): Binned error profiles keyed by slice or coordinate name.
        calibration (CalibrationReport): Global calibration report for the same evaluation run.
    """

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


def _fit_local_hyperplanes(
    dZ: jax.Array,
    dy: jax.Array,
    dists: jax.Array,
    ridge: float = 1e-8,
) -> tuple[jax.Array, jax.Array]:
    r"""Fit ridge-regularized local tangent hyperplanes across $k$-nearest neighbors.

    Solves a batched Gaussian-weighted normal-equations problem per anchor point to
    estimate local gradient vectors and weighted goodness-of-fit ($R^2$).

    ### Mathematical Formulation
    For anchor $i$ with neighbor displacements $\Delta \mathbf{Z}_i$, target differences
    $\Delta \mathbf{y}_i$, and Gaussian weights $w_{ik} = \exp\!\left(-\frac{1}{2}(d_{ik}/h_i)^2\right)$:

    $$\hat{\mathbf{g}}_i = \left(\Delta \mathbf{Z}_i^\top \mathbf{W}_i \Delta \mathbf{Z}_i + \lambda_i \mathbf{I}\right)^{-1} \Delta \mathbf{Z}_i^\top \mathbf{W}_i \Delta \mathbf{y}_i$$

    ### Usage Example
    ```python
    import jax.numpy as jnp

    dZ = jnp.ones((8, 16, 4))
    dy = jnp.ones((8, 16))
    dists = jnp.linalg.norm(dZ, axis=-1)
    r2, grads = _fit_local_hyperplanes(dZ, dy, dists)
    ```

    Args:
        dZ (jax.Array): Neighbor displacement tensor, 3D array of shape ``(N, K, D)``.
        dy (jax.Array): Neighbor target differences, 2D array of shape ``(N, K)``.
        dists (jax.Array): Euclidean neighbor distances, 2D array of shape ``(N, K)``.
        ridge (float): Relative Tikhonov regularization factor for collinear stencils. Defaults to ``1e-8``.

    Returns:
        tuple[jax.Array, jax.Array]: Tuple ``(r2, grads)`` with shapes ``(N,)`` and ``(N, D)``.
    """
    # Gaussian/inverse-distance weights normalized by each point's local median neighbor radius
    h_scale = jnp.clip(jnp.median(dists, axis=1, keepdims=True), min=1e-12)
    weights = jnp.exp(-0.5 * (dists / h_scale) ** 2)  # (N, K)
    sqrt_w = jnp.sqrt(weights)

    X_w = dZ * sqrt_w[:, :, None]  # (N, K, D)
    y_w = dy * sqrt_w  # (N, K)

    # Normal equations: (X_w^T X_w + reg * I) g = X_w^T y_w
    gram = jnp.einsum("nkd,nke->nde", X_w, X_w)
    trace_scale = jnp.clip(jnp.trace(gram, axis1=1, axis2=2) / dZ.shape[-1], min=1e-12)
    reg_eye = (ridge * trace_scale)[:, None, None] * jnp.eye(dZ.shape[-1], dtype=dZ.dtype)[None, :, :]
    rhs = jnp.einsum("nkd,nk->nd", X_w, y_w)
    grads = jnp.linalg.solve(gram + reg_eye, rhs[..., None])[..., 0]  # (N, D)

    # Weighted centered R^2 around the local neighborhood weighted mean
    pred_dy = jnp.einsum("nkd,nd->nk", dZ, grads)
    ss_res = jnp.sum(weights * (dy - pred_dy) ** 2, axis=1)
    dy_bar = jnp.sum(weights * dy, axis=1, keepdims=True) / jnp.clip(jnp.sum(weights, axis=1, keepdims=True), min=1e-12)
    ss_tot = jnp.sum(weights * (dy - dy_bar) ** 2, axis=1)

    # Flat constant patches (ss_tot ≈ 0) are perfectly planar (R^2 = 1.0)
    r2 = jnp.where(ss_tot > 1e-15, jnp.clip(1.0 - ss_res / jnp.clip(ss_tot, min=1e-15), 0.0, 1.0), 1.0)
    return r2, grads


def compute_manifold_complexity(
    Z: jax.Array,
    targets: jax.Array | dict[str, jax.Array],
    num_bins: int = 50,
    k_neighbors: int = 5,
    k_plane_neighbors: int | None = None,
    max_samples: int = 8192,
    key: jax.Array | None = None,
    sweep_values: jax.Array | np.ndarray | None = None,
    sweep_group_ids: jax.Array | np.ndarray | None = None,
    c2_lambdas: Sequence[float] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
) -> ManifoldComplexityReport:
    r"""Compute empirical variograms, local Lipschitz bounds, and tangent-plane diagnostics.

    Evaluates spatial roughness, $1\sigma$-standardized gradient sensitivity, SVD
    anisotropy ratios, and optional $C^2$ sweep metrics on a parameter manifold
    prior to surrogate training or basis reduction.

    ### Mathematical Formulation
    Binned semivariance and secant Lipschitz quotients over pairwise distances are:

    $$\hat{\gamma}(h_b) = \frac{1}{2\vert{}\mathcal{P}_b\vert{}}\sum_{(i,j)\in\mathcal{P}_b}(y_i - y_j)^2, \quad L_{ik} = \frac{\vert{}y_i - y_k\vert{}}{\Vert{}\mathbf{z}_i - \mathbf{z}_k\Vert{}_2}$$

    ### Process Architecture
    1. **Subsampling & pairwise distances:** Subsample to ``max_samples`` if needed and compute Euclidean distance bins up to the 98th percentile.
    2. **Neighborhood extraction:** Gather $k$-NN secant pairs and overdetermined local tangent stencils standardized by per-coordinate $\sigma_z$.
    3. **Per-target diagnostics:** Compute semivariograms, Lipschitz percentiles, local hyperplane $R^2$, normalized gradient sensitivities, and singular-value anisotropy ratios.
    4. **Sweep regularity:** Optionally evaluate finite-difference $C^2$ metrics grouped by ``sweep_group_ids``.

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    Z = jnp.ones((64, 4))
    y = jnp.sum(Z, axis=1)
    report = ft.compute_manifold_complexity(
        Z, {"CL": y}, num_bins=10, k_neighbors=4
    )
    ```

    Args:
        Z (jax.Array): Manifold coordinate matrix, 2D array of shape ``(N, D)``.
        targets (jax.Array | dict[str, jax.Array]): Target values of shape ``(N,)`` or mapping from target names to 1D arrays.
        num_bins (int): Number of lag bins for the empirical semivariogram. Defaults to ``50``.
        k_neighbors (int): Neighbor count for secant Lipschitz estimates. Defaults to ``5``.
        k_plane_neighbors (int | None): Neighbor count for local hyperplane fits; defaults to ``max(k_neighbors, 2 * D + 4)``.
        max_samples (int): Maximum rows retained before pairwise distance computation. Defaults to ``8192``.
        key (jax.Array | None): Optional JAX PRNG key for subsampling. Defaults to ``None``.
        sweep_values (jax.Array | np.ndarray | None): Optional 1D sweep coordinates for $C^2$ checks. Defaults to ``None``.
        sweep_group_ids (jax.Array | np.ndarray | None): Optional 1D trajectory group identifiers. Defaults to ``None``.
        c2_lambdas (Sequence[float]): Smoothing penalties passed to ``_compute_sweep_c2_for_target``. Defaults to ``(1e-6, 1e-5, 1e-4, 1e-3, 1e-2)``.

    Returns:
        ManifoldComplexityReport: Aggregated spatial, gradient, and optional sweep regularity metrics.

    References:
        1. Cressie, N. (1993). *Statistics for Spatial Data*. Wiley.
    """
    Z = jnp.atleast_2d(Z)
    if not isinstance(targets, dict):
        targets = {"target": targets}
    targets_jax = {name: jnp.asarray(y).ravel() for name, y in targets.items()}

    N, D = Z.shape
    if N > max_samples:
        rng = jax.random.PRNGKey(0) if key is None else key
        idx = jax.random.choice(rng, N, shape=(max_samples,), replace=False)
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

    # Ensure overdetermined stencil (K >= 2D + 4) for local tangent plane R^2 while keeping k_neighbors for secants
    k_plane = min(N - 1, k_plane_neighbors if k_plane_neighbors is not None else max(k_neighbors, 2 * D + 4))
    k_max = max(min(k_neighbors, N - 1), k_plane)

    Z_dist_no_self = jnp.where(jnp.eye(N, dtype=bool), jnp.inf, Z_dist)
    sorted_nn = jnp.argsort(Z_dist_no_self, axis=1)[:, :k_max]
    row_idx = jnp.arange(N)[:, None]

    nn_indices = sorted_nn[:, : min(k_neighbors, N - 1)]
    local_dz = Z_dist[row_idx, nn_indices]

    plane_nn = sorted_nn[:, :k_plane]
    plane_dZ = Z[plane_nn] - Z[:, None, :]  # (N, k_plane, D)

    # Compute 1-sigma coordinate scales once outside the target loop: shape (D,)
    z_std = jnp.clip(jnp.std(Z, axis=0), min=1e-12)
    # Standardize neighbor displacements to 1-sigma units so ridge conditioning is isotropic across PCA_1..16 & states!
    plane_dZ_std = plane_dZ / z_std[None, None, :]
    plane_dists_std = jnp.linalg.norm(plane_dZ_std, axis=-1)

    semivariance: dict[str, np.ndarray] = {}
    lip_vals: dict[str, np.ndarray] = {}
    lip_p95: dict[str, float] = {}
    local_r2: dict[str, np.ndarray] = {}
    local_r2_p05: dict[str, float] = {}
    grad_sensitivity: dict[str, np.ndarray] = {}
    anisotropy_ratio: dict[str, float] = {}

    for name, y in targets_jax.items():
        gamma_flat = 0.5 * (y[triu_i] - y[triu_j]) ** 2
        gamma_sums = jnp.bincount(safe_idx, weights=gamma_flat * valid_w, length=num_bins)
        semivariance[name] = np.asarray(jnp.where(bin_counts > 0, gamma_sums / bin_counts, jnp.nan))

        local_dy = jnp.abs(y[:, None] - y[nn_indices])
        grads = np.asarray((local_dy / local_dz).ravel())
        lip_vals[name] = grads
        lip_p95[name] = float(np.percentile(grads, 95.0))

        # Local tangent-plane fit & 1-sigma standardized directional gradient spectrum
        plane_dy = y[plane_nn] - y[:, None]
        r2_arr, g_mat_std = _fit_local_hyperplanes(plane_dZ_std, plane_dy, plane_dists_std)
        r2_np = np.asarray(r2_arr)
        local_r2[name] = r2_np
        local_r2_p05[name] = float(np.percentile(r2_np, 5.0))

        # g_mat_std is now (∂y / ∂z_d) * σ_{z_d} -> change in y per 1-sigma natural shift in coordinate d!
        rms_g = np.asarray(jnp.sqrt(jnp.mean(g_mat_std**2, axis=0)))
        norm_g = float(np.linalg.norm(rms_g))
        grad_sensitivity[name] = rms_g / norm_g if norm_g > 1e-15 else rms_g

        svals = np.asarray(jnp.linalg.svd(g_mat_std, full_matrices=False, compute_uv=False))
        med_sval = float(np.median(svals)) if svals.size > 0 else 0.0
        anisotropy_ratio[name] = float(svals[0] / max(med_sval, 1e-12)) if svals.size > 1 else 1.0

    sweep_c2: dict[str, SweepC2Metrics] | None = None
    if sweep_values is not None and sweep_group_ids is not None:
        s_np = np.asarray(sweep_values, dtype=np.float64).ravel()
        g_np = np.asarray(sweep_group_ids).ravel()
        sweep_c2 = {
            name: _compute_sweep_c2_for_target(s_np, g_np, np.asarray(y_full, dtype=np.float64).ravel(), c2_lambdas)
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
        local_r2=local_r2,
        local_r2_p05=local_r2_p05,
        gradient_sensitivity=grad_sensitivity,
        anisotropy_ratio=anisotropy_ratio,
        k_plane_neighbors=k_plane,
    )


def _summarize_cliff_geometry(
    z_a_pool: np.ndarray,
    z_b_pool: np.ndarray,
    z_all: np.ndarray,
    rng: np.random.Generator,
    n_ref_trials: int = 16,
) -> CliffGeometrySummary:
    r"""Summarize directional alignment and midpoint clustering for top cliff pairs.

    Computes coordinate-wise energy alignment, the leading unoriented normal via
    eigendecomposition, and nearest-neighbor dispersion against random background sets.

    ### Mathematical Formulation
    Using unit secant vectors $\hat{\mathbf{u}}_m = (\mathbf{z}_{b,m} - \mathbf{z}_{a,m}) / \Vert{}\mathbf{z}_{b,m} - \mathbf{z}_{a,m}\Vert{}_2$:

    $$\mathbf{S} = \frac{1}{M}\sum_{m=1}^{M}\hat{\mathbf{u}}_m\hat{\mathbf{u}}_m^\top, \quad \text{collinearity} = \frac{\lambda_{\max}(\mathbf{S})}{\operatorname{tr}(\mathbf{S})}$$

    ### Usage Example
    ```python
    import numpy as np

    rng = np.random.default_rng(0)
    z_all = rng.normal(size=(50, 3))
    summary = _summarize_cliff_geometry(
        z_all[:10], z_all, z_all, rng=rng, n_ref_trials=4
    )
    ```

    Args:
        z_a_pool (np.ndarray): First coordinates of candidate cliff pairs, shape ``(M, D)``.
        z_b_pool (np.ndarray): Second coordinates of candidate cliff pairs, shape ``(M, D)``.
        z_all (np.ndarray): Background coordinate pool for clustering baselines, shape ``(N, D)``.
        rng (np.random.Generator): NumPy generator used for reference subsampling.
        n_ref_trials (int): Number of random subsets averaged for the clustering ratio. Defaults to ``16``.

    Returns:
        CliffGeometrySummary: Deduplicated midpoints, alignment weights, principal normal, and clustering stats.
    """
    dz = z_b_pool - z_a_pool  # (M, D)
    norms = np.clip(np.linalg.norm(dz, axis=1, keepdims=True), a_min=1e-15, a_max=None)
    unit_dirs = dz / norms  # (M, D)

    # 1. Coordinate fraction of cliff jump energy (sums to 1.0 across D dimensions)
    dir_alignment = np.mean(unit_dirs**2, axis=0)

    # 2. Unoriented directional scatter matrix U^T U / M -> principal normal & collinearity
    scatter = (unit_dirs.T @ unit_dirs) / max(len(unit_dirs), 1)
    eigvals, eigvecs = np.linalg.eigh(scatter)
    principal_normal = eigvecs[:, -1]
    if principal_normal[int(np.argmax(np.abs(principal_normal)))] < 0:
        principal_normal = -principal_normal
    collinearity = float(eigvals[-1] / max(float(np.sum(eigvals)), 1e-15))

    # 3. Spatial clustering of unique cliff midpoints vs. equal-cardinality random subsamples
    raw_mids = 0.5 * (z_a_pool + z_b_pool)
    # Deduplicate near-identical midpoints (when one corrupted outlier pairs with multiple neighbors!)
    _, unique_idx = np.unique(np.round(raw_mids, decimals=6), axis=0, return_index=True)
    mids = raw_mids[np.sort(unique_idx)]
    m_uniq = len(mids)

    if m_uniq < 2 or len(z_all) <= m_uniq:
        clustering_ratio = 0.0 if m_uniq == 1 and len(z_a_pool) > 1 else 1.0
    else:
        mid_sq = np.sum(mids**2, axis=1)
        mid_d2 = np.clip(mid_sq[:, None] + mid_sq[None, :] - 2.0 * (mids @ mids.T), 0.0, None)
        np.fill_diagonal(mid_d2, np.inf)
        cliff_nn_mean = float(np.mean(np.sqrt(np.min(mid_d2, axis=1))))

        ref_means = []
        for _ in range(n_ref_trials):
            ref_pts = z_all[rng.choice(len(z_all), size=m_uniq, replace=False)]
            ref_sq = np.sum(ref_pts**2, axis=1)
            ref_d2 = np.clip(ref_sq[:, None] + ref_sq[None, :] - 2.0 * (ref_pts @ ref_pts.T), 0.0, None)
            np.fill_diagonal(ref_d2, np.inf)
            ref_means.append(float(np.mean(np.sqrt(np.min(ref_d2, axis=1)))))
        ref_nn_mean = float(np.mean(ref_means))
        clustering_ratio = cliff_nn_mean / max(ref_nn_mean, 1e-15)

    return CliffGeometrySummary(
        midpoints=mids,
        direction_alignment=dir_alignment,
        principal_normal=principal_normal,
        collinearity=collinearity,
        spatial_clustering_ratio=float(clustering_ratio),
        dominant_dim=int(np.argmax(dir_alignment)),
    )


def find_top_cliffs(
    Z: jax.Array,
    targets: jax.Array | dict[str, jax.Array],
    top_n: int = 3,
    cliff_pool_size: int = 128,
    min_dist: float = 1e-5,
    max_samples: int = 8192,
    key: jax.Array | None = None,
) -> CliffReport:
    r"""Identify steepest pairwise response jumps and characterize cliff geometry.

    Ranks candidate point pairs by secant slope magnitude across manifold coordinates
    and summarizes directional alignment and spatial clustering for each target.

    ### Mathematical Formulation
    For valid pairs with $\Vert{}\mathbf{z}_i - \mathbf{z}_j\Vert{}_2 \ge d_{\min}$, secant slopes are:

    $$s_{ij} = \frac{\vert{}y_i - y_j\vert{}}{\Vert{}\mathbf{z}_i - \mathbf{z}_j\Vert{}_2}$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    Z = jnp.array([[0.0, 0.0], [0.1, 0.0], [1.0, 0.0]])
    y = jnp.array([0.0, 5.0, 5.1])
    report = ft.find_top_cliffs(
        Z, {"CL": y}, top_n=1, cliff_pool_size=2
    )
    ```

    Args:
        Z (jax.Array): Manifold coordinate matrix, 2D array of shape ``(N, D)``.
        targets (jax.Array | dict[str, jax.Array]): Target values of shape ``(N,)`` or mapping from target names to 1D arrays.
        top_n (int): Number of top :class:`CliffPair` records retained per target. Defaults to ``3``.
        cliff_pool_size (int): Pool size passed to geometry summarization. Defaults to ``128``.
        min_dist (float): Minimum pairwise coordinate separation admitted. Defaults to ``1e-5``.
        max_samples (int): Maximum samples retained before pairwise evaluation. Defaults to ``8192``.
        key (jax.Array | None): Optional JAX PRNG key for subsampling. Defaults to ``None``.

    Returns:
        CliffReport: Ranked cliff pairs and optional geometry summaries per target.

    Raises:
        ValueError: If no point pairs satisfy $\Vert{}\mathbf{z}_i - \mathbf{z}_j\Vert{}_2 \ge \text{min\_dist}$.
    """
    Z = jnp.atleast_2d(Z)
    if not isinstance(targets, dict):
        targets = {"target": targets}

    n_orig = Z.shape[0]
    rng_key = jax.random.PRNGKey(0) if key is None else key
    if n_orig > max_samples:
        sub_idx = jax.random.choice(rng_key, n_orig, shape=(max_samples,), replace=False)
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

    k_pool = min(max(top_n, cliff_pool_size), n_valid)
    k_eff = min(top_n, n_valid)
    z_np = np.asarray(Z_sub)
    dist_np = np.asarray(z_dist)
    np_seed = int(np.asarray(jax.random.randint(rng_key, (), 0, 2**31 - 1)))
    np_rng = np.random.default_rng(np_seed)

    cliffs_by_target: dict[str, list[CliffPair]] = {}
    geometry_by_target: dict[str, CliffGeometrySummary] = {}

    for name, y_arr in targets_sub.items():
        y_diff_abs = jnp.abs(y_arr[:, None] - y_arr[None, :])
        safe_dist = jnp.where(valid_mask, z_dist, 1.0)
        grads = jnp.where(valid_mask, y_diff_abs / safe_dist, -jnp.inf)

        pool_grads, flat_idx = jax.lax.top_k(grads.ravel(), k_pool)
        rows, cols = jnp.unravel_index(flat_idx, grads.shape)
        rows_np, cols_np, grads_np = np.asarray(rows), np.asarray(cols), np.asarray(pool_grads)

        y_np = np.asarray(y_arr)
        pairs: list[CliffPair] = []
        for r_i, c_i, g in zip(rows_np[:k_eff], cols_np[:k_eff], grads_np[:k_eff]):
            ri, ci = int(r_i), int(c_i)
            pairs.append(
                CliffPair(
                    idx_a=int(orig_indices[ri]),
                    idx_b=int(orig_indices[ci]),
                    z_a=z_np[ri],
                    z_b=z_np[ci],
                    y_a=float(y_np[ri]),
                    y_b=float(y_np[ci]),
                    delta_z=float(dist_np[ri, ci]),
                    delta_y=float(y_np[ci] - y_np[ri]),
                    gradient=float(g),
                )
            )
        cliffs_by_target[name] = pairs
        geometry_by_target[name] = _summarize_cliff_geometry(z_np[rows_np], z_np[cols_np], z_np, rng=np_rng)

    return CliffReport(cliffs=cliffs_by_target, min_dist=min_dist, geometry=geometry_by_target)


def _unpack_eval(preds) -> tuple[jax.Array, jax.Array | None]:
    """Unpack mean and optional variance arrays from a prediction object.

    Args:
        preds: Array-like predictions or a ``SurrogateEvaluation`` object exposing mean/variance attributes.

    Returns:
        tuple[jax.Array, jax.Array | None]: Tuple ``(mean_2d, var_2d)`` with shape ``(N, M)`` or ``None``.

    Raises:
        TypeError: If ``preds`` does not expose a non-``None`` mean field.
    """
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
    r"""Evaluate point accuracy and probabilistic calibration metrics per output.

    Computes MAE, RMSE, NRMSE, and $R^2$ for all surrogates, and adds standardized
    z-score variance, miscalibration statistics, and scoring rules when variances
    are present.

    ### Mathematical Formulation
    Gaussian negative log-likelihood and standardized residual variance are:

    $$\mathrm{NLL} = \frac{1}{2}\log(2\pi\sigma^2) + \frac{(y - \mu)^2}{2\sigma^2}, \quad \mathrm{Var}(z) = \mathrm{Var}\!\left(\frac{y - \mu}{\sigma}\right)$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    y_true = jnp.array([[1.0], [2.0], [3.0]])
    y_pred = jnp.array([[1.1], [1.9], [3.1]])
    report = ft.evaluate_calibration(
        y_pred, y_true, target_names=["CL"]
    )
    ```

    Args:
        preds_or_surrogate: Prediction object/array or surrogate exposing ``predict(test_x, compute_derivatives=False)``.
        test_y (jax.Array): Ground-truth targets, shape ``(N,)`` or ``(N, M)``.
        test_x (jax.Array | None): Evaluation inputs required when passing a surrogate. Defaults to ``None``.
        target_names (Sequence[str] | None): Optional output channel labels. Defaults to ``None``.
        num_cal_bins (int): Number of calibration/quantile bins. Defaults to ``100``.
        max_scoring_samples (int): Subsample cap for proper scoring-rule evaluation. Defaults to ``25000``.

    Returns:
        CalibrationReport: Per-channel :class:`OutputCalibration` metrics and backend tag.

    Raises:
        ValueError: If ``test_x`` is missing for a surrogate or ``target_names`` length mismatches ``test_y``.
    """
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
    std_np = np.sqrt(np.maximum(np.asarray(var_2d, dtype=np.float64), 0.0)) if var_2d is not None else None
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
        is_det_channel = ys is None or (ch_prob is not None and not ch_prob[i]) or (not np.any(ys > 1e-12))
        if is_det_channel:
            results[name] = OutputCalibration(mae=mae, rmse=rmse, nrmse=nrmse, r2=r2)
            continue

        # 3. Probabilistic UQ calibration & proper scoring rules
        safe_std = np.maximum(ys, 1e-12)
        z_var = float(np.var(resid / safe_std))

        if _HAS_UCT:
            cal = uct.metrics.get_all_average_calibration(yp, safe_std, yt, num_bins=num_cal_bins, verbose=False)  # type: ignore
            sharp = uct.metrics.get_all_sharpness_metrics(safe_std, verbose=False)  # type: ignore
            scores = uct.metrics.get_all_scoring_rule_metrics(  # type: ignore
                yp[score_idx],
                safe_std[score_idx],
                yt[score_idx],
                resolution=99,
                scaled=True,
                verbose=False,
            )  # type: ignore
            exp_p, obs_p = uct.metrics_calibration.get_proportion_lists_vectorized(  # type: ignore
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
            nll = float(np.mean(0.5 * np.log(2.0 * np.pi * safe_std**2) + 0.5 * (resid / safe_std) ** 2))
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
    r"""Compute binned surrogate error metrics across conditioning or latent slices.

    Bins prediction residuals over linear or logarithmic intervals for each requested
    feature and attaches a global :class:`CalibrationReport`.

    ### Mathematical Formulation
    For samples in bin $b$, normalized RMSE is scaled by global target standard deviation:

    $$\mathrm{NRMSE}_b = \frac{\sqrt{\frac{1}{|B_b|}\sum_{i\in B_b}(\hat{y}_i - y_i)^2}}{\max(\sigma_y, 10^{-12})}$$

    ### Usage Example
    ```python
    import jax.numpy as jnp
    import flowtangent as ft

    x = jnp.linspace(0.0, 1.0, 20)[:, None]
    y = x.copy()
    report = ft.evaluate_sliced_errors(
        y, x, y, target_names=["CL"], n_bins=4
    )
    ```

    Args:
        preds_or_surrogate: Prediction object/array or surrogate exposing ``predict(test_x, compute_derivatives=False)``.
        test_x (jax.Array): Evaluation inputs, 2D array of shape ``(N, D)``.
        test_y (jax.Array): Ground-truth targets, shape ``(N,)`` or ``(N, M)``.
        slice_features (Mapping[str, jax.Array] | None): Optional feature arrays keyed by name; defaults to columns of ``test_x``.
        slice_bins (Mapping[str, jax.Array | np.ndarray] | None): Optional explicit bin-edge arrays per feature.
        target_names (Sequence[str] | None): Optional output channel labels. Defaults to ``None``.
        log_features (set[str] | Sequence[str]): Feature names binned on a log scale. Defaults to ``()``.
        n_bins (int): Number of intervals when generating default bins. Defaults to ``20``.
        rel_eps (float): Floor on ``|test_y|`` for relative RMSE stability. Defaults to ``1e-3``.

    Returns:
        SlicingReport: Binned slice metrics paired with global calibration diagnostics.

    Raises:
        ValueError: If any slice feature length does not match ``test_y``.
    """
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
            sums = jax.vmap(lambda row: jnp.bincount(bin_idx, weights=row * in_range_w, length=k_intervals))(vals_on)
            return jnp.where(counts[None, :] > 0, sums / safe_counts[None, :], jnp.nan)

        mae_bins = _bin_mean(abs_err_T)
        rmse_bins = jnp.sqrt(_bin_mean(sq_err_T))
        nrmse_bins = rmse_bins / y_global_std
        rel_rmse_bins = jnp.sqrt(_bin_mean(sq_rel_T))

        edges_np = np.asarray(edges)
        centers_np = np.sqrt(edges_np[:-1] * edges_np[1:]) if is_log else 0.5 * (edges_np[:-1] + edges_np[1:])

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
