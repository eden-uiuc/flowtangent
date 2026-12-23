"""Space-filling and coordinate-conditioning audit for Paper B (Figure 2).

Compares:
  1. Raw cleaned UIUC seed catalog
  2. NeuralFoil-style 3-parent convex CST blend + LogNormal(0, 0.15) jitter
  3. Iteratively PCA-pruned `mUIUC` core manifold
"""
import flowtangent as ft
import jax.numpy as jnp
import math
import numpy as np
import plotly.graph_objects as go

from dataclasses import dataclass
from flowtangent.airfoils import _AF_REGISTRY
from pathlib import Path
from plotly.subplots import make_subplots
from typing import Sequence, Any
from tqdm import tqdm


@dataclass
class SpaceFillingAudit:
    name: str
    n_foils: int
    geom_sigma_max: float
    geom_sigma_p95: float
    nn_mah_dists: np.ndarray
    nn_l2_dists: np.ndarray
    nn_l2_max_to_median: float
    singular_values: np.ndarray
    effective_rank: float
    high_mode_roughness_frac: float
    log10_box_fill_ratio: float
    metric_distortion_cv: float


def validate_library():
    """
    Validates the airfoil dataset via hard geometric constraints and latent eigenspace norms.
    Displays a histogram of distances, then launches an interactive matplotlib session
    to manually inspect airfoils with a Mahalanobis distance >= 0.95.
    """
    print(f"Starting validation of {len(_AF_REGISTRY)} airfoils...")

    valid_airfoils = {}
    inspection_queue = []  # Stores tuples of (name, reason)

    # ---------------------------------------------------------
    # PASS 1: Hard Geometric & Topological Constraints
    # ---------------------------------------------------------
    for name in tqdm(_AF_REGISTRY, desc="Inspecting Airfoils"):
        if "30p" in name or "ua79sff" in name or "r1145" in name:
            continue

        try:
            af = ft.airfoils.load_foil(name)
        except Exception as e:
            inspection_queue.append((name, f"Load crash: {str(e)}"))
            continue

        thickness = af.y_upper - af.y_lower

        if jnp.any(thickness < -1e-5):
            inspection_queue.append((name, "Self-intersecting surfaces"))
        elif af.max_thickness < 0.01:
            inspection_queue.append((name, f"Collapsed thickness ({af.max_thickness:.4f})"))
        elif thickness[-1] > 0.05:
            inspection_queue.append((name, f"Large TE gap ({thickness[-1]:.4f})"))
        else:
            feature_vector = jnp.concatenate([af.y_upper, af.y_lower])
            valid_airfoils[name] = feature_vector

    print(f"Found {len(inspection_queue)} invalid airfoils.")

    return valid_airfoils

def fit_cst_weights(
    x_cos: np.ndarray,
    Y_surfaces: np.ndarray,
    n_weights_per_side: int = 8,
    n1: float = 0.5,
    n2: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fits Kulfan CST weights + trailing-edge gap Δz_TE to canonical [upper, lower] airfoil arrays.

    Assumes `Y_surfaces` has shape `(N, 2 * M)` ordered as `[y_upper(x_cos), y_lower(x_cos)]`
    (or pass split upper/lower grids of length M over `x_cos` in [0, 1]).

    Returns:
        Tuple `(weights_all, basis_pinv_or_B, te_gaps)` where `weights_all` has shape `(N, 2 * K)`
        and `B` has shape `(M, K)`.
    """
    m = len(x_cos)
    if Y_surfaces.shape[1] != 2 * m:
        raise ValueError(f"Expected Y_surfaces width 2*len(x_cos)={2 * m}, got {Y_surfaces.shape[1]}.")

    k_ord = n_weights_per_side - 1
    class_fn = (np.clip(x_cos, 0.0, 1.0) ** n1) * ((1.0 - np.clip(x_cos, 0.0, 1.0)) ** n2)

    # Bernstein basis matrix S_r(x) for r = 0..k_ord
    B = np.zeros((m, n_weights_per_side), dtype=np.float64)
    for r in range(n_weights_per_side):
        binom = math.comb(k_ord, r)
        B[:, r] = class_fn * binom * (x_cos**r) * ((1.0 - x_cos) ** (k_ord - r))

    y_up = Y_surfaces[:, :m]
    y_lo = Y_surfaces[:, m:]

    # Separate linear trailing-edge thickness term x * y_TE (assuming x_cos[-1] == 1.0)
    te_up = y_up[:, -1:]
    te_lo = y_lo[:, -1:]
    rhs_up = y_up - x_cos[None, :] * te_up
    rhs_lo = y_lo - x_cos[None, :] * te_lo

    # Ridge-stabilized least-squares CST projection
    gram = B.T @ B + 1e-10 * np.eye(n_weights_per_side)
    proj = np.linalg.solve(gram, B.T)  # (K, M)

    w_up = rhs_up @ proj.T  # (N, K)
    w_lo = rhs_lo @ proj.T  # (N, K)
    weights = np.hstack([w_up, w_lo])
    te_terms = np.hstack([te_up, te_lo])
    return weights, B, te_terms


def sample_neuralfoil_style_cst(
    seed_cst_weights: np.ndarray,
    B: np.ndarray,
    x_cos: np.ndarray,
    seed_te_terms: np.ndarray,
    n_samples: int,
    lognormal_sigma: float = 0.15,
    thickness_log_sigma: float = 0.25,
    rng_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generates `n_samples` valid airfoils via 3-parent convex CST blending + lognormal jitter.

    Returns:
        Tuple of `(Y_valid, W_valid, valid_yield_fraction)`.
    """
    rng = np.random.default_rng(rng_seed)
    n_seeds, two_k = seed_cst_weights.shape
    k = two_k // 2

    y_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    n_attempted = 0

    while len(y_list) < n_samples:
        batch = max(n_samples - len(y_list), 256)
        n_attempted += batch

        # 1. Sample 3 random parent airfoils and Dirichlet(1, 1, 1) simplex weights
        parent_idx = rng.integers(0, n_seeds, size=(batch, 3))
        bary = rng.dirichlet([1.0, 1.0, 1.0], size=batch)  # (batch, 3)

        w_blend = np.einsum("bi,bik->bk", bary, seed_cst_weights[parent_idx])
        te_blend = np.einsum("bi,bik->bk", bary, seed_te_terms[parent_idx])

        # 2. Multiplicative LogNormal(0, 0.15) CST parameter perturbation + global thickness scaling
        jitter = rng.lognormal(mean=0.0, sigma=lognormal_sigma, size=w_blend.shape)
        t_scale = rng.lognormal(mean=0.0, sigma=thickness_log_sigma, size=(batch, 1))
        w_pert = w_blend * jitter * t_scale
        te_pert = np.maximum(te_blend * t_scale, 0.0)

        # 3. Reconstruct surfaces & filter out self-intersecting shapes (y_up < y_lo on interior)
        y_up = (w_pert[:, :k] @ B.T) + x_cos[None, :] * te_pert[:, 0:1]
        y_lo = (w_pert[:, k:] @ B.T) + x_cos[None, :] * te_pert[:, 1:2]
        interior = (x_cos > 0.005) & (x_cos < 0.995)
        valid_mask = np.all(y_up[:, interior] > y_lo[:, interior], axis=1)

        for wy, yu, yl in zip(w_pert[valid_mask], y_up[valid_mask], y_lo[valid_mask]):
            y_list.append(np.concatenate([yu, yl]))
            w_list.append(wy)
            if len(y_list) == n_samples:
                break

    valid_yield = n_samples / max(n_attempted, 1)
    return np.asarray(y_list), np.asarray(w_list), valid_yield


def evaluate_space_filling(
    name: str,
    X_surfaces: np.ndarray,
    native_coords: np.ndarray | None = None,
    k: int = 16,
) -> SpaceFillingAudit:
    """Computes Mahalanobis void sigma, effective rank, box-fill ratio, and metric distortion."""
    X = np.asarray(X_surfaces, dtype=np.float64)
    n = X.shape[0]
    mu = np.mean(X, axis=0)
    Xc = X - mu

    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    Z_pca = U[:, :k] * S[:k]
    Z_mah = U[:, :k]  # Matches Z / S[:k] in analyze_pruning_tradeoffs

    # 1. Intrinsic Mahalanobis nearest-neighbor void distribution (in universal sigma units)
    zm_sq = np.sum(Z_mah**2, axis=1)
    dm_sq = np.clip(zm_sq[:, None] + zm_sq[None, :] - 2.0 * (Z_mah @ Z_mah.T), 0.0, None)
    np.fill_diagonal(dm_sq, np.inf)
    nn_mah = np.sqrt(np.min(dm_sq, axis=1)) * np.sqrt(n)

    # 2. Physical L2 surface nearest-neighbor spacing
    x_sq = np.sum(Xc**2, axis=1)
    dx_sq = np.clip(x_sq[:, None] + x_sq[None, :] - 2.0 * (Xc @ Xc.T), 0.0, None)
    np.fill_diagonal(dx_sq, np.inf)
    nn_l2 = np.sqrt(np.min(dx_sq, axis=1))
    l2_ratio = float(np.max(nn_l2) / max(float(np.median(nn_l2)), 1e-15))

    # 3. Spectral participation ratio (effective dimensionality) & high-mode (>k) roughness energy
    eig_var = S**2
    total_var = float(np.sum(eig_var))
    eff_rank = float((total_var**2) / max(float(np.sum(eig_var**2)), 1e-15))
    high_mode_frac = float(np.sum(eig_var[k:]) / max(total_var, 1e-15))

    # 4. Native coordinate hyperbox fill efficiency & metric isometric distortion
    coords = Z_pca if native_coords is None else np.asarray(native_coords, dtype=np.float64)[:, :k]
    cov_c = np.cov(coords, rowvar=False)
    # Log10 ratio of +-2*sigma ellipsoid axis product (sqrt(det(Cov))) to axis-aligned bounding box
    sign, logdet = np.linalg.slogdet(cov_c + 1e-16 * np.eye(coords.shape[1]))
    box_spans = np.clip(np.max(coords, axis=0) - np.min(coords, axis=0), 1e-12, None)
    # Compare effective 4-sigma volume (4^k * sqrt(det(Cov))) against bounding-box volume prod(spans)
    log_ellipsoid_box = coords.shape[1] * np.log(4.0) + 0.5 * (logdet if sign > 0 else -100.0)
    log_bbox = float(np.sum(np.log(box_spans)))
    log10_fill = float((log_ellipsoid_box - log_bbox) / np.log(10.0))

    # Coefficient of variation of pairwise ||p_i - p_j|| / ||x_i - x_j|| across a random 1024-pair sample
    rng = np.random.default_rng(0)
    idx_i = rng.integers(0, n, size=2048)
    idx_j = rng.integers(0, n, size=2048)
    keep = idx_i != idx_j
    idx_i, idx_j = idx_i[keep], idx_j[keep]
    dp = np.linalg.norm(coords[idx_i] - coords[idx_j], axis=1)
    dx = np.linalg.norm(X[idx_i] - X[idx_j], axis=1)
    valid_pairs = dx > 1e-9
    ratios = dp[valid_pairs] / dx[valid_pairs]
    distortion_cv = float(np.std(ratios) / max(float(np.mean(ratios)), 1e-15))

    return SpaceFillingAudit(
        name=name,
        n_foils=n,
        geom_sigma_max=float(np.max(nn_mah)),
        geom_sigma_p95=float(np.percentile(nn_mah, 95.0)),
        nn_mah_dists=nn_mah,
        nn_l2_dists=nn_l2,
        nn_l2_max_to_median=l2_ratio,
        singular_values=S,
        effective_rank=eff_rank,
        high_mode_roughness_frac=high_mode_frac,
        log10_box_fill_ratio=log10_fill,
        metric_distortion_cv=distortion_cv,
    )

from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def run_pruning_and_audits(
    valid_airfoils_dict: dict[str, Any],
    max_prunes: int = 500,
    target_n_airfoils: int | None = None,
    k_pca: int = 16,
    n_cst_per_side: int = 8,
    rng_seed: int = 42,
) -> tuple[dict[str, list[float]], dict[str, SpaceFillingAudit], dict[str, np.ndarray]]:
    """Runs iterative Mahalanobis pruning from Raw UIUC -> mUIUC and audits against CST.

    Args:
        valid_airfoils_dict: Mapping `{name: array_of_shape_(2 * n_points,)}` ordered `[y_upper, y_lower]`.
        max_prunes: Total pruning steps to trace for Panel 2a's history curve.
        target_n_airfoils: Final `mUIUC` cardinality (defaults to `len(valid_airfoils_dict) - max_prunes`,
            or can be an intermediate knee-point along the trajectory).
        k_pca: Number of retained un-whitened PCA modes.
        n_cst_per_side: Kulfan CST Bernstein order + 1 per surface (8 -> 16 total CST weights).
        rng_seed: Reproducible seed for 3-parent CST simplex + LogNormal(0, 0.15) sampling.

    Returns:
        Tuple of `(pruning_history, audits_by_name, datasets_by_name)`.
    """
    pruned_dict = {name: np.asarray(vec, dtype=np.float64).ravel() for name, vec in valid_airfoils_dict.items()}
    X_raw = np.stack(list(pruned_dict.values()), axis=0)
    n_start, two_m = X_raw.shape
    n_points = two_m // 2

    theta = np.linspace(0.0, np.pi, n_points)
    x_cos = 0.5 * (1.0 - np.cos(theta))

    max_prunes = min(max_prunes, n_start - (k_pca + 2))
    final_target_n = target_n_airfoils if target_n_airfoils is not None else (n_start - max_prunes)
    X_muiuc: np.ndarray | None = None
    retained_names: set[str] = set()

    history: dict[str, list[float]] = {
        "n_airfoils": [],
        "max_void_mah": [],
        "p95_void_mah": [],
        "geom_sigma": [],
        "p95_sigma": [],
    }

    for step in range(max_prunes + 1):
        names = list(pruned_dict.keys())
        X_curr = np.stack(list(pruned_dict.values()), axis=0)
        n_curr = len(names)

        if n_curr == final_target_n:
            X_muiuc = X_curr.copy()
            retained_names = set(names)

        Xc = X_curr - np.mean(X_curr, axis=0, keepdims=True)
        U, _, _ = np.linalg.svd(Xc, full_matrices=False)
        Z_mah = U[:, :k_pca]  # Identical to (U[:, :k] * S[:k]) / S[:k]

        z_sq = np.sum(Z_mah**2, axis=1)
        d_sq = np.clip(z_sq[:, None] + z_sq[None, :] - 2.0 * (Z_mah @ Z_mah.T), 0.0, None)
        np.fill_diagonal(d_sq, np.inf)
        nn_dists = np.sqrt(np.min(d_sq, axis=1))

        max_void = float(np.max(nn_dists))
        p95_void = float(np.percentile(nn_dists, 95.0))
        isolated_idx = int(np.argmax(nn_dists))

        history["n_airfoils"].append(float(n_curr))
        history["max_void_mah"].append(max_void)
        history["p95_void_mah"].append(p95_void)
        history["geom_sigma"].append(max_void * np.sqrt(n_curr))
        history["p95_sigma"].append(p95_void * np.sqrt(n_curr))

        if step < max_prunes:
            pruned_dict.pop(names[isolated_idx])

    if X_muiuc is None:
        X_muiuc = np.stack(list(pruned_dict.values()), axis=0)
    if not retained_names:
        retained_names = set(pruned_dict.keys())

    X_pruned_out = np.stack(
        [np.asarray(vec, dtype=np.float64).ravel() for k_name, vec in valid_airfoils_dict.items() if k_name not in retained_names],
        axis=0,
    )

    n_target = X_muiuc.shape[0]

    # Fit CST weights to the raw cleaned UIUC seeds & draw matched-N NeuralFoil-style blended samples
    seed_w, B_mat, seed_te = fit_cst_weights(x_cos, X_raw, n_weights_per_side=n_cst_per_side)
    X_nf_cst, W_nf_cst, cst_valid_yield = sample_neuralfoil_style_cst(
        seed_cst_weights=seed_w,
        B=B_mat,
        x_cos=x_cos,
        seed_te_terms=seed_te,
        n_samples=n_target,
        rng_seed=rng_seed,
    )
    print(f"NeuralFoil-style CST matched sample (N={n_target}): non-intersecting yield = {cst_valid_yield:.1%}")


    # Evaluate all 3 representations on equal footing (using native CST coords for CST box-fill/distortion!)
    raw_w, _, _ = fit_cst_weights(x_cos, X_raw, n_weights_per_side=n_cst_per_side)
    X_raw_cst_recon = np.hstack([
        (raw_w[:, :n_cst_per_side] @ B_mat.T) + x_cos[None, :] * seed_te[:, 0:1],
        (raw_w[:, n_cst_per_side:] @ B_mat.T) + x_cos[None, :] * seed_te[:, 1:2],
    ])
    audits = {
        "Raw UIUC": evaluate_space_filling("Raw UIUC", X_raw, native_coords=None, k=k_pca),
        "CST": evaluate_space_filling("CST", X_nf_cst, native_coords=W_nf_cst, k=k_pca),
        "Pruned mUIUC": evaluate_space_filling("Pruned mUIUC", X_muiuc, native_coords=None, k=k_pca),
    }
    datasets = {
        "Raw UIUC": X_raw,
        "CST": X_nf_cst,
        "Pruned mUIUC": X_muiuc,
        "Pruned Outliers": X_pruned_out,
        "Raw CST Recon": X_raw_cst_recon,
        "raw_cst_w": raw_w,
        "nf_cst_w": W_nf_cst,
    }
    return history, audits, datasets


def _compute_pca_recon_rmse(X_eval: np.ndarray, X_basis_train: np.ndarray, k_pca: int) -> np.ndarray:
    """Projects `X_eval` onto the top `k_pca` un-whitened modes of `X_basis_train` and returns surface RMSE (y/c)."""
    mu = np.mean(X_basis_train, axis=0, keepdims=True)
    Xc_train = X_basis_train - mu
    _, _, Vt = np.linalg.svd(Xc_train, full_matrices=False)
    V_k = Vt[:k_pca].T  # (2*M, k_pca)

    Xc_eval = X_eval - mu
    X_hat = mu + (Xc_eval @ V_k) @ V_k.T
    return np.sqrt(np.mean((X_eval - X_hat) ** 2, axis=1))


def plot_figure2_space_filling(
    history: dict[str, list[float]],
    audits: dict[str, SpaceFillingAudit],
    datasets: dict[str, np.ndarray],
    k_pca: int = 16,
    export_pdf: str | Path | None = None,
) -> go.Figure:
    """Builds the 4-panel Figure 2 comparing Raw UIUC, CST, and Pruned mUIUC.

    Panels:
      a: Iterative Mahalanobis pruning trajectory (tight reversed x-range, Max vs P95 legend, start/end callouts)
      b: Empirical CDF of nearest-neighbor isolation with explicit mUIUC ceiling vs >10σ outlier tails
      c: Surface reconstruction RMSE histogram in the refined mUIUC PCA-16 basis (Retained vs Pruned-Out vs CST-16)
      d: Pairwise parameter-to-surface metric isometry scatter (||Δp||_2 vs ||Δx||_2)
    """
    colors = {
        "Raw UIUC": "#7F7F7F",         # Neutral slate grey
        "CST": "#D55E00",              # Vermilion
        "Pruned mUIUC": "#0072B2",     # Deep blue
        "Pruned Outliers": "#CC79A7",  # Okabe-Ito reddish purple (distinct for held-out pruned shapes!)
    }
    dashes = {"Raw UIUC": "dot", "CST": "dash", "Pruned mUIUC": "solid"}

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Iterative PCA Pruning Trajectory",
            "Nearest-Neighbor Isolation Distribution (ECDF)",
            f"mUIUC Basis Surface Reconstruction Error (k={k_pca})",
            "Parameter-to-Surface Metric Isometry",
        ),
        horizontal_spacing=0.11,
        vertical_spacing=0.17,
    )

    # =========================================================================
    # Panel a (1, 1): Iterative Pruning History (tight reversed range, inward callouts)
    # =========================================================================
    n_arr = np.asarray(history["n_airfoils"])
    max_sig = np.asarray(history["geom_sigma"])
    p95_sig = np.asarray(history["p95_sigma"])

    fig.add_trace(
        go.Scatter(
            x=n_arr,
            y=max_sig,
            mode="lines",
            name="Max Isolation (σ<sub>max</sub>)",
            legend="legend",
            line=dict(color="#111111", width=2.2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=n_arr,
            y=p95_sig,
            mode="lines",
            name="95th Pctl Isolation (σ<sub>95</sub>)",
            legend="legend",
            line=dict(color="#009E73", width=1.9, dash="dash"),
        ),
        row=1,
        col=1,
    )

    raw_n = int(n_arr[0])
    raw_sig = float(max_sig[0])
    muiuc_n = audits["Pruned mUIUC"].n_foils
    muiuc_sig = audits["Pruned mUIUC"].geom_sigma_max

    fig.add_trace(
        go.Scatter(
            x=[raw_n, muiuc_n],
            y=[raw_sig, muiuc_sig],
            mode="markers",
            marker=dict(
                size=8,
                color=[colors["Raw UIUC"], colors["Pruned mUIUC"]],
                line=dict(color="#111111", width=1),
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=raw_n,
        y=raw_sig,
        xref="x",
        yref="y",
        text=f"Raw UIUC (N={raw_n}, σ={raw_sig:.2f})",
        showarrow=True,
        arrowhead=2,
        ax=55,
        ay=22,
        xanchor="left",
        font=dict(size=10, color="#333333"),
    )
    fig.add_annotation(
        x=muiuc_n,
        y=muiuc_sig,
        xref="x",
        yref="y",
        text=f"Pruned mUIUC (N={muiuc_n}, σ={muiuc_sig:.2f})",
        showarrow=True,
        arrowhead=2,
        ax=-55,
        ay=-150,
        xanchor="right",
        font=dict(size=10, color=colors["Pruned mUIUC"]),
    )

    # Explicit reversed range prevents Plotly annotation auto-padding from squishing the curve!
    pad_n = max(int(0.035 * abs(raw_n - muiuc_n)), 10)
    min_n_hist = int(np.min(n_arr))
    fig.update_xaxes(
        range=[raw_n + pad_n, min_n_hist - pad_n],
        title_text="Retained Airfoils <i>N</i>",
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Nearest-Neighbor Void (σ units)", row=1, col=1)

    # =========================================================================
    # Panel b (1, 2): Nearest-Neighbor ECDF + Explicit Max-Cap Vertical Line
    # =========================================================================
    for label in ("Raw UIUC", "CST", "Pruned mUIUC"):
        aud = audits[label]
        sorted_nn = np.sort(aud.nn_mah_dists)
        ecdf_y = np.arange(1, len(sorted_nn) + 1) / len(sorted_nn)
        fig.add_trace(
            go.Scatter(
                x=sorted_nn,
                y=ecdf_y,
                mode="lines",
                name=f"{label} (σ<sub>max</sub>={aud.geom_sigma_max:.2f})",
                legend="legend2",
                line=dict(color=colors[label], width=2.2, dash=dashes[label]),
            ),
            row=1,
            col=2,
        )

    fig.add_vline(
        x=muiuc_sig,
        line_dash="dot",
        line_color=colors["Pruned mUIUC"],
        line_width=1.8,
        row=1,
        col=2,  # type: ignore
    )
    fig.add_annotation(
        x=muiuc_sig,
        y=0.52,
        xref="x2",
        yref="y2",
        text=f"<b>mUIUC cap:<br>σ = {muiuc_sig:.2f}</b>",
        showarrow=True,
        arrowhead=2,
        ax=46,
        ay=0,
        font=dict(size=10, color=colors["Pruned mUIUC"]),
    )

    raw_max = audits["Raw UIUC"].geom_sigma_max
    cst_max = audits["CST"].geom_sigma_max
    fig.add_trace(
        go.Scatter(
            x=[raw_max, cst_max],
            y=[1.0, 1.0],
            mode="markers",
            marker=dict(size=7, symbol="x", color=[colors["Raw UIUC"], colors["CST"]]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    tail_x = max(raw_max, cst_max)
    fig.add_annotation(
        x=min(raw_max, cst_max),
        y=0.96,
        xref="x2",
        yref="y2",
        text=(
            f"Outlier tails:<br>"
            f"UIUC σ<sub>max</sub> = {raw_max:.1f}<br>"
            f"CST σ<sub>max</sub> = {cst_max:.1f}"
        ),
        showarrow=True,
        arrowhead=2,
        ax=-52,
        ay=26,
        align="left",
        font=dict(size=9.5, color="#333333"),
    )
    fig.update_xaxes(title_text="Nearest-Neighbor Distance (σ units)", range=[0.0, tail_x * 1.07], row=1, col=2)
    fig.update_yaxes(title_text="Empirical CDF", range=[0.0, 1.05], row=1, col=2)

    # =========================================================================
    # Panel c (2, 1): Out-of-Basis vs. In-Basis Surface Reconstruction RMSE
    # =========================================================================
    X_mu = datasets["Pruned mUIUC"]
    X_out = datasets["Pruned Outliers"]

    rmse_in = _compute_pca_recon_rmse(X_mu, X_mu, k_pca=k_pca)
    rmse_out = _compute_pca_recon_rmse(X_out, X_mu, k_pca=k_pca)

    log_in = np.log10(np.clip(rmse_in, 1e-8, None))
    log_out = np.log10(np.clip(rmse_out, 1e-8, None))

    series_c: list[tuple[str, np.ndarray, np.ndarray, str]] = [
        (f"Retained mUIUC (n={len(rmse_in)})", log_in, rmse_in, colors["Pruned mUIUC"]),
        (f"Pruned UIUC Outliers (n={len(rmse_out)})", log_out, rmse_out, colors["Pruned Outliers"]),
    ]
    if "Raw CST Recon" in datasets:
        rmse_cst = np.sqrt(np.mean((datasets["Raw UIUC"] - datasets["Raw CST Recon"]) ** 2, axis=1))
        log_cst = np.log10(np.clip(rmse_cst, 1e-8, None))
        series_c.append((f"CST-16 Direct Fit (n={len(rmse_cst)})", log_cst, rmse_cst, colors["CST"]))

    lo_bin = float(min(np.min(s[1]) for s in series_c)) - 0.08
    hi_bin = float(max(np.max(s[1]) for s in series_c)) + 0.08
    bin_size = (hi_bin - lo_bin) / 34.0

    for s_label, log_vals, raw_vals, s_color in series_c:
        p95_err = float(np.percentile(raw_vals, 95.0))
        fig.add_trace(
            go.Histogram(
                x=log_vals,
                histnorm="probability density",
                xbins=dict(start=lo_bin, end=hi_bin, size=bin_size),
                name=f"{s_label} — P95={p95_err * 100:.3f}%c",
                legend="legend3",
                opacity=0.52,
                marker=dict(color=s_color, line=dict(color=s_color, width=1.1)),
            ),
            row=2,
            col=1,
        )

    # Reference vertical line at 0.1% chord (10^-3 c, typical wind-tunnel / manufacturing contour tolerance)
    fig.add_vline(
        x=-3.0,
        line_dash="dash",
        line_color="#333333",
        line_width=1.5,
        row=2,
        col=1,  # type: ignore
    )
    fig.add_annotation(
        x=-3.0,
        y=0.92,
        xref="x3",
        yref="y3 domain",
        text="0.1%<i>c</i> (10<sup>−3</sup>)",
        showarrow=False,
        xanchor="left",
        xshift=6,
        font=dict(size=9.5, color="#333333"),
    )

    # Clean power-of-10 tick labels on log10 x-axis
    tick_powers = list(range(int(np.floor(lo_bin)), int(np.ceil(hi_bin)) + 1))
    fig.update_xaxes(
        title_text="Surface Reconstruction RMSE (Δ<i>y</i><sub>RMS</sub> / <i>c</i>)",
        range=[lo_bin, hi_bin],
        tickvals=tick_powers,
        ticktext=[f"10<sup>{p}</sup>" for p in tick_powers],
        row=2,
        col=1,
    )
    fig.update_yaxes(title_text="Probability Density", row=2, col=1)

    # =========================================================================
    # Panel d (2, 2): Clean Metric Isometry Scatter (||Δp||_2 vs ||Δx||_2)
    # =========================================================================
    rng = np.random.default_rng(7)
    X_cst = datasets["CST"]
    W_cst = datasets["nf_cst_w"][:, :k_pca]

    Xc_mu = X_mu - np.mean(X_mu, axis=0, keepdims=True)
    U_mu, S_mu, _ = np.linalg.svd(Xc_mu, full_matrices=False)
    Z_mu = U_mu[:, :k_pca] * S_mu[:k_pca]

    n_pairs = 900
    i_cst, j_cst = rng.integers(0, len(X_cst), size=n_pairs), rng.integers(0, len(X_cst), size=n_pairs)
    m_cst = i_cst != j_cst
    dx_cst = np.linalg.norm(X_cst[i_cst[m_cst]] - X_cst[j_cst[m_cst]], axis=1)
    dp_cst_raw = np.linalg.norm(W_cst[i_cst[m_cst]] - W_cst[j_cst[m_cst]], axis=1)
    cst_scale = float(np.dot(dx_cst, dp_cst_raw) / max(float(np.dot(dx_cst, dx_cst)), 1e-15))
    dp_cst = dp_cst_raw / max(cst_scale, 1e-15)

    i_mu, j_mu = rng.integers(0, len(X_mu), size=n_pairs), rng.integers(0, len(X_mu), size=n_pairs)
    m_mu = i_mu != j_mu
    dx_mu = np.linalg.norm(X_mu[i_mu[m_mu]] - X_mu[j_mu[m_mu]], axis=1)
    dp_mu = np.linalg.norm(Z_mu[i_mu[m_mu]] - Z_mu[j_mu[m_mu]], axis=1)

    max_xy = float(max(np.percentile(dx_cst, 99.5), np.percentile(dx_mu, 99.5), np.percentile(dp_cst, 99.5))) * 1.05

    fig.add_trace(
        go.Scatter(
            x=dx_cst,
            y=dp_cst,
            mode="markers",
            name=f"CST-16 (CV={audits['CST'].metric_distortion_cv:.1%})",
            legend="legend4",
            marker=dict(size=4.5, color=colors["CST"], opacity=0.38),
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=dx_mu,
            y=dp_mu,
            mode="markers",
            name=f"mUIUC PCA-16 (CV={audits['Pruned mUIUC'].metric_distortion_cv:.2%})",
            legend="legend4",
            marker=dict(size=4.5, color=colors["Pruned mUIUC"], opacity=0.65),
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, max_xy],
            y=[0.0, max_xy],
            mode="lines",
            name="Exact Isometry",
            showlegend=False,
            line=dict(color="#111111", width=1.2, dash="dot"),
        ),
        row=2,
        col=2,
    )
    fig.update_xaxes(title_text="Physical Surface Distance ‖Δ<b>x</b>‖<sub>2</sub>", range=[0.0, max_xy], row=2, col=2)
    fig.update_yaxes(title_text="Scaled Parameter Distance ‖Δ<b>p</b>‖<sub>2</sub>", range=[0.0, max_xy], row=2, col=2)

    # Nature Portfolio bold lowercase panel labels (a, b, c, d)
    panel_coords = [(-0.07, 1.06, "a"), (0.48, 1.06, "b"), (-0.07, 0.45, "c"), (0.48, 0.45, "d")]
    for px, py, tag in panel_coords:
        fig.add_annotation(
            x=px,
            y=py,
            xref="paper",
            yref="paper",
            text=f"<b>{tag}</b>",
            showarrow=False,
            font=dict(family="Arial, Helvetica, sans-serif", size=14, color="#000000"),
        )

    legend_style = dict(
        bgcolor="rgba(255,255,255,0.84)",
        bordercolor="rgba(180,180,180,0.6)",
        borderwidth=1,
        font=dict(size=9.2),
    )
    fig.update_layout(
        template="plotly_white",
        barmode="overlay",
        width=1080,
        height=790,
        font=dict(family="Arial, Helvetica, sans-serif", size=11, color="#111111"),
        margin=dict(l=72, r=40, t=55, b=55),
        legend=dict(x=0.44, y=0.98, xanchor="right", yanchor="top", **legend_style),
        legend2=dict(x=0.99, y=0.59, xanchor="right", yanchor="bottom", **legend_style),
        legend3=dict(x=0.01, y=0.42, xanchor="left", yanchor="top", **legend_style),
        legend4=dict(x=0.56, y=0.42, xanchor="left", yanchor="top", **legend_style),
    )

    if export_pdf is not None:
        out_path = Path(export_pdf)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(out_path), format="pdf")

    return fig
if __name__ == "__main__":
    run_dir = Path(__file__).resolve().parent

    valid_airfoils_dict = validate_library()

    history, audits, datasets = run_pruning_and_audits(
        valid_airfoils_dict,
        max_prunes=250,          # Traces full curve in Panel 2a
        target_n_airfoils=1400,  # Set to your exact chosen mUIUC airfoil count!
        k_pca=16,
    )
    fig2 = plot_figure2_space_filling(history, audits, datasets=datasets, k_pca=16, export_pdf=run_dir / "figures/fig2_space_filling.pdf")
    fig2.show()