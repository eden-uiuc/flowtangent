"""04_reproduce_validation.py: End-to-end reproduction of mUIUC-4D validation figures and LaTeX tables.

Reads strictly from the four archived release artifacts:
  1. mUIUC_4D_final.zarr (or muiuc_4d.zarr)
  2. pca_basis.safetensors
  3. ood_airfoils.safetensors
  4. splits_benchmark.json
"""

from __future__ import annotations

import argparse
import json
import math
import string
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
import xarray as xr
from plotly.subplots import make_subplots
from safetensors import safe_open
from safetensors.numpy import load_file
from tqdm.auto import tqdm

import flowtangent as ft
from flowtangent.components.airfoils._data import _AF_REGISTRY

# ======================================================================================================================
# Helper Functions
# ======================================================================================================================


def load_release_bundle(data_dir: Path) -> dict:
    """Loads spectral basis, OOD holdouts, split manifest, and raw Zarr dataset."""
    pca_path = data_dir / "pca_basis.safetensors"
    ood_path = data_dir / "ood_airfoils.safetensors"
    splits_path = data_dir / "splits_benchmark.json"
    zarr_path = data_dir / "mUIUC_4D.zarr"

    for p in (pca_path, ood_path, splits_path, zarr_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing required release artifact: {p}")

    pca = load_file(str(pca_path))
    with safe_open(str(pca_path), framework="numpy") as f:
        pca_meta = f.metadata() or {}
    core_names = json.loads(pca_meta["foil_names_json"])

    ood = load_file(str(ood_path))
    with safe_open(str(ood_path), framework="numpy") as f:
        ood_meta = f.metadata() or {}
    ood_names = json.loads(ood_meta["foil_names_json"])

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    ds_raw = xr.open_zarr(str(zarr_path), consolidated=True)

    return {
        "pca": pca,
        "core_names": core_names,
        "ood": ood,
        "ood_names": ood_names,
        "splits": splits,
        "ds_raw": ds_raw,
        "zarr_path": zarr_path,
    }


def build_clean_tabular_dataset(zarr_path: Path, pca: dict, core_names: list[str], name_func=Callable):
    """Applies the 3-gate hygiene protocol and attaches 16-mode un-whitened PCA coordinates."""
    muiuc_raw = ft.utils.data.XArrayDataset(source=str(zarr_path)).to_tabular(["run", "alpha"])
    muiuc = muiuc_raw.dropna(["alpha"])  # Gate 1: BL non-convergence
    muiuc.proxy.ds.load()

    # Gate 2: Worker wall-time timeouts (Re == 0)
    muiuc = muiuc.filter(jnp.nonzero(muiuc.Re != 0.0)[0])

    # Gate 3: Physical admissibility bounds
    admissible = (muiuc.CD >= 1e-3) & (muiuc.CD <= 1.0) & (jnp.abs(muiuc.CM) <= 1.0)
    muiuc = muiuc.filter(jnp.nonzero(admissible)[0])

    muiuc = muiuc.add_variable("log10_Re", jnp.log10(muiuc.Re), quiet=True)
    muiuc = muiuc.add_variable("log10_CD", jnp.log10(muiuc.CD), quiet=True)

    muiuc = muiuc.transform_variable(name_func)

    # Map each record's foil_name to its 16-mode un-whitened Z_muiuc row
    name_to_idx = {name: i for i, name in enumerate(core_names)}
    foil_strings = np.asarray(muiuc.foil_name)
    row_indices = np.fromiter(
        (name_to_idx[str(s).strip()] for s in foil_strings), dtype=np.int32, count=len(foil_strings)
    )
    z_coords = pca["Z_muiuc"][row_indices]  # (N_clean, 16)

    for m in range(z_coords.shape[1]):
        muiuc = muiuc.add_variable(f"z_{m + 1}", jnp.asarray(z_coords[:, m]), quiet=True)

    # Normalize inputs via FlowTangent Design Space
    y_af = ft.models.design.Parameter(name="y_af", is_transform=True, transform_sources=("foil_name",))
    Mach = ft.models.design.Parameter(name="Mach")
    Re = ft.models.design.Parameter(name="log10_Re")
    flap_loc = ft.models.design.Parameter(name="flap_x/c")
    flap_angle = ft.models.design.Parameter(name="flap_angle")
    alpha = ft.models.design.Parameter(name="alpha")

    CL = ft.models.design.Parameter(name="CL", is_output=True)
    CD = ft.models.design.Parameter(name="log10_CD", is_output=True)
    CM = ft.models.design.Parameter(name="CM", is_output=True)

    theta = (y_af, Mach, Re, flap_loc, flap_angle, alpha, CL, CD, CM)

    geofold = ft.models.manifolds.LinearPCA(input_dim=256, latent_dim=16, whiten=False).fit(jnp.asarray(pca["Y_muiuc"]))
    machfold = ft.models.manifolds.ScalingManifold(method="normalize", mean=muiuc.Mach.mean(), std=muiuc.Mach.std())
    refold = ft.models.manifolds.ScalingManifold(
        method="normalize", mean=muiuc.log10_Re.mean(), std=muiuc.log10_Re.std()
    )
    hingefold = ft.models.manifolds.ScalingManifold(
        method="normalize",
        mean=getattr(muiuc, "flap_x/c").mean(),
        std=getattr(muiuc, "flap_x/c").std(),
    )
    deltafold = ft.models.manifolds.ScalingManifold(
        method="normalize", mean=muiuc.flap_angle.mean(), std=muiuc.flap_angle.std()
    )
    alphafold = ft.models.manifolds.ScalingManifold(method="normalize", mean=muiuc.alpha.mean(), std=muiuc.alpha.std())

    mfold = geofold + machfold + refold + hingefold + deltafold + alphafold

    CL_pce = ft.models.surrogates.PolynomialChaos(name="CL", input_dim=21, output_dim=1)
    CD_pce = ft.models.surrogates.PolynomialChaos(name="CD", input_dim=21, output_dim=1)
    CM_pce = ft.models.surrogates.PolynomialChaos(name="CM", input_dim=21, output_dim=1)

    d_space = ft.models.DesignSpace(dataset=muiuc, manifold=mfold, parameters=theta, surrogate=CL_pce | CD_pce | CM_pce)
    DL, _ = d_space.get_dataloaders(batch_size=4096)
    ZDL = ft.utils.data.LatentDataLoader(DL, manifold=mfold)

    Z_chunks, Y_chunks = zip(
        *[(np.asarray(xb), np.asarray(yb)) for xb, yb in tqdm(ZDL, desc="Loading Manifold Projections")]
    )
    Z_raw = np.vstack(Z_chunks)
    Z_all = Z_raw[:, 1, :] if Z_raw.ndim == 3 else Z_raw
    Y_raw = np.vstack(Y_chunks)
    Y_all = Y_raw[:, 1, :] if Y_raw.ndim == 3 else Y_raw

    return muiuc_raw, muiuc, Z_all, Y_all


# ======================================================================================================================
# FIGURE 1
# ======================================================================================================================


def _deflect_plain_flap(
    x_cos: np.ndarray,
    y_up: np.ndarray,
    y_lo: np.ndarray,
    hinge_xc: float,
    flap_deg: float,
    hinge_ymid_frac: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float]]:
    """Applies rigid-body plain-flap rotation downstream of `hinge_xc` (positive `flap_deg` = downward TE)."""
    yh_up = float(np.interp(hinge_xc, x_cos, y_up))
    yh_lo = float(np.interp(hinge_xc, x_cos, y_lo))
    y_hinge = yh_lo + hinge_ymid_frac * (yh_up - yh_lo)

    # Downward TE deflection corresponds to clockwise rotation (-flap_deg in right-handed x-y plane)
    theta = -np.deg2rad(flap_deg)
    c_t, s_t = np.cos(theta), np.sin(theta)

    def _rot_branch(xv: np.ndarray, yv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        aft = xv > hinge_xc
        dx = xv[aft] - hinge_xc
        dy = yv[aft] - y_hinge
        x_out, y_out = xv.copy(), yv.copy()
        x_out[aft] = hinge_xc + c_t * dx - s_t * dy
        y_out[aft] = y_hinge + s_t * dx + c_t * dy
        return x_out, y_out

    xu_d, yu_d = _rot_branch(x_cos, y_up)
    xl_d, yl_d = _rot_branch(x_cos, y_lo)
    return xu_d, yu_d, xl_d, yl_d, (hinge_xc, y_hinge)


def plot_figure1_basis_and_flap(
    Y_muiuc: np.ndarray,
    k_pca: int = 16,
    sigma_mult: float = 2.0,
    out_path: str | Path | None = None,
) -> go.Figure:
    """Builds a 3x3 Figure 1 showing Modes 1-6 (±2σ physical perturbations), flap kinematics, and cumulative variance.

    Args:
        Y_muiuc: Retained mUIUC airfoil matrix of shape `(N_foils, 2 * M)` ordered `[y_upper, y_lower]`.
        k_pca: Retained spectral truncation rank (16).
        sigma_mult: Standard-deviation multiple for mode perturbation envelopes (default ±2σ).
        out_path: Optional path for single-file vector PDF export.
    """
    X = np.asarray(Y_muiuc, dtype=np.float64)
    n_foils, two_m = X.shape
    m_pts = two_m // 2

    theta = np.linspace(0.0, np.pi, m_pts)
    x_cos = 0.5 * (1.0 - np.cos(theta))

    mu = np.mean(X, axis=0)
    Xc = X - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    # Per-mode empirical standard deviation in un-whitened L2 coordinates and % variance explained
    mode_std = S / np.sqrt(max(n_foils - 1, 1))
    eig_var = S**2
    var_pct = 100.0 * eig_var / np.sum(eig_var)
    cum_var_pct = np.cumsum(var_pct)

    mode_titles = [f"Mode {i + 1} ({var_pct[i]:.1f}% var, σ<sub>{i + 1}</sub>={mode_std[i]:.3f})" for i in range(6)]
    row3_titles = [
        "Flap Deflection Sweep (x<sub>h</sub>/c = 0.75)",
        "Flap Hinge Station Sweep (δ<sub>f</sub> = +12°)",
        f"Cumulative Surface Variance (k = 1..{k_pca})",
    ]

    fig = make_subplots(
        rows=3,
        cols=3,
        subplot_titles=tuple(mode_titles + row3_titles),
        horizontal_spacing=0.075,
        vertical_spacing=0.13,
    )

    c_mean, c_plus, c_minus = "#111111", "#0072B2", "#D55E00"

    def _closed_loop(xu: np.ndarray, yu: np.ndarray, xl: np.ndarray, yl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.concatenate([xu[::-1], xl[1:]]), np.concatenate([yu[::-1], yl[1:]])

    mu_x, mu_y = _closed_loop(x_cos, mu[:m_pts], x_cos, mu[m_pts:])

    # =========================================================================
    # Rows 1-2 (Panels a-f): First 6 Un-Whitened Physical PCA Modes
    # =========================================================================
    for idx in range(6):
        r_i = (idx // 3) + 1
        c_i = (idx % 3) + 1
        show_leg = idx == 0

        delta_vec = sigma_mult * mode_std[idx] * Vt[idx]
        s_plus = mu + delta_vec
        s_minus = mu - delta_vec

        px_p, py_p = _closed_loop(x_cos, s_plus[:m_pts], x_cos, s_plus[m_pts:])
        px_m, py_m = _closed_loop(x_cos, s_minus[:m_pts], x_cos, s_minus[m_pts:])

        fig.add_trace(
            go.Scatter(
                x=mu_x,
                y=mu_y,
                mode="lines",
                name="Mean Airfoil s̄",
                legend="legend",
                showlegend=show_leg,
                line=dict(color=c_mean, width=1.8),
            ),
            row=r_i,
            col=c_i,
        )
        fig.add_trace(
            go.Scatter(
                x=px_p,
                y=py_p,
                mode="lines",
                name=f"+{sigma_mult:.0f}σ<sub>m</sub> Mode Perturbation",
                legend="legend",
                showlegend=show_leg,
                line=dict(color=c_plus, width=1.8, dash="solid"),
            ),
            row=r_i,
            col=c_i,
        )
        fig.add_trace(
            go.Scatter(
                x=px_m,
                y=py_m,
                mode="lines",
                name=f"−{sigma_mult:.0f}σ<sub>m</sub> Mode Perturbation",
                legend="legend",
                showlegend=show_leg,
                line=dict(color=c_minus, width=1.8, dash="dash"),
            ),
            row=r_i,
            col=c_i,
        )
        fig.update_xaxes(range=[-0.03, 1.03], dtick=0.25, showticklabels=(r_i == 2), row=r_i, col=c_i)
        fig.update_yaxes(
            range=[-0.16, 0.19],
            title_text="<i>y / c</i>" if c_i == 1 else "",
            row=r_i,
            col=c_i,
        )

    for c_i in range(1, 4):
        fig.update_xaxes(title_text="<i>x / c</i>", row=2, col=c_i)

    # =========================================================================
    # Row 3, Col 1 (Panel g): Plain-Flap Deflection Envelope (-10°, 0°, +15°)
    # =========================================================================
    flap_specs = [
        (-10.0, "δ<sub>f</sub> = −10°", "#009E73", "dot"),
        (0.0, "δ<sub>f</sub> = 0° (Clean)", "#111111", "solid"),
        (15.0, "δ<sub>f</sub> = +15°", "#D55E00", "dash"),
    ]
    hinge_pt = (0.75, 0.0)
    for f_deg, f_lbl, f_col, f_dash in flap_specs:
        xu, yu, xl, yl, hinge_pt = _deflect_plain_flap(x_cos, mu[:m_pts], mu[m_pts:], 0.75, f_deg)
        lx, ly = _closed_loop(xu, yu, xl, yl)
        fig.add_trace(
            go.Scatter(
                x=lx,
                y=ly,
                mode="lines",
                name=f_lbl,
                legend="legend2",
                line=dict(color=f_col, width=1.9, dash=f_dash),
            ),
            row=3,
            col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=[hinge_pt[0]],
            y=[hinge_pt[1]],
            mode="markers",
            showlegend=False,
            marker=dict(size=7, color="#0072B2", symbol="circle-open", line=dict(width=2)),
        ),
        row=3,
        col=1,
    )
    fig.update_xaxes(title_text="<i>x / c</i>", range=[-0.03, 1.03], dtick=0.25, row=3, col=1)
    fig.update_yaxes(title_text="<i>y / c</i>", range=[-0.16, 0.19], row=3, col=1)

    # =========================================================================
    # Row 3, Col 2 (Panel h): Flap Hinge Station Bounds (x_h/c in {0.60, 0.78, 0.95})
    # =========================================================================
    hinge_specs = [
        (0.60, "x<sub>h</sub>/c = 0.60", "#0072B2", "solid"),
        (0.78, "x<sub>h</sub>/c = 0.78", "#009E73", "dash"),
        (0.95, "x<sub>h</sub>/c = 0.95", "#CC79A7", "dot"),
    ]
    h_xs, h_ys, h_cols = [], [], []
    for h_xc, h_lbl, h_col, h_dash in hinge_specs:
        xu, yu, xl, yl, hp = _deflect_plain_flap(x_cos, mu[:m_pts], mu[m_pts:], h_xc, 12.0)
        lx, ly = _closed_loop(xu, yu, xl, yl)
        h_xs.append(hp[0])
        h_ys.append(hp[1])
        h_cols.append(h_col)
        fig.add_trace(
            go.Scatter(
                x=lx,
                y=ly,
                mode="lines",
                name=h_lbl,
                legend="legend3",
                line=dict(color=h_col, width=1.9, dash=h_dash),
            ),
            row=3,
            col=2,
        )
    fig.add_trace(
        go.Scatter(
            x=h_xs,
            y=h_ys,
            mode="markers",
            showlegend=False,
            marker=dict(size=7, color=h_cols, symbol="diamond"),
        ),
        row=3,
        col=2,
    )
    fig.update_xaxes(title_text="<i>x / c</i>", range=[-0.03, 1.03], dtick=0.25, row=3, col=2)
    fig.update_yaxes(range=[-0.16, 0.19], row=3, col=2)

    # =========================================================================
    # Row 3, Col 3 (Panel i): Unexplained Residual Variance 100 - CumVar (%)
    # =========================================================================
    m_idx = np.arange(1, k_pca + 1)
    residual_pct = np.clip(100.0 - cum_var_pct[:k_pca], 1e-5, 100.0)
    fig.add_trace(
        go.Scatter(
            x=m_idx,
            y=residual_pct,
            mode="lines+markers",
            showlegend=False,
            marker=dict(size=5.5, color="#0072B2"),
            line=dict(color="#0072B2", width=2.1),
        ),
        row=3,
        col=3,
    )
    fig.add_annotation(
        x=k_pca,
        y=np.log10(residual_pct[-1]),
        xref="x9",
        yref="y9",
        text=f"k={k_pca}: {cum_var_pct[k_pca - 1]:.3f}% var",
        showarrow=True,
        arrowhead=2,
        ax=-58,
        ay=-48,
        font=dict(size=9.5, color="#0072B2"),
    )
    fig.update_xaxes(title_text="Retained PCA Modes <i>k</i>", dtick=3, range=[0.5, k_pca + 0.6], row=3, col=3)
    fig.update_yaxes(title_text="Unexplained Variance (%)", type="log", row=3, col=3)

    # Nature bold lowercase panel labels (a..i)
    tags = "abcdefghi"
    row_ys = [1.045, 0.68, 0.31]
    col_xs = [-0.055, 0.305, 0.665]
    for r_i, py in enumerate(row_ys):
        for c_i, px in enumerate(col_xs):
            fig.add_annotation(
                x=px,
                y=py,
                xref="paper",
                yref="paper",
                text=f"<b>{tags[3 * r_i + c_i]}</b>",
                showarrow=False,
                font=dict(family="Arial, Helvetica, sans-serif", size=13, color="#000000"),
            )

    leg_box = dict(
        bgcolor="rgba(255,255,255,0.85)",
        bordercolor="rgba(180,180,180,0.6)",
        borderwidth=1,
        font=dict(size=8.8),
    )
    fig.update_layout(
        template="plotly_white",
        width=1120,
        height=820,
        font=dict(family="Arial, Helvetica, sans-serif", size=10.5, color="#111111"),
        margin=dict(l=65, r=30, t=58, b=52),
        legend=dict(orientation="h", x=0.0, y=1.085, xanchor="left", yanchor="top", **leg_box),
        legend2=dict(x=0.008, y=0.01, xanchor="left", yanchor="bottom", **leg_box),
        legend3=dict(x=0.37, y=0.01, xanchor="left", yanchor="bottom", **leg_box),
    )

    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(out_path), format="pdf")

    return fig


# ======================================================================================================================
# FIGURE 2
# ======================================================================================================================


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


def sample_cst(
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


def compute_pca_recon_rmse(X_eval: np.ndarray, X_basis_train: np.ndarray, k_pca: int) -> np.ndarray:
    """Projects `X_eval` onto the top `k_pca` un-whitened modes of `X_basis_train` and returns surface RMSE (y/c)."""
    mu = np.mean(X_basis_train, axis=0, keepdims=True)
    Xc_train = X_basis_train - mu
    _, _, Vt = np.linalg.svd(Xc_train, full_matrices=False)
    V_k = Vt[:k_pca].T  # (2*M, k_pca)

    Xc_eval = X_eval - mu
    X_hat = mu + (Xc_eval @ V_k) @ V_k.T
    return np.sqrt(np.mean((X_eval - X_hat) ** 2, axis=1))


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
        [
            np.asarray(vec, dtype=np.float64).ravel()
            for k_name, vec in valid_airfoils_dict.items()
            if k_name not in retained_names
        ],
        axis=0,
    )

    n_target = X_muiuc.shape[0]

    # Fit CST weights to the raw cleaned UIUC seeds & draw matched-N NeuralFoil-style blended samples
    seed_w, B_mat, seed_te = fit_cst_weights(x_cos, X_raw, n_weights_per_side=n_cst_per_side)
    X_nf_cst, W_nf_cst, cst_valid_yield = sample_cst(
        seed_cst_weights=seed_w,
        B=B_mat,
        x_cos=x_cos,
        seed_te_terms=seed_te,
        n_samples=n_target,
        rng_seed=rng_seed,
    )
    print(f"CST matched sample (N={n_target}): non-intersecting yield = {cst_valid_yield:.1%}")

    # Evaluate all 3 representations on equal footing (using native CST coords for CST box-fill/distortion!)
    raw_w, _, _ = fit_cst_weights(x_cos, X_raw, n_weights_per_side=n_cst_per_side)
    X_raw_cst_recon = np.hstack(
        [
            (raw_w[:, :n_cst_per_side] @ B_mat.T) + x_cos[None, :] * seed_te[:, 0:1],
            (raw_w[:, n_cst_per_side:] @ B_mat.T) + x_cos[None, :] * seed_te[:, 1:2],
        ]
    )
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


def plot_figure2_space_filling(
    history: dict[str, list[float]],
    audits: dict[str, SpaceFillingAudit],
    datasets: dict[str, np.ndarray],
    k_pca: int = 16,
    out_path: str | Path | None = None,
) -> go.Figure:
    """Builds the 4-panel Figure 2 comparing Raw UIUC, CST, and Pruned mUIUC.

    Panels:
      a: Iterative Mahalanobis pruning trajectory (tight reversed x-range, Max vs P95 legend, start/end callouts)
      b: Empirical CDF of nearest-neighbor isolation with explicit mUIUC ceiling vs >10σ outlier tails
      c: Surface reconstruction RMSE histogram in the refined mUIUC PCA-16 basis (Retained vs Pruned-Out vs CST-16)
      d: Pairwise parameter-to-surface metric isometry scatter (||Δp||_2 vs ||Δx||_2)
    """
    colors = {
        "Raw UIUC": "#7F7F7F",  # Neutral slate grey
        "CST": "#D55E00",  # Vermilion
        "Pruned mUIUC": "#0072B2",  # Deep blue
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
        text=(f"Outlier tails:<br>UIUC σ<sub>max</sub> = {raw_max:.1f}<br>CST σ<sub>max</sub> = {cst_max:.1f}"),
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

    rmse_in = compute_pca_recon_rmse(X_mu, X_mu, k_pca=k_pca)
    rmse_out = compute_pca_recon_rmse(X_out, X_mu, k_pca=k_pca)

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

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(out_path), format="pdf")

    return fig


# ======================================================================================================================
# FIGURE 3
# ======================================================================================================================


def _tex_int(val: int) -> str:
    """Formats an integer with LaTeX-safe `{,}` thousand separators for text or math mode."""
    return f"{int(val):,}".replace(",", "{,}")


def write_hygiene_macros(
    macros_out: str | Path | None,
    *,
    n_runs: int,
    n_alphas: int,
    n_total: int,
    n_finished_runs: int,
    n_finished_pts: int,
    n_clean_pts: int,
) -> None:
    r"""Writes deterministic LaTeX `\newcommand` macros for the mUIUC-4D hygiene audit."""
    if macros_out is None:
        return

    n_timeout_runs = n_runs - n_finished_runs
    n_timeout_pts = n_total - n_finished_pts

    finished_run_pct = 100.0 * n_finished_runs / max(n_runs, 1)
    timeout_run_pct = 100.0 * n_timeout_runs / max(n_runs, 1)
    clean_of_finished_pct = 100.0 * n_clean_pts / max(n_finished_pts, 1)
    clean_net_pct = 100.0 * n_clean_pts / max(n_total, 1)

    lines = [
        "% Auto-generated by 04_reproduce_validation.py (Figure 3 Hygiene Audit)",
        "% Usage in prose: \\CleanRecordCount{} records (\\CleanNetYieldPct{}\\% of allocated slots)",
        f"\\newcommand{{\\ScheduledRunCount}}{{{_tex_int(n_runs)}}}",
        f"\\newcommand{{\\AlphasPerRun}}{{{int(n_alphas)}}}",
        f"\\newcommand{{\\AllocatedSlots}}{{{_tex_int(n_total)}}}",
        f"\\newcommand{{\\FinishedRunCount}}{{{_tex_int(n_finished_runs)}}}",
        f"\\newcommand{{\\TimeoutRunCount}}{{{_tex_int(n_timeout_runs)}}}",
        f"\\newcommand{{\\FinishedRunPct}}{{{finished_run_pct:.1f}}}",
        f"\\newcommand{{\\TimeoutRunPct}}{{{timeout_run_pct:.1f}}}",
        f"\\newcommand{{\\FinishedSlotCount}}{{{_tex_int(n_finished_pts)}}}",
        f"\\newcommand{{\\TimeoutSlotCount}}{{{_tex_int(n_timeout_pts)}}}",
        f"\\newcommand{{\\CleanRecordCount}}{{{_tex_int(n_clean_pts)}}}",
        f"\\newcommand{{\\CleanFinishedYieldPct}}{{{clean_of_finished_pct:.1f}}}",
        f"\\newcommand{{\\CleanNetYieldPct}}{{{clean_net_pct:.1f}}}",
    ]

    out_path = Path(macros_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  Saved LaTeX hygiene macros -> {out_path}")


def plot_figure3_from_muiuc_raw(
    muiuc_raw,
    n_alphas: int = 42,
    alphas_schedule: np.ndarray | None = None,
    sobol_subsample: int = 3000,
    fig_out: str | Path | None = None,
    macros_out: str | Path | None = None,
) -> go.Figure:
    """Plots 2D Sobol condition projections colored by per-polar yield (a-c) and Mach-stratified α survival (d).

    Panels:
      a: Sobol projection — log10(Re) vs. Mach (colored by polar yield %)
      b: Sobol projection — Mach vs. Flap Deflection δ_f (colored by polar yield %)
      c: Sobol projection — log10(Re) vs. Flap Deflection δ_f (colored by polar yield %)
      d: Polar survival (%) vs. α (overall curve with 0.25° stall markers + Mach-regime stratification)
    """
    if alphas_schedule is None:
        alphas_schedule = np.concatenate(
            [
                np.arange(0.0, 8.0, 1.0),
                np.arange(8.0, 15.25, 0.25),
                np.arange(-1.0, -6.0, -1.0),
            ]
        )
    alphas_schedule = np.asarray(alphas_schedule, dtype=np.float64)
    if len(alphas_schedule) != n_alphas:
        raise ValueError(f"Expected alphas_schedule of length {n_alphas}, got {len(alphas_schedule)}.")

    if hasattr(muiuc_raw, "proxy") and hasattr(muiuc_raw.proxy, "ds"):
        muiuc_raw.proxy.ds.load()

    re_flat = np.asarray(muiuc_raw.Re, dtype=np.float64).ravel()
    n_total = len(re_flat)
    if n_total % n_alphas != 0:
        raise ValueError(
            f"muiuc_raw length ({n_total}) is not a multiple of n_alphas={n_alphas}. "
            "Pass muiuc_raw prior to calling .dropna() or .filter()."
        )
    n_runs = n_total // n_alphas

    re_2d = re_flat.reshape(n_runs, n_alphas)
    mach_2d = np.asarray(muiuc_raw.Mach, dtype=np.float64).reshape(n_runs, n_alphas)
    flap_2d = np.asarray(muiuc_raw.flap_angle, dtype=np.float64).reshape(n_runs, n_alphas)

    alpha_2d = np.asarray(muiuc_raw.alpha, dtype=np.float64).reshape(n_runs, n_alphas)
    cd_2d = np.asarray(muiuc_raw.CD, dtype=np.float64).reshape(n_runs, n_alphas)
    cm_2d = np.asarray(muiuc_raw.CM, dtype=np.float64).reshape(n_runs, n_alphas)

    # Gate 1: Non-timeout runs (Re > 0)
    with np.errstate(all="ignore"):
        re_run = np.nanmax(np.where(re_2d == 0.0, np.nan, re_2d), axis=1)
    valid_run = ~np.isnan(re_run) & (re_run > 0.0)
    n_finished_runs = int(np.sum(valid_run))

    def _collapse_cond(arr_2d: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            return np.nanmedian(arr_2d[valid_run], axis=1)

    log_re_run = np.log10(re_run[valid_run])
    mach_run = _collapse_cond(mach_2d)
    flap_run = _collapse_cond(flap_2d)

    sort_a = np.argsort(alphas_schedule)
    alphas_sorted = alphas_schedule[sort_a]

    a_sub = alpha_2d[valid_run][:, sort_a]
    cd_sub = cd_2d[valid_run][:, sort_a]
    cm_sub = cm_2d[valid_run][:, sort_a]

    conv_mat = (
        ~np.isnan(a_sub) & ~np.isnan(cd_sub) & ~np.isnan(cm_sub) & (cd_sub >= 1e-3) & (cd_sub <= 1.0) & (cm_sub <= 1.0)
    )

    # Per-polar completion percentage across the 42 alpha steps
    polar_yield_pct = 100.0 * np.mean(conv_mat, axis=1)

    n_clean_pts = int(np.sum(conv_mat))
    n_finished_pts = n_finished_runs * n_alphas

    print(
        f"=== Figure 3 Hygiene Audit ===\n"
        f"  Total allocated slots : {n_total:,} ({n_runs:,} runs × {n_alphas} α)\n"
        f"  Non-timeout runs      : {n_finished_runs:,} / {n_runs:,} ({n_finished_runs / max(n_runs, 1):.1%})\n"
        f"  Clean converged pts   : {n_clean_pts:,} / {n_finished_pts:,} finished slots "
        f"({n_clean_pts / max(n_finished_pts, 1):.1%}; {n_clean_pts / max(n_total, 1):.1%} net)"
    )

    if macros_out is not None:
        write_hygiene_macros(
            macros_out,
            n_runs=n_runs,
            n_alphas=n_alphas,
            n_total=n_total,
            n_finished_runs=n_finished_runs,
            n_finished_pts=n_finished_pts,
            n_clean_pts=n_clean_pts,
        )

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Sobol Condition Coverage: log<sub>10</sub>(Re) vs. Mach",
            "Sobol Condition Coverage: Mach vs. Flap Deflection δ<sub>f</sub>",
            "Sobol Condition Coverage: log<sub>10</sub>(Re) vs. Flap Deflection δ<sub>f</sub>",
            "Polar Convergence Survival Across Incidence α",
        ),
        horizontal_spacing=0.11,
        vertical_spacing=0.17,
    )

    # Subsample finished Sobol runs once so Panels a, b, c show the exact same condition cohort
    rng = np.random.default_rng(0)
    ok_cond = ~np.isnan(log_re_run) & ~np.isnan(mach_run) & ~np.isnan(flap_run)
    ok_idx = np.flatnonzero(ok_cond)
    sub = rng.choice(ok_idx, size=min(sobol_subsample, len(ok_idx)), replace=False)

    # Sort subsample so lower-yield corner points render on top rather than getting buried under 100% points!
    sub = sub[np.argsort(polar_yield_pct[sub])[::-1]]

    shared_cbar = dict(
        title=dict(text="Polar Yield (%)", side="right", font=dict(size=9.5)),
        len=0.40,
        thickness=11,
        x=1.01,
        y=0.80,
        tickfont=dict(size=8.5),
    )

    sobol_panels = [
        # (row, col, x_arr, y_arr, x_title, y_title, x_range, y_range, show_scale)
        (
            1,
            1,
            log_re_run[sub],
            mach_run[sub],
            "log<sub>10</sub>(<i>Re</i>)",
            "Mach Number <i>Ma</i>",
            [4.62, 6.56],
            [-0.025, 0.625],
            False,
        ),
        (
            1,
            2,
            mach_run[sub],
            flap_run[sub],
            "Mach Number <i>Ma</i>",
            "Flap Deflection δ<sub>f</sub> (deg)",
            [-0.025, 0.625],
            [-10.9, 15.9],
            True,
        ),
        (
            2,
            1,
            log_re_run[sub],
            flap_run[sub],
            "log<sub>10</sub>(<i>Re</i>)",
            "Flap Deflection δ<sub>f</sub> (deg)",
            [4.62, 6.56],
            [-10.9, 15.9],
            False,
        ),
    ]

    for r_i, c_i, xv, yv, xt, yt, x_range, y_range, show_cb in sobol_panels:
        fig.add_trace(
            go.Scatter(
                x=xv,
                y=yv,
                mode="markers",
                showlegend=False,
                marker=dict(
                    size=4.2,
                    color=polar_yield_pct[sub],
                    cmin=25.0,
                    cmax=100.0,
                    colorscale="Plasma",
                    opacity=0.75,
                    showscale=show_cb,
                    colorbar=shared_cbar if show_cb else None,
                ),
                hovertemplate=f"{xt}: %{{x:.2f}}<br>{yt}: %{{y:.2f}}<br>Polar Yield: %{{marker.color:.1f}}%<extra></extra>",
            ),
            row=r_i,
            col=c_i,
        )
        fig.update_xaxes(title_text=xt, range=x_range, row=r_i, col=c_i)
        fig.update_yaxes(title_text=yt, range=y_range, row=r_i, col=c_i)

    # =========================================================================
    # Panel d (2, 2): 1D Survival vs. α (Overall + Stratified by Mach Regime)
    # =========================================================================
    mach_bands = [
        ("Incompressible / Low (Ma < 0.2)", ok_cond & (mach_run < 0.20), "#009E73", "dot"),
        ("Mid-Subsonic (0.2 ≤ Ma < 0.4)", ok_cond & (mach_run >= 0.20) & (mach_run < 0.40), "#E69F00", "dash"),
        ("Compressible (0.4 ≤ Ma ≤ 0.6)", ok_cond & (mach_run >= 0.40), "#D55E00", "dashdot"),
    ]
    for b_label, b_mask, b_color, b_dash in mach_bands:
        if np.sum(b_mask) > 0:
            fig.add_trace(
                go.Scatter(
                    x=alphas_sorted,
                    y=100.0 * np.mean(conv_mat[b_mask, :], axis=0),
                    mode="lines",
                    name=b_label,
                    legend="legend",
                    line=dict(width=1.7, color=b_color, dash=b_dash),
                ),
                row=2,
                col=2,
            )

    # Overall ensemble mean with explicit markers (visually showing 1.0° -> 0.25° spacing at α >= 8°!)
    fig.add_trace(
        go.Scatter(
            x=alphas_sorted,
            y=100.0 * np.mean(conv_mat, axis=0),
            mode="lines+markers",
            name="All Finished Polars",
            legend="legend",
            marker=dict(size=5.2, color="#0072B2"),
            line=dict(width=2.4, color="#0072B2"),
        ),
        row=2,
        col=2,
    )

    fig.update_xaxes(title_text="Angle of Attack α (deg)", range=[-5.5, 15.5], row=2, col=2)
    fig.update_yaxes(title_text="Pointwise Convergence Survival (%)", range=[0.0, 105.0], row=2, col=2)

    for px, py, tag in [(-0.07, 1.06, "a"), (0.48, 1.06, "b"), (-0.07, 0.45, "c"), (0.48, 0.45, "d")]:
        fig.add_annotation(
            x=px,
            y=py,
            xref="paper",
            yref="paper",
            text=f"<b>{tag}</b>",
            showarrow=False,
            font=dict(family="Arial, Helvetica, sans-serif", size=14, color="#000000"),
        )

    fig.update_layout(
        template="plotly_white",
        width=1080,
        height=790,
        font=dict(family="Arial, Helvetica, sans-serif", size=11, color="#111111"),
        margin=dict(l=72, r=68, t=55, b=55),
        legend=dict(
            x=0.56,
            y=0.04,
            xanchor="left",
            yanchor="bottom",
            bgcolor="rgba(255,255,255,0.86)",
            bordercolor="rgba(180,180,180,0.6)",
            borderwidth=1,
            font=dict(size=9.0),
        ),
    )

    if fig_out is not None:
        Path(fig_out).parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(fig_out), format="pdf")

    return fig


# ======================================================================================================================
# FIGURE 5
# ======================================================================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all mUIUC-4D Technical Validation figures and tables.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing the 4 Zenodo artifacts")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("validation_outputs"), help="Output directory for PDFs & TeX"
    )
    parser.add_argument(
        "--only",
        default="all",
        help="Comma-separated stages to run: fig1,fig2,fig3,manifold,all (default: all)",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stages = {s.strip().lower() for s in args.only.split(",")}
    run_all = "all" in stages

    bundle = load_release_bundle(args.data_dir)

    @lru_cache(maxsize=2048)
    def surf_lookup(name: str):
        safe_name = name.replace("-", "_").replace(".", "_")
        if safe_name and safe_name[0] in string.digits:
            safe_name = f"af_{safe_name}"

        af = getattr(ft.airfoils, safe_name)

        y_af = jnp.concatenate([af.y_upper, af.y_lower])
        return y_af

    def name2surf(batch: dict) -> dict:
        names = batch["foil_name"]
        if hasattr(names, "values"):
            names = names.values
        names = np.asarray(names, dtype=str).ravel()
        ref_names = np.asarray(bundle["core_names"], dtype=str).ravel()
        ref_surfs = np.asarray(bundle["pca"]["Y_muiuc"])

        idx = np.searchsorted(ref_names, names)
        clipped = np.minimum(idx, len(bundle["core_names"]) - 1).astype(np.int64)
        matched = (idx < len(ref_names)) & (ref_names[clipped] == names)

        if np.all(matched):
            # Pure CPU NumPy gather -> avoids JAX->NumPy->JAX ping-pong
            batch["y_af"] = ref_surfs[clipped]
        else:
            # Active-learning fallback if an unseen airfoil name appears
            out = np.empty((len(names), ref_surfs.shape[1]), dtype=ref_surfs.dtype)
            out[matched] = ref_surfs[clipped[matched]]
            for i in np.flatnonzero(~matched):
                out[i] = np.asarray(surf_lookup(str(names[i])))
            batch["y_af"] = out

        return batch

    if run_all or "fig1" in stages:
        print("[1/5] Generating Fig. 1 (Un-whitened PCA modes & flap kinematics)...")
        plot_figure1_basis_and_flap(bundle["pca"]["Y_muiuc"], out_path=args.out_dir / "fig1_pca_modes_and_flaps.pdf")

    if run_all or "fig2" in stages:
        print("[2/5] Generating Fig. 2 (Mahalanobis void pruning, NN ECDF, CST OOD RMSE, & isometry)...")
        valid_airfoils = validate_library()
        history, audits, datasets = run_pruning_and_audits(valid_airfoils, 250, 1400)
        plot_figure2_space_filling(history, audits, datasets, out_path=args.out_dir / "fig2_pruning_audit.pdf")

    muiuc_raw = None
    muiuc_clean = None
    if run_all or ("fig3" in stages) or ("manifold" in stages):
        print("Unraveling Zarr archive and applying 3-gate hygiene filter...")
        muiuc_raw, muiuc_clean, Z_all, Y_all = build_clean_tabular_dataset(
            bundle["zarr_path"], bundle["pca"], bundle["core_names"], name_func=name2surf
        )

    if run_all or "fig3" in stages:
        print("[3/5] Generating Fig. 3 (Sobol yield & polar survival) + hygiene_macros.tex...")
        plot_figure3_from_muiuc_raw(
            muiuc_raw,
            fig_out=args.out_dir / "fig3_sobol_yield.pdf",
            macros_out=args.out_dir / "hygiene_macros.tex",
        )

    if run_all or "manifold" in stages:
        print("[4/5] Generating Fig. 4 (Manifold complexity)...")
        FEAT_NAMES = [f"PCA_{i + 1}" for i in range(16)] + [
            "Mach",
            "log10_Re",
            "flap_x/c",
            "flap_angle",
            "alpha",
        ]

        targets_dict = {
            "CL": jnp.asarray(Y_all[:, 0]),
            "log10_CD": jnp.asarray(Y_all[:, 1]),
            "CM": jnp.asarray(Y_all[:, 2]),
        }

        # Zero-collision polar grouping directly from Z_all (no 1D hash birthday collisions)
        print("  Grouping polars...")
        # PCA_1..3 + (Mach, log10_Re, flap_x/c, flap_angle) uniquely identify every (foil, Sobol) run
        id_cols = [0, 1, 2, 16, 17, 18, 19]
        keys_q = np.ascontiguousarray(np.round(Z_all[:, id_cols], 5), dtype=np.float64)
        row_dtype = np.dtype((np.void, keys_q.dtype.itemsize * keys_q.shape[1]))
        _, run_group_ids, group_counts = np.unique(
            keys_q.view(row_dtype).ravel(),
            return_inverse=True,
            return_counts=True,
        )
        print(
            f"  Grouping complete: {len(group_counts):,} unique polars "
            f"(median={np.median(group_counts):.0f} pts, max={np.max(group_counts)} pts/polar)."
        )

        comp_report = ft.models.diagnostics.compute_manifold_complexity(
            Z=jnp.asarray(Z_all),
            targets=targets_dict,
            num_bins=50,
            k_neighbors=5,
            max_samples=8192,
            sweep_values=Z_all[:, 20],
            sweep_group_ids=run_group_ids[: len(Z_all)],
        )

        comp_fig = ft.plots.diagnostics.manifold_complexity(
            comp_report,
            feature_names=FEAT_NAMES,
            overlay=True,
        )

        comp_fig.write_image(args.out_dir / "fig4_manifold_complexity.pdf", format="pdf")

        print("[5/5] Generating Fig. 5 (Secant cliffs)...")
        cliff_report = ft.models.diagnostics.find_top_cliffs(
            Z=jnp.asarray(Z_all),
            targets=targets_dict,
            top_n=3,
            cliff_pool_size=128,
            min_dist=1e-3,
            max_samples=8192,
        )

        cliff_fig = ft.plots.diagnostics.cliff_regime_summary(
            cliff_report, targets=("CL", "log10_CD", "CM"), feature_names=FEAT_NAMES
        )
        cliff_fig.write_image(args.out_dir / "fig5_cliff_summary.pdf", format="pdf")

        def _tex_escape(text: str) -> str:
            return text.replace("_", "\\_").replace("%", "\\%")

        def _fmt_float(val: float, fmt: str) -> str:
            return "--" if not np.isfinite(val) else format(float(val), fmt)

        med_cd_cts = 1e4 * (10.0 ** float(np.median(Y_all[:, 1])))

        def write_table_3_tex(
            table_out: str | Path,
            *,
            comp_report,
            cliff_report,
            feat_names: list[str] | tuple[str, ...],
            med_cd_cts: float,
            targets: tuple[str, ...] = ("CL", "log10_CD", "CM"),
            rows_only: bool = False,
        ) -> None:
            r"""Writes a LaTeX Table 3 (or bare \\input rows) matching the multi-target diagnostic printout."""
            ln10 = float(np.log(10.0))
            row_lines: list[str] = []

            for t_name in targets:
                gamma = np.asarray(comp_report.semivariance[t_name], dtype=float)
                valid_g = gamma[np.isfinite(gamma)]
                nugget = float(valid_g[0]) if len(valid_g) else float("nan")
                sill = float(np.nanpercentile(valid_g, 90.0)) if len(valid_g) else float("nan")
                nug_sill_pct = (
                    100.0 * nugget / max(sill, 1e-15) if np.isfinite(nugget) and np.isfinite(sill) else float("nan")
                )

                lip95 = float(comp_report.lipschitz_p95[t_name])
                r2_05 = float(comp_report.local_r2_p05[t_name]) if comp_report.local_r2_p05 else float("nan")
                aniso = float(comp_report.anisotropy_ratio[t_name]) if comp_report.anisotropy_ratio else float("nan")
                c2 = comp_report.sweep_c2[t_name]
                geom = cliff_report.geometry[t_name]

                dom_feat = _tex_escape(str(feat_names[geom.dominant_dim]))
                dom_share = 100.0 * float(geom.direction_alignment[geom.dominant_dim])

                odd_even_cell = f"{_fmt_float(c2.odd_even_mae, '.4f')} ({_fmt_float(c2.odd_even_p50, '.4f')})"
                if t_name == "log10_CD" and np.isfinite(c2.odd_even_p50) and np.isfinite(med_cd_cts):
                    cts_est = med_cd_cts * ln10 * float(c2.odd_even_p50)
                    odd_even_cell += (
                        f" \\newline {{\\footnotesize $\\approx {cts_est:.1f}$ cts @ {med_cd_cts:.1f} cts}}"
                    )

                cliff_cell = (
                    f"col={_fmt_float(geom.collinearity, '.2f')}, "
                    f"clus={_fmt_float(geom.spatial_clustering_ratio, '.2f')}$\\times$ \\newline "
                    f"{{\\footnotesize {dom_feat} ({dom_share:.1f}\\%)}}"
                )

                row_lines.append(
                    " & ".join(
                        [
                            f"\\texttt{{{_tex_escape(t_name)}}}",
                            f"{_fmt_float(nug_sill_pct, '.2f')}\\%",
                            _fmt_float(lip95, ".2f"),
                            _fmt_float(r2_05, ".3f"),
                            f"{_fmt_float(aniso, '.2f')}$\\times$",
                            odd_even_cell,
                            cliff_cell,
                        ]
                    )
                    + " \\\\"
                )

            out_path = Path(table_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if rows_only:
                out_path.write_text("\n".join(row_lines) + "\n", encoding="utf-8")
            else:
                tex = "\n".join(
                    [
                        "% Auto-generated by 04_reproduce_validation.py (Table 3 Multi-Target Diagnostics)",
                        "\\begin{table*}[t]",
                        "\\centering",
                        "\\caption{Multi-target manifold regularity, polar $C^2$ sweep residuals, and cliff geometry across \\texttt{mUIUC-4D}.}",
                        "\\label{tab:manifold_diagnostics}",
                        "\\begin{tabular}{lrrrrll}",
                        "\\toprule",
                        "Target & Nugget/Sill & $\\mathrm{Lip}_{95}$ & $R^2_{\\mathrm{loc},05}$ & Aniso. & Odd--Even MAE (p50) & Cliff Geometry \\\\",
                        "\\midrule",
                        *row_lines,
                        "\\bottomrule",
                        "\\end{tabular}",
                        "\\end{table*}",
                    ]
                )
                out_path.write_text(tex + "\n", encoding="utf-8")

            print(f"  Saved LaTeX Table 3 -> {out_path}")

        write_table_3_tex(
            args.out_dir / "mainfold_diagnostic.tex",
            comp_report=comp_report,
            cliff_report=cliff_report,
            feat_names=FEAT_NAMES,
            med_cd_cts=med_cd_cts,
        )

    print(f"Validation reproduction complete. Outputs written to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
