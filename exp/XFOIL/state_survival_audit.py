"""Unified 4D+α Zarr dataset hygiene audit and multi-target manifold complexity runner (Paper B)."""

import json
import flowtangent as ft
from pathlib import Path
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from flowtangent.models.design import DesignSpace, Parameter
from flowtangent.models.manifolds import LinearPCA, ScalingManifold
from flowtangent.models.surrogates import PolynomialChaos
from flowtangent.models.diagnostics import CliffReport

from functools import lru_cache
import string
from typing import Sequence



data_dir = Path.home() / "dev/datasets/mUIUC_5D.zarr"
data_dir.mkdir(parents=True, exist_ok=True)
run_dir = Path.home() / "dev/flowtangent/exp/XFOIL"

# Canonical 21D feature names matching `mfold = geofold + machfold + refold + hingefold + deltafold + alphafold`
N_PCA = 16
FEAT_NAMES = [f"PCA_{i + 1}" for i in range(N_PCA)] + [
    "Mach",
    "log10_Re",
    "flap_x/c",
    "flap_angle",
    "alpha",
]
IDX_MACH, IDX_RE, IDX_HINGE, IDX_FLAP, IDX_ALPHA = 16, 17, 18, 19, 20


# =============================================================================
# 1. Load Zarr via XArrayDataset & Track Exact 3-Stage Hygiene Gate Counts
# =============================================================================
ds_xr_raw = ft.utils.data.XArrayDataset(source=data_dir)

# Optional: inspect raw 2D (run, alpha) Zarr cube BEFORE dropna/filtering for Fig. 3 survival maps!
raw_xr = ds_xr_raw.proxy.ds
n_total_slots = int(raw_xr.sizes["run"] * raw_xr.sizes["alpha"])

XFD_tab = ds_xr_raw.to_tabular(["run", "alpha"])
XFD_nonan = XFD_tab.dropna(["alpha"])
XFD_nonan.proxy.ds.load()
n_after_nan = len(XFD_nonan)

# Gate 2: Strip zero-filled worker timeouts (minimum sampled Re is 50,000)
XFD_notimeout = XFD_nonan.filter(jnp.nonzero(XFD_nonan.Re != 0.0)[0])
n_after_timeout = len(XFD_notimeout)

# Gate 3: Physical aerodynamic admissibility bounds
XFD = XFD_notimeout.add_variable("log10_Re", jnp.log10(XFD_notimeout.Re), quiet=True)
XFD = XFD.filter(jnp.nonzero((XFD.CD <= 1.0) & (XFD.CD >= 1e-3) & (jnp.abs(XFD.CM) <= 1.0))[0])
XFD = XFD.add_variable("log10_CD", jnp.log10(XFD.CD), quiet=True)
n_clean = len(XFD)

print(
    f"=== Zarr Gate Hygiene Summary ===\n"
    f"  Attempted (run × 42 α) : {n_total_slots:,}\n"
    f"  After NaN drop (conv.) : {n_after_nan:,} ({n_after_nan / n_total_slots:.1%})\n"
    f"  After Re!=0 (timeouts) : {n_after_timeout:,} ({n_after_timeout / n_total_slots:.1%})\n"
    f"  After CD/CM bounds     : {n_clean:,} ({n_clean / n_total_slots:.1%} net yield)"
)


# =============================================================================
# 2. Construct Joint 21D DesignSpace & Extract Latent + Multi-Target Arrays
# =============================================================================
y_af = Parameter(name="y_af", is_transform=True, transform_sources=("foil_name",))
Mach = Parameter(name="Mach")
Re = Parameter(name="log10_Re")
flap_loc = Parameter(name="flap_x/c")
flap_angle = Parameter(name="flap_angle")
alpha = Parameter(name="alpha")

CL = Parameter(name="CL", is_output=True)
CD = Parameter(name="log10_CD", is_output=True)
CM = Parameter(name="CM", is_output=True)

theta_s = (y_af, Mach, Re, flap_loc, flap_angle, alpha)

unique_names = sorted(
    str(n) for n in set(np.asarray(ds_xr_raw.foil_name)) if str(n) not in ("", "None", "nan")
)

cache_file = Path(run_dir / ".cache/x_surf_table.npz")
unique_names_arr = np.asarray(unique_names, dtype=str)

cached = np.load(cache_file, allow_pickle=False)
assert np.array_equal(cached["names"], unique_names_arr)
X_SURF_NP = cached["x_surf"]
X_SURF = jnp.asarray(X_SURF_NP)
print("X_SURF loaded from cache.")

_sort_order = np.argsort(unique_names_arr)
_SORTED_NAMES = unique_names_arr[_sort_order]
_SORTED_SURFS = X_SURF_NP[_sort_order]  # CPU float64 ndarray, (N_foils, D_surf)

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

    idx = np.searchsorted(_SORTED_NAMES, names)
    clipped = np.minimum(idx, len(_SORTED_NAMES) - 1)
    matched = (idx < len(_SORTED_NAMES)) & (_SORTED_NAMES[clipped] == names)

    if np.all(matched):
        # Pure CPU NumPy gather -> avoids JAX->NumPy->JAX ping-pong in StreamingDataset
        batch["y_af"] = _SORTED_SURFS[clipped]
    else:
        # Active-learning fallback if an unseen airfoil name appears
        out = np.empty((len(names), _SORTED_SURFS.shape[1]), dtype=_SORTED_SURFS.dtype)
        out[matched] = _SORTED_SURFS[clipped[matched]]
        for i in np.flatnonzero(~matched):
            out[i] = np.asarray(surf_lookup(str(names[i])))
        batch["y_af"] = out

    return batch

XFD = XFD.transform_variable(name2surf)

geofold = LinearPCA(input_dim=256, latent_dim=N_PCA, whiten=False).fit(X_SURF)  # type: ignore
machfold = ScalingManifold(method="normalize", mean=XFD.Mach.mean(), std=XFD.Mach.std())
refold = ScalingManifold(method="normalize", mean=XFD.log10_Re.mean(), std=XFD.log10_Re.std())
hingefold = ScalingManifold(
    method="normalize",
    mean=getattr(XFD, "flap_x/c").mean(),
    std=getattr(XFD, "flap_x/c").std(),
)
deltafold = ScalingManifold(method="normalize", mean=XFD.flap_angle.mean(), std=XFD.flap_angle.std())
alphafold = ScalingManifold(method="normalize", mean=XFD.alpha.mean(), std=XFD.alpha.std())

mfold = geofold + machfold + refold + hingefold + deltafold + alphafold

CL_pce = PolynomialChaos(name="CL", max_degree=3, input_dim=21, output_dim=1, q_norm=1.0)
CD_pce = PolynomialChaos(name="CD", max_degree=4, input_dim=21, output_dim=1, q_norm=0.8)
CM_pce = PolynomialChaos(name="CM", max_degree=4, input_dim=21, output_dim=1, q_norm=0.8)

p_space = DesignSpace(
    dataset=XFD,
    manifold=mfold,
    surrogate=CL_pce | CD_pce | CM_pce,
    parameters=theta_s + (CL, CD, CM),
)

# IMPORTANT: Ensure unshuffled traversal so `run_group_ids` matches `Z_all` row-for-row!
DL, _ = p_space.get_dataloaders(batch_size=4096, shuffle=False)
ZDL = ft.utils.data.LatentDataLoader(DL, mfold)

print("Loading data...")
Z_chunks, Y_chunks = zip(*[(np.asarray(xb), np.asarray(yb)) for xb, yb in ZDL])
Z_raw = np.vstack(Z_chunks)
# Handle case where LatentDataLoader returns (B, 1, D) or (B, D)
Z_all = Z_raw[:, 1, :] if Z_raw.ndim == 3 else Z_raw
Y_raw = np.vstack(Y_chunks)
Y_all = Y_raw[:, 1, :] if Y_raw.ndim == 3 else Y_raw
print("Load complete.")

# Zero-collision polar grouping directly from Z_all (no 1D hash birthday collisions)
print("Grouping polars...")
# PCA_1..3 + (Mach, log10_Re, flap_x/c, flap_angle) uniquely identify every (foil, Sobol) run
id_cols = [0, 1, 2, IDX_MACH, IDX_RE, IDX_HINGE, IDX_FLAP]
keys_q = np.ascontiguousarray(np.round(Z_all[:, id_cols], 5), dtype=np.float64)
row_dtype = np.dtype((np.void, keys_q.dtype.itemsize * keys_q.shape[1]))
_, run_group_ids, group_counts = np.unique(
    keys_q.view(row_dtype).ravel(),
    return_inverse=True,
    return_counts=True,
)
print(
    f"Grouping complete: {len(group_counts):,} unique polars "
    f"(median={np.median(group_counts):.0f} pts, max={np.max(group_counts)} pts/polar)."
)

targets_dict = {
    "CL": jnp.asarray(Y_all[:, 0]),
    "log10_CD": jnp.asarray(Y_all[:, 1]),
    "CM": jnp.asarray(Y_all[:, 2]),
}


# =============================================================================
# 3. Multi-Target Manifold Complexity (Variogram, Lipschitz, Local R^2, Anisotropy, C^2)
# =============================================================================
c2_lams = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
comp_report = ft.models.diagnostics.compute_manifold_complexity(
    Z=jnp.asarray(Z_all),
    targets=targets_dict,
    num_bins=50,
    k_neighbors=5,
    max_samples=8192,
    sweep_values=Z_all[:, IDX_ALPHA],
    sweep_group_ids=run_group_ids[: len(Z_all)],
    c2_lambdas=c2_lams,
)

# 4. Multi-Target Top Cliffs + Cliff Pool Regime Geometry
cliff_report = ft.models.diagnostics.find_top_cliffs(
    Z=jnp.asarray(Z_all),
    targets=targets_dict,
    top_n=3,
    cliff_pool_size=128,
    min_dist=1e-3,
    max_samples=8192,
)


# =============================================================================
# 5. Print Summary Audit & Ready-to-Paste LaTeX Rows for Table 3
# =============================================================================
med_cd_cts = 1e4 * (10.0 ** float(np.median(Y_all[:, 1])))
ln10 = np.log(10.0)

print("\n=== Table 3 Multi-Target Diagnostic Summary ===")
for t_name in ("CL", "log10_CD", "CM"):
    gamma = comp_report.semivariance[t_name]
    valid_g = gamma[~np.isnan(gamma)]
    nugget = float(valid_g[0]) if len(valid_g) else float("nan")
    sill = float(np.nanpercentile(valid_g, 90.0)) if len(valid_g) else float("nan")
    nug_sill = nugget / max(sill, 1e-15)

    lip95 = comp_report.lipschitz_p95[t_name]
    r2_05 = comp_report.local_r2_p05[t_name] if comp_report.local_r2_p05 else float("nan")
    aniso = comp_report.anisotropy_ratio[t_name] if comp_report.anisotropy_ratio else float("nan")
    c2 = comp_report.sweep_c2[t_name]
    geom = cliff_report.geometry[t_name]
    dom_feat = FEAT_NAMES[geom.dominant_dim]
    dom_share = 100.0 * float(geom.direction_alignment[geom.dominant_dim])

    extra = ""
    if t_name == "log10_CD":
        extra = f" (~{med_cd_cts * ln10 * c2.odd_even_p50:.1f} cts @ med {med_cd_cts:.1f} cts)"

    print(
        f"[{t_name:<8}] Nugget/Sill={nug_sill:6.2%} | Lip_P95={lip95:6.2f} | "
        f"R2_loc_P05={r2_05:5.3f} | Aniso={aniso:5.2f}x | "
        f"OddEven_MAE={c2.odd_even_mae:.4f} (p50={c2.odd_even_p50:.4f}){extra} | "
        f"Cliffs: Collinearity={geom.collinearity:.2f}, Cluster={geom.spatial_clustering_ratio:.2f}x, "
        f"Dom={dom_feat} ({dom_share:.1f}%)"
    )



# =============================================================================
# 6. Render & Export Upgraded Diagnostic Figures (Figs. 4 & 5)
# =============================================================================
# fig_comp = ft.plots.diagnostics.manifold_complexity(
#     comp_report,
#     feature_names=FEAT_NAMES,
#     overlay=True,
# )
# fig_comp.write_image(run_dir / "figures/fig4_manifold_complexity.pdf", format="pdf")
# fig_comp.show()

def plot_cliff_regime_summary(
    report: CliffReport,
    targets: Sequence[str] = ("CL", "log10_CD", "CM"),
    feature_names: Sequence[str] | None = None,
    projection_dims: tuple[int, int] | None = None,
    export_pdf: str | Path | None = None,
) -> go.Figure:
    """Builds a compact 3x2 main-text Figure 5 combining Row 1 cliff pool geometry across all targets."""
    if report.geometry is None:
        raise ValueError("CliffReport.geometry is empty; run find_top_cliffs with cliff_pool_size > 0.")

    active_targets = [t for t in targets if t in report.geometry and t in report.cliffs]
    n_rows = len(active_targets)
    first_pairs = report.cliffs[active_targets[0]]
    dim = first_pairs[0].z_a.shape[0]
    feat_labels = (
        list(feature_names)
        if (feature_names is not None and len(feature_names) == dim)
        else [f"z_{j}" for j in range(dim)]
    )

    subplot_titles: list[str] = []
    proj_axes_per_row: list[tuple[int, int]] = []
    for t_name in active_targets:
        geom = report.geometry[t_name]
        if projection_dims is not None and dim >= 2:
            d0, d1 = projection_dims
        else:
            top2 = np.argsort(geom.direction_alignment)[::-1][:2]
            d0, d1 = int(top2[0]), int(top2[1])
        proj_axes_per_row.append((d0, d1))

        meta = (
            f"Collinearity={geom.collinearity:.2f}, "
            f"Cluster={geom.spatial_clustering_ratio:.2f}× random (n={len(geom.midpoints)})"
        )
        subplot_titles.extend([
            f"{t_name} — Pool Jump Energy E[u<sub>d</sub>²]<br><sup>{meta}</sup>",
            f"{t_name} — Cliff Midpoint Regime Map ({feat_labels[d0]} vs. {feat_labels[d1]})",
        ])

    fig = make_subplots(
        rows=n_rows,
        cols=2,
        column_widths=[0.56, 0.44],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.10,
        vertical_spacing=0.13 if n_rows > 1 else 0.0,
    )

    color_a, color_b, color_pool = "#111111", "#D55E00", "#009E73"

    for r_idx, t_name in enumerate(active_targets):
        row = r_idx + 1
        geom = report.geometry[t_name]
        pairs = report.cliffs[t_name]
        d0, d1 = proj_axes_per_row[r_idx]
        show_leg = r_idx == 0

        fig.add_trace(
            go.Bar(
                x=feat_labels,
                y=geom.direction_alignment,
                name="Pool E[u²]",
                showlegend=False,
                marker=dict(color=color_pool, line=dict(color=color_a, width=0.6)),
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="Energy Share", range=[0.0, 1.05], row=row, col=1)
        if row == n_rows:
            fig.update_xaxes(tickangle=-40, row=row, col=1)

        mids = geom.midpoints
        fig.add_trace(
            go.Scatter(
                x=mids[:, d0],
                y=mids[:, d1],
                mode="markers",
                name="Cliff Pool Midpoints",
                legendgroup="pool",
                showlegend=show_leg,
                marker=dict(size=6, color=color_pool, opacity=0.55),
            ),
            row=row,
            col=2,
        )

        top_mids = np.array([0.5 * (p.z_a + p.z_b) for p in pairs])
        fig.add_trace(
            go.Scatter(
                x=top_mids[:, d0],
                y=top_mids[:, d1],
                mode="markers+text",
                text=[f"#{i + 1}" for i in range(len(pairs))],
                textposition="top center",
                name=f"Top {len(pairs)} Steepest Cliffs",
                legendgroup="stars",
                showlegend=show_leg,
                marker=dict(size=10, color=color_b, symbol="star", line=dict(color=color_a, width=0.8)),
            ),
            row=row,
            col=2,
        )
        fig.update_xaxes(title_text=feat_labels[d0], row=row, col=2)
        fig.update_yaxes(title_text=feat_labels[d1], row=row, col=2)

    # Bold lowercase Nature panel labels (a..f)
    tags = "abcdef"
    row_ys = [1.05, 0.67, 0.29][:n_rows]
    for r_i, py in enumerate(row_ys):
        for c_i, px in enumerate([-0.06, 0.53]):
            fig.add_annotation(
                x=px,
                y=py,
                xref="paper",
                yref="paper",
                text=f"<b>{tags[2 * r_i + c_i]}</b>",
                showarrow=False,
                font=dict(family="Arial, Helvetica, sans-serif", size=13, color="#000000"),
            )

    fig.update_layout(
        template="plotly_white",
        width=1100,
        height=295 * n_rows,
        font=dict(family="Arial, Helvetica, sans-serif", size=10.5, color="#111111"),
        margin=dict(l=65, r=35, t=60, b=65),
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1.0),
    )
    if export_pdf is not None:
        Path(export_pdf).parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(export_pdf), format="pdf")
    return fig

# for t_name in ("CL", "log10_CD", "CM"):
#     fig_cl = ft.plots.diagnostics.top_cliffs(
#         cliff_report,
#         target_name=t_name,
#         feature_names=FEAT_NAMES,
#         summary_row=True,
#     )
#     fig_cl.write_image(run_dir / f"figures/fig5_cliffs_{t_name}.pdf", format="pdf")

# fig_cl_summary = plot_cliff_regime_summary(cliff_report, targets=("CL", "log10_CD", "CM"), feature_names=FEAT_NAMES, export_pdf=run_dir / "figures/fig5_summary.pdf")


def plot_figure3_from_muiuc_raw(
    muiuc_raw,
    n_alphas: int = 42,
    alphas_schedule: np.ndarray | None = None,
    sobol_subsample: int = 3000,
    export_pdf: str | Path | None = None,
) -> go.Figure:
    """Plots 2D Sobol condition projections colored by per-polar yield (a-c) and Mach-stratified α survival (d).

    Panels:
      a: Sobol projection — log10(Re) vs. Mach (colored by polar yield %)
      b: Sobol projection — Mach vs. Flap Deflection δ_f (colored by polar yield %)
      c: Sobol projection — log10(Re) vs. Flap Deflection δ_f (colored by polar yield %)
      d: Polar survival (%) vs. α (overall curve with 0.25° stall markers + Mach-regime stratification)
    """
    if alphas_schedule is None:
        alphas_schedule = np.concatenate([
            np.arange(0.0, 8.0, 1.0),
            np.arange(8.0, 15.25, 0.25),
            np.arange(-1.0, -6.0, -1.0),
        ])
    alphas_schedule = np.asarray(alphas_schedule, dtype=np.float64)
    if len(alphas_schedule) != n_alphas:
        raise ValueError(f"Expected alphas_schedule of length {n_alphas}, got {len(alphas_schedule)}.")

    if hasattr(muiuc_raw, "proxy") and hasattr(muiuc_raw.proxy, "ds"):
        muiuc_raw.proxy.ds.load()

    re_flat = np.asarray(muiuc_raw.Re, dtype=np.float64).ravel()
    n_total = len(re_flat)
    if n_total % n_alphas != 0:
        raise ValueError(
            f"XFD_raw length ({n_total}) is not a multiple of n_alphas={n_alphas}. "
            "Pass XFD_raw prior to calling .dropna() or .filter()."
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
        ~np.isnan(a_sub)
        & ~np.isnan(cd_sub)
        & ~np.isnan(cm_sub)
        & (cd_sub >= 1e-3)
        & (cd_sub <= 1.0)
        & (cm_sub <= 1.0)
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
            1, 1,
            log_re_run[sub], mach_run[sub],
            "log<sub>10</sub>(<i>Re</i>)", "Mach Number <i>Ma</i>",
            [4.62, 6.56], [-0.025, 0.625],
            False,
        ),
        (
            1, 2,
            mach_run[sub], flap_run[sub],
            "Mach Number <i>Ma</i>", "Flap Deflection δ<sub>f</sub> (deg)",
            [-0.025, 0.625], [-10.9, 15.9],
            True,
        ),
        (
            2, 1,
            log_re_run[sub], flap_run[sub],
            "log<sub>10</sub>(<i>Re</i>)", "Flap Deflection δ<sub>f</sub> (deg)",
            [4.62, 6.56], [-10.9, 15.9],
            False,
        ),
    ]

    for r_i, c_i, xv, yv, xt, yt, xr, yr, show_cb in sobol_panels:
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
        fig.update_xaxes(title_text=xt, range=xr, row=r_i, col=c_i)
        fig.update_yaxes(title_text=yt, range=yr, row=r_i, col=c_i)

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

    if export_pdf is not None:
        Path(export_pdf).parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(export_pdf), format="pdf")

    return fig

# XFD_raw = ft.utils.data.XArrayDataset(source=data_dir).to_tabular(["run", "alpha"])
# fig3 = plot_figure3_from_xfd_raw(XFD_raw, export_pdf=run_dir / "figures/fig3_state_survival.pdf")




def build_and_save_geometry_splits(
    foil_names_per_row: np.ndarray,
    test_foil_frac: float = 0.15,
    discrete_catalog_n_foils: int = 32,
    rng_seed: int = 2026,
    export_json: str | Path | None = "splits_benchmark.json",
) -> dict[str, np.ndarray]:
    """Creates a strict geometry-disjoint train/test split and a 32-foil discrete-catalog subset."""
    foils_flat = np.asarray(foil_names_per_row).astype(str).ravel()
    unique_foils = np.sort(np.unique(foils_flat))
    n_foils = len(unique_foils)

    rng = np.random.default_rng(rng_seed)
    perm = rng.permutation(n_foils)
    n_test = max(1, int(round(test_foil_frac * n_foils)))

    test_foils = np.sort(unique_foils[perm[:n_test]])
    train_foils = np.sort(unique_foils[perm[n_test:]])
    discrete_foils = np.sort(
        train_foils[rng.choice(len(train_foils), size=min(discrete_catalog_n_foils, len(train_foils)), replace=False)]
    )

    if export_json is not None:
        payload = {
            "seed": rng_seed,
            "n_total_muiuc_foils": int(n_foils),
            "n_train_foils": int(len(train_foils)),
            "n_unseen_test_foils": int(len(test_foils)),
            "n_discrete_baseline_foils": int(len(discrete_foils)),
            "train_foils": train_foils.tolist(),
            "unseen_test_foils": test_foils.tolist(),
            "discrete_baseline_foils": discrete_foils.tolist(),
        }
        out_p = Path(export_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))

    return {
        "train_mask": np.isin(foils_flat, train_foils),
        "test_mask": np.isin(foils_flat, test_foils),
        "discrete_train_mask": np.isin(foils_flat, discrete_foils),
    }


def _eval_rff_bayes_linear(
    Z_train: np.ndarray,
    Y_train: np.ndarray,
    Z_test: np.ndarray,
    Y_test: np.ndarray,
    z_scales: np.ndarray,
    n_features: int = 2048,
    lengthscale: float = 2.4,
    noise_var_ratio: float = 0.015,
    rng_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Bayesian linear / RFF-GP regression across all 3 targets simultaneously in O(N M^2 + M^3).

    Returns:
        Tuple of `(rmse_per_target, p95_abs_err_per_target, nll_per_target)`, each of shape `(3,)`.
    """
    rng = np.random.default_rng(rng_seed)
    d_in = Z_train.shape[1]

    # Standardize each coordinate by global training std so stationary RBF kernel acts ARD-like across PCA + states
    Zs_tr = Z_train / z_scales[None, :]
    Zs_te = Z_test / z_scales[None, :]

    W = rng.normal(loc=0.0, scale=1.0 / lengthscale, size=(d_in, n_features))
    b = rng.uniform(0.0, 2.0 * np.pi, size=(1, n_features))
    scale_phi = np.sqrt(2.0 / n_features)

    # Chunk feature projection on large N so peak RAM stays under ~1 GB
    def _build_gram_and_rhs(Zs: np.ndarray, Y: np.ndarray, chunk: int = 32768) -> tuple[np.ndarray, np.ndarray]:
        gram = np.zeros((n_features, n_features), dtype=np.float64)
        rhs = np.zeros((n_features, Y.shape[1]), dtype=np.float64)
        for s in range(0, len(Zs), chunk):
            phi = scale_phi * np.cos(Zs[s : s + chunk] @ W + b)
            gram += phi.T @ phi
            rhs += phi.T @ Y[s : s + chunk]
        return gram, rhs

    y_mean = np.mean(Y_train, axis=0, keepdims=True)
    y_std = np.clip(np.std(Y_train, axis=0, keepdims=True), 1e-8, None)
    Yn_tr = (Y_train - y_mean) / y_std

    gram, rhs = _build_gram_and_rhs(Zs_tr, Yn_tr)

    # Empirical Bayes ridge precision: prior weight variance = 1.0, observation noise variance = noise_var_ratio
    # Posterior precision A = (1 / sigma_n^2) Phi^T Phi + I  =>  (Phi^T Phi + sigma_n^2 I) w = Phi^T y
    reg_mat = gram + noise_var_ratio * np.eye(n_features, dtype=np.float64)
    L_chol = np.linalg.cholesky(reg_mat)
    weights = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, rhs))  # (M, 3)

    # Evaluate test predictions & exact epistemic + aleatoric predictive variance in chunks
    preds_n = np.zeros_like(Y_test, dtype=np.float64)
    pred_var_n = np.zeros(len(Z_test), dtype=np.float64)
    for s in range(0, len(Zs_te), 16384):
        phi_te = scale_phi * np.cos(Zs_te[s : s + 16384] @ W + b)
        preds_n[s : s + 16384] = phi_te @ weights
        # Solve L v = phi_te^T  =>  epistemic_var = sigma_n^2 * ||v||^2
        v_sol = np.linalg.solve(L_chol, phi_te.T)
        pred_var_n[s : s + 16384] = noise_var_ratio * (1.0 + np.sum(v_sol**2, axis=0))

    preds = y_mean + preds_n * y_std
    pred_std = np.sqrt(pred_var_n)[:, None] * y_std  # (N_test, 3)

    abs_err = np.abs(Y_test - preds)
    rmse = np.sqrt(np.mean(abs_err**2, axis=0))
    p95 = np.percentile(abs_err, 95.0, axis=0)
    nll = np.mean(0.5 * np.log(2.0 * np.pi * (pred_std**2)) + 0.5 * ((abs_err / pred_std) ** 2), axis=0)
    return rmse, p95, nll


def run_and_plot_figure6_learning_curves(
    Z_all: np.ndarray,
    Y_all: np.ndarray,
    foil_names_per_row: np.ndarray,
    sample_sizes: Sequence[int] = (2_000, 5_000, 12_000, 30_000, 75_000, 180_000, 400_000),
    max_test_points: int = 50_000,
    n_rff_features: int = 2048,
    export_pdf: str | Path | None = None,
    export_splits_json: str | Path | None = "splits_benchmark.json",
) -> go.Figure:
    """Evaluates unseen-geometry surrogate learning curves (Full mUIUC vs. 32-Foil Discrete Catalog) for Fig. 6."""
    Z_np = np.asarray(Z_all, dtype=np.float64)
    Y_np = np.asarray(Y_all, dtype=np.float64)  # Columns: [CL, log10_CD, CM]

    splits = build_and_save_geometry_splits(
        foil_names_per_row,
        export_json=export_splits_json,
    )

    rng = np.random.default_rng(42)
    tr_full_idx = np.flatnonzero(splits["train_mask"])
    tr_disc_idx = np.flatnonzero(splits["discrete_train_mask"])
    te_all_idx = np.flatnonzero(splits["test_mask"])
    te_idx = rng.choice(te_all_idx, size=min(max_test_points, len(te_all_idx)), replace=False)

    Z_test, Y_test = Z_np[te_idx], Y_np[te_idx]
    z_scales = np.clip(np.std(Z_np[tr_full_idx], axis=0), 1e-8, None)

    results: dict[str, dict[str, list]] = {
        "Full mUIUC (1,190 Train Foils)": {"n": [], "rmse": [], "p95": [], "nll": []},
        "32-Foil Discrete Catalog": {"n": [], "rmse": [], "p95": [], "nll": []},
    }

    cohorts = [
        ("Full mUIUC (1,190 Train Foils)", tr_full_idx),
        ("32-Foil Discrete Catalog", tr_disc_idx),
    ]

    for c_name, pool_idx in cohorts:
        eff_sizes = sorted({min(int(s), len(pool_idx)) for s in sample_sizes if int(s) <= len(pool_idx) or s == sample_sizes[0]})
        if len(pool_idx) not in eff_sizes:
            eff_sizes.append(len(pool_idx))
        eff_sizes = sorted(set(eff_sizes))

        for n_s in eff_sizes:
            sub_i = rng.choice(pool_idx, size=n_s, replace=False)
            rmse, p95, nll = _eval_rff_bayes_linear(
                Z_np[sub_i],
                Y_np[sub_i],
                Z_test,
                Y_test,
                z_scales=z_scales,
                n_features=n_rff_features,
            )
            results[c_name]["n"].append(n_s)
            results[c_name]["rmse"].append(rmse)
            results[c_name]["p95"].append(p95)
            results[c_name]["nll"].append(nll)
            print(f"[{c_name:<30}] N={n_s:>7,} | RMSE: CL={rmse[0]:.4f}, logCD={rmse[1]:.4f}, CM={rmse[2]:.4f}")

    target_titles = ["Lift Coefficient <i>C<sub>L</sub></i>", "Log Drag log<sub>10</sub>(<i>C<sub>D</sub></i>)", "Moment Coefficient <i>C<sub>m</sub></i>"]
    fig = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=tuple(
            [f"{t} — Unseen-Foil RMSE" for t in target_titles]
            + [f"{t} — 95th Pctl Error (P<sub>95</sub>)" for t in target_titles]
        ),
        horizontal_spacing=0.085,
        vertical_spacing=0.17,
    )

    styles = {
        "Full mUIUC (1,190 Train Foils)": ("#0072B2", "solid", "circle"),
        "32-Foil Discrete Catalog": ("#D55E00", "dash", "square"),
    }

    for c_name, res in results.items():
        color, dash, sym = styles[c_name]
        n_vec = np.asarray(res["n"])
        rmse_mat = np.vstack(res["rmse"])  # (K, 3)
        p95_mat = np.vstack(res["p95"])    # (K, 3)

        for t_col in range(3):
            fig.add_trace(
                go.Scatter(
                    x=n_vec,
                    y=rmse_mat[:, t_col],
                    mode="lines+markers",
                    name=c_name,
                    legendgroup=c_name,
                    showlegend=(t_col == 0),
                    marker=dict(size=6, color=color, symbol=sym),
                    line=dict(color=color, width=2.2, dash=dash),
                ),
                row=1,
                col=t_col + 1,
            )
            fig.add_trace(
                go.Scatter(
                    x=n_vec,
                    y=p95_mat[:, t_col],
                    mode="lines+markers",
                    name=c_name,
                    legendgroup=c_name,
                    showlegend=False,
                    marker=dict(size=6, color=color, symbol=sym),
                    line=dict(color=color, width=2.2, dash=dash),
                ),
                row=2,
                col=t_col + 1,
            )

    for c_i in range(1, 4):
        fig.update_xaxes(type="log", showticklabels=True, row=1, col=c_i)
        fig.update_xaxes(title_text="Training Polar Records <i>N</i>", type="log", row=2, col=c_i)
        fig.update_yaxes(title_text="Unseen-Foil RMSE" if c_i == 1 else "", type="log", row=1, col=c_i)
        fig.update_yaxes(title_text="95th Pctl |Error|" if c_i == 1 else "", type="log", row=2, col=c_i)

    # Nature bold lowercase panel labels (a..f)
    tags = "abcdef"
    for r_i, py in enumerate([1.06, 0.45]):
        for c_i, px in enumerate([-0.055, 0.305, 0.665]):
            fig.add_annotation(
                x=px,
                y=py,
                xref="paper",
                yref="paper",
                text=f"<b>{tags[3 * r_i + c_i]}</b>",
                showarrow=False,
                font=dict(family="Arial, Helvetica, sans-serif", size=13, color="#000000"),
            )

    fig.update_layout(
        template="plotly_white",
        width=1120,
        height=740,
        font=dict(family="Arial, Helvetica, sans-serif", size=10.5, color="#111111"),
        margin=dict(l=68, r=30, t=62, b=55),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.85)",
        ),
    )

    if export_pdf is not None:
        Path(export_pdf).parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(export_pdf), format="pdf")

    return fig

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
    export_pdf: str | Path | None = None,
) -> go.Figure:
    """Builds a 3x3 Figure 1 showing Modes 1-6 (±2σ physical perturbations), flap kinematics, and cumulative variance.

    Args:
        X_muiuc: Retained mUIUC airfoil matrix of shape `(N_foils, 2 * M)` ordered `[y_upper, y_lower]`.
        k_pca: Retained spectral truncation rank (16).
        sigma_mult: Standard-deviation multiple for mode perturbation envelopes (default ±2σ).
        export_pdf: Optional path for single-file vector PDF export.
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

    mode_titles = [
        f"Mode {i + 1} ({var_pct[i]:.1f}% var, σ<sub>{i + 1}</sub>={mode_std[i]:.3f})"
        for i in range(6)
    ]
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

    if export_pdf is not None:
        Path(export_pdf).parent.mkdir(parents=True, exist_ok=True)
        fig.write_image(str(export_pdf), format="pdf")

    return fig


# 1. Generate Figure 1 straight from your mUIUC surface matrix (N=1400, 256)
fig1 = plot_figure1_basis_and_flap(X_SURF, k_pca=16, export_pdf=run_dir / "figures/fig1_pca_modes_and_flaps.pdf")

# 2. Recover exact geometry ID per row of Z_all (works even if DataLoader shuffled!)
foil_keys = np.ascontiguousarray(np.round(Z_all[:, :4], 6), dtype=np.float64)
foil_row_dtype = np.dtype((np.void, foil_keys.dtype.itemsize * 4))
_, foil_group_ids = np.unique(foil_keys.view(foil_row_dtype).ravel(), return_inverse=True)
print(f"Detected {len(np.unique(foil_group_ids))} unique mUIUC geometries in Z_all.")

# Pass `XFD.foil_name[:len(Z_all)]` if unshuffled, or `foil_group_ids` directly!
fig6 = run_and_plot_figure6_learning_curves(
    Z_all=Z_all,
    Y_all=Y_all,
    foil_names_per_row=foil_group_ids,
    export_pdf=run_dir / "figures/fig6_learning_curves.pdf",
    export_splits_json=run_dir / "splits_benchmark.json",
)