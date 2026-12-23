from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import plotly.io as pio
from plotly import graph_objects as go
from plotly.subplots import make_subplots

from .themes import marker_set, plasma_dark

if TYPE_CHECKING:
    from ..models.diagnostics import (
        CalibrationReport,
        CliffReport,
        ErrorMetric,
        ManifoldComplexityReport,
        SlicingReport,
    )

# --- Helpers ---

_METRIC_LABELS: dict[ErrorMetric, tuple[str, str | None]] = {
    "nrmse": ("Normalized RMSE (RMSE / σ_y)", ".1%"),
    "rel_rmse": ("Relative RMS Error", ".1%"),
    "mae": ("Mean Absolute Error", None),
    "rmse": ("Root Mean Squared Error", None),
}


def _resolve_theme(theme: Optional[go.layout.Template | str]) -> go.layout.Template:
    if theme is None:
        default_name = pio.templates.default
        return pio.templates[default_name] if isinstance(default_name, str) else default_name
    if isinstance(theme, str):
        return pio.templates[theme] if theme in pio.templates else plasma_dark
    return theme


# --- Diagnostic Plotting ---


def manifold_complexity(
    report: ManifoldComplexityReport,
    feature_names: Sequence[str] | None = None,
    overlay: bool = True,
    theme: Optional[go.layout.Template | str] = None,
) -> go.Figure:
    """Plot variograms, k-NN Lipschitz slopes, local tangent-plane R², directional sensitivity, and optional C² curves."""
    resolved_theme = _resolve_theme(theme)

    var_names = list(report.semivariance.keys())
    if not var_names:
        raise ValueError("ManifoldComplexityReport contains no target series.")

    has_c2 = report.sweep_c2 is not None and any(m.n_trajectories > 0 for m in report.sweep_c2.values())
    has_plane = report.local_r2 is not None and report.gradient_sensitivity is not None and len(report.local_r2) > 0
    n_series = len(var_names)

    # Infer feature labels for directional gradient sensitivity bars
    first_sens = (
        next(iter(report.gradient_sensitivity.values())) if (has_plane and report.gradient_sensitivity) else None
    )
    dim = int(first_sens.shape[0]) if first_sens is not None else 0
    feat_labels = (
        list(feature_names)
        if (feature_names is not None and len(feature_names) == dim)
        else [f"z<sub>{j}</sub>" for j in range(dim)]
    )

    # Layout geometry:
    # - overlay=True + has_plane: balanced 2x2 (or 2x3 with C^2) dashboard grid
    # - overlay=False (or legacy report without local_r2): 1 row per target across active columns
    use_two_row_grid = overlay and has_plane
    if use_two_row_grid:
        n_rows = 2
        n_cols = 3 if has_c2 else 2
        if has_c2:
            plot_titles = (
                "Manifold Variogram",
                f"Local Lipschitz Gradients (k={report.k_neighbors})",
                "Along-Sweep C² Smoothness & Chatter",
                f"Local Tangent-Plane Fit R² (k={report.k_plane_neighbors})",
                "Variance Standardized Directional Gradient Sensitivity (RMS)",
                "",
            )
            specs = [
                [{}, {}, {}],
                [{}, {"colspan": 2}, None],
            ]
        else:
            plot_titles = (
                "Manifold Variogram",
                f"Local Lipschitz Gradients (k={report.k_neighbors})",
                f"Local Tangent-Plane Fit R² (k={report.k_plane_neighbors})",
                "Directional Gradient Sensitivity (RMS)",
            )
            specs = [[{}, {}], [{}, {}]]
    else:
        base_titles = ["Manifold Variogram", f"Local Lipschitz Gradients (k={report.k_neighbors})"]
        if has_plane:
            base_titles.extend(
                [
                    f"Local Tangent-Plane Fit R² (k={report.k_plane_neighbors})",
                    "Directional Gradient Sensitivity (RMS)",
                ]
            )
        if has_c2:
            base_titles.append("Along-Sweep C² Smoothness & Chatter")

        n_cols = len(base_titles)
        n_rows = 1 if overlay else n_series
        specs = None
        plot_titles = (
            tuple(base_titles) if overlay else tuple(f"{name} — {t}" for name in var_names for t in base_titles)
        )

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        specs=specs,
        subplot_titles=plot_titles,
        horizontal_spacing=0.075 if n_cols >= 3 else 0.10,
        vertical_spacing=0.16 if use_two_row_grid else (0.12 if n_rows > 1 else 0.0),
    )

    shared_clip = max(float(np.percentile(report.lipschitz_values[n], 99.0)) for n in var_names)
    shared_clip = max(shared_clip, 1e-12)
    font_color = resolved_theme.layout.font.color or "#333333"
    colorway = resolved_theme.layout.colorway or pio.templates["plotly"].layout.colorway

    def _add_histogram_trace(
        values: np.ndarray,
        edges: np.ndarray,
        row_i: int,
        col_i: int,
        trace_name: str,
        hex_or_color: str,
    ) -> None:
        """Uses step-filled polygons when overlay+bars coexist so layout.barmode='group' doesn't split histograms."""
        if overlay and has_plane and n_series > 1:
            counts, _ = np.histogram(values, bins=edges)
            # Build crisp step-histogram coordinates (x0, x0, x1, x1, ...)
            x_step = np.repeat(edges, 2)
            y_step = np.concatenate(([0], np.repeat(counts, 2), [0]))
            fig.add_trace(
                go.Scatter(
                    x=x_step,
                    y=y_step,
                    mode="lines",
                    fill="tozeroy",
                    name=trace_name,
                    legendgroup=trace_name,
                    showlegend=False,
                    opacity=0.55,
                    line=dict(color=hex_or_color, width=1.5),
                ),
                row=row_i,
                col=col_i,
            )
        else:
            fig.add_trace(
                go.Histogram(
                    x=values,
                    xbins=dict(start=float(edges[0]), end=float(edges[-1]), size=float(edges[1] - edges[0])),
                    name=trace_name,
                    legendgroup=trace_name,
                    showlegend=False,
                    opacity=0.55 if (overlay and n_series > 1) else 0.80,
                    marker=dict(color=hex_or_color, line=dict(color=hex_or_color, width=1)),
                ),
                row=row_i,
                col=col_i,
            )

    for idx, name in enumerate(var_names):
        base_row = 1 if overlay else idx + 1
        color = colorway[idx % len(colorway)]
        symbol = marker_set[idx % len(marker_set)]
        line_c = color if (overlay and n_series > 1) else font_color
        y_anchor = 0.96 - (0.12 * (idx % 5)) if (overlay and n_series > 1) else 0.95

        # Resolve (row, col) coordinates for each panel
        vario_rc = (base_row, 1)
        lip_rc = (base_row, 2)
        if use_two_row_grid:
            r2_rc = (2, 1)
            sens_rc = (2, 2)
            c2_rc = (1, 3)
        else:
            r2_rc = (base_row, 3)
            sens_rc = (base_row, 4)
            c2_rc = (base_row, 5 if has_plane else 3)

        # --- Panel 1: Empirical Variogram ---
        gamma = report.semivariance[name]
        valid_bins = ~np.isnan(gamma)
        fig.add_trace(
            go.Scatter(
                x=report.bin_centers[valid_bins],
                y=gamma[valid_bins],
                mode="markers+lines",
                name=name,
                legendgroup=name,
                showlegend=overlay and n_series > 1,
                marker=dict(size=6, color=color, symbol=symbol),
                line=dict(width=2, color=color),
            ),
            row=vario_rc[0],
            col=vario_rc[1],
        )

        # --- Panel 2: Local Lipschitz Gradient Histogram ---
        raw_lip = report.lipschitz_values[name]
        clip_val = shared_clip if overlay else max(float(np.percentile(raw_lip, 99.0)), 1e-12)
        lip_edges = np.linspace(0.0, clip_val, report.n_bins + 1)
        _add_histogram_trace(
            np.clip(raw_lip, a_min=0.0, a_max=clip_val),
            lip_edges,
            lip_rc[0],
            lip_rc[1],
            name,
            color,
        )

        p95_lip = report.lipschitz_p95[name]
        lip_label = f"{name} P95: {p95_lip:.2f}" if (overlay and n_series > 1) else f"95th Pctl: {p95_lip:.2f}"
        fig.add_vline(
            x=p95_lip,
            line_dash="dash",
            line_color=line_c,
            line_width=2,
            row=lip_rc[0],
            col=lip_rc[1],  # type: ignore
        )
        lip_sub = fig.get_subplot(lip_rc[0], lip_rc[1])
        fig.add_annotation(
            x=p95_lip,
            y=y_anchor,
            xref=lip_sub.xaxis.plotly_name.replace("axis", ""),  # type: ignore
            yref=f"{lip_sub.yaxis.plotly_name.replace('axis', '')} domain",  # type: ignore
            text=lip_label,
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(size=11, color=line_c),
            bgcolor="rgba(255,255,255,0.0)",
        )

        # --- Panels 3 & 4: Local Hyperplane R^2 & Directional Gradient Sensitivity ---
        if has_plane and report.local_r2 is not None and report.gradient_sensitivity is not None:
            r2_vals = np.clip(report.local_r2[name], 0.0, 1.0)
            r2_edges = np.linspace(0.0, 1.0, min(report.n_bins, 40) + 1)
            _add_histogram_trace(r2_vals, r2_edges, r2_rc[0], r2_rc[1], name, color)

            if report.local_r2_p05 is not None and name in report.local_r2_p05:
                p05_r2 = report.local_r2_p05[name]
                r2_label = f"{name} P05: {p05_r2:.2f}" if (overlay and n_series > 1) else f"5th Pctl: {p05_r2:.2f}"
                fig.add_vline(
                    x=p05_r2,
                    line_dash="dash",
                    line_color=line_c,
                    line_width=2,
                    row=r2_rc[0],
                    col=r2_rc[1],  # type: ignore
                )
                r2_sub = fig.get_subplot(r2_rc[0], r2_rc[1])
                fig.add_annotation(
                    x=p05_r2,
                    y=y_anchor,
                    xref=r2_sub.xaxis.plotly_name.replace("axis", ""),  # type: ignore
                    yref=f"{r2_sub.yaxis.plotly_name.replace('axis', '')} domain",  # type: ignore
                    text=r2_label,
                    showarrow=False,
                    xanchor="right" if p05_r2 > 0.72 else "left",
                    xshift=-6 if p05_r2 > 0.72 else 6,
                    font=dict(size=11, color=line_c),
                    bgcolor="rgba(255,255,255,0.0)",
                )

            sens = report.gradient_sensitivity[name]
            aniso = report.anisotropy_ratio.get(name, float("nan")) if report.anisotropy_ratio else float("nan")
            fig.add_trace(
                go.Bar(
                    x=feat_labels,
                    y=sens,
                    name=f"{name} (κ={aniso:.1f})" if not np.isnan(aniso) else name,
                    legendgroup=name,
                    showlegend=False,
                    opacity=0.85,
                    marker=dict(color=color, line=dict(color=font_color, width=0.5)),
                    hovertemplate=(
                        f"<b>{name}</b> (Anisotropy σ₁/σ_med = {aniso:.2f})<br>"
                        "Coordinate: %{x}<br>"
                        "Normalized RMS ∂y/∂z: %{y:.3f}<extra></extra>"
                    ),
                ),
                row=sens_rc[0],
                col=sens_rc[1],
            )
            if not np.isnan(aniso):
                sens_sub = fig.get_subplot(sens_rc[0], sens_rc[1])
                fig.add_annotation(
                    x=0.98,
                    y=y_anchor,
                    xref=f"{sens_sub.xaxis.plotly_name.replace('axis', '')} domain",  # type: ignore
                    yref=f"{sens_sub.yaxis.plotly_name.replace('axis', '')} domain",  # type: ignore
                    text=(
                        f"{name} σ₁/σ<sub>med</sub>: {aniso:.2f}×"
                        if (overlay and n_series > 1)
                        else f"Anisotropy σ₁/σ<sub>med</sub>: {aniso:.2f}×"
                    ),
                    showarrow=False,
                    xanchor="right",
                    font=dict(size=11, color=line_c),
                    bgcolor="rgba(255,255,255,0.0)",
                )

        # --- Optional Panel: Along-Sweep C^2 Penalized Spline & Odd-Even Floor ---
        if has_c2 and report.sweep_c2 is not None and name in report.sweep_c2:
            c2 = report.sweep_c2[name]
            lams = np.array(sorted(c2.smoothing_mae.keys()), dtype=float)
            s_maes = np.array([c2.smoothing_mae[k] for k in lams], dtype=float)
            med_d2 = np.array([c2.smoothing_med_d2[k] for k in lams], dtype=float)
            p95_d2 = np.array([c2.smoothing_p95_d2[k] for k in lams], dtype=float)
            custom = np.column_stack([med_d2, p95_d2])

            fig.add_trace(
                go.Scatter(
                    x=lams,
                    y=s_maes,
                    mode="markers+lines",
                    name=f"{name} C² Spline",
                    legendgroup=name,
                    showlegend=False,
                    customdata=custom,
                    marker=dict(size=7, color=color, symbol=symbol),
                    line=dict(width=2, color=color),
                    hovertemplate=(
                        f"<b>{name}</b> (n={c2.n_trajectories:,} sweeps)<br>"
                        "λ: %{x:.1e}<br>"
                        "Smoothing MAE: %{y:.4g}<br>"
                        "Median |f''|: %{customdata[0]:.3g}<br>"
                        "95th Pctl |f''|: %{customdata[1]:.3g}<extra></extra>"
                    ),
                ),
                row=c2_rc[0],
                col=c2_rc[1],
            )

            if c2.odd_even_mae is not None:
                oe_label = (
                    f"{name} Odd-Even: {c2.odd_even_mae:.4g}"
                    if (overlay and n_series > 1)
                    else f"Odd-Even Interp MAE: {c2.odd_even_mae:.4g} (p50={c2.odd_even_p50:.4g})"
                )
                fig.add_hline(
                    y=c2.odd_even_mae,
                    line_dash="dot",
                    line_color=line_c,
                    line_width=1.8,
                    row=c2_rc[0],
                    col=c2_rc[1],  # type: ignore
                )
                c2_sub = fig.get_subplot(c2_rc[0], c2_rc[1])
                fig.add_annotation(
                    x=0.03,
                    y=c2.odd_even_mae,
                    xref=f"{c2_sub.xaxis.plotly_name.replace('axis', '')} domain",  # type: ignore
                    yref=c2_sub.yaxis.plotly_name.replace("axis", ""),  # type: ignore
                    text=oe_label,
                    showarrow=False,
                    xanchor="left",
                    yanchor="bottom",
                    yshift=3,
                    font=dict(size=10.5, color=line_c),
                    bgcolor="rgba(255,255,255,0.0)",
                )

    # Axis titles across active panel coordinates
    active_rows = [1] if use_two_row_grid else list(range(1, n_rows + 1))
    for r in active_rows:
        fig.update_xaxes(
            title_text="Latent Distance ‖<i>Z<sub>i</sub></i> − <i>Z<sub>j</sub></i>‖<sub>2</sub>", row=r, col=1
        )
        fig.update_yaxes(title_text="Semivariance", row=r, col=1)
        fig.update_xaxes(title_text="Local Gradient |Δ<i>y</i>| / ‖Δ<i>Z</i>‖<sub>2</sub>", row=r, col=2)
        fig.update_yaxes(title_text="Frequency", row=r, col=2)

        if has_plane:
            r2_r, r2_c = (2, 1) if use_two_row_grid else (r, 3)
            s_r, s_c = (2, 2) if use_two_row_grid else (r, 4)
            fig.update_xaxes(
                title_text="Local Linear Fit <i>R</i>²<sub>loc</sub>", range=[-0.02, 1.02], row=r2_r, col=r2_c
            )
            fig.update_yaxes(title_text="Frequency", row=r2_r, col=r2_c)
            fig.update_xaxes(title_text="Coordinate", row=s_r, col=s_c)
            fig.update_yaxes(title_text="Normalized RMS |∂<i>y</i>/∂<i>z<sub>d</sub></i>|", row=s_r, col=s_c)

        if has_c2:
            c2_r, c2_c = (1, 3) if use_two_row_grid else (r, 5 if has_plane else 3)
            fig.update_xaxes(title_text="C² Roughness Penalty λ", type="log", row=c2_r, col=c2_c)
            fig.update_yaxes(title_text="Along-Sweep MAE", row=c2_r, col=c2_c)

    if use_two_row_grid:
        fig_width = 1480 if has_c2 else 1100
        fig_height = 840
    else:
        fig_width = min(460 * n_cols, 1950)
        fig_height = 430 * n_rows

    fig.update_layout(
        template=resolved_theme,
        barmode="group" if (overlay and has_plane and n_series > 1) else ("overlay" if overlay else "relative"),
        height=fig_height,
        width=fig_width,
        margin=dict(l=65, r=40, t=75, b=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04 if use_two_row_grid else 1.06,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.0)",
        ),
    )
    return fig


def top_cliffs(
    report: CliffReport,
    target_name: str | None = None,
    feature_names: Sequence[str] | None = None,
    projection_dims: tuple[int, int] | None = None,
    summary_row: bool = True,
    theme: Optional[go.layout.Template | str] = None,
) -> go.Figure:
    """Plot cliff pool directional/spatial geometry (optional Row 1) and steepest individual cliff pairs."""
    if not report.cliffs:
        raise ValueError("CliffReport is empty.")

    resolved_theme = _resolve_theme(theme)
    t_name = target_name if target_name is not None else next(iter(report.cliffs))
    pairs = report.cliffs[t_name]
    if len(pairs) == 0:
        raise ValueError(f"No cliffs recorded for target '{t_name}'.")

    dim = pairs[0].z_a.shape[0]
    feat_labels = (
        list(feature_names)
        if (feature_names is not None and len(feature_names) == dim)
        else [f"z_{j}" for j in range(dim)]
    )

    geom = report.geometry.get(t_name) if (summary_row and report.geometry is not None) else None
    has_geom_row = geom is not None
    row_offset = 1 if has_geom_row else 0
    n_rows = len(pairs) + row_offset

    # Pick 2D projection axes for cliff midpoint regime map (defaults to top-2 cliff alignment coordinates)
    if geom is not None:
        if projection_dims is not None and dim >= 2:
            d0, d1 = projection_dims
        elif dim >= 2:
            top2 = np.argsort(geom.direction_alignment)[::-1][:2]
            d0, d1 = int(top2[0]), int(top2[1])
        else:
            d0, d1 = 0, 0

    subplot_titles: list[str] = []
    if geom is not None:
        geom_meta = (
            f"Collinearity={geom.collinearity:.2f}, "
            f"Spatial Clustering={geom.spatial_clustering_ratio:.2f}× random "
            f"(n={len(geom.midpoints)} unique midpoints)"
        )
        proj_subtitle = (
            f"{feat_labels[d0]} vs {feat_labels[d1]} (top-2 cliff coordinates)"
            if dim >= 2
            else f"1D Midpoint Distribution ({feat_labels[0]})"
        )
        subplot_titles.extend(
            [
                f"Cliff Pool Directional Jump Energy E[u<sub>d</sub>²]<br><sup>{geom_meta}</sup>",
                f"Cliff Midpoint Regime Map<br><sup>{proj_subtitle}</sup>",
            ]
        )

    for i, p in enumerate(pairs):
        summary = (
            f"Cliff {i + 1} (rows {p.idx_a} vs {p.idx_b}) — "
            f"|Δ{t_name}|={abs(p.delta_y):.3g}, ‖Δz‖={p.delta_z:.2e}, Slope={p.gradient:.2e}"
        )
        subplot_titles.extend([f"Latent Coordinates<br><sup>{summary}</sup>", "Signed Latent Step (z_B − z_A)"])

    fig = make_subplots(
        rows=n_rows,
        cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=subplot_titles,
        horizontal_spacing=0.09,
        vertical_spacing=min(0.14, 0.42 / max(n_rows - 1, 1)) if n_rows > 1 else 0.0,
    )

    color_a = resolved_theme.layout.font.color or "#111111"
    color_b, color_step, color_pool = "#D55E00", "#0072B2", "#009E73"

    # --- Optional Row 1: Pool-Level Cliff Direction & 2D Regime Localization ---
    if geom is not None:
        custom_pnorm = geom.principal_normal[:, None]
        fig.add_trace(
            go.Bar(
                x=feat_labels,
                y=geom.direction_alignment,
                name="Pool E[u²]",
                showlegend=False,
                customdata=custom_pnorm,
                marker=dict(color=color_pool, line=dict(color=color_a, width=0.6)),
                hovertemplate=(
                    "Coordinate: %{x}<br>"
                    "Jump Energy Share E[u²]: %{y:.1%}<br>"
                    "Principal Normal v₁: %{customdata[0]:+.3f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.update_yaxes(title_text="Energy Fraction E[u<sub>d</sub>²]", range=[0.0, 1.05], row=1, col=1)

        mids = geom.midpoints
        y_proj_pool = mids[:, d1] if dim >= 2 else np.zeros(len(mids))
        fig.add_trace(
            go.Scatter(
                x=mids[:, d0],
                y=y_proj_pool,
                mode="markers",
                name="Cliff Pool Midpoints",
                showlegend=True,
                marker=dict(size=6.5, color=color_pool, opacity=0.55),
                hovertemplate=(
                    f"{feat_labels[d0]}: %{{x:.3g}}<br>"
                    f"{feat_labels[d1] if dim >= 2 else '0'}: %{{y:.3g}}<extra>Pool Midpoint</extra>"
                ),
            ),
            row=1,
            col=2,
        )

        # Overlay the individual top_n worst cliff midpoints as numbered stars so rows below tie directly to the map!
        top_mids = np.array([0.5 * (p.z_a + p.z_b) for p in pairs])
        top_y_proj = top_mids[:, d1] if dim >= 2 else np.zeros(len(pairs))
        fig.add_trace(
            go.Scatter(
                x=top_mids[:, d0],
                y=top_y_proj,
                mode="markers+text",
                text=[f"#{i + 1}" for i in range(len(pairs))],
                textposition="top center",
                name=f"Top {len(pairs)} Cliffs",
                showlegend=True,
                marker=dict(size=11, color=color_b, symbol="star", line=dict(color=color_a, width=0.8)),
                hovertemplate=(
                    "<b>Cliff %{text}</b><br>"
                    f"{feat_labels[d0]}: %{{x:.3g}}<br>"
                    f"{feat_labels[d1] if dim >= 2 else '0'}: %{{y:.3g}}<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )
        fig.update_xaxes(title_text=feat_labels[d0], row=1, col=2)
        fig.update_yaxes(title_text=feat_labels[d1] if dim >= 2 else "", row=1, col=2)

    # --- Pair Inspection Rows ---
    for idx, pair in enumerate(pairs):
        row = idx + 1 + row_offset
        show_leg = idx == 0

        fig.add_trace(
            go.Scatter(
                x=feat_labels,
                y=pair.z_a,
                mode="lines+markers",
                name="Point A",
                legendgroup="A",
                showlegend=show_leg,
                line=dict(color=color_a, width=1.5),
                marker=dict(size=6, color=color_a),
            ),
            row=row,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=feat_labels,
                y=pair.z_b,
                mode="lines+markers",
                name="Point B",
                legendgroup="B",
                showlegend=show_leg,
                line=dict(color=color_b, width=1.5, dash="dash"),
                marker=dict(size=6, color=color_b, symbol="square"),
            ),
            row=row,
            col=1,
        )
        fig.update_yaxes(title_text="Latent Value", row=row, col=1)

        dz_vec = pair.z_b - pair.z_a
        fig.add_trace(
            go.Bar(
                x=feat_labels,
                y=dz_vec,
                name="Δz (B − A)",
                legendgroup="dz",
                showlegend=show_leg,
                marker=dict(color=color_step, line=dict(color=color_a, width=0.6)),
            ),
            row=row,
            col=2,
        )
        fig.update_yaxes(title_text="Δz", zeroline=True, zerolinecolor=color_a, row=row, col=2)

    fig.update_layout(
        template=resolved_theme,
        title=dict(text=f"Top Secant Gradient Cliffs — {t_name}", x=0.5),
        height=340 * n_rows,
        width=1150,
        margin=dict(l=60, r=40, t=95, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def cliff_regime_summary(
    report: CliffReport,
    targets: Sequence[str] = ("CL", "log10_CD", "CM"),
    feature_names: Sequence[str] | None = None,
    projection_dims: tuple[int, int] | None = None,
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
        subplot_titles.extend(
            [
                f"{t_name} — Pool Jump Energy E[u<sub>d</sub>²]<br><sup>{meta}</sup>",
                f"{t_name} — Cliff Midpoint Regime Map ({feat_labels[d0]} vs. {feat_labels[d1]})",
            ]
        )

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

    return fig


def calibration_curves(report: CalibrationReport, theme: Optional[go.layout.Template | str] = None) -> go.Figure:
    """Plot reliability diagrams with shaded miscalibration area for probabilistic outputs."""
    uq_items = [(k, v) for k, v in report.outputs.items() if v.expected_props is not None]
    if not uq_items:
        raise ValueError("No outputs in CalibrationReport contain predictive uncertainty.")

    resolved_theme = _resolve_theme(theme)
    ref_color = resolved_theme.layout.font.color or "#111111"

    n_cols = min(3, len(uq_items))
    n_rows = (len(uq_items) + n_cols - 1) // n_cols
    titles = [f"{name} (Miscal. Area={m.miscal_area:.3f}, z-Var={m.z_score_variance:.2f})" for name, m in uq_items]

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=titles,
        horizontal_spacing=0.08,
        vertical_spacing=0.15,
    )

    for idx, (name, m) in enumerate(uq_items):
        r, c = (idx // n_cols) + 1, (idx % n_cols) + 1
        fig.add_trace(
            go.Scatter(
                x=[0.0, 1.0],
                y=[0.0, 1.0],
                mode="lines",
                line=dict(color=ref_color, dash="dash", width=1.5),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter(
                x=m.expected_props,
                y=m.observed_props,
                mode="lines",
                name=name,
                showlegend=False,
                line=dict(color="#0072B2", width=2.5),
                fill="tonexty",
                fillcolor="rgba(0, 114, 178, 0.20)",
            ),
            row=r,
            col=c,
        )
        fig.update_xaxes(title_text="Expected Coverage", range=[0, 1], row=r, col=c)
        fig.update_yaxes(
            title_text="Observed Coverage",
            range=[0, 1],
            scaleanchor=f"x{idx + 1 if idx else ''}",
            row=r,
            col=c,
        )

    fig.update_layout(
        template=resolved_theme,
        title=dict(text="Predictive Interval Calibration", x=0.5),
        height=380 * n_rows,
        width=380 * n_cols,
        margin=dict(l=60, r=40, t=75, b=60),
    )
    return fig


def error_heatmaps(
    report: SlicingReport,
    metric: ErrorMetric = "nrmse",
    zmax: float | None = None,
    max_cols: int = 3,
    show_counts: bool = False,
    log_counts: bool = False,
    theme: Optional[go.layout.Template | str] = None,
    colorscale: Optional[str] = "Viridis",
) -> go.Figure:
    """Render binned surrogate errors as compact heatmaps or error-colored count histograms."""
    param_names = list(report.slices.keys())
    if not param_names:
        raise ValueError("SlicingReport contains no feature slices.")

    n_params = len(param_names)
    n_targets = len(report.target_names)
    n_cols = min(max_cols, n_params)
    n_rows = math.ceil(n_params / n_cols)

    if zmax is None:
        all_vals = np.concatenate([s.metrics[metric].ravel() for s in report.slices.values()])
        finite_vals = all_vals[np.isfinite(all_vals)]
        zmax = float(np.percentile(finite_vals, 98.0)) if finite_vals.size else 1.0

    cbar_title, tick_fmt = _METRIC_LABELS[metric]

    resolved_theme = _resolve_theme(theme)
    if theme is None:
        colors = colorscale
    else:
        tmpl_cs = getattr(resolved_theme.layout, "colorscale", None)
        colors = tmpl_cs.sequential if (tmpl_cs is not None and getattr(tmpl_cs, "sequential", None)) else colorscale

    top_margin, bottom_margin = 70, 50
    row_px = 195 if show_counts else (26 * n_targets + 56)
    gap_px = 46 if n_rows > 1 else 0
    plot_h = n_rows * row_px + max(n_rows - 1, 0) * gap_px
    total_height = plot_h + top_margin + bottom_margin
    v_spacing = min(gap_px / max(plot_h, 1), 0.85 / (n_rows - 1)) if n_rows > 1 else 0.0

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=param_names,
        horizontal_spacing=0.06 if not show_counts else 0.07,
        vertical_spacing=v_spacing,
    )

    for idx, param in enumerate(param_names):
        r, c = (idx // n_cols) + 1, (idx % n_cols) + 1
        sl = report.slices[param]
        z_mat = sl.metrics[metric]
        counts = np.asarray(sl.counts)

        if show_counts:
            seg_height = np.where(counts > 0, counts / max(n_targets, 1), 0.0)
            for o_idx, target_name in enumerate(report.target_names):
                z_row = np.asarray(z_mat[o_idx], dtype=float)
                color_vals = np.where(np.isfinite(z_row), z_row, 0.0)
                custom = np.column_stack([counts, z_row])

                fig.add_trace(
                    go.Bar(
                        x=sl.centers,
                        y=seg_height,
                        customdata=custom,
                        marker=dict(
                            color=color_vals,
                            coloraxis="coloraxis",
                            line=dict(width=0),
                        ),
                        showlegend=False,
                        hovertemplate=(
                            f"{param}: %{{x:.4g}}<br>"
                            f"Output: {target_name}<br>"
                            f"{metric.upper()}: %{{customdata[1]:.4g}}<br>"
                            "Samples in bin: %{customdata[0]:,}<extra></extra>"
                        ),
                    ),
                    row=r,
                    col=c,
                )
            fig.update_yaxes(
                type="log" if log_counts else "linear",
                title_text="Count" if c == 1 else None,
                scaleanchor=None,
                row=r,
                col=c,
            )
        else:
            counts_grid = np.broadcast_to(counts[None, :], z_mat.shape)
            fig.add_trace(
                go.Heatmap(
                    z=z_mat,
                    x=sl.centers,
                    y=report.target_names,
                    customdata=counts_grid,
                    coloraxis="coloraxis",
                    hovertemplate=(
                        f"{param}: %{{x:.4g}}<br>"
                        "Output: %{y}<br>"
                        f"{metric.upper()}: %{{z:.4g}}<br>"
                        "Samples in bin: %{customdata:,}<extra></extra>"
                    ),
                ),
                row=r,
                col=c,
            )
            fig.update_yaxes(
                type="category",
                showticklabels=(c == 1),
                scaleanchor=None,
                constrain="domain",
                row=r,
                col=c,
            )

        fig.update_xaxes(
            type="log" if sl.is_log else "linear",
            scaleanchor=None,
            row=r,
            col=c,
        )

    mode_label = "Sample Density & Error" if show_counts else "Binned Error"
    fig.update_layout(
        template=resolved_theme,
        title=dict(text=f"Surrogate {mode_label} — {cbar_title}", x=0.5),
        height=total_height,
        width=360 * n_cols,
        barmode="stack",
        bargap=0.06,
        coloraxis=dict(
            colorscale=colors,
            cmin=0.0,
            cmax=zmax,
            colorbar=dict(title=cbar_title, tickformat=tick_fmt),
        ),
        margin=dict(l=65, r=80, t=top_margin, b=bottom_margin),
    )
    return fig


__all__ = [
    "manifold_complexity",
    "top_cliffs",
    "cliff_regime_summary",
    "calibration_curves",
    "error_heatmaps",
]
