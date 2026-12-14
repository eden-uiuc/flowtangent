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
    overlay: bool = True,
    theme: Optional[go.layout.Template | str] = None,
) -> go.Figure:
    """Plot empirical variograms, local k-NN Lipschitz histograms, and optional 1D sweep C^2 curves."""
    resolved_theme = _resolve_theme(theme)

    var_names = list(report.semivariance.keys())
    if not var_names:
        raise ValueError("ManifoldComplexityReport contains no target series.")

    has_c2 = report.sweep_c2 is not None and any(
        m.n_trajectories > 0 for m in report.sweep_c2.values()
    )
    n_cols = 3 if has_c2 else 2
    n_series = len(var_names)
    n_rows = 1 if overlay else n_series

    base_titles = ["Manifold Variogram", f"Local Lipschitz Gradients (k={report.k_neighbors})"]
    if has_c2:
        base_titles.append("Along-Sweep C² Smoothness & Chatter")

    if overlay:
        plot_titles = tuple(base_titles)
    else:
        plot_titles = tuple(f"{name} — {t}" for name in var_names for t in base_titles)

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=plot_titles,
        horizontal_spacing=0.075 if has_c2 else 0.10,
        vertical_spacing=0.12 if n_rows > 1 else 0.0,
    )

    shared_clip = max(float(np.percentile(report.lipschitz_values[n], 99.0)) for n in var_names)
    shared_clip = max(shared_clip, 1e-12)
    font_color = resolved_theme.layout.font.color or "#333333"
    colorway = resolved_theme.layout.colorway or pio.templates["plotly"].layout.colorway

    for idx, name in enumerate(var_names):
        row = 1 if overlay else idx + 1
        color = colorway[idx % len(colorway)]
        symbol = marker_set[idx % len(marker_set)]

        # --- Col 1: Empirical Variogram ---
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
            row=row,
            col=1,
        )

        # --- Col 2: Local Lipschitz Gradient Histogram ---
        raw_lip = report.lipschitz_values[name]
        clip_val = shared_clip if overlay else max(float(np.percentile(raw_lip, 99.0)), 1e-12)
        bin_size = clip_val / report.n_bins

        fig.add_trace(
            go.Histogram(
                x=np.clip(raw_lip, a_min=0.0, a_max=clip_val),
                xbins=dict(start=0.0, end=clip_val, size=bin_size),
                name=name,
                legendgroup=name,
                showlegend=False,
                opacity=0.55 if (overlay and n_series > 1) else 0.80,
                marker=dict(color=color, line=dict(color=color, width=1)),
            ),
            row=row,
            col=2,
        )

        p95_lip = report.lipschitz_p95[name]
        y_anchor = 0.96 - (0.12 * (idx % 5)) if (overlay and n_series > 1) else 0.95
        label_prefix = f"{name} P95" if (overlay and n_series > 1) else "95th Pctl"
        line_c = color if (overlay and n_series > 1) else font_color

        fig.add_vline(
            x=p95_lip,
            line_dash="dash",
            line_color=line_c,
            line_width=2,
            row=row,
            col=2,  # type: ignore
        )
        fig.add_annotation(
            x=p95_lip,
            y=y_anchor,
            xref=fig.get_subplot(row, 2).xaxis.plotly_name.replace("axis", ""),  # type: ignore
            yref=f"{fig.get_subplot(row, 2).yaxis.plotly_name.replace('axis', '')} domain",  # type: ignore
            text=f"{label_prefix}: {p95_lip:.2f}",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(size=11, color=line_c),
            bgcolor="rgba(255,255,255,0.0)",
        )

        # --- Col 3: Along-Sweep C^2 Penalized Spline & Odd-Even Floor ---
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
                row=row,
                col=3,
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
                    row=row,
                    col=3,  # type: ignore
                )
                fig.add_annotation(
                    x=0.03,
                    y=c2.odd_even_mae,
                    xref=f"{fig.get_subplot(row, 3).xaxis.plotly_name.replace('axis', '')} domain",  # type: ignore
                    yref=fig.get_subplot(row, 3).yaxis.plotly_name.replace("axis", ""),  # type: ignore
                    text=oe_label,
                    showarrow=False,
                    xanchor="left",
                    yanchor="bottom",
                    yshift=3,
                    font=dict(size=10.5, color=line_c),
                    bgcolor="rgba(255,255,255,0.0)",
                )

    for r in range(1, n_rows + 1):
        fig.update_xaxes(
            title_text="Latent Distance ‖<i>Z<sub>i</sub></i> − <i>Z<sub>j</sub></i>‖<sub>2</sub>",
            row=r,
            col=1,
        )
        fig.update_yaxes(title_text="Semivariance", row=r, col=1)
        fig.update_xaxes(
            title_text="Local Gradient |Δ<i>y</i>| / ‖Δ<i>Z</i>‖<sub>2</sub>",
            row=r,
            col=2,
        )
        fig.update_yaxes(title_text="Frequency", row=r, col=2)
        if has_c2:
            fig.update_xaxes(
                title_text="C² Roughness Penalty λ",
                type="log",
                row=r,
                col=3,
            )
            fig.update_yaxes(title_text="Along-Sweep MAE", row=r, col=3)

    fig.update_layout(
        template=resolved_theme,
        barmode="overlay" if overlay else "relative",
        height=430 * n_rows,
        width=1480 if has_c2 else 1050,
        margin=dict(l=65, r=40, t=70, b=60),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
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
    theme: Optional[go.layout.Template | str] = None,
) -> go.Figure:
    """Plot the steepest cliff pairs: latent coordinates (left) + signed step Δz (right)."""
    if not report.cliffs:
        raise ValueError("CliffReport is empty.")

    resolved_theme = _resolve_theme(theme)
    t_name = target_name if target_name is not None else next(iter(report.cliffs))
    pairs = report.cliffs[t_name]
    n_rows = len(pairs)
    if n_rows == 0:
        raise ValueError(f"No cliffs recorded for target '{t_name}'.")

    dim = pairs[0].z_a.shape[0]
    feat_labels = list(feature_names) if feature_names is not None else [f"z_{j}" for j in range(dim)]

    subplot_titles = []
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
        vertical_spacing=0.14 if n_rows > 1 else 0.0,
    )

    color_a = resolved_theme.layout.font.color or "#111111"
    color_b, color_step = "#D55E00", "#0072B2"

    for idx, pair in enumerate(pairs):
        row = idx + 1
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
        height=330 * n_rows,
        width=1100,
        margin=dict(l=60, r=40, t=90, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1.0),
    )
    return fig


def calibration_curves(
    report: CalibrationReport, theme: Optional[go.layout.Template | str] = None
) -> go.Figure:
    """Plot reliability diagrams with shaded miscalibration area for probabilistic outputs."""
    uq_items = [(k, v) for k, v in report.outputs.items() if v.expected_props is not None]
    if not uq_items:
        raise ValueError("No outputs in CalibrationReport contain predictive uncertainty.")

    resolved_theme = _resolve_theme(theme)
    ref_color = resolved_theme.layout.font.color or "#111111"

    n_cols = min(3, len(uq_items))
    n_rows = (len(uq_items) + n_cols - 1) // n_cols
    titles = [
        f"{name} (Miscal. Area={m.miscal_area:.3f}, z-Var={m.z_score_variance:.2f})"
        for name, m in uq_items
    ]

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
        colors = (
            tmpl_cs.sequential
            if (tmpl_cs is not None and getattr(tmpl_cs, "sequential", None))
            else colorscale
        )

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
    "calibration_curves",
    "error_heatmaps",
]
