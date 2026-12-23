"""Figure 6 generator & canonical geometry-disjoint benchmark split builder (Paper B)."""

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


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