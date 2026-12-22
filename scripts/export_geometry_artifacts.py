"""Export and cross-verify pca_basis.safetensors, ood_airfoils.safetensors, and splits_benchmark.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr
from safetensors.numpy import load_file, save_file


def _compute_max_mahalanobis_nn_void(u_k: np.ndarray) -> float:
    """Computes worst-case nearest-neighbor void sigma_max in whitened k-D Mahalanobis space."""
    n_samples = u_k.shape[0]
    z_tilde = np.sqrt(float(n_samples)) * u_k  # (N, k), unit empirical column variance S_m^2 / N
    diff = z_tilde[:, None, :] - z_tilde[None, :, :]
    dist_sq = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(dist_sq, np.inf)
    nn_dist = np.sqrt(np.min(dist_sq, axis=1))
    return float(np.max(nn_dist))


def export_geometry_artifacts(
    y_muiuc: np.ndarray,
    core_foil_names: list[str],
    y_ood: np.ndarray,
    ood_foil_names: list[str],
    zarr_path: str | Path = "mUIUC_4D_final.zarr",
    out_dir: str | Path = ".",
    k_modes: int = 16,
    train_count: int = 1190,
    split_seed: int = 42,
    v_k_override: np.ndarray | None = None,
    s_k_override: np.ndarray | None = None,
    mean_override: np.ndarray | None = None,
) -> None:
    """Writes and audits pca_basis.safetensors, ood_airfoils.safetensors, and splits_benchmark.json."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    y_muiuc64 = np.asarray(y_muiuc, dtype=np.float64)
    y_ood64 = np.asarray(y_ood, dtype=np.float64)
    core_names = [str(n).strip() for n in core_foil_names]
    ood_names = [str(n).strip() for n in ood_foil_names]

    assert y_muiuc64.shape == (1400, 256), f"Expected Y_muiuc (1400, 256), got {y_muiuc64.shape}"
    assert y_ood64.shape == (250, 256), f"Expected Y_ood (250, 256), got {y_ood64.shape}"
    assert len(core_names) == 1400 and len(set(core_names)) == 1400, "Core foil names must be 1,400 unique strings."
    assert len(ood_names) == 250 and len(set(ood_names)) == 250, "OOD foil names must be 250 unique strings."
    assert set(core_names).isdisjoint(set(ood_names)), "Overlap detected between core mUIUC and pruned OOD sets!"

    # 1. Cross-check foil_name identifiers directly against mUIUC_4D_final.zarr
    ds = xr.open_zarr(str(zarr_path), consolidated=True)
    zarr_foils_all = [str(x).strip() for x in ds["foil_name"].load().values]
    zarr_unique_ordered = list(dict.fromkeys(zarr_foils_all))
    assert set(zarr_unique_ordered) == set(core_names), (
        f"Mismatch between Zarr foil_name set ({len(zarr_unique_ordered)}) and core_foil_names!"
    )

    # Reorder Y_muiuc to match the exact unique foil appearance order in Zarr if needed
    if core_names != zarr_unique_ordered:
        print("Re-indexing Y_muiuc rows to match Zarr foil_name appearance order...")
        idx_map = {name: i for i, name in enumerate(core_names)}
        perm = [idx_map[name] for name in zarr_unique_ordered]
        y_muiuc64 = y_muiuc64[perm]
        core_names = zarr_unique_ordered

    # 2. Cosine chordwise abscissae (Eq. 1 in Methods Subsection 1)
    theta = np.linspace(0.0, np.pi, 128, dtype=np.float64)
    x_cos = 0.5 * (1.0 - np.cos(theta))

    # 3. Centered SVD (or verify caller-supplied sign-locked basis)
    mean_contour = (
        np.asarray(mean_override, dtype=np.float64)
        if mean_override is not None
        else np.mean(y_muiuc64, axis=0)
    )
    y_centered = y_muiuc64 - mean_contour[None, :]
    u_full, s_full, vt_full = np.linalg.svd(y_centered, full_matrices=False)

    if v_k_override is not None and s_k_override is not None:
        # Preserve exact mode sign conventions from Fig. 1 if already locked
        v_k = np.asarray(v_k_override, dtype=np.float64)
        s_k = np.asarray(s_k_override, dtype=np.float64)
        assert v_k.shape == (256, k_modes) and s_k.shape == (k_modes,)
        z_muiuc = y_centered @ v_k
        u_k = z_muiuc / s_k[None, :]
    else:
        v_k = vt_full[:k_modes, :].T  # (256, 16)
        s_k = s_full[:k_modes]        # (16,)
        u_k = u_full[:, :k_modes]
        z_muiuc = u_k * s_k[None, :]  # (1400, 16) un-whitened coordinates

    var_ratio_k = float(np.sum(s_k ** 2) / np.sum(s_full ** 2))
    sigma_max = _compute_max_mahalanobis_nn_void(u_k)
    rmse_core = float(np.sqrt(np.mean((y_centered - (z_muiuc @ v_k.T)) ** 2)))

    # Project OOD holdout airfoils onto the mUIUC basis for convenience
    y_ood_centered = y_ood64 - mean_contour[None, :]
    z_ood = y_ood_centered @ v_k
    rmse_ood = float(np.sqrt(np.mean((y_ood_centered - (z_ood @ v_k.T)) ** 2)))

    print(
        f"Spectral Basis Audit (k={k_modes}):\n"
        f"  - Cumulative variance explained: {100.0 * var_ratio_k:.4f}% (target > 99.9%)\n"
        f"  - Max Mahalanobis NN void:       {sigma_max:.3f} sigma\n"
        f"  - Core mUIUC recon. RMSE:        {rmse_core:.6e} c\n"
        f"  - OOD 250 holdout recon. RMSE:   {rmse_ood:.6e} c"
    )

    # 4. Save pca_basis.safetensors (exact keys documented in Data Records)
    pca_file = out_path / "pca_basis.safetensors"
    save_file(
        {
            "x_cos": x_cos.astype(np.float32),
            "Y_muiuc": y_muiuc64.astype(np.float32),
            "mean_contour": mean_contour.astype(np.float32),
            "V_k": v_k.astype(np.float32),
            "S_k": s_k.astype(np.float32),
            "Z_muiuc": z_muiuc.astype(np.float32),
        },
        str(pca_file),
        metadata={
            "format_version": "1.0.0",
            "dataset": "mUIUC-4D",
            "surface_ordering": "[y_upper(128), y_lower(128)]",
            "k_modes": str(k_modes),
            "variance_explained": f"{var_ratio_k:.8f}",
            "max_mahalanobis_void_sigma": f"{sigma_max:.4f}",
            "foil_names_json": json.dumps(core_names),
        },
    )

    # 5. Save ood_airfoils.safetensors
    ood_file = out_path / "ood_airfoils.safetensors"
    save_file(
        {
            "x_cos": x_cos.astype(np.float32),
            "Y_ood": y_ood64.astype(np.float32),
            "Z_ood_projected": z_ood.astype(np.float32),
        },
        str(ood_file),
        metadata={
            "format_version": "1.0.0",
            "dataset": "mUIUC-4D-OOD-250",
            "surface_ordering": "[y_upper(128), y_lower(128)]",
            "foil_names_json": json.dumps(ood_names),
        },
    )

    # 6. Build deterministic 85% / 15% (1,190 / 210) geometry-disjoint benchmark split
    rng = np.random.default_rng(split_seed)
    shuffled_indices = rng.permutation(len(core_names))
    train_idx = np.sort(shuffled_indices[:train_count])
    test_idx = np.sort(shuffled_indices[train_count:])

    train_foils = [core_names[int(i)] for i in train_idx]
    test_foils = [core_names[int(i)] for i in test_idx]

    splits_payload = {
        "dataset": "mUIUC-4D",
        "split_protocol": "geometry_disjoint_85_15",
        "random_seed": split_seed,
        "counts": {
            "core_total": len(core_names),
            "train_geometries": len(train_foils),
            "test_unseen_geometries": len(test_foils),
            "ood_pruned_geometries": len(ood_names),
        },
        "core_foil_names": core_names,
        "train_foils": train_foils,
        "test_foils": test_foils,
        "ood_pruned_foils": ood_names,
    }

    splits_file = out_path / "splits_benchmark.json"
    splits_file.write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")

    # 7. Quick round-trip verification
    loaded_pca = load_file(str(pca_file))
    assert set(loaded_pca.keys()) == {"x_cos", "Y_muiuc", "mean_contour", "V_k", "S_k", "Z_muiuc"}
    print(f"Exported and verified:\n  - {pca_file}\n  - {ood_file}\n  - {splits_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export mUIUC-4D Safetensors and split JSON artifacts.")
    parser.add_argument("--npz", required=True, help="NPZ containing Y_muiuc, core_names, Y_ood, ood_names")
    parser.add_argument("--zarr", default="mUIUC_4D_final.zarr", help="Path to finalized Zarr v2 archive")
    parser.add_argument("--out-dir", default=".", help="Output directory for Safetensors and JSON files")
    args = parser.parse_args()

    raw = np.load(args.npz, allow_pickle=True)
    export_geometry_artifacts(
        y_muiuc=raw["Y_muiuc"],
        core_foil_names=list(raw["core_names"]),
        y_ood=raw["Y_ood"],
        ood_foil_names=list(raw["ood_names"]),
        zarr_path=args.zarr,
        out_dir=args.out_dir,
        v_k_override=raw["V_k"] if "V_k" in raw else None,
        s_k_override=raw["S_k"] if "S_k" in raw else None,
        mean_override=raw["mean_contour"] if "mean_contour" in raw else None,
    )
