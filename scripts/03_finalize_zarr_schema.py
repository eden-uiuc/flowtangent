"""03_finalize_zarr_schema.py: Finalize mUIUC-4D Zarr schema, populate J/t, drop NaN J, and lock chunks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr

EXPECTED_COND_VARS = ["flap_angle", "flap_x/c", "Re", "Mach"]
EXPECTED_POLAR_VARS = [
    "alpha",
    "CL",
    "CD",
    "CDp",
    "CM",
    "Top_Xtr",
    "Bot_Xtr",
    "Top_Itr",
    "Bot_Itr",
]


def finalize_muiuc4d_zarr(
    src_zarr: str | Path,
    dst_zarr: str | Path,
    run_chunk: int = 4096,
) -> None:
    """Normalizes `bend_data` (recomputes `J/t`, drops `J`), verifies coordinates, and writes clean Zarr chunks."""
    ds = xr.open_zarr(str(src_zarr), consolidated=True)

    # 1. Recompute thin-skin closed-cell torsional constant J/t = 4 * Area^2 / Slen & drop solid 'J'
    bend_coords = [str(v) for v in ds.coords["bend_var"].values]
    if "J/t" in bend_coords:
        area = ds["bend_data"].sel(bend_var="Area").load().values
        slen = ds["bend_data"].sel(bend_var="Slen").load().values

        # Preserve 0.0 on zero-initialized worker timeouts (Slen == 0) and NaN on aborted geometry/BEND runs
        jt_clean = np.full_like(area, np.nan, dtype=np.float32)
        zero_mask = (slen == 0.0) & (area == 0.0)
        pos_mask = np.isfinite(slen) & np.isfinite(area) & (slen > 0.0)
        jt_clean[zero_mask] = 0.0
        jt_clean[pos_mask] = (4.0 * (area[pos_mask] ** 2)) / slen[pos_mask]

        bend_np = ds["bend_data"].load().values.copy()
        jt_idx = bend_coords.index("J/t")
        bend_np[:, jt_idx] = jt_clean
        ds["bend_data"].values = bend_np

    if "J" in bend_coords:
        ds = ds.drop_sel(bend_var=["J"])

    # 2. Verify schema against Paper B Table 2 & Data Records
    assert list(map(str, ds.coords["cond_var"].values)) == EXPECTED_COND_VARS, (
        f"Unexpected cond_var order: {ds.coords['cond_var'].values}"
    )
    assert list(map(str, ds.coords["polar_var"].values)) == EXPECTED_POLAR_VARS, (
        f"Unexpected polar_var order: {ds.coords['polar_var'].values}"
    )
    assert ds.sizes["bend_var"] == 23, f"Expected 23 bend_var entries after dropping 'J', got {ds.sizes['bend_var']}"

    # 3. Classify runs: timeouts (Re == 0), whole-sweep non-converged (Re > 0 & all polar slots NaN), and converged
    re_vals = ds["conditions"].sel(cond_var="Re").load().values
    alpha_vals = ds["polar_data"].sel(polar_var="alpha").load().values

    non_timeout_mask = re_vals > 0.0
    has_converged_alpha = np.any(np.isfinite(alpha_vals), axis=1)
    converged_runs = non_timeout_mask & has_converged_alpha
    aborted_runs = non_timeout_mask & (~has_converged_alpha)
    timeout_runs = ~non_timeout_mask

    print(
        f"Run audit across {ds.sizes['run']:,} total sweeps:\n"
        f"  - Converged (>=1 valid alpha): {int(np.sum(converged_runs)):,}\n"
        f"  - Whole-sweep non-converged:   {int(np.sum(aborted_runs)):,}\n"
        f"  - Worker timeout (Re == 0):    {int(np.sum(timeout_runs)):,}"
    )

    # Verify 100% finite bend_data across runs that yielded at least one converged polar point
    bend_converged = ds["bend_data"].values[converged_runs]
    if not np.all(np.isfinite(bend_converged)):
        bad_row_mask = ~np.all(np.isfinite(bend_converged), axis=1)
        bad_cols = np.where(~np.all(np.isfinite(bend_converged), axis=0))[0]
        bad_names = [str(ds.coords["bend_var"].values[i]) for i in bad_cols]
        raise ValueError(
            f"Non-finite bend_data on {int(np.sum(bad_row_mask)):,} polar-converged runs in columns: {bad_names}"
        )

    # 4. Strip all Zarr v3-specific codec metadata (`serializer`, `compressors`, `chunks`, etc.)
    ds = ds.drop_encoding()

    # Ensure string variables/coords use standard fixed-width NumPy Unicode (<U) for Zarr v2 compatibility
    for name, var in list(ds.variables.items()):
        if var.dtype.kind == "O" or str(var.dtype) == "string":
            ds[name] = var.astype("U")

    ds_chunked = ds.chunk(
        {
            "run": run_chunk,
            "alpha": int(ds.sizes["alpha"]),
            "cond_var": int(ds.sizes["cond_var"]),
            "bend_var": int(ds.sizes["bend_var"]),
            "polar_var": int(ds.sizes["polar_var"]),
        }
    )

    out_path = Path(dst_zarr)
    print(f"Writing finalized Zarr v2 archive to {out_path} (run_chunk={run_chunk})...")
    ds_chunked.to_zarr(
        str(out_path),
        mode="w",
        consolidated=True,
        zarr_format=2,
    )
    print("Done! Verified 23/23 finite bend_var columns on all polar-converged runs and wrote consolidated Zarr v2.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finalize mUIUC-4D Zarr layout and BEND torsional metadata.")
    parser.add_argument("--src", required=True, help="Path to raw/working Zarr directory")
    parser.add_argument("--dst", required=True, help="Path to clean output muiuc_4d.zarr directory")
    parser.add_argument("--run-chunk", type=int, default=4096, help="Chunk size along the `run` axis (default: 4096)")
    args = parser.parse_args()
    finalize_muiuc4d_zarr(args.src, args.dst, run_chunk=args.run_chunk)
