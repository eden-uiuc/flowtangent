import string
import sys
from functools import lru_cache
from pathlib import Path

import jax.numpy as jnp
from tqdm import tqdm, trange

from flowtangent.components.airfoils._classes import Airfoil
from flowtangent.utils.io import _ft_root

# ----------------------------------------------------------------------------------------------------------------------
#  Airfoil Directory
# ----------------------------------------------------------------------------------------------------------------------

_AF_DIR = _ft_root() / "data/airfoils/files"
_AF_REGISTRY = {}
STUB_FILE = Path(__file__).resolve().parent / "_data.pyi"


def _sanitize_for_python(stem: str) -> str:
    """Converts a messy filename stem into a valid Python identifier."""
    # Replace both hyphens and periods with underscores
    safe_name = stem.replace("-", "_").replace(".", "_")

    # If it starts with a number, prepend 'af_'
    if safe_name and safe_name[0] in string.digits:
        safe_name = f"af_{safe_name}"

    return safe_name


# 1. Build the registry ONCE at module initialization
if _AF_DIR.exists():
    for file_path in _AF_DIR.glob("*.dat"):
        attr_name = _sanitize_for_python(file_path.stem)
        # Store the exact Path object, completely eliminating the need to reverse the string
        _AF_REGISTRY[attr_name] = file_path

    # Optional: Catch .txt files as well
    for file_path in _AF_DIR.glob("*.txt"):
        attr_name = _sanitize_for_python(file_path.stem)
        if attr_name not in _AF_REGISTRY:
            _AF_REGISTRY[attr_name] = file_path


# 2. Simplified Loading Logic
@lru_cache(maxsize=None)
def load_foil(name: str, n_pts: int = 128):
    """Hidden helper that does the disk I/O, safely cached."""
    if name not in _AF_REGISTRY:
        raise AttributeError(f"Airfoil '{name}' not found in library.")

    return Airfoil.from_file(_AF_REGISTRY[name], n_pts=n_pts)


def __getattr__(name: str):
    """Intercepts module-level attribute access."""
    if name.startswith("_"):
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
    return load_foil(name)


def __dir__():
    """Allows IDEs and the `dir()` command to see the available airfoils."""
    return list(_AF_REGISTRY.keys()) + ["load_foil"]


def generate_stub():
    """Generates the .pyi stub file for IDE autocomplete."""
    lines = [
        "from typing import Any",
        "from ._classes import Airfoil",
        "",
        "def load_foil(name: str, n_pts: int = 128) -> Airfoil: ...",
        "",
    ]

    for attr_name in sorted(_AF_REGISTRY.keys()):
        lines.append(f"{attr_name}: Airfoil")

    STUB_FILE.write_text("\n".join(lines))
    print(f"Generated {STUB_FILE.name} with {len(_AF_REGISTRY)} airfoils.")


def validate_library(plotting: bool = False, k=32):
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
    for name in tqdm(_AF_REGISTRY.keys(), desc="Inspecting Airfoils"):
        if "30p" in name or "ua79sff" in name or "r1145" in name:
            continue

        try:
            af = load_foil(name)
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

    from matplotlib import pyplot as plt

    for name, reason in inspection_queue:
        af = load_foil(name)
        if plotting:
            plt.plot(af.x_upper, af.y_upper, color="#FC6255", label="interpolated")
            plt.plot(af.x_lower, af.y_lower, color="#FC6255", label="interpolated")
            plt.plot(af.raw_coordinates[:, 0], af.raw_coordinates[:, 1], color="#0B078A", label="raw")  # type: ignore
            plt.title(f"{name} Raw vs Interpolated: {reason}")
            plt.axis("equal")
            plt.show()

    # ---------------------------------------------------------
    # PASS 2: Eigenspace Norms (Absolute Threshold >= 0.95)
    # ---------------------------------------------------------
    names = list(valid_airfoils.keys())
    X = jnp.stack(list(valid_airfoils.values()))

    mu = jnp.mean(X, axis=0)
    X_centered = X - mu
    U, S, Vt = jnp.linalg.svd(X_centered, full_matrices=False)

    # Mahalanobis Distance: Latent projection normalized by singular values
    Z = U * S
    distances = jnp.linalg.norm(Z / (S + 1e-8), axis=1)

    # Use absolute raw distance threshold
    threshold = 0.95
    outlier_indices = jnp.where(distances >= threshold)[0]
    safe_indices = jnp.where(distances < threshold)[0]

    # Sort outliers so you see the worst ones first
    sorted_outliers = sorted(outlier_indices, key=lambda idx: distances[idx], reverse=True)

    for idx in sorted_outliers:
        inspection_queue.append((names[idx], f"Mahalanobis Dist: {distances[idx]:.2f} (>= 0.95)"))

    # ---------------------------------------------------------
    # PASS 3: Histogram Plot
    # ---------------------------------------------------------

    import matplotlib.pyplot as plt

    if plotting:
        print(f"\nFound {len(outlier_indices)} statistical outliers (Dist >= 0.95).")
        print("Displaying distance histogram. Close the plot to begin manual inspection...")

        plt.figure(figsize=(10, 6))
        plt.hist(distances[safe_indices], bins=50, alpha=0.7, color="blue", label="Normal Airfoils (< 0.95)")

        if len(outlier_indices) > 0:
            plt.hist(distances[outlier_indices], bins=10, alpha=0.9, color="red", label="Outliers (>= 0.95)")

        plt.axvline(x=threshold, color="black", linestyle="--", linewidth=1.5, label="Threshold (0.95)")
        plt.title("Airfoil Eigenspace Norms (Mahalanobis Distance)")
        plt.xlabel("Distance from Dataset Mean")
        plt.ylabel("Frequency")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()  # Pauses here until user closes histogram

        # ---------------------------------------------------------
        # PASS 4: Interactive Visual Inspection
        # ---------------------------------------------------------
        if not inspection_queue:
            print("\nNo airfoils flagged for inspection. Validation complete.")
            return

        print(f"\nStarting manual review of {len(inspection_queue)} flagged airfoils.")
        print("Close the plot window to advance to the next airfoil.")

        for i, (name, reason) in enumerate(inspection_queue, 1):
            # print(f"Inspecting {i}/{len(inspection_queue)}: {name}...")

            try:
                print(f"{name}\nFlagged for: {reason}")
            except Exception as e:
                print(f"  -> Could not plot {name}: {str(e)}")

        import numpy as np

        def get_curvature(x, y):
            """Calculates geometric curvature using standard NumPy gradients."""
            x, y = np.array(x), np.array(y)

            # Calculate differentials (adding epsilon to prevent div-by-zero at the LE)
            dx = np.gradient(x) + 1e-12
            dy = np.gradient(y)

            # First derivative (y') and second derivative (y'')
            yp = dy / dx
            ypp = np.gradient(yp) / dx

            # True curvature magnitude
            kappa = np.abs(ypp) / (1.0 + yp**2) ** 1.5
            return kappa

        print(f"Launching diagnostic suite for {len(sorted_outliers)} outliers...")

        # Reconstruct using only the top-k "smooth" components
        X_smooth = jnp.dot(X_centered, jnp.dot(Vt[:k].T, Vt[:k])) + mu

        # 3. Interactive Plotting Loop
        for idx in sorted_outliers:
            name = names[idx]
            dist = distances[idx]

            af = getattr(sys.modules[__name__], name)
            x = np.array(af.x_upper)

            y_up_raw = np.array(af.y_upper)
            y_lo_raw = np.array(af.y_lower)

            # Extract the smoothed reconstruction
            y_up_smooth = np.array(X_smooth[idx, :128])
            y_lo_smooth = np.array(X_smooth[idx, 128:])

            # Calculate curvatures
            kappa_up = get_curvature(x, y_up_raw)
            kappa_lo = get_curvature(x, y_lo_raw)

            # Create 3-panel diagnostic plot
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10))
            fig.suptitle(f"Diagnostic: {name} (M-Dist: {dist:.2f})", fontsize=14, fontweight="bold")

            # Panel 1: Raw Geometry (Look for blunt trailing edges)
            ax1.plot(x, y_up_raw, "b-", label="Interp. Upper")
            ax1.plot(x, y_lo_raw, "r-", label="Interp. Lower")
            ax1.scatter(af.raw_coordinates[:, 0], af.raw_coordinates[:, 1], c="c", label="File Coordinates")
            ax1.set_aspect("equal")
            ax1.set_title("1. Raw Interpolated Geometry")
            ax1.grid(True, alpha=0.3)
            ax1.legend()

            # Panel 2: Curvature (Look for spikes away from X=0)
            ax2.plot(x, kappa_up, "b-", label="Upper Curvature")
            ax2.plot(x, kappa_lo, "r-", label="Lower Curvature")
            ax2.set_yscale("log")
            ax2.set_title("2. Surface Curvature (Log Scale)")
            ax2.set_ylabel(r"$\kappa$")
            ax2.grid(True, alpha=0.3)
            ax2.legend()

            # Panel 3: PCA Residual (The exact noise isolating this airfoil)
            ax3.plot(x, y_up_raw - y_up_smooth, "b-", label="Upper Residual")
            ax3.plot(x, y_lo_raw - y_lo_smooth, "r-", label="Lower Residual")
            ax3.set_title(f"3. PCA Reconstruction Residual (Top {k} Components)")
            ax3.set_xlabel("X Coordinate")
            ax3.set_ylabel(r"$\Delta Y$")
            ax3.axhline(0, color="black", linewidth=1)
            ax3.grid(True, alpha=0.3)
            ax3.legend()

            plt.tight_layout()
            plt.show()

    print("\nInspection complete.")
    return valid_airfoils


def evaluate_naca_overlap(valid_uiuc_dict, n_samples=5000, n_pts=128, k=32):
    """
    Generates a massive dense sampling of the NACA parameter space using jax.vmap,
    then tests if the UIUC principal components can accurately reconstruct it.
    """

    import jax

    print(f"Generating {n_samples * 2} NACA airfoils on the GPU...")
    key = jax.random.PRNGKey(42)
    k1, k2, k3, k4, k5, k6, k7 = jax.random.split(key, 7)

    # ---------------------------------------------------------
    # 1. VMAP Setup (Vectorizing the math functions)
    # ---------------------------------------------------------
    # in_axes specifies which arguments are arrays (0) and which are static/fixed (None)
    vmap_naca4 = jax.vmap(Airfoil._naca_4_math, in_axes=(0, 0, 0, None))
    vmap_naca5 = jax.vmap(Airfoil._naca_5_math, in_axes=(0, 0, 0, 0, None))

    # ---------------------------------------------------------
    # 2. Sample the NACA 4-Series Space
    # ---------------------------------------------------------
    m_4 = jax.random.uniform(k1, (n_samples,), minval=0.0, maxval=0.09)
    p_4 = jax.random.uniform(k2, (n_samples,), minval=0.1, maxval=0.9)
    t_4 = jax.random.uniform(k3, (n_samples,), minval=0.05, maxval=0.25)

    # Execute 5,000 airfoils in one GPU call
    _, y_up_4, y_lo_4 = vmap_naca4(m_4, p_4, t_4, n_pts)
    features_4 = jnp.concatenate([y_up_4, y_lo_4], axis=1)

    # ---------------------------------------------------------
    # 3. Sample the NACA 5-Series Space
    # ---------------------------------------------------------
    # design_cl (0.15 to 0.9), p_idx (1 to 5), q_val (0 or 1), thickness (0.05 to 0.25)
    cl_5 = jax.random.uniform(k4, (n_samples,), minval=0.15, maxval=0.9)
    p_idx_5 = jax.random.randint(k5, (n_samples,), minval=1, maxval=6)
    q_val_5 = jax.random.randint(k6, (n_samples,), minval=0, maxval=2)
    t_5 = jax.random.uniform(k7, (n_samples,), minval=0.05, maxval=0.25)

    # Execute 5,000 airfoils in one GPU call
    _, y_up_5, y_lo_5 = vmap_naca5(cl_5, p_idx_5, q_val_5, t_5, n_pts)
    features_5 = jnp.concatenate([y_up_5, y_lo_5], axis=1)

    X_naca = jnp.vstack([features_4, features_5])

    # ---------------------------------------------------------
    # 4. Extract the UIUC Basis
    # ---------------------------------------------------------
    print("Computing UIUC SVD basis...")
    X_uiuc = jnp.stack(list(valid_uiuc_dict.values()))
    mu_uiuc = jnp.mean(X_uiuc, axis=0)
    X_uiuc_centered = X_uiuc - mu_uiuc

    U, S, Vt_uiuc = jnp.linalg.svd(X_uiuc_centered, full_matrices=False)

    # ---------------------------------------------------------
    # 5. The Subspace Overlap Test
    # ---------------------------------------------------------
    print("Testing NACA geometries against UIUC basis...")
    basis = Vt_uiuc[:k]

    # Project NACA airfoils into the UIUC space, then reconstruct them
    X_naca_centered = X_naca - mu_uiuc
    naca_reconstructed = jnp.dot(X_naca_centered, jnp.dot(basis.T, basis)) + mu_uiuc

    # Calculate MSE
    mse = jnp.mean((X_naca - naca_reconstructed) ** 2, axis=1)

    print(f"Mean Reconstruction Error: {jnp.mean(mse):.2e}")
    print(f"Max Reconstruction Error:  {jnp.max(mse):.2e}")

    if jnp.max(mse) < 1e-5:
        print("\nVerdict: UIUC already completely spans the NACA design space.")
        print("No Gram-Schmidt augmentation is required.")
        return X_uiuc
    else:
        print("\nVerdict: NACA manifold contains novel geometry.")
        print("Building joint Gram-Schmidt/SVD basis...")
        X_joint = jnp.vstack([X_uiuc, X_naca])
        return X_joint


def calculate_latent_voids(valid_airfoils_dict, k=32):
    """
    Calculates the maximum empty void (dispersion) in the latent geometry manifold
    using the Mahalanobis Nearest-Neighbor distance.
    """
    # 1. Project into Latent Space
    X = jnp.stack(list(valid_airfoils_dict.values()))
    mu = jnp.mean(X, axis=0)
    X_centered = X - mu

    U, S, Vt = jnp.linalg.svd(X_centered, full_matrices=False)
    Z = U[:, :k] * S[:k]  # Latent scores (1650, k)

    # 2. Normalize by Singular Values to get Mahalanobis Space
    # We add a tiny epsilon to prevent division by zero on low-variance components
    Z_mah = Z / (S[:k] + 1e-8)

    # 3. Compute pairwise distance matrix (O(N^2) is fast for N=1650 in JAX)
    # Using the expanding norm trick: (a-b)^2 = a^2 + b^2 - 2ab
    Z_sq = jnp.sum(Z_mah**2, axis=1)
    dist_sq = Z_sq.reshape(-1, 1) + Z_sq.reshape(1, -1) - 2 * jnp.dot(Z_mah, Z_mah.T)

    # Clip negative zeros from floating point errors, then sqrt
    dist_matrix = jnp.sqrt(jnp.clip(dist_sq, min=0.0))

    # 4. Find Nearest Neighbors (ignoring self-distance of 0 on the diagonal)
    # Fill diagonal with infinity so an airfoil doesn't pick itself
    mask = jnp.eye(dist_matrix.shape[0], dtype=bool)
    dist_matrix_no_self = jnp.where(mask, jnp.inf, dist_matrix)

    # Find the distance to the closest neighbor for every airfoil
    nearest_neighbor_dists = jnp.min(dist_matrix_no_self, axis=1)

    # 5. The Maximum Void is the maximum of these nearest-neighbor distances
    max_void = jnp.max(nearest_neighbor_dists)
    mean_void = jnp.mean(nearest_neighbor_dists)

    print(f"\nMean distance to nearest airfoil: {mean_void:.4f}")
    print(f"Maximum geometric void size:      {max_void:.4f}")

    # Optional: Identify the most isolated airfoil
    isolated_idx = jnp.argmax(nearest_neighbor_dists)
    names = list(valid_airfoils_dict.keys())
    print(f"Most isolated geometry: {names[isolated_idx]}")

    return nearest_neighbor_dists, max_void


def analyze_pruning_tradeoffs(valid_airfoils_dict, max_prunes=500, k=16):
    """
    Iteratively prunes the latent space and plots the statistical tradeoff
    between geometric density and required Sobol condition sampling.
    """
    pruned_dict = dict(valid_airfoils_dict)

    history = {
        "n_airfoils": [],
        "max_void_mah": [],
        "geom_sigma": [],
    }

    print(f"Tracking pruning tradeoffs for {max_prunes} steps...")

    import numpy as np
    from tqdm import trange

    for step in trange(max_prunes + 1, desc="Pruning Airfoils"):
        names = list(pruned_dict.keys())
        X = jnp.stack(list(pruned_dict.values()))
        n_airfoils = len(names)

        # 1. Re-fit PCA and calculate Mahalanobis Nearest-Neighbors
        mu = jnp.mean(X, axis=0)
        X_centered = X - mu
        U, S, Vt = jnp.linalg.svd(X_centered, full_matrices=False)

        Z = U[:, :k] * S[:k]
        Z_mah = Z / (S[:k] + 1e-8)

        Z_sq = jnp.sum(Z_mah**2, axis=1)
        dist_sq = Z_sq.reshape(-1, 1) + Z_sq.reshape(1, -1) - 2 * jnp.dot(Z_mah, Z_mah.T)
        dist_matrix = jnp.sqrt(jnp.clip(dist_sq, min=0.0))

        mask = jnp.eye(dist_matrix.shape[0], dtype=bool)
        dist_matrix_no_self = jnp.where(mask, jnp.inf, dist_matrix)
        nearest_neighbor_dists = jnp.min(dist_matrix_no_self, axis=1)

        max_void = float(jnp.max(nearest_neighbor_dists))
        isolated_idx = int(jnp.argmax(nearest_neighbor_dists))
        worst_airfoil = names[isolated_idx]

        # 2. Record Metrics
        history["n_airfoils"].append(n_airfoils)
        history["max_void_mah"].append(max_void)

        # Convert to Universal Sigma units for ARD Kernel comparison
        history["geom_sigma"].append(max_void * np.sqrt(n_airfoils))

        # 3. Prune the worst offender for the next loop
        if step < max_prunes:
            pruned_dict.pop(worst_airfoil)

    # --- Plotting the Tradeoffs ---
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 12))
    x_axis = history["n_airfoils"]

    # Panel 1: The Raw Geometric Void
    ax1.plot(x_axis, history["max_void_mah"], "b-", linewidth=2)
    # ax1.set_title("Max Geometric Void (Mahalanobis)")
    ax1.set_ylabel("Raw Distance")
    ax1.invert_xaxis()  # Read left-to-right as airfoils are removed
    ax1.grid(True, alpha=0.3)

    # Panel 2: The Isotropic Convergence (Sigma Units)
    ax2.plot(x_axis, history["geom_sigma"], "b-", label=r"Geometry Void ($\sigma$)")
    # ax2.set_title("Space Convergence (ARD Kernel Confidence)")
    ax2.set_ylabel(r"Standard Deviations ($\sigma$)")
    ax2.set_yscale("log")
    ax2.invert_xaxis()
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return pruned_dict, worst_airfoil, history


def regularize_design_space(valid_airfoils_dict, max_prunes=250, k=16, plotting=False):
    """
    Visualizes the 1400/250 split to ensure the retained core dataset
    still covers the primary aerodynamic design space.
    """
    # 1. Run the pruner exactly as before to get the two sets
    # (Assuming you modify prune_latent_space to return both dictionaries)
    kept_dict, next_prune, history = analyze_pruning_tradeoffs(valid_airfoils_dict, max_prunes=max_prunes, k=k)
    pruned_dict = {k: v for k, v in valid_airfoils_dict.items() if k not in kept_dict}

    # 2. Project BOTH sets into the PCA space defined ONLY by the Kept airfoils
    X_keep = jnp.stack(list(kept_dict.values()))
    X_prune = jnp.stack(list(pruned_dict.values()))

    mu_keep = jnp.mean(X_keep, axis=0)
    X_centered = X_keep - mu_keep
    U, S, Vt = jnp.linalg.svd(X_centered, full_matrices=False)

    basis = Vt[:k]

    # Get coordinates in the new 16D space
    Z_keep = jnp.dot(X_centered, basis.T)
    Z_prune = jnp.dot(X_prune - mu_keep, basis.T)

    X_prune_reconstructed = jnp.dot(Z_prune, basis) + mu_keep
    mse_prune = jnp.mean((X_prune - X_prune_reconstructed) ** 2, axis=1)

    import numpy as np

    mse_prune_np = np.array(mse_prune)

    mean_mse = np.mean(mse_prune_np)
    median_mse = np.median(mse_prune_np)
    p95_mse = np.percentile(mse_prune_np, 95)
    max_mse = np.max(mse_prune_np)

    # 3. Plot the top 2 Principal Components to check for Family Extinction
    import matplotlib.pyplot as plt

    if plotting:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Panel 1: Latent Space Scatter
        ax1.scatter(Z_keep[:, 0], Z_keep[:, 1], c="blue", alpha=0.5, label=f"Kept Core ({len(kept_dict)})", s=15)
        ax1.scatter(
            Z_prune[:, 0], Z_prune[:, 1], c="red", alpha=0.8, marker="x", label=f"Pruned OOD ({len(pruned_dict)})", s=30
        )
        ax1.set_title("Latent Space Distribution (PC1 vs PC2)")
        ax1.set_xlabel("Principal Component 1")
        ax1.set_ylabel("Principal Component 2")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Panel 2: Reconstruction Error Histogram
        ax2.hist(mse_prune_np, bins=40, color="red", alpha=0.7, edgecolor="black")
        ax2.axvline(median_mse, color="blue", linestyle="dashed", linewidth=2, label=f"Median: {median_mse:.2e}")
        ax2.axvline(p95_mse, color="black", linestyle="dashed", linewidth=2, label=f"95th Pctl: {p95_mse:.2e}")
        ax2.set_title("OOD Reconstruction Error (MSE) via 16D Core Basis")
        ax2.set_xlabel("Mean Squared Error")
        ax2.set_ylabel("Frequency")
        # Log scale is often necessary for MSE histograms to see the extreme outliers
        ax2.set_yscale("log")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    # 5. Summary Statistics Output
    print("\n--- OOD Reconstruction Error Statistics ---")
    print(f"Median MSE: {median_mse:.2e} (Typical OOD Error)")
    print(f"Mean MSE:   {mean_mse:.2e}")
    print(f"95th Pctl:  {p95_mse:.2e} (Extreme Geometry Error)")
    print(f"Max MSE:    {max_mse:.2e}")

    # 4. Print a random sample of what got thrown away
    import numpy as np

    print("\nSample of Pruned Geometries (Check for extinct families):")
    pruned_names = list(pruned_dict.keys())
    pruned_names.sort()
    for name in pruned_names:
        print(f" - {name}")

    return kept_dict, pruned_dict


if __name__ == "__main__":
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots

    generate_stub()
    latent_dim = 16
    valid_airfoils = validate_library(k=latent_dim)

    bw_pub = go.layout.Template(
        layout=go.Layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color="black", family="Serif", size=14),
            colorway=["black", "#444444", "#888888", "#bbbbbb"],
            colorscale=dict(sequential=px.colors.sequential.Greys),
            xaxis=dict(
                gridcolor="#eeeeee",
                zerolinecolor="black",
                linecolor="black",
                mirror=True,
                ticks="outside",
                showline=True,
            ),
            yaxis=dict(
                gridcolor="#eeeeee",
                zerolinecolor="black",
                linecolor="black",
                mirror=True,
                ticks="outside",
                showline=True,
            ),
        )
    )
    pio.templates.default = bw_pub

    def calculate_and_plot_latent_voids(valid_airfoils_dict, k=32):
        """
        Calculates the maximum empty void and generates publication plots for
        PCA variance and 2D latent space isolation.
        """
        # 1. Project into Latent Space
        X = jnp.stack(list(valid_airfoils_dict.values()))
        mu = jnp.mean(X, axis=0)
        X_centered = X - mu

        # Full SVD to get all singular values for accurate total variance
        U, S, Vt = jnp.linalg.svd(X_centered, full_matrices=False)
        Z = U[:, :k] * S[:k]

        # 2. Normalize to Mahalanobis Space
        Z_mah = Z / (S[:k] + 1e-8)

        # 3. Compute pairwise distance matrix
        Z_sq = jnp.sum(Z_mah**2, axis=1)
        dist_sq = Z_sq.reshape(-1, 1) + Z_sq.reshape(1, -1) - 2 * jnp.dot(Z_mah, Z_mah.T)
        dist_matrix = jnp.sqrt(jnp.clip(dist_sq, min=0.0))

        # 4. Find Nearest Neighbors
        mask = jnp.eye(dist_matrix.shape[0], dtype=bool)
        dist_matrix_no_self = jnp.where(mask, jnp.inf, dist_matrix)
        nearest_neighbor_dists = jnp.min(dist_matrix_no_self, axis=1)

        # 5. Extract Void Info
        max_void = float(jnp.max(nearest_neighbor_dists))
        mean_void = float(jnp.mean(nearest_neighbor_dists))
        isolated_idx = int(jnp.argmax(nearest_neighbor_dists))
        names = list(valid_airfoils_dict.keys())

        print(f"Mean distance to nearest airfoil: {mean_void:.4f}")
        print(f"Maximum geometric void size:      {max_void:.4f}")
        print(f"Most isolated geometry:           {names[isolated_idx]}")

        # ==========================================
        # Plot 1: Scree Plot / Cumulative Variance
        # ==========================================
        # Eigenvalues are the squared singular values
        eigenvalues = np.array(S**2)
        total_variance = np.sum(eigenvalues)
        var_explained = (eigenvalues / total_variance) * 100
        cum_var = np.cumsum(var_explained)

        # We plot up to k=32
        x_components = np.arange(1, k + 1)

        fig1 = make_subplots(specs=[[{"secondary_y": True}]])

        # Bar chart for individual variance
        fig1.add_trace(
            go.Bar(x=x_components, y=var_explained[:k], name="Variance per Dimension", marker_color="#cccccc"),
            secondary_y=False,
        )

        # Line chart for cumulative variance
        fig1.add_trace(
            go.Scatter(
                x=x_components,
                y=cum_var[:k],
                mode="lines+markers",
                name="Cumulative Variance",
                line=dict(color="black", width=2),
                marker=dict(size=6, color="black"),
            ),
            secondary_y=True,
        )

        # Callout at dimension 16
        cum_var_16 = cum_var[15]  # 0-indexed
        fig1.add_vline(x=16, line_width=1.5, line_dash="dash", line_color="#444444")

        fig1.add_annotation(
            x=16,
            y=cum_var_16,
            xref="x",
            yref="y2",
            text=f"<b>Dim 16:</b> {cum_var_16:.1f}% Variance Captured",
            showarrow=True,
            arrowhead=2,
            ax=-20,
            ay=30,
            bgcolor="rgba(255, 255, 255, 0.9)",
            bordercolor="black",
            borderwidth=1,
        )

        fig1.update_layout(
            # title=dict(text="Latent Space Principal Component Variance", x=0.5, xanchor='center'),
            xaxis=dict(title="Principal Component Index", tickmode="linear", tick0=1, dtick=2),
            legend=dict(x=0.5, y=-0.2, xanchor="center", yanchor="top", orientation="h"),
            margin=dict(l=60, r=60, t=50, b=60),
            width=600,
            height=600,
        )
        fig1.update_yaxes(title_text="Explained Variance (%)", secondary_y=False)
        fig1.update_yaxes(title_text="Cumulative Variance (%)", secondary_y=True, range=[0, 105])

        # ==========================================
        # Plot 2: 2D Scatter with Latent Void
        # ==========================================
        # Convert JAX arrays to numpy for plotting math
        Z_mah_np = np.array(Z_mah)
        z_iso = Z_mah_np[isolated_idx]

        # Find the specific nearest neighbor in the 32D space
        nn_idx = int(jnp.argmin(dist_matrix_no_self[isolated_idx]))
        z_nn = Z_mah_np[nn_idx]

        # Vector 1 (u1): The exact isolation vector
        v1 = z_iso - z_nn
        u1 = v1 / np.linalg.norm(v1)

        # Vector 2 (u2): Gram-Schmidt orthogonalization against the 1st Principal Component
        e1 = np.zeros_like(u1)
        e1[0] = 1.0
        u2 = e1 - np.dot(e1, u1) * u1

        # Fallback if u1 was almost perfectly aligned with e1
        if np.linalg.norm(u2) < 1e-5:
            e1[0], e1[1] = 0.0, 1.0
            u2 = e1 - np.dot(e1, u1) * u1

        u2 = u2 / np.linalg.norm(u2)

        # Project the 32D dataset onto this custom 2D plane
        proj_x = np.dot(Z_mah_np, u1)
        proj_y = np.dot(Z_mah_np, u2)

        iso_x, iso_y = proj_x[isolated_idx], proj_y[isolated_idx]
        nn_x, nn_y = proj_x[nn_idx], proj_y[nn_idx]

        fig2 = go.Figure()

        # Plot the projected dataset
        fig2.add_trace(
            go.Scatter(
                x=proj_x, y=proj_y, mode="markers", marker=dict(size=5, color="rgba(0,0,0,0.2)"), name="Valid Airfoils"
            )
        )

        # Highlight the nearest neighbor on the boundary
        fig2.add_trace(
            go.Scatter(
                x=[nn_x],
                y=[nn_y],
                mode="markers",
                marker=dict(size=7, color="#888888", symbol="circle"),
                name="Nearest Neighbor",
            )
        )

        # Highlight the isolated airfoil
        fig2.add_trace(
            go.Scatter(
                x=[iso_x],
                y=[iso_y],
                mode="markers",
                marker=dict(size=8, color="black", symbol="x"),
                name="Griffiths 30% Suction",
            )
        )

        # Draw the void radius circle (now accurate in this 2D slice)
        fig2.add_shape(
            type="circle",
            xref="x",
            yref="y",
            x0=iso_x - max_void,
            y0=iso_y - max_void,
            x1=iso_x + max_void,
            y1=iso_y + max_void,
            line_color="black",
            line_dash="dash",
            line_width=1.5,
            fillcolor="rgba(0,0,0,0.05)",
        )

        # Annotation pointing to the void radius
        fig2.add_annotation(
            x=iso_x + (max_void * 0.7),
            y=iso_y + (max_void * 0.7),
            text=f"Max Void<br>(r={max_void:.2f})",
            showarrow=True,
            arrowhead=2,
            ax=40,
            ay=-40,
        )

        # NEW: Callout pointing directly to the isolated Griffiths airfoil
        fig2.add_annotation(
            x=iso_x,
            y=iso_y,
            text="<b>Griffith 30% Suction</b>",
            showarrow=True,
            arrowhead=2,
            ax=-70,
            ay=-30,
            bgcolor="rgba(255, 255, 255, 0.9)",
            bordercolor="black",
            borderwidth=1,
        )

        fig2.update_layout(
            showlegend=False,
            # title=dict(text="Latent Void Projection (Cross-Section along Isolation Vector)", x=0.5, xanchor='center'),
            xaxis_title="Isolation Vector ($u_1$)",
            yaxis_title="Orthogonal Vector ($u_2$)",
            yaxis=dict(scaleanchor="x", scaleratio=1),  # Locks 1:1 aspect ratio
            margin=dict(l=60, r=20, t=50, b=60),
            width=600,
            height=600,
        )

        # Preview
        fig1.show()
        fig2.show()

        fig1.write_image(Path(__file__).resolve().parent / "pca_variance.pdf")
        fig2.write_image(Path(__file__).resolve().parent / "latent_void_scatter.pdf")

        return nearest_neighbor_dists, max_void

    # kept_dict, pruned_dict = regularize_design_space(valid_airfoils)
    # X_airfoils = evaluate_naca_overlap(kept_dict, k=latent_dim)

    # nearest_neighbor_dists, max_void = calculate_and_plot_latent_voids(valid_airfoils, 16)

    # ==========================================
    # 1. Compute Function (Run once, takes ~10 mins)
    # ==========================================
    def run_pruning_tradeoffs(valid_airfoils_dict, max_prunes=500, k=16):
        """
        Iteratively prunes the latent space and records the statistical tradeoff
        between geometric density and required Sobol condition sampling.
        """
        pruned_dict = dict(valid_airfoils_dict)

        history = {
            "n_airfoils": [],
            "max_void_mah": [],
            "geom_sigma": [],
        }

        print(f"Tracking pruning tradeoffs for {max_prunes} steps...")

        for step in trange(max_prunes + 1, desc="Pruning Airfoils"):
            names = list(pruned_dict.keys())
            X = jnp.stack(list(pruned_dict.values()))
            n_airfoils = len(names)

            # Re-fit PCA and calculate Mahalanobis Nearest-Neighbors
            mu = jnp.mean(X, axis=0)
            X_centered = X - mu
            U, S, Vt = jnp.linalg.svd(X_centered, full_matrices=False)

            Z = U[:, :k] * S[:k]
            Z_mah = Z / (S[:k] + 1e-8)

            Z_sq = jnp.sum(Z_mah**2, axis=1)
            dist_sq = Z_sq.reshape(-1, 1) + Z_sq.reshape(1, -1) - 2 * jnp.dot(Z_mah, Z_mah.T)
            dist_matrix = jnp.sqrt(jnp.clip(dist_sq, min=0.0))

            mask = jnp.eye(dist_matrix.shape[0], dtype=bool)
            dist_matrix_no_self = jnp.where(mask, jnp.inf, dist_matrix)
            nearest_neighbor_dists = jnp.min(dist_matrix_no_self, axis=1)

            max_void = float(jnp.max(nearest_neighbor_dists))
            isolated_idx = int(jnp.argmax(nearest_neighbor_dists))
            worst_airfoil = names[isolated_idx]

            # Record Metrics (convert to standard Python floats for JSON serialization)
            history["n_airfoils"].append(int(n_airfoils))
            history["max_void_mah"].append(float(max_void))
            history["geom_sigma"].append(float(max_void * np.sqrt(n_airfoils)))

            # Prune the worst offender for the next loop
            if step < max_prunes:
                pruned_dict.pop(worst_airfoil)

        return pruned_dict, worst_airfoil, history

    # ==========================================
    # 2. Plotting Function (Run instantly for tweaking)
    # ==========================================
    def plot_pruning_tradeoffs(history):
        """
        Renders the Plotly charts from a computed history dictionary.
        """
        bw_pub = go.layout.Template(
            layout=go.Layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(color="black", family="Serif", size=14),
                colorway=["black", "#444444", "#888888", "#bbbbbb"],
                colorscale=dict(sequential=px.colors.sequential.Greys),
                xaxis=dict(
                    gridcolor="#eeeeee",
                    zerolinecolor="black",
                    linecolor="black",
                    mirror=True,
                    ticks="outside",
                    showline=True,
                ),
                yaxis=dict(
                    gridcolor="#eeeeee",
                    zerolinecolor="black",
                    linecolor="black",
                    mirror=True,
                    ticks="outside",
                    showline=True,
                ),
            )
        )
        pio.templates.default = bw_pub

        fig = make_subplots(
            rows=2,
            cols=1,
            subplot_titles=("Max Geometric Void (Mahalanobis)", "Space Convergence (ARD Kernel Confidence)"),
            vertical_spacing=0.15,
        )

        fig = go.Figure()

        x_axis = history["n_airfoils"]

        # Extract data points for annotations (safeguard against short runs)
        idx_0 = 0
        idx_250 = min(250, len(x_axis) - 1)

        n_0, void_0, sig_0 = x_axis[idx_0], history["max_void_mah"][idx_0], history["geom_sigma"][idx_0]
        n_250, void_250, sig_250 = x_axis[idx_250], history["max_void_mah"][idx_250], history["geom_sigma"][idx_250]

        # Panel 1: The Raw Geometric Void
        fig.add_trace(
            go.Scatter(
                x=x_axis,
                y=history["max_void_mah"],
                mode="lines",
                name="Raw Distance",
                line=dict(color="black", width=2),
            ),
            # row=1, col=1
        )

        fig.add_annotation(
            x=n_0,
            y=void_0,
            text=f"<b>Initial Dataset</b><br>Max Void: {void_0:.2f} ({sig_0:.1f}σ)",
            showarrow=True,
            arrowhead=2,
            ax=70,
            ay=-30,  # row=1, col=1
        )
        fig.add_annotation(
            x=n_250,
            y=void_250,
            text=f"<b>Breakpoint (1400 Airfoils)</b><br>Max Void: {void_250:.2f} ({sig_250:.1f}σ)",
            showarrow=True,
            arrowhead=2,
            ax=-90,
            ay=-160,  # row=1, col=1
        )

        # Axis formatting
        fig.update_xaxes(title_text="Number of Airfoils Remaining", range=[1655, 1340])
        fig.update_yaxes(title_text="Raw Distance")

        fig.update_layout(
            height=450,
            width=700,
            showlegend=False,
            margin=dict(l=60, r=40, t=20, b=80),
        )

        fig.show()
        return fig

    def evaluate_reduced_space_fast(kept_dict, pruned_dict, k=16):
        """
        Modified to accept the pre-split dictionaries directly,
        saving the 10-minute trade study re-compute.
        Generates independent figures for easy LaTeX subfigure export.
        """
        # 1. Project BOTH sets into the PCA space defined ONLY by the Kept airfoils
        X_keep = jnp.stack(list(kept_dict.values()))
        X_prune = jnp.stack(list(pruned_dict.values()))

        mu_keep = jnp.mean(X_keep, axis=0)
        X_centered = X_keep - mu_keep
        U, S, Vt = jnp.linalg.svd(X_centered, full_matrices=False)

        basis = Vt[:k]

        # Get coordinates in the new 16D space
        Z_keep = jnp.dot(X_centered, basis.T)
        Z_prune = jnp.dot(X_prune - mu_keep, basis.T)

        X_prune_reconstructed = jnp.dot(Z_prune, basis) + mu_keep
        mse_prune = jnp.mean((X_prune - X_prune_reconstructed) ** 2, axis=1)

        mse_prune_np = np.array(mse_prune)

        bw_pub = go.layout.Template(
            layout=go.Layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(color="black", family="Serif", size=13),
                colorway=["black", "#444444", "#888888", "#bbbbbb"],
                colorscale=dict(sequential=px.colors.sequential.Greys),
                xaxis=dict(
                    gridcolor="#eeeeee",
                    zerolinecolor="black",
                    linecolor="black",
                    mirror=True,
                    ticks="outside",
                    showline=True,
                ),
                yaxis=dict(
                    gridcolor="#eeeeee",
                    zerolinecolor="black",
                    linecolor="black",
                    mirror=True,
                    ticks="outside",
                    showline=True,
                ),
            )
        )

        pio.templates.default = bw_pub

        median_mse = np.median(mse_prune_np)
        p95_mse = np.percentile(mse_prune_np, 95)

        # ==========================================
        # Figure A: Latent Space Scatter
        # ==========================================
        fig1 = go.Figure()

        fig1.add_trace(
            go.Scatter(
                x=np.array(Z_keep[:, 0]),
                y=np.array(Z_keep[:, 1]),
                mode="markers",
                marker=dict(size=4, color="rgba(0, 0, 0, 0.4)"),
                name=f"Kept Core ({len(kept_dict)})",
            )
        )
        fig1.add_trace(
            go.Scatter(
                x=np.array(Z_prune[:, 0]),
                y=np.array(Z_prune[:, 1]),
                mode="markers",
                marker=dict(size=6, color="#888888", symbol="x"),
                name=f"Pruned OOD ({len(pruned_dict)})",
            )
        )

        fig1.update_layout(
            # title=dict(text="Latent Space Distribution (PC1 vs PC2)", x=0.5, xanchor='center'),
            xaxis_title="Principal Component 1",
            yaxis_title="Principal Component 2",
            height=500,
            width=500,
            margin=dict(l=60, r=20, t=60, b=60),
            legend=dict(x=0.02, y=0.98, bgcolor="rgba(255, 255, 255, 0.8)", bordercolor="black", borderwidth=1),
        )

        # ==========================================
        # Figure B: Reconstruction Error Histogram
        # ==========================================
        fig2 = go.Figure()

        fig2.add_trace(
            go.Histogram(
                x=mse_prune_np,
                nbinsx=40,
                marker=dict(color="#cccccc", line=dict(color="black", width=1)),
                name="Pruned Airfoils",
            )
        )

        # Add Vertical Lines for Median and 95th Percentile
        fig2.add_vline(
            x=median_mse,
            line_dash="dash",
            line_color="black",
            line_width=2,
            annotation_text=f"Median:<br>{median_mse:.2e}",
            annotation_position="top right",
        )
        fig2.add_vline(
            x=p95_mse,
            line_dash="dot",
            line_color="#444444",
            line_width=2,
            annotation_text=f"95th Pctl:<br>{p95_mse:.2e}",
            annotation_position="top right",
        )

        fig2.update_layout(
            # title=dict(text="Out-of-Distribution Reconstruction Error", x=0.5, xanchor='center'),
            xaxis_title="Mean Squared Error (MSE)",
            yaxis_title="Frequency",
            height=500,
            width=500,
            margin=dict(l=60, r=20, t=60, b=60),
            showlegend=False,
        )

        # Enforce scientific notation on the MSE axis
        fig2.update_xaxes(exponentformat="e")

        # Show both individually
        fig1.show()
        fig2.show()

        fig1.write_image("latent_distribution_pc1_pc2.pdf")
        fig2.write_image("ood_reconstruction_error.pdf")

        return median_mse, p95_mse

    def finalize_and_visualize_pca(valid_airfoils_dict, kept_dict, k=16, original_void=0.32):
        """
        Computes the final PCA space on the pruned core dataset.
        Visualizes its newly reduced maximum void along its own isolation vector,
        and plots the pure top 16 generative eigenfoils.
        """
        # ==========================================
        # 1. Compute Final PCA & Find New Max Void
        # ==========================================
        X_kept = jnp.stack(list(kept_dict.values()))
        mu_kept = jnp.mean(X_kept, axis=0)
        U_kept, S_kept, Vt_kept = jnp.linalg.svd(X_kept - mu_kept, full_matrices=False)

        Z_kept = U_kept[:, :k] * S_kept[:k]
        Z_mah_kept = Z_kept / (S_kept[:k] + 1e-8)

        # Recalculate Mahalanobis distances for the pruned dataset
        Z_sq_kept = jnp.sum(Z_mah_kept**2, axis=1)
        dist_sq_kept = Z_sq_kept.reshape(-1, 1) + Z_sq_kept.reshape(1, -1) - 2 * jnp.dot(Z_mah_kept, Z_mah_kept.T)
        dist_matrix_kept = jnp.sqrt(jnp.clip(dist_sq_kept, min=0.0))

        mask_kept = jnp.eye(dist_matrix_kept.shape[0], dtype=bool)
        dist_matrix_no_self_kept = jnp.where(mask_kept, jnp.inf, dist_matrix_kept)
        nn_dists_kept = jnp.min(dist_matrix_no_self_kept, axis=1)

        max_void_kept = float(jnp.max(nn_dists_kept))
        isolated_idx = int(jnp.argmax(nn_dists_kept))
        nn_idx = int(jnp.argmin(dist_matrix_no_self_kept[isolated_idx]))

        # Define the 2D projection plane (u1, u2) based on the NEW isolation vector
        z_iso = Z_mah_kept[isolated_idx]
        z_nn = Z_mah_kept[nn_idx]
        v1 = z_iso - z_nn
        u1 = v1 / np.linalg.norm(v1)

        # Gram-Schmidt orthogonalization for the y-axis
        e1 = np.zeros_like(u1)
        e1[0] = 1.0
        u2 = e1 - np.dot(e1, u1) * u1
        if np.linalg.norm(u2) < 1e-5:
            e1[0], e1[1] = 0.0, 1.0
            u2 = e1 - np.dot(e1, u1) * u1
        u2 = u2 / np.linalg.norm(u2)

        # Project the pruned dataset onto this new plane
        proj_x = np.dot(Z_mah_kept, u1)
        proj_y = np.dot(Z_mah_kept, u2)

        iso_x, iso_y = proj_x[isolated_idx], proj_y[isolated_idx]
        nn_x, nn_y = proj_x[nn_idx], proj_y[nn_idx]
        kept_names = list(kept_dict.keys())

        # Save the full specification
        pca_spec = {
            "mu": np.array(mu_kept),
            "basis": np.array(Vt_kept[:k]),
            "singular_values": np.array(S_kept[:k]),
            "latent_scores": np.array(Z_kept),
            "kept_names": kept_names,
        }

        # ==========================================
        # 2. Setup Plotly Template
        # ==========================================
        bw_pub = go.layout.Template(
            layout=go.Layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(color="black", family="Serif", size=14),
                colorway=["black", "#444444", "#888888", "#bbbbbb"],
                colorscale=dict(sequential=px.colors.sequential.Greys),
                xaxis=dict(
                    gridcolor="#eeeeee",
                    zerolinecolor="black",
                    linecolor="black",
                    mirror=True,
                    ticks="outside",
                    showline=True,
                ),
                yaxis=dict(
                    gridcolor="#eeeeee",
                    zerolinecolor="black",
                    linecolor="black",
                    mirror=True,
                    ticks="outside",
                    showline=True,
                ),
            )
        )
        pio.templates.default = bw_pub

        # ==========================================
        # 3. Plot 1: The Reduced Latent Void
        # ==========================================
        fig1 = go.Figure()

        # All pruned airfoils
        fig1.add_trace(
            go.Scatter(
                x=proj_x,
                y=proj_y,
                mode="markers",
                marker=dict(size=5, color="rgba(0,0,0,0.2)"),
                name="Pruned Core Airfoils",
            )
        )

        # Highlight Nearest Neighbor
        fig1.add_trace(
            go.Scatter(
                x=[nn_x],
                y=[nn_y],
                mode="markers",
                marker=dict(size=7, color="#888888", symbol="circle"),
                name="Nearest Neighbor",
            )
        )

        # Highlight the New Isolated Airfoil
        fig1.add_trace(
            go.Scatter(
                x=[iso_x],
                y=[iso_y],
                mode="markers",
                marker=dict(size=8, color="black", symbol="x"),
                name=f"Target ({kept_names[isolated_idx]})",
            )
        )

        # Draw the newly reduced void radius circle
        fig1.add_shape(
            type="circle",
            xref="x",
            yref="y",
            x0=iso_x - max_void_kept,
            y0=iso_y - max_void_kept,
            x1=iso_x + max_void_kept,
            y1=iso_y + max_void_kept,
            line_color="black",
            line_dash="dash",
            line_width=1.5,
            fillcolor="rgba(0,0,0,0.05)",
        )

        # Text callout contrasting the before/after
        fig1.add_annotation(
            x=iso_x + (max_void_kept * 0.7),
            y=iso_y + (max_void_kept * 0.7),
            text=f"<b>Refined Void</b><br>r = {max_void_kept:.2f}<br><i>(Reduced from {original_void:.2f})</i>",
            showarrow=True,
            arrowhead=2,
            ax=60,
            ay=-50,
            bgcolor="rgba(255, 255, 255, 0.9)",
            bordercolor="black",
            borderwidth=1,
        )

        fig1.update_layout(
            # title=dict(text="Validation of Latent Space Density (Post-Pruning Cross-Section)", x=0.5, xanchor='center'),
            xaxis_title="Isolation Vector ($u_1$)",
            yaxis_title="Orthogonal Vector ($u_2$)",
            yaxis=dict(scaleanchor="x", scaleratio=1),  # Lock 1:1 ratio so the circle renders perfectly
            margin=dict(l=60, r=40, t=60, b=60),
            width=600,
            height=600,
            legend=dict(yanchor="top", y=0.98, xanchor="left", x=0.02, bgcolor="rgba(255,255,255,0.8)"),
        )
        fig1.show()
        fig1.write_image("refined_pca_rotation.pdf")

        # ==========================================
        # 4. Plot 2: The 16 Pure Eigenfoils
        # ==========================================
        half_idx = X_kept.shape[1] // 2
        x_coords = np.linspace(0, 1, half_idx)
        x_wrap = np.concatenate([x_coords, x_coords[::-1]])

        fig2 = make_subplots(
            rows=4,
            cols=4,
            subplot_titles=[f"PC {i + 1}" for i in range(16)],
            horizontal_spacing=0.03,
            vertical_spacing=0.06,
        )

        for i in range(16):
            row = (i // 4) + 1
            col = (i % 4) + 1

            # Extract the pure eigenvector and wrap it for polygon plotting
            mode = np.array(Vt_kept[i])
            y_wrap = np.concatenate([mode[:half_idx], mode[half_idx:][::-1]])

            # Plot the pure mode
            fig2.add_trace(
                go.Scatter(
                    x=x_wrap,
                    y=y_wrap,
                    mode="lines",
                    line=dict(color="black", width=1.5),
                    fill="toself",
                    fillcolor="rgba(0,0,0,0.05)",
                ),
                row=row,
                col=col,
            )

            # Add a zero-line for reference
            fig2.add_hline(y=0, line_width=1, line_dash="dash", line_color="#cccccc", row=row, col=col)

            # Clean up axes for the grid
            fig2.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, row=row, col=col)
            fig2.update_yaxes(
                showticklabels=False,
                showgrid=False,
                zeroline=False,
                scaleanchor=f"x{i + 1}",
                scaleratio=1,
                range=[-0.15, 0.15],
                row=row,
                col=col,
            )

        fig2.update_layout(
            # title=dict(text="The Pure 16 Generative Eigenfoils (Principal Modes of Variation)", x=0.5, xanchor='center'),
            height=800,
            width=900,
            margin=dict(l=40, r=40, t=80, b=40),
            showlegend=False,
        )
        fig2.show()
        fig2.write_image("eigenfoils.pdf")

        return pca_spec

    def evaluate_reduced_space(valid_airfoils_dict, max_prunes=250, k=16):
        """
        Visualizes the split to ensure the retained core dataset
        still covers the primary aerodynamic design space, projecting the pruned
        airfoils into the PCA space defined exclusively by the kept core.
        """
        # 1. Run the compute function to get the explicit kept/pruned split
        print(f"Executing trade study to isolate {max_prunes} pruned airfoils...")
        kept_dict, _, _ = run_pruning_tradeoffs(valid_airfoils_dict, max_prunes=max_prunes, k=k)
        pruned_dict = {k: v for k, v in valid_airfoils_dict.items() if k not in kept_dict}

        # 2. Project BOTH sets into the PCA space defined ONLY by the Kept airfoils
        X_keep = jnp.stack(list(kept_dict.values()))
        X_prune = jnp.stack(list(pruned_dict.values()))

        mu_keep = jnp.mean(X_keep, axis=0)
        X_centered = X_keep - mu_keep
        U, S, Vt = jnp.linalg.svd(X_centered, full_matrices=False)

        basis = Vt[:k]

        # Get coordinates in the new 16D space
        Z_keep = jnp.dot(X_centered, basis.T)
        Z_prune = jnp.dot(X_prune - mu_keep, basis.T)

        X_prune_reconstructed = jnp.dot(Z_prune, basis) + mu_keep
        mse_prune = jnp.mean((X_prune - X_prune_reconstructed) ** 2, axis=1)

        mse_prune_np = np.array(mse_prune)
        mean_mse = np.mean(mse_prune_np)
        median_mse = np.median(mse_prune_np)
        p95_mse = np.percentile(mse_prune_np, 95)
        max_mse = np.max(mse_prune_np)

        # ==========================================
        # 3. Construct Plotly Subplots
        # ==========================================
        bw_pub = go.layout.Template(
            layout=go.Layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                font=dict(color="black", family="Serif", size=13),
                colorway=["black", "#444444", "#888888", "#bbbbbb"],
                colorscale=dict(sequential=px.colors.sequential.Greys),
                xaxis=dict(
                    gridcolor="#eeeeee",
                    zerolinecolor="black",
                    linecolor="black",
                    mirror=True,
                    ticks="outside",
                    showline=True,
                ),
                yaxis=dict(
                    gridcolor="#eeeeee",
                    zerolinecolor="black",
                    linecolor="black",
                    mirror=True,
                    ticks="outside",
                    showline=True,
                ),
            )
        )
        pio.templates.default = bw_pub

        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Latent Space Distribution (PC1 vs PC2)", "Out-of-Distribution Reconstruction Error"),
            horizontal_spacing=0.1,
        )

        # Panel 1: Latent Space Scatter
        fig.add_trace(
            go.Scatter(
                x=np.array(Z_keep[:, 0]),
                y=np.array(Z_keep[:, 1]),
                mode="markers",
                marker=dict(size=4, color="rgba(0, 0, 0, 0.4)"),
                name=f"Kept Core ({len(kept_dict)})",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=np.array(Z_prune[:, 0]),
                y=np.array(Z_prune[:, 1]),
                mode="markers",
                marker=dict(size=6, color="#888888", symbol="x"),
                name=f"Pruned OOD ({len(pruned_dict)})",
            ),
            row=1,
            col=1,
        )

        # Panel 2: Reconstruction Error Histogram
        fig.add_trace(
            go.Histogram(
                x=mse_prune_np,
                nbinsx=40,
                marker=dict(color="#cccccc", line=dict(color="black", width=1)),
                name="Pruned Airfoils",
            ),
            row=1,
            col=2,
        )

        # Add Vertical Lines for Median and 95th Percentile
        fig.add_vline(
            x=median_mse,
            line_dash="dash",
            line_color="black",
            line_width=2,
            annotation_text=f"Median:<br>{median_mse:.2e}",
            annotation_position="top right",
            row=1,
            col=2,
        )
        fig.add_vline(
            x=p95_mse,
            line_dash="dot",
            line_color="#444444",
            line_width=2,
            annotation_text=f"95th Pctl:<br>{p95_mse:.2e}",
            annotation_position="top right",
            row=1,
            col=2,
        )

        # Formatting and Layout
        fig.update_xaxes(title_text="Principal Component 1", row=1, col=1)
        fig.update_yaxes(title_text="Principal Component 2", row=1, col=1)

        fig.update_xaxes(title_text="Mean Squared Error (MSE)", row=1, col=2)
        fig.update_yaxes(title_text="Frequency (Log Scale)", row=1, col=2)

        fig.update_layout(
            # title=dict(text="Validation of PCA Basis on Pruned Topologies", x=0.5, xanchor='center'),
            height=500,
            width=1000,
            margin=dict(l=60, r=40, t=80, b=60),
            legend=dict(x=0.02, y=0.98, bgcolor="rgba(255, 255, 255, 0.8)", bordercolor="black", borderwidth=1),
        )

        fig.show()

        # ==========================================
        # 4. Summary Statistics & Sample Output
        # ==========================================
        print("\n--- Out-of-Distribution (OOD) Reconstruction Error ---")
        print(f"Median MSE: {median_mse:.2e} (Typical OOD Error)")
        print(f"Mean MSE:   {mean_mse:.2e}")
        print(f"95th Pctl:  {p95_mse:.2e} (Extreme Geometry Error)")
        print(f"Max MSE:    {max_mse:.2e}")

        print("\nSample of Pruned Geometries (Check for extinct families):")
        pruned_names = list(pruned_dict.keys())
        pruned_names.sort()
        for name in pruned_names[:20]:  # Just printing the first 20 to keep the console clean
            print(f" - {name}")
        if len(pruned_names) > 20:
            print(f" ... and {len(pruned_names) - 20} more.")

        return kept_dict, pruned_dict

    import json

    with open(Path(__file__).resolve().parent / "kept_dict.json", "r") as f:
        kept_keys = set(json.load(f))

    kept_dict = {k: v for k, v in valid_airfoils.items() if k in kept_keys}
    pruned_dict = {k: v for k, v in valid_airfoils.items() if k not in kept_keys}

    # Check reconstruction error on the eliminated geometries
    median_mse, p95_mse = evaluate_reduced_space_fast(kept_dict, pruned_dict, k=16)

    print("\nPhase 3: Finalizing PCA Manifold and generating Eigenfoils...")
    # Generate the 2D comparison plot and the 4x4 Eigenfoil grid
    pca_spec = finalize_and_visualize_pca(valid_airfoils, kept_dict, k=16)

    # Save the final mathematical specification for the Equinox SVGP pipeline
    np.savez_compressed(
        "final_generative_manifold_k16.npz",
        mu=pca_spec["mu"],
        basis=pca_spec["basis"],
        singular_values=pca_spec["singular_values"],
        latent_scores=pca_spec["latent_scores"],
    )
    print("\nPipeline Complete. Manifold saved to 'final_generative_manifold_k16.npz'.")
