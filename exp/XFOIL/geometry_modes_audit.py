"""Figure 1 generator: Un-whitened mUIUC PCA physical mode perturbations & plain-flap kinematics."""

from pathlib import Path
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots



run_dir = Path.home() / "dev/flowtangent/exp/XFOIL"
cache_file = Path(run_dir / ".cache/x_surf_table.npz")

cached = np.load(cache_file, allow_pickle=False)
X_SURF_NP = cached["x_surf"]
print("X_SURF loaded from cache.")

plot_figure1_basis_and_flap(X_SURF_NP, export_pdf=run_dir/"figures/fig1_modes.pdf")