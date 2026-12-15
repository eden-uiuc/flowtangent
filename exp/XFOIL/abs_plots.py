import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

# ==========================================
# 1. Define the Template
# ==========================================
bw_pub = go.layout.Template(
    layout=go.Layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="black", family="Serif", size=14),
        colorway=["black", "#444444", "#888888", "#bbbbbb"],
        colorscale=dict(
            sequential=px.colors.sequential.Greys,
        ),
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

import plotly.io as pio
pio.templates["bw_pub"] = bw_pub
pio.templates.default = "bw_pub"

# ==========================================
# 2. Generate Data
# ==========================================
# Feasible Subsurface (Manifold)
x = np.linspace(-2, 2, 50)
y = np.linspace(-2, 2, 50)
X, Y = np.meshgrid(x, y)
# A smooth, curved topology representing the R(c)=0 state constraint surface
Z = 0.5 * np.sin(X) * np.cos(Y) - 0.2 * X

# Bezier Control Points
# Placed to demonstrate how they govern the curve along the manifold
cp_x = np.array([-1.5, -0.5, 0.8, 1.8])
cp_y = np.array([-1.5, 1.2, 1.5, -1.0])
# Set Z values so the control polygon hovers slightly above/around the surface
cp_z = 0.5 * np.sin(cp_x) * np.cos(cp_y) - 0.2 * cp_x + np.array([0.1, 0.4, 0.2, 0.05])

# Compute 3D Cubic Bezier Curve
t = np.linspace(0, 1, 100)
# (1-t)^3 P0 + 3(1-t)^2 t P1 + 3(1-t)t^2 P2 + t^3 P3
B_x = (1-t)**3 * cp_x[0] + 3*(1-t)**2 * t * cp_x[1] + 3*(1-t) * t**2 * cp_x[2] + t**3 * cp_x[3]
B_y = (1-t)**3 * cp_y[0] + 3*(1-t)**2 * t * cp_y[1] + 3*(1-t) * t**2 * cp_y[2] + t**3 * cp_y[3]
B_z = (1-t)**3 * cp_z[0] + 3*(1-t)**2 * t * cp_z[1] + 3*(1-t) * t**2 * cp_z[2] + t**3 * cp_z[3]

# ==========================================
# 3. Construct the Plot
# ==========================================
fig = go.Figure()

# Trace 1: The Feasible Submanifold
fig.add_trace(go.Surface(
    x=X, y=Y, z=Z,
    colorscale='Greys',
    opacity=0.65,
    showscale=False,
    name="Feasible Submanifold",
    contours=dict(
        x=dict(show=True, color='#cccccc', width=1),
        y=dict(show=True, color='#cccccc', width=1),
        z=dict(show=False)
    )
))

# Trace 2: The Control Polygon
fig.add_trace(go.Scatter3d(
    x=cp_x, y=cp_y, z=cp_z,
    mode='markers+lines',
    marker=dict(size=5, color='black', symbol='square'),
    line=dict(color='black', width=2, dash='dash'),
    name="Control Polygon"
))

# Trace 3: The Continuous Aerodynamic Curve (Bezier)
fig.add_trace(go.Scatter3d(
    x=B_x, y=B_y, z=B_z,
    mode='lines',
    line=dict(color='black', width=6),
    name="Continuous Geometry Curve"
))

# ==========================================
# 4. Layout & 3D Styling Corrections
# ==========================================
fig.update_layout(
    # title=dict(
    #     text="Continuous Bezier Specification on Feasible Submanifold",
    #     x=0.5,
    #     xanchor='center'
    # ),
    scene=dict(
        xaxis_title="Latent Geometry (Z1)",
        yaxis_title="Latent Geometry (Z2)",
        zaxis_title="Flight State Constraint Residual",
        # Force 3D axes to obey the 2D template rules (no gray backgrounds)
        xaxis=dict(showbackground=False, gridcolor="#eeeeee", zerolinecolor="black", linecolor="black"),
        yaxis=dict(showbackground=False, gridcolor="#eeeeee", zerolinecolor="black", linecolor="black"),
        zaxis=dict(showbackground=False, gridcolor="#eeeeee", zerolinecolor="black", linecolor="black"),
        # Adjust camera for a clean publication angle
        camera=dict(
            eye=dict(x=1.6, y=-1.6, z=0.8),
            projection=dict(type="orthographic") # Orthographic often looks cleaner in print
        )
    ),
    legend=dict(
        yanchor="top",
        y=0.95,
        xanchor="left",
        x=0.05,
        bgcolor="rgba(255, 255, 255, 0.8)",
        bordercolor="black",
        borderwidth=1
    ),
    margin=dict(l=0, r=0, b=0, t=50)
)

# Export for publication (requires kaleido for static image export)
fig.write_image(Path(__file__).resolve().parent/"manifold_bezier_concept.pdf", width=800, height=600)

fig.show()