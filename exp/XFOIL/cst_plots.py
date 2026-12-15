import numpy as np
import math
import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio
import flowtangent as ft

# ==========================================
# 1. Define the Template
# ==========================================
bw_pub = go.layout.Template(
    layout=go.Layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="black", family="Serif", size=14),
        colorway=["black", "#444444", "#888888", "#bbbbbb"],
        colorscale=dict(sequential=px.colors.sequential.Greys),
        xaxis=dict(gridcolor="#eeeeee", zerolinecolor="black", linecolor="black", mirror=True, ticks="outside", showline=True),
        yaxis=dict(gridcolor="#eeeeee", zerolinecolor="black", linecolor="black", mirror=True, ticks="outside", showline=True),
    )
)
pio.templates.default = ft.plots.styles.nord_light

# ==========================================
# 2. CST Airfoil Mathematics
# ==========================================
def shape_function(x_val, A):
    n = len(A) - 1
    S = np.zeros_like(x_val)
    for i, a in enumerate(A):
        S += a * math.comb(n, i) * (x_val**i) * ((1 - x_val)**(n - i))
    return S

def cst_airfoil(Au, Al, N_points=200):
    x = np.linspace(0, 1, N_points)
    C = (x**0.5) * (1 - x)
    yu = C * shape_function(x, Au)
    yl = C * shape_function(x, Al)
    return x, yu, yl

# ==========================================
# 3. Compute Data (Airfoils & Latent Space)
# ==========================================
A_upper_valid = np.array([0.15, 0.15, 0.15, 0.15, 0.15])
A_lower_valid = np.array([-0.15, -0.15, -0.15, -0.15, -0.15])

A_upper_invalid = np.array([0.15, 0.15, 0.15, 0.15, 0.15])
A_lower_invalid = np.array([-0.15, 0.55, -0.15, -0.15, -0.15])

x_val, yu_val, yl_val = cst_airfoil(A_upper_valid, A_lower_valid)
x_inv, yu_inv, yl_inv = cst_airfoil(A_upper_invalid, A_lower_invalid)

x_val_wrap = np.concatenate([x_val, x_val[::-1]])
y_val_wrap = np.concatenate([yu_val, yl_val[::-1]])
x_inv_wrap = np.concatenate([x_inv, x_inv[::-1]])
y_inv_wrap = np.concatenate([yu_inv, yl_inv[::-1]])

grid_size = 100
al1_vals = np.linspace(-0.4, 0.8, grid_size)
al2_vals = np.linspace(-0.5, 0.3, grid_size)
viability_map = np.zeros((grid_size, grid_size))

x_eval = np.linspace(0.01, 0.99, 100)
C_eval = (x_eval**0.5) * (1 - x_eval)
yu_eval = C_eval * shape_function(x_eval, A_upper_valid)

for i, al2 in enumerate(al2_vals):
    for j, al1 in enumerate(al1_vals):
        A_l_test = np.array([-0.15, al1, al2, -0.15, -0.15])
        yl_test = C_eval * shape_function(x_eval, A_l_test)
        if np.any(yl_test > yu_eval):
            viability_map[i, j] = 1.0 

# ==========================================
# 4. Figure A: Latent Space Slice
# ==========================================
fig_a = go.Figure()
fig_a.add_trace(go.Contour(
    x=al1_vals, y=al2_vals, z=viability_map,
    colorscale=[[0, 'white'], [1, '#e8e8e8']],
    showscale=False, contours=dict(coloring='heatmap'), hoverinfo='skip'
))
fig_a.add_trace(go.Contour(
    x=al1_vals, y=al2_vals, z=viability_map,
    colorscale=[[0, 'black'], [1, 'black']],
    contours=dict(type='constraint', operation='=', value=0.5, showlabels=False),
    line=dict(color='black', width=2, dash='dot'),
))
fig_a.add_trace(go.Scatter(
    x=[-0.15, 0.55], y=[-0.15, -0.15], mode='markers+text',
    marker=dict(color=['black', '#888888'], size=10, symbol=['circle', 'x']),
    text=["<b>Z</b>", "<b>Z + ΔZ</b>"], textposition=["bottom left", "bottom right"],
    showlegend=False
))
fig_a.add_annotation(
    x=0.51, y=-0.15, ax=-0.11, ay=-0.15,
    xref="x", yref="y", axref="x", ayref="y",
    showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="black"
)
fig_a.update_layout(
    showlegend=False,
    xaxis_title="A_lower[1]", yaxis_title="A_lower[2]",
    width=500, height=450, 
    margin=dict(l=60, r=10, t=30, b=60)  # Relaxed left and bottom margins
)

from pathlib import Path

fig_a.write_image(Path(__file__).resolve().parent/"latent_space_slice.pdf")

# ==========================================
# 5. Figure B: Valid Airfoil (Z)
# ==========================================
fig_b = go.Figure()
fig_b.add_trace(go.Scatter(
    x=x_val_wrap, y=y_val_wrap, fill='toself', fillcolor='rgba(0,0,0,0.1)', 
    line=dict(color='black', width=2), showlegend=False
))
z_str = "[0.15, ..., -0.15, <b>-0.15</b>, -0.15, ...]"
fig_b.add_annotation(x=0.5, y=-0.35, text=f"CST Coordinates: {z_str}", showarrow=False)

fig_b.update_layout(
    xaxis_title="Chord (x/c)", yaxis_title="Thickness (y/c)",
    yaxis=dict(scaleanchor="x", scaleratio=1, range=[-0.4, 0.4]),
    width=500, height=450, 
    margin=dict(l=60, r=10, t=30, b=60)
)
fig_b.write_image(Path(__file__).resolve().parent/"valid_airfoil_z.pdf")

# ==========================================
# 6. Figure C: Invalid Geometry (Z + ΔZ)
# ==========================================
fig_c = go.Figure()
fig_c.add_trace(go.Scatter(
    x=x_inv_wrap, y=y_inv_wrap, fill='toself', fillcolor='rgba(136,136,136,0.2)', 
    line=dict(color='#888888', width=2, dash='dash'), showlegend=False
))
dz_str = "[0.15, ..., -0.15, <b>0.55</b>, -0.15, ...]"
fig_c.add_annotation(x=0.5, y=-0.35, text=f"CST Coordinates: {dz_str}", showarrow=False)
fig_c.add_annotation(
    x=0.25, y=0.08, text="Surface<br>Crossing", 
    showarrow=True, arrowhead=2, arrowwidth=1.5, ax=-30, ay=-40
)

fig_c.update_layout(
    xaxis_title="Chord (x/c)", yaxis_title="Thickness (y/c)",
    yaxis=dict(scaleanchor="x", scaleratio=1, range=[-0.4, 0.4]),
    width=500, height=450, 
    margin=dict(l=60, r=10, t=30, b=60)
)
fig_c.write_image(Path(__file__).resolve().parent/"invalid_airfoil_dz.pdf")

# To preview in notebook/IDE
fig_a.show()
fig_b.show()
fig_c.show()