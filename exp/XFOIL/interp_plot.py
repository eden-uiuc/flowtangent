import flowtangent as ft
from pathlib import Path

af = ft.airfoils.goe462
fig = af.plot(title=" ", show_raw=True, show_markers=True, theme=ft.plots.styles.bw_pub)


fig.update_layout(
    # showlegend=False,  # Hides the legend
    width=500, height=450, 
    margin=dict(l=60, r=10, t=30, b=60)
)

fig.write_image(Path(__file__).resolve().parent / "GOE462.pdf")