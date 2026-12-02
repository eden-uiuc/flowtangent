# import os
# os.environ["JAX_PLATFORMS"] = "cpu"
from flowtangent.geo.splines import BezierSpline, BSpline
import jax
import matplotlib.pyplot as plt
import jax.numpy as jnp
import numpy as np
import time
from scipy.interpolate import BSpline as scipyBSpline
from scipy.interpolate import BPoly

def test_splines():

    control_points = jnp.array([
        [0.0, 0.0],
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 1.0],
        [4.0, 2.0],
        [5.0, 0.0],
    ])

    t0 = time.time()

    # Initialize splines

    bezier = BezierSpline(control_points=control_points)

    t_bez_init = time.time()
    # print("Bezier at s=0.5:", bezier.evaluate_points(0.5))
    bezier_curve = bezier.evaluate(0.0, n_points=100)
    t_bez_eval = time.time()

    bspline = BSpline(control_points=control_points, degree=3)

    t_bspline_init = time.time()
    # print("BSpline at s=0.5:", bspline.evaluate_points(0.5))
    bspline_curve = bspline.evaluate(0.0, n_points=100)
    t_bspline_eval = time.time()


    # # Compare with existing tools

    # # Bezier curve 
    # s = np.linspace (0,1, 100)
    # bezier_ref = BPoly(control_points[:, None, :],[0.0, 1.0])
    # bezier_ref_curve = bezier_ref(s)

    # t_sp_bezier = time.time()

    # #Bspline
    # p =3
    # n_ctrl = control_points.shape[0]
    # t = np.concatenate ([np.zeros(p), np.linspace(0,1, n_ctrl+1-p), np.ones(p)])

    # bspline_ref = scipyBSpline(t, control_points,p)
    # bspline_ref_curve = bspline_ref(s)

    # t_sp_bspline = time.time()

    for curve, t in (
        ("FT Bezier Init", t_bez_init - t0),
        ("FT Bezier Eval", t_bez_eval - t_bez_init),
        # ("SP Bezier", t_sp_bezier - t_bspline),
        ("FT BSpline Init", t_bspline_init - t_bez_eval),
        ("FT BSpline Eval", t_bspline_eval - t_bspline_init),
        # ("SP BSpline", t_sp_bspline - t_sp_bezier)
    ):
        print(f"{curve:<12} | {t:.2f} s")


    # Plot
    plt.figure(figsize=(8, 5))

    plt.plot(control_points[:, 0], control_points[:, 1], "ko--", label="Control Points")
    plt.plot(bezier_curve[:, 0], bezier_curve[:, 1], label="Bezier Spline")

    plt.plot(bspline_curve[:, 0], bspline_curve[:, 1], label="B-Spline")
    # plt.scatter(bezier_ref_curve[:,0], bezier_ref_curve[:,1], label="Bezier Spline Scipy")
    # plt.scatter(bspline_ref_curve[:,0], bspline_ref_curve[:,1], label="Bspline Spline Scipy")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.grid()
    plt.legend()
    plt.show()


if __name__ == "__main__":
    test_splines()


