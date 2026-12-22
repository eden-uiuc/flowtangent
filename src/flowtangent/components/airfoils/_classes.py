# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from functools import total_ordering
from pathlib import Path
from typing import Optional

# package imports
import jax
import jax.numpy as jnp
import numpy as np  # For loading from disk
import plotly.graph_objects as go
import plotly.io as pio

# FlowTangent imports
from flowtangent.utils import empty_array

from ...core._component import Component
from ...plots import airfoil as plot_airfoil

# ----------------------------------------------------------------------------------------------------------------------
#  Airfoil
# ----------------------------------------------------------------------------------------------------------------------


@total_ordering
class Airfoil(Component):
    r"""Represent and construct 2D airfoil sections on cosine-spaced chord grids.

    Subclasses ``Component`` to carry airfoil thickness, camber, and surface-contour
    arrays for aerodynamic analysis, parameterization, and downstream MDO workflows.
    Supports JIT-compiled NACA 4- and 5-digit generation as well as Selig/Lednicer
    file ingestion with deterministic surface interpolation and smoothing.

    ### Mathematical Formulation
    Chordwise evaluation points use a cosine spacing in $[0, 1]$ from $\theta \in [0, \pi]$:

    $$x_j = \frac{1}{2}\left(1 - \cos\theta_j\right), \quad j = 0, \dots, n_{\mathrm{pts}} - 1$$

    NACA 4-digit thickness uses the standard polynomial distribution:

    $$y_t(x) = 5t\left(0.2969\sqrt{x} - 0.1260x - 0.3516x^2 + 0.2843x^3 - 0.1015x^4\right)$$

    Camber and thickness assemble into surface coordinates and section descriptors:

    $$y_{\mathrm{up}} = y_c + y_t, \quad y_{\mathrm{lo}} = y_c - y_t, \quad y_c = \frac{1}{2}(y_{\mathrm{up}} + y_{\mathrm{lo}})$$

    ### Process Architecture
    1. **Source resolution:** Construct analytic NACA 4/5 surfaces via JIT kernels or parse Selig/Lednicer ``.dat`` files.
    2. **Topology normalization:** Partition and sort upper/lower contours around the leading edge, optionally removing trailing-edge hooks on imported files.
    3. **Resampling & cleanup:** Interpolate onto a cosine-spaced grid, apply third-derivative-gated smoothing on file imports, and enforce non-crossing upper/lower bounds.
    4. **Loop assembly:** Concatenate trailing-edge-to-leading-edge-to-trailing-edge coordinates for plotting and downstream consumers.

    ### Usage Example
    ```python
    import flowtangent as ft

    foil = ft.Airfoil.from_naca("2412", n_pts=128)
    _ = foil.x_upper.shape
    ```

    Attributes:
        source_file (Optional[str | Path]): Source ``.dat`` path when loaded from disk, otherwise ``None``.
        thickness_to_chord (float): Recorded thickness-to-chord ratio; defaults to ``0.0``.
        max_thickness (float): Maximum surface thickness $y_{\mathrm{up}} - y_{\mathrm{lo}}$; defaults to ``0.0``.
        wedge_angle (float): Trailing-edge or section wedge angle metadata; defaults to ``0.0``.
        raw_coordinates (Optional[jax.Array]): Unresampled input coordinates from file import, shape ``(M, 2)`` or ``None``.
        coordinates (jax.Array): Closed Selig-ordered contour ``(x_loop, y_loop)``, shape ``(2 * n_pts - 1, 2)``.
        camber (jax.Array): Mean camber line $(y_{\mathrm{up}} + y_{\mathrm{lo}}) / 2$, 1D array of shape ``(n_pts,)``.
        x_coordinates (jax.Array): Closed loop chordwise coordinates, 1D array of shape ``(2 * n_pts - 1,)``.
        y_coordinates (jax.Array): Closed loop vertical coordinates, 1D array of shape ``(2 * n_pts - 1,)``.
        x_upper (jax.Array): Upper-surface chordwise coordinates, 1D array of shape ``(n_pts,)``.
        x_lower (jax.Array): Lower-surface chordwise coordinates, 1D array of shape ``(n_pts,)``.
        y_upper (jax.Array): Upper-surface vertical coordinates, 1D array of shape ``(n_pts,)``.
        y_lower (jax.Array): Lower-surface vertical coordinates, 1D array of shape ``(n_pts,)``.

    References:
        1. Abbott, I. H. & von Doenhoff, A. E. (1959). *Theory of Wing Sections*. Dover Publications.
    """

    source_file: Optional[str | Path] = None

    thickness_to_chord: float = 0.0
    max_thickness: float = 0.0
    wedge_angle: float = 0.0

    raw_coordinates: Optional[jax.Array] = None  # For file import reference
    coordinates: jax.Array = empty_array((0, 2))
    camber: jax.Array = empty_array()

    x_coordinates: jax.Array = empty_array()
    y_coordinates: jax.Array = empty_array()

    x_upper: jax.Array = empty_array()
    x_lower: jax.Array = empty_array()

    y_upper: jax.Array = empty_array()
    y_lower: jax.Array = empty_array()

    @staticmethod
    @jax.jit(static_argnames=["n_points"])
    def _naca_4_math(m: float, p: float, t: float, n_points: int = 128):
        r"""Evaluate NACA 4-digit camber and thickness distributions on a cosine grid.

        Uses a small positive floor on ``p`` inside ``jnp.where`` guards so JIT compilation
        avoids division-by-zero ``NaN``s on symmetric sections.

        ### Mathematical Formulation
        $$y_c(x) = \begin{cases} \frac{m}{p^2}(2px - x^2), & x \le p \\ \frac{m}{(1 - p)^2}\left((1 - 2p) + 2px - x^2\right), & x > p \end{cases}$$

        ### Usage Example
        ```python
        x, y_up, y_lo = ft.Airfoil._naca_4_math(
            0.02, 0.4, 0.12, n_points=128
        )
        ```

        Args:
            m (float): Maximum camber as a fraction of chord.
            p (float): Chordwise position of maximum camber as a fraction of chord.
            t (float): Maximum thickness as a fraction of chord.
            n_points (int): Number of cosine-spaced chord stations. Defaults to ``128``.

        Returns:
            tuple[jax.Array, jax.Array, jax.Array]: Tuple ``(x, y_upper, y_lower)``, each a 1D array of shape ``(n_points,)``.

        References:
            1. Abbott, I. H. & von Doenhoff, A. E. (1959). *Theory of Wing Sections*. Dover Publications.
        """
        theta = jnp.linspace(0, jnp.pi, n_points)
        x = 0.5 * (1 - jnp.cos(theta))

        yt = 5 * t * (0.2969 * jnp.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)

        # Safe denominators to prevent NaN generation in the JIT compiler
        p_safe = jnp.where(p == 0, 1e-7, p)

        yc_fwd = (m / p_safe**2) * (2 * p_safe * x - x**2)
        yc_aft = (m / (1 - p_safe) ** 2) * ((1 - 2 * p_safe) + 2 * p_safe * x - x**2)

        # Multiplex the camber line
        yc = jnp.where(p == 0, 0.0, jnp.where(x <= p, yc_fwd, yc_aft))

        return x, yc + yt, yc - yt

    @staticmethod
    @jax.jit(static_argnames=["n_points"])
    def _naca_5_math(design_cl: float, p_idx: int, q_val: int, t: float, n_points: int = 128):
        r"""Evaluate NACA 5-digit normal or reflexed camber and thickness distributions.

        Selects tabular constants indexed by ``p_idx`` and ``q_val`` using JAX masking
        so the kernel remains JIT-compatible across normal and reflexed sections.

        ### Mathematical Formulation
        $$y_c(x) = \frac{C_{L,\mathrm{des}}}{0.3}\, \tilde{y}_c(x; p, q), \quad y_{\mathrm{up/lo}} = y_c \pm y_t$$

        ### Usage Example
        ```python
        x, y_up, y_lo = ft.Airfoil._naca_5_math(
            0.3, 3, 0, 0.12, n_points=128
        )
        ```

        Args:
            design_cl (float): Design lift coefficient scaling factor (first digit times ``0.15``).
            p_idx (int): Camber-position index in ``1..5`` (second digit).
            q_val (int): Camber-line flag, ``0`` for normal and ``1`` for reflexed (third digit).
            t (float): Maximum thickness as a fraction of chord (last two digits divided by ``100``).
            n_points (int): Number of cosine-spaced chord stations. Defaults to ``128``.

        Returns:
            tuple[jax.Array, jax.Array, jax.Array]: Tuple ``(x, y_upper, y_lower)``, each a 1D array of shape ``(n_points,)``.

        References:
            1. Abbott, I. H. & von Doenhoff, A. E. (1959). *Theory of Wing Sections*. Dover Publications.
        """
        theta = jnp.linspace(0, jnp.pi, n_points)
        x = 0.5 * (1 - jnp.cos(theta))

        # ----------------------------------------------------
        # 1. Constants Mapping (Indices 0 to 5)
        # ----------------------------------------------------
        # Normal (Q=0) Constants
        m_q0 = jnp.array([0.0, 0.0580, 0.1260, 0.2025, 0.2900, 0.3910])
        k1_q0 = jnp.array([0.0, 361.4, 51.64, 15.957, 6.643, 3.230])

        # Reflexed (Q=1) Constants
        # (Note: P=1 is theoretically undefined for reflexed, filled with 0.0)
        m_q1 = jnp.array([0.0, 0.0, 0.1300, 0.2130, 0.2980, 0.3910])
        k1_q1 = jnp.array([0.0, 0.0, 51.99, 15.793, 6.520, 3.191])
        k2k1_q1 = jnp.array([0.0, 0.0, 0.000764, 0.00677, 0.0303, 0.1355])

        # Select constants based on the Q digit
        m = jnp.where(q_val == 1, m_q1[p_idx], m_q0[p_idx])
        k1 = jnp.where(q_val == 1, k1_q1[p_idx], k1_q0[p_idx])
        k2k1 = jnp.where(q_val == 1, k2k1_q1[p_idx], 0.0)

        # Safe denominator protection for the JIT compiler
        m_safe = jnp.where(m == 0, 1e-7, m)

        # ----------------------------------------------------
        # 2. Camber Line (Q=0)
        # ----------------------------------------------------
        yc_q0_fwd = (k1 / 6.0) * (x**3 - 3 * m_safe * x**2 + (m_safe**2) * (3 - m_safe) * x)
        yc_q0_aft = (k1 * (m_safe**3) / 6.0) * (1 - x)
        yc_0 = jnp.where(x <= m, yc_q0_fwd, yc_q0_aft)

        # ----------------------------------------------------
        # 3. Reflexed Camber Line (Q=1)
        # ----------------------------------------------------
        # We multiplex the cubic weight: 1.0 for forward, (k2/k1) for aft
        cubic_weight = jnp.where(x <= m, 1.0, k2k1)

        yc_1 = (k1 / 6.0) * (
            cubic_weight * (x - m_safe) ** 3 - k2k1 * (1 - m_safe) ** 3 * x - (m_safe**3) * x + m_safe**3
        )

        # ----------------------------------------------------
        # 4. Final Assembly
        # ----------------------------------------------------
        # Select the correct camber math, apply the scale, and zero out if m=0
        camber_scale = design_cl / 0.3
        yc_raw = jnp.where(q_val == 1, yc_1, yc_0)
        yc = jnp.where(m == 0, 0.0, yc_raw) * camber_scale

        # Standard thickness distribution
        yt = 5 * t * (0.2969 * jnp.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)

        return x, yc + yt, yc - yt

    @staticmethod
    @jax.jit(static_argnames=["n_points"])
    def _interpolate_surface(points: jax.Array, n_points: int = 128):
        """Resample a Selig-ordered airfoil contour onto a cosine grid under JIT.

        Splits points around the minimum-``x`` leading edge, sorts each surface with
        tiny monotonic tie-breakers, and linearly interpolates onto ``x_grid``.

        Args:
            points (jax.Array): Selig-ordered contour coordinates, 2D array of shape ``(N, 2)``.
            n_points (int): Number of cosine-spaced chord stations. Defaults to ``128``.

        Returns:
            tuple[jax.Array, jax.Array, jax.Array]: Tuple ``(x_grid, y_upper_interp, y_lower_interp)``,
                each a 1D array of shape ``(n_points,)``.
        """
        N = points.shape[0]
        idx = jnp.arange(N)

        # 1. Find Leading Edge
        LE_idx = jnp.argmin(points[:, 0])

        # 2. Fixed-shape masking
        is_upper = idx <= LE_idx
        is_lower = idx >= LE_idx

        # Push invalid points to infinity so they sort to the end
        x_upper = jnp.where(is_upper, points[:, 0], jnp.inf)
        y_upper = jnp.where(is_upper, points[:, 1], 0.0)

        x_lower = jnp.where(is_lower, points[:, 0], jnp.inf)
        y_lower = jnp.where(is_lower, points[:, 1], 0.0)

        # 3. Sort (Inf goes to the back)
        sort_u = jnp.argsort(x_upper)
        x_upper, y_upper = x_upper[sort_u], y_upper[sort_u]

        sort_l = jnp.argsort(x_lower)
        x_lower, y_lower = x_lower[sort_l], y_lower[sort_l]

        # 4. Enforce strict monotonicity for jnp.interp without dynamic jnp.unique
        epsilon = jnp.arange(N) * 1e-9
        x_upper = x_upper + epsilon
        x_lower = x_lower + epsilon

        # 5. Interpolate
        theta = jnp.linspace(0, jnp.pi, n_points)
        x_grid = 0.5 * (1 - jnp.cos(theta))

        y_upper_interp = jnp.interp(x_grid, x_upper, y_upper)
        y_lower_interp = jnp.interp(x_grid, x_lower, y_lower)

        return x_grid, y_upper_interp, y_lower_interp

    @staticmethod
    def _laplacian_smoothing(x, y, le_buffer=10, threshold_multiplier=3.0, max_passes=5):
        """Smooth localized third-derivative spikes on resampled airfoil surfaces.

        Uses a distance-weighted neighbor replacement for interior nodes exceeding a
        robust median-plus-scale jerk threshold while keeping leading-edge buffers intact.

        Args:
            x (np.ndarray | jax.Array): Chordwise coordinates, 1D array.
            y (np.ndarray | jax.Array): Surface vertical coordinates, 1D array matching ``x``.
            le_buffer (int): Number of leading-edge stations excluded from thresholding. Defaults to ``10``.
            threshold_multiplier (float): Standard-deviation multiplier above median jerk. Defaults to ``3.0``.
            max_passes (int): Maximum smoothing iterations. Defaults to ``5``.

        Returns:
            jax.Array: Smoothed vertical coordinates, 1D array matching ``y``.
        """
        y_smooth = np.copy(y)

        for _ in range(max_passes):
            # 1. Calculate physical derivatives using the actual x-coordinates
            dy1 = np.gradient(y_smooth, x)
            dy2 = np.gradient(dy1, x)
            dy3 = np.gradient(dy2, x)

            # 2. Isolate the mid-chord and trailing edge
            mid_chord_dy3 = np.abs(dy3[le_buffer:-le_buffer])

            if len(mid_chord_dy3) == 0:
                break

            median_jerk = np.median(mid_chord_dy3)
            std_jerk = np.std(mid_chord_dy3)

            # Dynamic threshold based on true physical jerk
            threshold = median_jerk + (threshold_multiplier * std_jerk)

            # 3. Find anomalous nodes (ignoring the LE buffer)
            anomalies = []
            for i in range(le_buffer, len(y_smooth) - 1):
                if np.abs(dy3[i]) > threshold:
                    anomalies.append(i)

            if not anomalies:
                break  # Cleaned

            # 4. Apply Distance-Weighted Smoothing for non-uniform grids
            for i in anomalies:
                dx_left = x[i] - x[i - 1]
                dx_right = x[i + 1] - x[i]
                total_dx = dx_left + dx_right

                # Weight by opposite distance (closer node has higher influence)
                w_left = dx_right / total_dx
                w_right = dx_left / total_dx

                # Replaces the spike with a clean, physically linear interpolation
                # between its immediate neighbors in the cosine space.
                y_smooth[i] = (w_left * y_smooth[i - 1]) + (w_right * y_smooth[i + 1])

        return jnp.array(y_smooth)

    @classmethod
    def _from_surfaces(cls, name: str, x: jax.Array, y_up: jax.Array, y_lo: jax.Array):
        """Assemble an ``Airfoil`` instance from aligned upper and lower surface arrays.

        Args:
            name (str): Airfoil identifier stored on the component.
            x (jax.Array): Shared chordwise coordinates, 1D array of shape ``(n_pts,)``.
            y_up (jax.Array): Upper-surface coordinates, 1D array of shape ``(n_pts,)``.
            y_lo (jax.Array): Lower-surface coordinates, 1D array of shape ``(n_pts,)``.

        Returns:
            Airfoil: Populated airfoil component with closed loop coordinates.
        """
        camber = (y_up + y_lo) / 2.0
        thickness = y_up - y_lo
        max_t = jnp.max(thickness)

        # Reconstruct the continuous loop for standard plotting (TE -> LE -> TE)
        x_loop = jnp.concatenate((x[::-1], x[1:]))
        y_loop = jnp.concatenate((y_up[::-1], y_lo[1:]))

        return cls(
            name=name,
            camber=camber,
            max_thickness=float(max_t),
            thickness_to_chord=float(max_t / 1.0),
            coordinates=jnp.column_stack((x_loop, y_loop)),
            x_coordinates=x_loop,
            y_coordinates=y_loop,
            x_upper=x,
            x_lower=x,
            y_upper=y_up,
            y_lower=y_lo,
        )

    @classmethod
    def from_naca(cls, code: str, n_pts: int = 128):
        """Construct an airfoil from a 4-digit or 5-digit NACA designation.

        ### Usage Example
        ```python
        foil = ft.Airfoil.from_naca("4412", n_pts=128)
        ```

        Args:
            code (str): 4-digit or 5-digit NACA code string.
            n_pts (int): Number of cosine-spaced points per surface. Defaults to ``128``.

        Returns:
            Airfoil: Constructed airfoil component.

        Raises:
            ValueError: If ``code`` does not strip to 4 or 5 digits.
        """
        code = code.strip()
        name = f"NACA {code}"

        if len(code) == 4:
            m = int(code[0]) / 100.0
            p = int(code[1]) / 10.0
            t = int(code[2:]) / 100.0
            x, y_up, y_lo = cls._naca_4_math(m, p, t, n_pts)

        elif len(code) == 5:
            design_cl = int(code[0]) * 0.15
            p_idx = int(code[1])
            q_val = int(code[2])
            t = int(code[3:]) / 100.0
            x, y_up, y_lo = cls._naca_5_math(design_cl, p_idx, q_val, t, n_pts)

        else:
            raise ValueError(f"Invalid NACA code: '{code}'. Must be 4 or 5 digits.")

        return cls._from_surfaces(name, x, y_up, y_lo)

    @classmethod
    def from_file(cls, file_path: str | Path, n_pts: int = 128):
        """Load and resample an airfoil from a Selig- or Lednicer-formatted ``.dat`` file.

        ### Process Architecture
        1. **Format detection:** Identify Lednicer headers or fall back to Selig coordinate rows.
        2. **De-hooking:** Extrapolate trailing-edge slopes on open/hooked contours before resampling.
        3. **Resampling & smoothing:** Interpolate onto a cosine grid via ``_interpolate_surface`` and clean with ``_laplacian_smoothing``.

        ### Usage Example
        ```python
        foil = ft.Airfoil.from_file(
            "uiuc_airfoils/e387.dat", n_pts=128
        )
        ```

        Args:
            file_path (str | Path): Path to the airfoil ``.dat`` file.
            n_pts (int): Number of cosine-spaced points per surface. Defaults to ``128``.

        Returns:
            Airfoil: Resampled airfoil component with ``source_file`` and ``raw_coordinates`` recorded.

        Raises:
            OSError: If ``file_path`` cannot be opened or read.
        """
        file_path = Path(file_path)

        with open(file_path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        is_lednicer = False
        data_start_idx = 0
        n_up, n_lo = 0, 0

        # Detect Format (Lednicer header check)
        for i, line in enumerate(lines[:5]):
            parts = line.replace(",", " ").split()
            if len(parts) == 2:
                try:
                    val1, val2 = float(parts[0]), float(parts[1])
                    if val1 > 1.5 and val2 > 1.5:
                        is_lednicer = True
                        n_up, n_lo = int(val1), int(val2)
                        data_start_idx = i + 1
                        break
                except ValueError:
                    continue

        if not is_lednicer:
            for i, line in enumerate(lines):
                parts = line.replace(",", " ").split()
                if len(parts) >= 2:
                    try:
                        _ = float(parts[0]), float(parts[1])
                        data_start_idx = i
                        break
                    except ValueError:
                        continue

        # Extract Raw Coordinates
        raw_coords = []
        for line in lines[data_start_idx:]:
            parts = line.replace(",", " ").split()
            if len(parts) >= 2:
                try:
                    raw_coords.append([float(parts[0]), float(parts[1])])
                except ValueError:
                    continue

        # Extract Raw Coordinates
        raw_coords = np.array(raw_coords)
        x_raw, y_raw = raw_coords[:, 0], raw_coords[:, 1]

        # 1. Standardize to LE -> TE for both surfaces to apply the filter
        if is_lednicer:
            x_up, y_up = x_raw[:n_up], y_raw[:n_up]
            x_lo, y_lo = x_raw[n_up : n_up + n_lo], y_raw[n_up : n_up + n_lo]
        else:
            le_idx = np.argmin(x_raw)
            # Reverse upper so it flows LE -> TE
            x_up, y_up = x_raw[: le_idx + 1][::-1], y_raw[: le_idx + 1][::-1]
            x_lo, y_lo = x_raw[le_idx:], y_raw[le_idx:]

        # 2. The Trailing Edge De-Hooking Filter
        def remove_te_hook(x, y):
            """Detects forced closures at X=1.0 and extrapolates the natural slope."""
            if len(x) > 3 and np.isclose(x[-1], 1.0):
                # Calculate natural slope using the two points just before the TE
                dx = x[-2] - x[-3]
                dy = y[-2] - y[-3]

                # Prevent divide-by-zero if data has vertical stacked points
                if dx > 1e-5:
                    linear_y = y[-2] + (dy / dx) * (1.0 - x[-2])
                    # if np.abs(y[-1] - linear_y) > 0.001:
                    y[-1] = linear_y
            return x, y

        # Check for closed TE, if it's open, check for a "hook" on the bottom and remove it
        if not np.isclose(x_up[-1], x_lo[-1]) and not np.isclose(y_up[-1], y_lo[-1]):
            x_up, y_up = remove_te_hook(x_up, y_up)
            x_lo, y_lo = remove_te_hook(x_lo, y_lo)

        # 3. Restitch into standard Selig topology (TE -> LE -> TE) for the JAX interpolator
        # Reverse upper back to TE -> LE
        x_up_rev, y_up_rev = x_up[::-1], y_up[::-1]

        # Prevent duplicating the exact Leading Edge point during concatenation
        if np.allclose([x_up_rev[-1], y_up_rev[-1]], [x_lo[0], y_lo[0]]):
            x_lo, y_lo = x_lo[1:], y_lo[1:]

        selig_x = np.concatenate([x_up_rev, x_lo])
        selig_y = np.concatenate([y_up_rev, y_lo])

        # 4. Pass clean, un-hooked data to your JIT-compiled interpolator
        points_jax = jnp.column_stack((selig_x, selig_y))
        x_grid, y_up_interp, y_lo_interp = cls._interpolate_surface(points_jax, n_pts)

        y_up_clean = cls._laplacian_smoothing(np.array(x_grid), np.array(y_up_interp))
        y_lo_clean = cls._laplacian_smoothing(np.array(x_grid), np.array(y_lo_interp))

        # Clean up overlapping surfaces
        y_max = jnp.maximum(y_up_clean, y_lo_clean)
        y_min = jnp.minimum(y_up_clean, y_lo_clean)

        y_up_clean = y_max
        y_lo_clean = y_min

        x_coord = jnp.concatenate([x_grid[::-1], x_grid[1:]])
        y_coord = jnp.concatenate([y_up_clean[::-1], y_lo_clean[1:]])

        return cls(
            name=file_path.stem,
            source_file=file_path,
            camber=jnp.asarray((y_up_clean + y_lo_clean) / 2.0),
            max_thickness=float(jnp.max(y_up_clean - y_lo_clean)),
            raw_coordinates=jnp.asarray(raw_coords),
            coordinates=jnp.column_stack((x_coord, y_coord)),
            x_coordinates=x_coord,
            y_coordinates=y_coord,
            x_upper=jnp.asarray(x_grid),
            x_lower=jnp.asarray(x_grid),
            y_upper=jnp.asarray(y_up_clean),
            y_lower=jnp.asarray(y_lo_clean),
        )

    def plot(
        self,
        title: Optional[str] = None,
        show_markers: bool = False,
        show_raw: bool = False,
        show_camber: bool = False,
        theme: Optional[go.layout.Template | str] = None,
        save_path: Optional[str] = None,
        show: bool = False,
    ) -> go.Figure:
        """Render a 1:1 aspect-ratio Plotly figure of the airfoil section.

        ### Usage Example
        ```python
        fig = foil.plot(title="NACA 2412", show_camber=True)
        ```

        Args:
            title (Optional[str]): Figure title; defaults to the component name if ``None``.
            show_markers (bool): Overlay discrete sample markers on the contour. Defaults to ``False``.
            show_raw (bool): Overlay ``raw_coordinates`` when present. Defaults to ``False``.
            show_camber (bool): Overlay the mean camber line. Defaults to ``False``.
            theme (Optional[go.layout.Template | str]): Plotly template or name; falls back to ``pio.templates.default``.
            save_path (Optional[str]): Output path to write the rendered figure, if provided.
            show (bool): Display the figure interactively. Defaults to ``False``.

        Returns:
            go.Figure: Configured Plotly figure instance.
        """
        return plot_airfoil(
            airfoil=self,
            title=title,
            show_markers=show_markers,
            show_raw=show_raw,
            show_camber=show_camber,
            theme=theme if theme is not None else pio.templates.default,
            save_path=save_path,
            show=show,
        )

    def __eq__(self, other):
        if not isinstance(other, Airfoil):
            return NotImplemented
        return self.name == other.name

    def __lt__(self, other):
        if not isinstance(other, Airfoil):
            return NotImplemented
        return self.name < other.name


def NACA(code: str, n_pts: int = 128):
    """Construct an ``Airfoil`` instance from a 4-digit or 5-digit NACA code.

    Delegates directly to :meth:`Airfoil.from_naca`.

    ### Usage Example
    ```python
    import flowtangent as ft

    foil = ft.NACA("0012", n_pts=128)
    ```

    Args:
        code (str): 4-digit or 5-digit NACA designation.
        n_pts (int): Number of cosine-spaced points per surface. Defaults to ``128``.

    Returns:
        Airfoil: Constructed airfoil component.

    Raises:
        ValueError: If ``code`` is not a valid 4- or 5-digit NACA designation.
    """
    return Airfoil.from_naca(code=code, n_pts=n_pts)
