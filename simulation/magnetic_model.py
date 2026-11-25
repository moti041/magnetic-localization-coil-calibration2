"""Core electromagnetic dipole model, Jacobians, and analytical localization.

Implements the mathematical formulation from:
"Magnetic Localization with Almost-Orthogonal Coils:
 A First-Order Calibration and Position Correction Method"

Conventions:
- Coordinates are Cartesian (x, y, z) in meters [m].
- Angles are in radians [rad] internally; presentation helpers convert to degrees [deg].
- Magnetic constant: MU0_OVER_4PI = 1e-7 T*m/A.
- Default dipole moment magnitude m = 10000 A*m^2 (giving C_m = 1e-3 T*m^3).
- Field magnitudes are in Tesla [T] (or nT if scaled consistently).
"""

from __future__ import annotations

import numpy as np

MU0_OVER_4PI = 1e-7  # T * m / A


def get_cm(moment: float = 10000.0, c_m: float | None = None) -> float:
    """Return the magnetic dipole scaling constant C_m = (mu_0 * m) / (4 * pi)."""
    if c_m is not None:
        return float(c_m)
    return MU0_OVER_4PI * float(moment)


def moment_directions(angles_rad: np.ndarray | list[float]) -> np.ndarray:
    """Compute the 3 unit moment direction vectors from 6 misalignment angles.

    Order of angles:
        alpha = [alpha_1, alpha_2, alpha_3, alpha_4, alpha_5, alpha_6]
              = [X_to_Y, X_to_Z, Y_to_X, Y_to_Z, Z_to_X, Z_to_Y]

    Parameters
    ----------
    angles_rad : array_like of shape (6,)
        Misalignment angles in radians.

    Returns
    -------
    directions : ndarray of shape (3, 3)
        Row i is the unit moment vector u_i of coil i.
    """
    a = np.asarray(angles_rad, dtype=float)
    if a.shape != (6,):
        raise ValueError(f"angles_rad must have shape (6,), got {a.shape}")

    a1, a2, a3, a4, a5, a6 = a
    u1 = np.array([np.cos(a1) * np.cos(a2), np.sin(a1) * np.cos(a2), np.sin(a2)])
    u2 = np.array([np.sin(a3) * np.cos(a4), np.cos(a3) * np.cos(a4), np.sin(a4)])
    u3 = np.array([np.sin(a5) * np.cos(a6), np.sin(a6), np.cos(a5) * np.cos(a6)])

    return np.vstack([u1, u2, u3])


def field_magnitudes(
    position: np.ndarray,
    directions: np.ndarray,
    moment: float = 10000.0,
    c_m: float | None = None,
) -> np.ndarray:
    """Compute scalar magnetic field magnitudes for 3 sequentially driven coils.

    H_i(r, u_i) = (C_m / r^4) * sqrt(3 * (u_i^T * r)^2 + r^2)
                = (C_m / r^3) * sqrt(3 * cos^2(theta_i) + 1)

    Parameters
    ----------
    position : ndarray of shape (3,) or (N, 3)
        Sensor position vector(s) in meters.
    directions : ndarray of shape (3, 3)
        Row i is unit moment direction vector u_i.
    moment : float
        Dipole moment magnitude in A*m^2.
    c_m : float, optional
        Precomputed C_m constant.

    Returns
    -------
    H : ndarray of shape (3,) or (N, 3)
        Field magnitudes in Tesla (or scaled field units).
    """
    scale = get_cm(moment, c_m)
    pos = np.asarray(position, dtype=float)
    dirs = np.asarray(directions, dtype=float)

    is_single = pos.ndim == 1
    if is_single:
        pos = pos.reshape(1, 3)

    r_norm = np.linalg.norm(pos, axis=1, keepdims=True)
    if np.any(r_norm < 1e-9):
        raise ValueError("Sensor position cannot be at the coordinate origin.")

    # pos: (N, 3), dirs: (3, 3) -> u_dot_r: (N, 3) where column i is u_i . r
    u_dot_r = pos @ dirs.T  # (N, 3)
    q = 3.0 * (u_dot_r**2) + (r_norm**2)  # (N, 3)
    H = (scale / (r_norm**4)) * np.sqrt(q)

    return H[0] if is_single else H


def position_jacobian(
    position: np.ndarray,
    directions: np.ndarray | None = None,
    moment: float = 10000.0,
    c_m: float | None = None,
) -> np.ndarray:
    """Analytical position Jacobian J_r = dH/dr in R^(3x3).

    Row i: grad_r H_i = H_i * [(3*(u_i^T*r)*u_i + r) / q_i - 4*r / r^2]^T

    Parameters
    ----------
    position : ndarray of shape (3,)
        Sensor position vector r in meters.
    directions : ndarray of shape (3, 3), optional
        Unit moment directions. If None, nominal orthogonal axes I_3 are used.
    moment : float
        Dipole moment magnitude.
    c_m : float, optional
        Precomputed C_m constant.

    Returns
    -------
    Jr : ndarray of shape (3, 3)
        Jacobian matrix dH/dr evaluated at position.
    """
    r = np.asarray(position, dtype=float).ravel()
    if r.shape != (3,):
        raise ValueError(f"position must have shape (3,), got {r.shape}")

    if directions is None:
        dirs = np.eye(3)
    else:
        dirs = np.asarray(directions, dtype=float)

    r_norm = np.linalg.norm(r)
    r_sq = r_norm**2
    H = field_magnitudes(r, dirs, moment, c_m)

    Jr = np.zeros((3, 3), dtype=float)
    for i in range(3):
        u = dirs[i]
        u_dot_r = float(np.dot(u, r))
        q = 3.0 * (u_dot_r**2) + r_sq
        grad = H[i] * ((3.0 * u_dot_r * u + r) / q - 4.0 * r / r_sq)
        Jr[i, :] = grad

    return Jr


def angle_jacobian(
    position: np.ndarray,
    moment: float = 10000.0,
    c_m: float | None = None,
    angles_rad: np.ndarray | None = None,
) -> np.ndarray:
    """Analytical angular Jacobian J_alpha = dH/d_alpha in R^(3x6).

    Evaluated at alpha = 0 (nominal orthogonal axes) as specified in the manuscript.
    Row i has nonzero entries only for coil i's two angles:
        d H_1 / d alpha_1 = H_1 * (3*x*y) / q_1
        d H_1 / d alpha_2 = H_1 * (3*x*z) / q_1
        d H_2 / d alpha_3 = H_2 * (3*y*x) / q_2
        d H_2 / d alpha_4 = H_2 * (3*y*z) / q_2
        d H_3 / d alpha_5 = H_3 * (3*z*x) / q_3
        d H_3 / d alpha_6 = H_3 * (3*z*y) / q_3

    Parameters
    ----------
    position : ndarray of shape (3,)
        Position vector r in meters (nominally r_0).
    moment : float
        Dipole moment magnitude.
    c_m : float, optional
        Precomputed C_m constant.
    angles_rad : ndarray of shape (6,), optional
        If provided and not all zeros, exact derivatives for arbitrary alpha are used.

    Returns
    -------
    Ja : ndarray of shape (3, 6)
        Angular Jacobian matrix dH/d_alpha.
    """
    r = np.asarray(position, dtype=float).ravel()
    if r.shape != (3,):
        raise ValueError(f"position must have shape (3,), got {r.shape}")

    scale = get_cm(moment, c_m)
    r_norm = np.linalg.norm(r)
    r_sq = r_norm**2
    x, y, z = r

    if angles_rad is None or np.allclose(angles_rad, 0.0):
        H = field_magnitudes(r, np.eye(3), moment, scale)
        q1 = 3.0 * (x**2) + r_sq
        q2 = 3.0 * (y**2) + r_sq
        q3 = 3.0 * (z**2) + r_sq

        Ja = np.zeros((3, 6), dtype=float)
        Ja[0, 0] = H[0] * (3.0 * x * y) / q1
        Ja[0, 1] = H[0] * (3.0 * x * z) / q1
        Ja[1, 2] = H[1] * (3.0 * y * x) / q2
        Ja[1, 3] = H[1] * (3.0 * y * z) / q2
        Ja[2, 4] = H[2] * (3.0 * z * x) / q3
        Ja[2, 5] = H[2] * (3.0 * z * y) / q3
        return Ja

    # General alpha derivation
    a = np.asarray(angles_rad, dtype=float)
    a1, a2, a3, a4, a5, a6 = a
    dirs = moment_directions(a)
    H = field_magnitudes(r, dirs, moment, scale)

    # Partial derivatives d u_i / d alpha_j
    du1_da1 = np.array([-np.sin(a1) * np.cos(a2), np.cos(a1) * np.cos(a2), 0.0])
    du1_da2 = np.array([-np.cos(a1) * np.sin(a2), -np.sin(a1) * np.sin(a2), np.cos(a2)])

    du2_da3 = np.array([np.cos(a3) * np.cos(a4), -np.sin(a3) * np.cos(a4), 0.0])
    du2_da4 = np.array([-np.sin(a3) * np.sin(a4), -np.cos(a3) * np.sin(a4), np.cos(a4)])

    du3_da5 = np.array([np.cos(a5) * np.cos(a6), 0.0, -np.sin(a5) * np.cos(a6)])
    du3_da6 = np.array([-np.sin(a5) * np.sin(a6), np.cos(a6), -np.cos(a5) * np.sin(a6)])

    Ja = np.zeros((3, 6), dtype=float)
    for i, (du_a, du_b, col_a, col_b) in enumerate([
        (du1_da1, du1_da2, 0, 1),
        (du2_da3, du2_da4, 2, 3),
        (du3_da5, du3_da6, 4, 5),
    ]):
        u = dirs[i]
        u_dot_r = np.dot(u, r)
        q = 3.0 * (u_dot_r**2) + r_sq
        factor = (3.0 * u_dot_r * H[i]) / q
        Ja[i, col_a] = factor * np.dot(r, du_a)
        Ja[i, col_b] = factor * np.dot(r, du_b)

    return Ja


def zhang_analytical_localization(
    observed_magnitudes: np.ndarray,
    moment: float = 10000.0,
    c_m: float | None = None,
    octant: tuple[int, int, int] = (1, 1, 1),
) -> np.ndarray:
    """Zhang's analytical closed-form localization under the orthogonality assumption.

    Parameters
    ----------
    observed_magnitudes : array_like of shape (3,)
        [H_1, H_2, H_3] field moduli measured sequentially.
    moment : float
        Dipole moment magnitude.
    c_m : float, optional
        Precomputed C_m constant.
    octant : tuple of ints (+1 or -1)
        Sign of coordinates (sx, sy, sz).

    Returns
    -------
    r0 : ndarray of shape (3,)
        Analytical position estimate [x0, y0, z0] in meters.
    """
    h = np.asarray(observed_magnitudes, dtype=float).ravel()
    if h.shape != (3,):
        raise ValueError(f"observed_magnitudes must have shape (3,), got {h.shape}")

    scale = get_cm(moment, c_m)
    norm_h = np.linalg.norm(h)
    if norm_h < 1e-15:
        raise ValueError("Field magnitudes are identically zero.")

    s = norm_h**2
    # Eq. (8): r0 = [sqrt(6) * C_m / norm_h]^(1/3)
    r0 = (np.sqrt(6.0) * scale / norm_h) ** (1.0 / 3.0)

    # Eqs. (9)-(11): radicands with clamping for robustness to noise
    rad_x = max((5.0 * h[0] ** 2 - h[1] ** 2 - h[2] ** 2) / (3.0 * s), 0.0)
    rad_y = max((5.0 * h[1] ** 2 - h[0] ** 2 - h[2] ** 2) / (3.0 * s), 0.0)
    rad_z = max((5.0 * h[2] ** 2 - h[0] ** 2 - h[1] ** 2) / (3.0 * s), 0.0)

    sx, sy, sz = np.sign(octant)
    if sx == 0:
        sx = 1
    if sy == 0:
        sy = 1
    if sz == 0:
        sz = 1

    return np.array([sx * r0 * np.sqrt(rad_x), sy * r0 * np.sqrt(rad_y), sz * r0 * np.sqrt(rad_z)])


def select_best_octant(
    observed_magnitudes: np.ndarray,
    reference_position: np.ndarray,
    moment: float = 10000.0,
    c_m: float | None = None,
) -> np.ndarray:
    """Select the candidate Zhang solution closest to a known reference position."""
    h = np.asarray(observed_magnitudes, dtype=float)
    ref = np.asarray(reference_position, dtype=float)
    candidates = []
    distances = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                cand = zhang_analytical_localization(h, moment, c_m, octant=(sx, sy, sz))
                candidates.append(cand)
                distances.append(np.linalg.norm(cand - ref))
    return candidates[int(np.argmin(distances))]


def calibrate_misalignment_angles(
    r_true_list: list[np.ndarray] | np.ndarray,
    r_0_list: list[np.ndarray] | np.ndarray,
    moment: float = 10000.0,
    c_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray, float]:
    """First-order calibration of six coil misalignment angles from N known positions.

    Implements Eqs. (8)-(12) of the manuscript:
        Delta r_i = r_true,i - r_0,i
        A = [J_alpha,1; ...; J_alpha,N] in R^(3N x 6)
        b = [J_r,1 * Delta r_1; ...; J_r,N * Delta r_N] in R^(3N)
        hat_alpha = -A^dagger * b

    Both Jacobians are evaluated at (r_0,i, 0) as specified in the manuscript.

    Returns
    -------
    alpha_hat : ndarray of shape (6,)
        Estimated misalignment angles in radians.
    A : ndarray of shape (3N, 6)
        Stacked angular calibration matrix.
    b : ndarray of shape (3N,)
        Stacked position discrepancy vector.
    rank : int
        Numerical rank of A.
    singular_values : ndarray of shape (6,)
        Singular values of A.
    cond_num : float
        Condition number of A.
    """
    scale = get_cm(moment, c_m)
    r_true_arr = np.asarray(r_true_list, dtype=float)
    r_0_arr = np.asarray(r_0_list, dtype=float)

    n_points = len(r_true_arr)
    if n_points != len(r_0_arr):
        raise ValueError("r_true_list and r_0_list must have the same length.")

    a_blocks = []
    b_blocks = []

    for i in range(n_points):
        r_gt = r_true_arr[i]
        r_0 = r_0_arr[i]
        dr = r_gt - r_0

        ja_i = angle_jacobian(r_0, moment=moment, c_m=scale)
        jr_i = position_jacobian(r_0, directions=np.eye(3), moment=moment, c_m=scale)

        a_blocks.append(ja_i)
        b_blocks.append(jr_i @ dr)

    A = np.vstack(a_blocks)  # (3N, 6)
    b = np.concatenate(b_blocks)  # (3N,)

    # SVD of A
    u, s, vh = np.linalg.svd(A, full_matrices=False)
    rank = int(np.sum(s > 1e-12 * s[0]))
    cond_num = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")

    # Solve least squares hat_alpha = -A^dagger * b
    alpha_hat, _, _, _ = np.linalg.lstsq(A, -b, rcond=None)

    return alpha_hat, A, b, rank, s, cond_num


def correct_position(
    r_0: np.ndarray,
    alpha_hat: np.ndarray,
    moment: float = 10000.0,
    c_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the first-order position correction using calibrated angles.

    Implements Eqs. (13)-(14) of the manuscript:
        J_r * Delta hat_r = -J_alpha * hat_alpha
        hat_r = r_0 + Delta hat_r

    Evaluated at r_0 with nominal directions.

    Returns
    -------
    r_corrected : ndarray of shape (3,)
        Corrected position estimate hat_r.
    delta_r_hat : ndarray of shape (3,)
        Position correction vector Delta hat_r.
    """
    scale = get_cm(moment, c_m)
    r0 = np.asarray(r_0, dtype=float).ravel()
    a_hat = np.asarray(alpha_hat, dtype=float).ravel()

    ja = angle_jacobian(r0, moment=moment, c_m=scale)
    jr = position_jacobian(r0, directions=np.eye(3), moment=moment, c_m=scale)

    try:
        delta_r_hat = np.linalg.solve(jr, -ja @ a_hat)
    except np.linalg.LinAlgError:
        delta_r_hat, _, _, _ = np.linalg.lstsq(jr, -ja @ a_hat, rcond=1e-6)

    r_corrected = r0 + delta_r_hat
    return r_corrected, delta_r_hat
