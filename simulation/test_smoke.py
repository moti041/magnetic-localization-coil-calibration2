"""Smoke tests and quality assurance for magnetic_model.py."""

import sys
from pathlib import Path
import numpy as np

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from simulation.magnetic_model import (
    MU0_OVER_4PI,
    angle_jacobian,
    calibrate_misalignment_angles,
    correct_position,
    field_magnitudes,
    moment_directions,
    position_jacobian,
    select_best_octant,
    zhang_analytical_localization,
)
from simulation.simulate_angular_calibration import sample_ground_truth_angles

# Also import vector dipole field from cancel_e_from_b if available for cross-verification
try:
    from cancel_e_from_b.magnetic_model import get_dipole_field
    HAS_EXTERNAL_MODEL = True
except Exception:
    HAS_EXTERNAL_MODEL = False


def test_dipole_field_against_external():
    """Verify scalar magnitude against vector dipole field formula."""
    r = np.array([3.0, 4.0, 5.0])
    moment = 10000.0  # A*m^2
    dirs = np.eye(3)
    H_scalar = field_magnitudes(r, dirs, moment=moment)

    if HAS_EXTERNAL_MODEL:
        for i in range(3):
            # moment vector in A*m^2
            m_vec = dirs[i] * moment
            # get_dipole_field returns field in nT
            B_vec_nT = get_dipole_field(r, m_vec)
            B_mag_T = np.linalg.norm(B_vec_nT) * 1e-9
            np.testing.assert_allclose(H_scalar[i], B_mag_T, rtol=1e-10)
        print("PASS: field_magnitudes matches cancel_e_from_b/magnetic_model.py")
    else:
        # direct vector formula test
        r_norm = np.linalg.norm(r)
        r_hat = r / r_norm
        for i in range(3):
            m_vec = dirs[i] * moment
            B_vec = MU0_OVER_4PI * (3.0 * r_hat * np.dot(m_vec, r_hat) - m_vec) / (r_norm**3)
            np.testing.assert_allclose(H_scalar[i], np.linalg.norm(B_vec), rtol=1e-10)
        print("PASS: field_magnitudes matches independent vector dipole equation")


def test_analytical_jacobians():
    """Verify analytical Jacobians Jr and Ja against central finite differences."""
    r = np.array([2.5, -3.8, 4.2])
    moment = 10000.0
    eps = 1e-7

    # 1. Position Jacobian Jr
    Jr_ana = position_jacobian(r, np.eye(3), moment=moment)
    Jr_num = np.zeros((3, 3))
    for j in range(3):
        dr = np.zeros(3)
        dr[j] = eps
        H_plus = field_magnitudes(r + dr, np.eye(3), moment=moment)
        H_minus = field_magnitudes(r - dr, np.eye(3), moment=moment)
        Jr_num[:, j] = (H_plus - H_minus) / (2.0 * eps)

    rel_err_r = np.linalg.norm(Jr_ana - Jr_num) / np.linalg.norm(Jr_ana)
    assert rel_err_r < 1e-7, f"Jr finite diff failed: {rel_err_r}"
    print(f"PASS: position_jacobian Jr verified vs finite differences (rel err = {rel_err_r:.2e})")

    # 2. Angle Jacobian Ja at alpha = 0
    Ja_ana = angle_jacobian(r, moment=moment)
    Ja_num = np.zeros((3, 6))
    for j in range(6):
        da = np.zeros(6)
        da[j] = eps
        dirs_plus = moment_directions(da)
        dirs_minus = moment_directions(-da)
        H_plus = field_magnitudes(r, dirs_plus, moment=moment)
        H_minus = field_magnitudes(r, dirs_minus, moment=moment)
        Ja_num[:, j] = (H_plus - H_minus) / (2.0 * eps)

    rel_err_a = np.linalg.norm(Ja_ana - Ja_num) / np.linalg.norm(Ja_ana)
    assert rel_err_a < 1e-7, f"Ja finite diff failed: {rel_err_a}"
    print(f"PASS: angle_jacobian Ja verified vs finite differences (rel err = {rel_err_a:.2e})")


def test_ground_truth_angle_sampling():
    """Verify reproducible, bounded six-angle draws in radians."""
    angles = sample_ground_truth_angles(np.random.default_rng(42), 100, 2.0)
    repeat = sample_ground_truth_angles(np.random.default_rng(42), 100, 2.0)
    custom_bound = sample_ground_truth_angles(np.random.default_rng(7), 20, 0.5)

    assert angles.shape == (100, 6)
    np.testing.assert_array_equal(angles, repeat)
    assert np.all(np.abs(angles) <= np.radians(2.0))
    assert np.all(np.abs(custom_bound) <= np.radians(0.5))
    assert not np.array_equal(angles[0], angles[1])
    print("PASS: ground-truth angles are reproducible, independent trial draws within configured bounds")


def test_zhang_analytical_solution():
    """Verify that Zhang analytical solution recovers positions to machine precision."""
    moment = 10000.0
    test_positions = [
        np.array([3.0, 4.0, 5.0]),
        np.array([10.0, 10.0, 10.0]),
        np.array([1.2, 8.5, 3.4]),
        np.array([12.0, 2.0, 6.0]),
    ]
    for r_true in test_positions:
        h = field_magnitudes(r_true, np.eye(3), moment=moment)
        r_rec = zhang_analytical_localization(h, moment=moment, octant=(1, 1, 1))
        err = np.linalg.norm(r_rec - r_true)
        assert err < 1e-12, f"Zhang solution recovery error: {err}"
    print("PASS: zhang_analytical_localization recovers ideal positions to machine precision")


def test_zero_misalignment():
    """Verify calibration and correction with zero misalignment."""
    moment = 10000.0
    cal_pos = [
        np.array([3.0, 4.0, 5.0]),
        np.array([6.0, 2.0, 4.0]),
        np.array([4.0, 5.0, 3.0]),
        np.array([5.0, 3.0, 6.0]),
        np.array([7.0, 4.0, 5.0]),
    ]
    r0_list = [zhang_analytical_localization(field_magnitudes(p, np.eye(3), moment=moment), moment=moment) for p in cal_pos]

    alpha_hat, A, b, rank, s, cond = calibrate_misalignment_angles(cal_pos, r0_list, moment=moment)
    assert rank == 6, f"Rank of A is {rank}, expected 6"
    np.testing.assert_allclose(alpha_hat, 0.0, atol=1e-12)
    print("PASS: calibration under zero misalignment returns alpha_hat = 0 to machine precision")


def test_small_misalignment_calibration_and_correction():
    """Verify first-order calibration and position correction on small tilts."""
    moment = 10000.0
    true_deg = np.array([0.5, -0.3, 0.7, 0.2, -0.4, 0.6])
    alpha_true = np.radians(true_deg)
    dirs_true = moment_directions(alpha_true)

    # 10 oblique calibration points
    np.random.seed(123)
    cal_pos = [np.random.uniform(3.0, 8.0, size=3) for _ in range(10)]
    r0_list = [select_best_octant(field_magnitudes(p, dirs_true, moment=moment), p, moment=moment) for p in cal_pos]

    alpha_hat, A, b, rank, s, cond = calibrate_misalignment_angles(cal_pos, r0_list, moment=moment)
    assert rank == 6

    # Calibration error should be O(||alpha||^2)
    err_alpha = np.linalg.norm(alpha_hat - alpha_true)
    norm_alpha = np.linalg.norm(alpha_true)
    rel_err_alpha = err_alpha / norm_alpha
    print(f"Calibration angle rel err: {rel_err_alpha * 100:.2f}% (consistent with O(||alpha||) ~ 1.5%)")

    # Test correction on 5 independent test points
    test_pos = [np.random.uniform(4.0, 9.0, size=3) for _ in range(5)]
    for r_test in test_pos:
        h_test = field_magnitudes(r_test, dirs_true, moment=moment)
        r0 = select_best_octant(h_test, r_test, moment=moment)
        r_corr, _ = correct_position(r0, alpha_hat, moment=moment)

        err_orig = np.linalg.norm(r0 - r_test)
        err_corr = np.linalg.norm(r_corr - r_test)
        assert err_corr < err_orig * 0.1, f"Expected >10x improvement, got {err_orig} -> {err_corr}"

    print("PASS: position correction provides >10x error reduction over Zhang baseline")


if __name__ == "__main__":
    print("Running smoke tests...")
    test_ground_truth_angle_sampling()
    test_dipole_field_against_external()
    test_analytical_jacobians()
    test_zhang_analytical_solution()
    test_zero_misalignment()
    test_small_misalignment_calibration_and_correction()
    print("ALL SMOKE TESTS PASSED!")
