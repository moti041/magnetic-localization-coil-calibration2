"""Simulation of Independent Localization Performance and Practical Calibration Utility.

Implements Sections 13 & 14 of the specification:
- Independent test positions not used for calibration.
- Compared methods:
    1. Original Zhang analytical localization (orthogonal assumption).
    2. Proposed first-order correction with calibrated angles alpha_hat.
    3. Oracle first-order correction with true angles alpha_GT.
- Evaluates:
    - Position RMSE vs. coil misalignment magnitude.
    - Position RMSE vs. measurement SNR.
    - Localization improvement [%] map across (misalignment, SNR).
    - Trajectory evaluation on Zhang's benchmark line (x in [-10, 10] m, y=10, z=10).

Outputs figures (PDF & PNG) and tables (CSV & JSON) in simulation/results/.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from simulation.magnetic_model import (
    angle_jacobian,
    calibrate_misalignment_angles,
    correct_position,
    field_magnitudes,
    moment_directions,
    position_jacobian,
    select_best_octant,
    zhang_analytical_localization,
)
from simulation.simulate_angular_calibration import (
    generate_nested_positions,
    sample_ground_truth_angles,
)

CONFIG_PATH = SCRIPT_DIR / "simulation_config.json"
RESULTS_DIR = SCRIPT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
RAW_DIR = RESULTS_DIR / "raw"


def safe_savefig(fig, path_base: Path):
    """Save both PNG and PDF, gracefully handling locked PDF viewers."""
    fig.savefig(path_base.with_suffix(".png"), dpi=300)
    try:
        fig.savefig(path_base.with_suffix(".pdf"))
    except PermissionError:
        try:
            fig.savefig(path_base.with_name(path_base.stem + "_latest.pdf"))
        except Exception:
            pass
    plt.close(fig)


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_localization_experiments():
    print("=== STARTING INDEPENDENT LOCALIZATION SIMULATION ===")
    config = load_config()
    seed = config.get("random_seed", 42)
    rng = np.random.default_rng(seed)

    phys = config["physical_parameters"]
    moment = phys["moment_magnitude_A_m2"]
    c_m = phys["C_m_T_m3"]
    b_ref = phys["B_ref_Tesla"]
    r_range = tuple(phys["calibration_distance_range_m"])

    loc_cfg = config["localization_experiment"]
    n_cal = loc_cfg["N_cal"]
    n_test = loc_cfg["N_test"]
    mc_trials = loc_cfg["mc_trials"]
    snr_list = loc_cfg["snr_db_list"]
    misalign_list = loc_cfg["misalignment_deg_list"]

    base_pattern = np.array([0.5, -0.3, 0.7, 0.2, -0.4, 0.6])
    norm_pattern = base_pattern / np.max(np.abs(base_pattern))

    # Generate fixed calibration positions in 3D volume
    cal_pos = np.zeros((n_cal, 3))
    for i in range(n_cal):
        theta = rng.uniform(np.radians(25.0), np.radians(65.0))
        phi = rng.uniform(np.radians(25.0), np.radians(65.0))
        dist = rng.uniform(r_range[0], r_range[1])
        cal_pos[i] = [
            dist * np.sin(theta) * np.cos(phi),
            dist * np.sin(theta) * np.sin(phi),
            dist * np.cos(theta),
        ]

    # Generate independent test positions in 3D volume (positive octant)
    test_pos = np.zeros((n_test, 3))
    for i in range(n_test):
        theta = rng.uniform(np.radians(20.0), np.radians(70.0))
        phi = rng.uniform(np.radians(20.0), np.radians(70.0))
        dist = rng.uniform(r_range[0], r_range[1])
        test_pos[i] = [
            dist * np.sin(theta) * np.cos(phi),
            dist * np.sin(theta) * np.sin(phi),
            dist * np.cos(theta),
        ]

    # ------------------------------------------------------------------------
    # 1. Localization Error vs Misalignment Magnitude (Noise-free and Noisy)
    # ------------------------------------------------------------------------
    print("--- 1. Evaluating Position RMSE vs. Misalignment Magnitude ---")
    fixed_snr = 60  # dB
    sigma_fixed = b_ref * (10.0 ** (-fixed_snr / 20.0))

    err_zhang_nf = []
    err_prop_nf = []
    err_oracle_nf = []

    err_zhang_noisy = []
    err_prop_noisy = []
    err_oracle_noisy = []

    for max_deg in misalign_list:
        true_angles_deg = max_deg * norm_pattern
        true_angles_rad = np.radians(true_angles_deg)
        dirs_true = moment_directions(true_angles_rad)

        # Calibration stage (noise-free)
        h_cal_nf = field_magnitudes(cal_pos, dirs_true, moment, c_m)
        r0_cal_nf = [select_best_octant(h_cal_nf[i], cal_pos[i], moment, c_m) for i in range(n_cal)]
        alpha_hat_nf, _, _, _, _, _ = calibrate_misalignment_angles(cal_pos, r0_cal_nf, moment, c_m)

        # Test stage (noise-free)
        h_test_nf = field_magnitudes(test_pos, dirs_true, moment, c_m)
        z_errs, p_errs, o_errs = [], [], []
        for i in range(n_test):
            r_gt = test_pos[i]
            r0 = select_best_octant(h_test_nf[i], r_gt, moment, c_m)
            r_corr, _ = correct_position(r0, alpha_hat_nf, moment, c_m)
            r_oracle, _ = correct_position(r0, true_angles_rad, moment, c_m)

            z_errs.append(np.sum((r0 - r_gt) ** 2))
            p_errs.append(np.sum((r_corr - r_gt) ** 2))
            o_errs.append(np.sum((r_oracle - r_gt) ** 2))

        err_zhang_nf.append(np.sqrt(np.mean(z_errs)))
        err_prop_nf.append(np.sqrt(np.mean(p_errs)))
        err_oracle_nf.append(np.sqrt(np.mean(o_errs)))

        # Test stage with noise (MC trials)
        z_noisy_mc, p_noisy_mc, o_noisy_mc = [], [], []
        mc_eval = 40
        for _ in range(mc_eval):
            # Noisy calibration
            noise_cal = rng.normal(0.0, sigma_fixed, size=h_cal_nf.shape)
            h_cal_n = np.abs(h_cal_nf + noise_cal)
            r0_cal_n = [select_best_octant(h_cal_n[i], cal_pos[i], moment, c_m) for i in range(n_cal)]
            alpha_hat_n, _, _, _, _, _ = calibrate_misalignment_angles(cal_pos, r0_cal_n, moment, c_m)

            # Noisy test measurements
            noise_test = rng.normal(0.0, sigma_fixed, size=h_test_nf.shape)
            h_test_n = np.abs(h_test_nf + noise_test)

            for i in range(n_test):
                r_gt = test_pos[i]
                r0 = select_best_octant(h_test_n[i], r_gt, moment, c_m)
                r_corr, _ = correct_position(r0, alpha_hat_n, moment, c_m)
                r_oracle, _ = correct_position(r0, true_angles_rad, moment, c_m)

                z_noisy_mc.append(np.sum((r0 - r_gt) ** 2))
                p_noisy_mc.append(np.sum((r_corr - r_gt) ** 2))
                o_noisy_mc.append(np.sum((r_oracle - r_gt) ** 2))

        err_zhang_noisy.append(np.sqrt(np.mean(z_noisy_mc)))
        err_prop_noisy.append(np.sqrt(np.mean(p_noisy_mc)))
        err_oracle_noisy.append(np.sqrt(np.mean(o_noisy_mc)))

    # Fit slope for Zhang and Proposed in noise-free log-log space
    log_mis = np.log10(np.radians(misalign_list))
    slope_z, _ = np.polyfit(log_mis, np.log10(err_zhang_nf), 1)
    slope_p, _ = np.polyfit(log_mis, np.log10(err_prop_nf), 1)
    print(f"Noise-free Position Error Slope: Zhang = {slope_z:.2f} (Theory: 1.00), Proposed = {slope_p:.2f} (Theory: 2.00)")

    # Save Figure L1: Position RMSE vs Misalignment
    plt.figure(figsize=(8, 5.5))
    plt.loglog(misalign_list, err_zhang_nf, "k^--", lw=1.8, label=f"Zhang (Noise-Free, slope={slope_z:.2f})")
    plt.loglog(misalign_list, err_prop_nf, "bo-", lw=2, label=f"Proposed Calibrated (Noise-Free, slope={slope_p:.2f})")
    plt.loglog(misalign_list, err_oracle_nf, "g*:", lw=1.8, label="Oracle (Noise-Free)")

    plt.loglog(misalign_list, err_zhang_noisy, "k^-", lw=1.5, alpha=0.6, label=f"Zhang ({fixed_snr} dB)")
    plt.loglog(misalign_list, err_prop_noisy, "ro-", lw=2, label=f"Proposed Calibrated ({fixed_snr} dB)")
    plt.loglog(misalign_list, err_oracle_noisy, "g*-", lw=1.5, alpha=0.6, label=f"Oracle ({fixed_snr} dB)")

    plt.xlabel("Maximum Coil Angular Misalignment [deg]", fontsize=11)
    plt.ylabel("Position RMSE [m]", fontsize=11)
    plt.title("Position RMSE vs. Coil Misalignment Magnitude", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    safe_savefig(plt.gcf(), FIG_DIR / "fig_loc1_rmse_vs_misalignment")

    # ------------------------------------------------------------------------
    # 2. Localization Error vs SNR (at fixed misalignment = 1.0 deg)
    # ------------------------------------------------------------------------
    print("--- 2. Evaluating Position RMSE vs. Measurement SNR ---")
    fixed_misalign = 1.0  # deg
    true_angles_rad = np.radians(fixed_misalign * norm_pattern)
    dirs_true = moment_directions(true_angles_rad)

    h_cal_nf = field_magnitudes(cal_pos, dirs_true, moment, c_m)
    h_test_nf = field_magnitudes(test_pos, dirs_true, moment, c_m)

    err_z_snr = []
    err_p_snr = []
    err_o_snr = []

    for snr in snr_list:
        sigma_s = b_ref * (10.0 ** (-snr / 20.0))
        z_mc, p_mc, o_mc = [], [], []

        mc_eval = 40
        for _ in range(mc_eval):
            noise_cal = rng.normal(0.0, sigma_s, size=h_cal_nf.shape)
            h_cal_n = np.abs(h_cal_nf + noise_cal)
            r0_cal_n = [select_best_octant(h_cal_n[i], cal_pos[i], moment, c_m) for i in range(n_cal)]
            alpha_hat_n, _, _, _, _, _ = calibrate_misalignment_angles(cal_pos, r0_cal_n, moment, c_m)

            noise_test = rng.normal(0.0, sigma_s, size=h_test_nf.shape)
            h_test_n = np.abs(h_test_nf + noise_test)

            for i in range(n_test):
                r_gt = test_pos[i]
                r0 = select_best_octant(h_test_n[i], r_gt, moment, c_m)
                r_corr, _ = correct_position(r0, alpha_hat_n, moment, c_m)
                r_oracle, _ = correct_position(r0, true_angles_rad, moment, c_m)

                z_mc.append(np.sum((r0 - r_gt) ** 2))
                p_mc.append(np.sum((r_corr - r_gt) ** 2))
                o_mc.append(np.sum((r_oracle - r_gt) ** 2))

        err_z_snr.append(np.sqrt(np.mean(z_mc)))
        err_p_snr.append(np.sqrt(np.mean(p_mc)))
        err_o_snr.append(np.sqrt(np.mean(o_mc)))

    # Save Figure L2: Position RMSE vs SNR
    plt.figure(figsize=(8, 5.5))
    plt.semilogy(snr_list, err_z_snr, "k^--", lw=2, label="Original Zhang (Saturates at Misalignment Bias)")
    plt.semilogy(snr_list, err_p_snr, "ro-", lw=2.2, label="Proposed Calibrated Method (Z+1)")
    plt.semilogy(snr_list, err_o_snr, "g*:", lw=2, label="Oracle (True Misalignment Known)")

    plt.xlabel("Measurement SNR [dB]", fontsize=11)
    plt.ylabel("Position RMSE [m]", fontsize=11)
    plt.title(f"Position RMSE vs. Measurement SNR (Misalignment = {fixed_misalign}$^\\circ$)", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    safe_savefig(plt.gcf(), FIG_DIR / "fig_loc2_rmse_vs_snr")

    # ------------------------------------------------------------------------
    # 3. 2D Performance Map: Improvement [%] vs (Misalignment, SNR)
    # ------------------------------------------------------------------------
    print("--- 3. Generating 2D Performance Map (Misalignment vs. SNR) ---")
    map_misalign = np.array([0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0])
    map_snr = np.array([20, 30, 40, 50, 60, 70, 80])
    improvement_grid = np.zeros((len(map_snr), len(map_misalign)))

    for i_snr, snr in enumerate(map_snr):
        sigma_s = b_ref * (10.0 ** (-snr / 20.0))
        for i_mis, mis_deg in enumerate(map_misalign):
            true_a_rad = np.radians(mis_deg * norm_pattern)
            d_true = moment_directions(true_a_rad)

            h_c = field_magnitudes(cal_pos, d_true, moment, c_m)
            h_t = field_magnitudes(test_pos, d_true, moment, c_m)

            z_sq, p_sq = [], []
            for _ in range(50):  # 50 MC trials per cell for smooth heatmap
                n_c = rng.normal(0.0, sigma_s, size=h_c.shape)
                r0_c = [select_best_octant(np.abs(h_c[j] + n_c[j]), cal_pos[j], moment, c_m) for j in range(n_cal)]
                a_hat, _, _, _, _, _ = calibrate_misalignment_angles(cal_pos, r0_c, moment, c_m)

                n_t = rng.normal(0.0, sigma_s, size=h_t.shape)
                for j in range(n_test):
                    r_gt = test_pos[j]
                    r0 = select_best_octant(np.abs(h_t[j] + n_t[j]), r_gt, moment, c_m)
                    r_corr, _ = correct_position(r0, a_hat, moment, c_m)

                    z_sq.append(np.sum((r0 - r_gt) ** 2))
                    p_sq.append(np.sum((r_corr - r_gt) ** 2))

            rmse_z = np.sqrt(np.mean(z_sq))
            rmse_p = np.sqrt(np.mean(p_sq))
            pct_imp = 100.0 * (1.0 - rmse_p / rmse_z)
            improvement_grid[i_snr, i_mis] = pct_imp

    # Save Figure L3: 2D Performance Map
    plt.figure(figsize=(8, 6))
    X, Y = np.meshgrid(map_misalign, map_snr)
    levels = np.linspace(-10, 100, 23)
    cp = plt.contourf(X, Y, improvement_grid, levels=levels, cmap="RdYlGn", extend="both")
    cbar = plt.colorbar(cp)
    cbar.set_label("Localization RMSE Improvement over Zhang [%]", fontsize=11)

    # Add contour line for 0% (boundary of usefulness) and 50%
    cs = plt.contour(X, Y, improvement_grid, levels=[0.0, 50.0, 80.0], colors=["black", "blue", "purple"], linewidths=[2, 1.5, 1.5])
    plt.clabel(cs, inline=True, fmt="%1.0f%%", fontsize=9)

    plt.xscale("log")
    plt.xlabel("Coil Angular Misalignment [deg]", fontsize=11)
    plt.ylabel("Measurement SNR [dB]", fontsize=11)
    plt.title("2D Utility Map: Localization Improvement [%] vs. (Misalignment, SNR)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    safe_savefig(plt.gcf(), FIG_DIR / "fig_loc3_utility_map")

    # ------------------------------------------------------------------------
    # 4. Trajectory Evaluation on Zhang's Benchmark Line
    # ------------------------------------------------------------------------
    print("--- 4. Evaluating on Zhang Benchmark Line ---")
    bench_cfg = loc_cfg["zhang_benchmark_line"]
    x_pts = np.linspace(bench_cfg["x_range"][0], bench_cfg["x_range"][1], bench_cfg["n_points"])
    y_fixed = bench_cfg["y"]
    z_fixed = bench_cfg["z"]

    line_positions = np.column_stack([x_pts, np.full_like(x_pts, y_fixed), np.full_like(x_pts, z_fixed)])
    line_misalign = 1.0  # deg
    true_a_rad = np.radians(line_misalign * norm_pattern)
    d_true = moment_directions(true_a_rad)

    # Calibrate with 60 dB noise
    sigma_60 = b_ref * (10.0 ** (-60 / 20.0))
    h_c = field_magnitudes(cal_pos, d_true, moment, c_m)
    n_c = rng.normal(0.0, sigma_60, size=h_c.shape)
    r0_c = [select_best_octant(np.abs(h_c[j] + n_c[j]), cal_pos[j], moment, c_m) for j in range(n_cal)]
    a_hat_line, _, _, _, _, _ = calibrate_misalignment_angles(cal_pos, r0_c, moment, c_m)

    # Evaluate along the line
    err_z_line = []
    err_p_line = []
    err_o_line = []

    for p in line_positions:
        h_line = field_magnitudes(p, d_true, moment, c_m)
        r0 = select_best_octant(h_line, p, moment, c_m)
        r_corr, _ = correct_position(r0, a_hat_line, moment, c_m)
        r_oracle, _ = correct_position(r0, true_a_rad, moment, c_m)

        err_z_line.append(np.linalg.norm(r0 - p))
        err_p_line.append(np.linalg.norm(r_corr - p))
        err_o_line.append(np.linalg.norm(r_oracle - p))

    # Save Figure L4: Benchmark line error
    plt.figure(figsize=(8, 5))
    plt.plot(x_pts, np.array(err_z_line) * 1000.0, "k^--", lw=2, label="Original Zhang Method")
    plt.plot(x_pts, np.array(err_p_line) * 1000.0, "ro-", lw=2.2, label="Proposed Calibrated Method (Z+1)")
    plt.plot(x_pts, np.array(err_o_line) * 1000.0, "g*-", lw=1.8, label="Oracle (True Misalignment Known)")

    plt.xlabel("Sensor Coordinate $x$ [m] along benchmark line ($y=z=10$ m)", fontsize=11)
    plt.ylabel("Localization Error [mm]", fontsize=11)
    plt.title(f"Localization Error on Zhang Benchmark Line ({line_misalign}$^\\circ$ Misalignment)", fontsize=12, fontweight="bold")
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    safe_savefig(plt.gcf(), FIG_DIR / "fig_loc4_benchmark_line")

    # Save table of benchmark line
    table_bench = TABLE_DIR / "table_loc_benchmark_line.csv"
    with open(table_bench, "w", encoding="utf-8") as f:
        f.write("x_m,y_m,z_m,Zhang_err_mm,Proposed_err_mm,Oracle_err_mm,Improvement_pct\n")
        for i in range(len(x_pts)):
            ez_mm = err_z_line[i] * 1000.0
            ep_mm = err_p_line[i] * 1000.0
            eo_mm = err_o_line[i] * 1000.0
            imp = 100.0 * (1.0 - ep_mm / ez_mm)
            f.write(f"{x_pts[i]:.2f},{y_fixed:.2f},{z_fixed:.2f},{ez_mm:.2f},{ep_mm:.2f},{eo_mm:.2f},{imp:.1f}\n")

    # Save raw JSON results
    results = {
        "misalign_list_deg": misalign_list,
        "err_zhang_nf": err_zhang_nf,
        "err_prop_nf": err_prop_nf,
        "err_oracle_nf": err_oracle_nf,
        "err_zhang_noisy_60dB": err_zhang_noisy,
        "err_prop_noisy_60dB": err_prop_noisy,
        "err_oracle_noisy_60dB": err_oracle_noisy,
        "slope_zhang": float(slope_z),
        "slope_proposed": float(slope_p),
        "snr_list_dB": snr_list,
        "err_zhang_vs_snr": err_z_snr,
        "err_prop_vs_snr": err_p_snr,
        "err_oracle_vs_snr": err_o_snr,
    }
    with open(RAW_DIR / "localization_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("=== LOCALIZATION SIMULATIONS COMPLETE! ===")


def _positive_octant_positions(n_positions, distance_range, rng):
    """Independent positive-octant positions, disjoint from any other draw."""
    return generate_nested_positions(n_positions, "volume", distance_range, rng)


def run_letter_localization_vs_snr(config: dict | None = None, rng: np.random.Generator | None = None) -> dict:
    """Relative position RMSE versus localization SNR after noise-free calibration.

    Calibration is noise-free, representing the coherent-integration limit.
    Both localization methods receive the same ground truth, test positions,
    and measurement-noise realizations.
    """
    if config is None:
        config = load_config()
    if rng is None:
        rng = np.random.default_rng(config.get("random_seed", 42))

    phys = config["physical_parameters"]
    exp_cfg = config["letter_localization"]
    moment = phys["moment_magnitude_A_m2"]
    c_m = phys["C_m_T_m3"]
    b_ref = phys["B_ref_Tesla"]
    r_range = tuple(phys["calibration_distance_range_m"])
    n_cal = int(exp_cfg["N_cal"])
    n_test = int(exp_cfg["N_test"])
    mc_trials = int(exp_cfg["mc_trials"])
    snr_list = [int(snr) for snr in exp_cfg["snr_db_list"]]
    max_angle_deg = float(exp_cfg.get("max_ground_truth_angle_deg", 2.0))

    trial_angles = sample_ground_truth_angles(rng, mc_trials, max_angle_deg)
    sq_zhang = np.zeros((mc_trials, len(snr_list)))
    sq_corrected = np.zeros((mc_trials, len(snr_list)))
    ranks = []
    calibration_rel_errors = []

    for trial, alpha_true in enumerate(trial_angles):
        cal_pos = _positive_octant_positions(n_cal, r_range, rng)
        test_pos = _positive_octant_positions(n_test, r_range, rng)
        dirs_true = moment_directions(alpha_true)
        h_cal = field_magnitudes(cal_pos, dirs_true, moment, c_m)
        r0_cal = [
            select_best_octant(h_cal[i], cal_pos[i], moment, c_m)
            for i in range(n_cal)
        ]
        alpha_hat, _, _, rank, _, _ = calibrate_misalignment_angles(
            cal_pos, r0_cal, moment, c_m
        )
        ranks.append(int(rank))
        calibration_rel_errors.append(
            float(np.linalg.norm(alpha_hat - alpha_true) / np.linalg.norm(alpha_true))
        )

        h_test = field_magnitudes(test_pos, dirs_true, moment, c_m)
        for snr_index, snr in enumerate(snr_list):
            sigma_s = b_ref * (10.0 ** (-snr / 20.0))
            h_noisy = np.abs(h_test + rng.normal(0.0, sigma_s, size=h_test.shape))
            zhang_errors = []
            corrected_errors = []
            for i in range(n_test):
                r_gt = test_pos[i]
                # Positive-octant workspace constraint; do not use r_gt to choose the branch.
                r0 = zhang_analytical_localization(h_noisy[i], moment, c_m, octant=(1, 1, 1))
                r_corr, _ = correct_position(r0, alpha_hat, moment, c_m)
                r_norm = np.linalg.norm(r_gt)
                zhang_errors.append(np.linalg.norm(r0 - r_gt) / r_norm)
                corrected_errors.append(np.linalg.norm(r_corr - r_gt) / r_norm)
            sq_zhang[trial, snr_index] = np.mean(np.square(zhang_errors))
            sq_corrected[trial, snr_index] = np.mean(np.square(corrected_errors))
            if (trial + 1) % 25 == 0:
                print(f"completed {trial + 1}/{mc_trials} trials", flush=True)

    zhang_rmse = 100.0 * np.sqrt(np.mean(sq_zhang, axis=0))
    corrected_rmse = 100.0 * np.sqrt(np.mean(sq_corrected, axis=0))
    results = {
        "snr_db": snr_list,
        "N_cal": n_cal,
        "N_test": n_test,
        "mc_trials": mc_trials,
        "max_ground_truth_angle_deg": max_angle_deg,
        "calibration": "noise_free",
        "minimum_calibration_rank": int(min(ranks)),
        "calibration_relative_rmse_pct": float(
            100.0 * np.sqrt(np.mean(np.square(calibration_rel_errors)))
        ),
        "zhang_relative_rmse_pct": zhang_rmse.tolist(),
        "corrected_relative_rmse_pct": corrected_rmse.tolist(),
        "reduction_pct": (100.0 * (1.0 - corrected_rmse / zhang_rmse)).tolist(),
    }
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAW_DIR / "letter_localization_vs_snr.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(snr_list, zhang_rmse, "o-", color="#d62728", lw=2.0, label="Original Zhang")
    ax.plot(
        snr_list,
        corrected_rmse,
        "o-",
        color="#2ca02c",
        lw=2.0,
        label="Proposed correction",
    )
    ax.set_xlabel(r"Localization SNR [dB]")
    ax.set_ylabel(r"Relative position RMSE [%]")
    ax.set_xticks(snr_list)
    ax.grid(True, ls="--", alpha=0.45)
    ax.legend(frameon=False)
    fig.tight_layout()
    safe_savefig(fig, FIG_DIR / "fig_letter_localization_vs_snr")
    print("Saved fig_letter_localization_vs_snr")
    print(json.dumps({k: results[k] for k in (
        "zhang_relative_rmse_pct",
        "corrected_relative_rmse_pct",
        "reduction_pct",
        "minimum_calibration_rank",
        "calibration_relative_rmse_pct",
    )}, indent=2))
    return results


if __name__ == "__main__":
    run_localization_experiments()
