"""Simulation of Angular Calibration for Almost-Orthogonal Coils.

Executes Experiments A, B, C, and D:
- Experiment A: Angular calibration accuracy versus SNR (with analytical covariance comparison)
- Experiment B: Angular calibration accuracy versus coil misalignment magnitude
- Experiment C: Number and spatial geometry of calibration positions (rank, condition, RMSE)
- Experiment D: Noise-free validation of the first-order approximation order O(||alpha||^2)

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
    field_magnitudes,
    moment_directions,
    position_jacobian,
    select_best_octant,
    zhang_analytical_localization,
)

CONFIG_PATH = SCRIPT_DIR / "simulation_config.json"
RESULTS_DIR = SCRIPT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
RAW_DIR = RESULTS_DIR / "raw"

for d in (FIG_DIR, TABLE_DIR, RAW_DIR):
    d.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def sample_ground_truth_angles(
    rng: np.random.Generator,
    n_trials: int,
    max_angle_deg: float = 2.0,
) -> np.ndarray:
    """Draw independent six-angle ground truths in radians for each trial."""
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    if not np.isfinite(max_angle_deg) or max_angle_deg <= 0.0:
        raise ValueError("max_angle_deg must be finite and positive")

    max_angle_rad = np.radians(max_angle_deg)
    return rng.uniform(-max_angle_rad, max_angle_rad, size=(n_trials, 6))


def generate_nested_positions(n_max: int, geometry: str, distance_range: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Generate nested position sets for fair comparison across N."""
    r_min, r_max = distance_range
    positions = np.zeros((n_max, 3))

    if geometry == "line":
        # Positions along a single line
        t = np.linspace(0.1, 1.0, n_max)
        direction = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        dist = r_min + t * (r_max - r_min)
        positions = dist[:, None] * direction[None, :]

    elif geometry == "plane":
        # Positions on a plane x + y + z = d (oblique)
        # Using two basis vectors on the plane
        u = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
        v = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
        n_plane = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        center = 0.5 * (r_min + r_max) * n_plane

        for i in range(n_max):
            r_plane = rng.uniform(-0.5 * (r_max - r_min), 0.5 * (r_max - r_min), size=2)
            p = center + r_plane[0] * u + r_plane[1] * v
            # Ensure in positive octant and within distance bounds
            p = np.abs(p)
            norm_p = np.linalg.norm(p)
            if norm_p < r_min:
                p = p * (r_min / norm_p)
            elif norm_p > r_max:
                p = p * (r_max / norm_p)
            positions[i] = p

    elif geometry == "volume":
        # Oblique 3D distribution in positive octant
        for i in range(n_max):
            # random direction in positive octant avoiding axes
            theta = rng.uniform(np.radians(25.0), np.radians(65.0))
            phi = rng.uniform(np.radians(25.0), np.radians(65.0))
            dist = rng.uniform(r_min, r_max)
            x = dist * np.sin(theta) * np.cos(phi)
            y = dist * np.sin(theta) * np.sin(phi)
            z = dist * np.cos(theta)
            positions[i] = np.array([x, y, z])

    else:
        raise ValueError(f"Unknown geometry: {geometry}")

    return positions


def run_experiment_a(config: dict, rng: np.random.Generator) -> dict:
    """Experiment A: Angular calibration accuracy versus SNR."""
    print("--- Running Experiment A: Accuracy vs SNR ---")
    phys = config["physical_parameters"]
    exp_cfg = config["experiment_A"]
    moment = phys["moment_magnitude_A_m2"]
    c_m = phys["C_m_T_m3"]
    b_ref = phys["B_ref_Tesla"]
    r_range = tuple(phys["calibration_distance_range_m"])

    snr_list = exp_cfg["snr_db_list"]
    n_cal_list = exp_cfg["N_cal_list"]
    mc_trials = exp_cfg["mc_trials"]
    max_angle_deg = exp_cfg.get("max_ground_truth_angle_deg", 2.0)
    trial_angles_rad = sample_ground_truth_angles(rng, mc_trials, max_angle_deg)

    # Generate maximum required positions
    max_n = max(n_cal_list)
    nested_pos = generate_nested_positions(max_n, "volume", r_range, rng)

    results = {
        "snr_db": snr_list,
        "n_cal": n_cal_list,
        "mc_trials": mc_trials,
        "relative_rmse_pct": {},
        "predicted_relative_rmse_pct": {},
        "noise_free_relative_error_pct": {},
        "noise_free_validation": {},
        "sigma_nT": {},
        "max_ground_truth_angle_deg": max_angle_deg,
        "ground_truth_angles_deg": np.degrees(trial_angles_rad).tolist(),
    }

    # Each trial's angles remain fixed across all positions, N values, and SNRs.
    for n in n_cal_list:
        pos_n = nested_pos[:n]
        trial_data = []
        noise_free_sq_errors = []
        relative_covariance_traces = []
        ranks = []
        condition_numbers = []
        forward_relative_residuals = []
        normal_equation_relative_residuals = []

        for true_rad in trial_angles_rad:
            norm_true = np.linalg.norm(true_rad)
            if norm_true == 0.0:
                raise ValueError("Relative angular error is undefined for zero ground truth")

            dirs_true = moment_directions(true_rad)
            h_true = field_magnitudes(pos_n, dirs_true, moment, c_m)
            r0_noiseless = [
                select_best_octant(h_true[i], pos_n[i], moment, c_m)
                for i in range(n)
            ]
            if not np.all(np.asarray(r0_noiseless) > 0.0):
                raise RuntimeError(
                    f"Noise-free calibration selected an invalid branch for N={n}"
                )

            r0_noiseless_array = np.asarray(r0_noiseless)
            h_reconstructed = field_magnitudes(
                r0_noiseless_array, np.eye(3), moment, c_m
            )
            forward_relative_residuals.append(
                np.linalg.norm(h_reconstructed - h_true) / np.linalg.norm(h_true)
            )

            alpha_hat, A_nom, b_nom, rank, _, cond = calibrate_misalignment_angles(
                pos_n, r0_noiseless, moment, c_m
            )
            if rank != 6 or not np.isfinite(cond):
                raise np.linalg.LinAlgError(
                    f"Noise-free calibration matrix is rank deficient for N={n}"
                )
            ranks.append(rank)
            condition_numbers.append(cond)

            residual = A_nom @ alpha_hat + b_nom
            a_norm = np.linalg.norm(A_nom, ord=2)
            normal_scale = a_norm * (
                a_norm * np.linalg.norm(alpha_hat) + np.linalg.norm(b_nom)
            )
            normal_equation_relative_residuals.append(
                np.linalg.norm(A_nom.T @ residual)
                / max(normal_scale, np.finfo(float).tiny)
            )

            e_rel = np.linalg.norm(alpha_hat - true_rad) / norm_true
            noise_free_sq_errors.append(e_rel**2)

            # Retain the covariance comparison, normalized by each trial's GT.
            ata_inv = np.linalg.inv(A_nom.T @ A_nom)
            relative_covariance_traces.append(np.trace(ata_inv) / norm_true**2)
            trial_data.append((true_rad, h_true, norm_true))

        noise_free_rmse_pct = 100.0 * np.sqrt(np.mean(noise_free_sq_errors))
        results["noise_free_relative_error_pct"][str(n)] = float(noise_free_rmse_pct)
        results["noise_free_validation"][str(n)] = {
            "minimum_rank": min(ranks),
            "maximum_condition_number": float(max(condition_numbers)),
            "wrong_branch_count": 0,
            "maximum_forward_relative_residual": float(
                max(forward_relative_residuals)
            ),
            "maximum_normal_equation_relative_residual": float(
                max(normal_equation_relative_residuals)
            ),
        }
        print(
            f"Noise-free N={n}: Relative angular RMSE = {noise_free_rmse_pct:.5f}%, "
            f"rank={min(ranks)}, max condition={max(condition_numbers):.2f}"
        )

        rmse_list = []
        pred_list = []
        for snr in snr_list:
            sigma_s = b_ref * (10.0 ** (-snr / 20.0))
            results["sigma_nT"][str(snr)] = float(sigma_s * 1e9)
            pred_rel_rmse_pct = (
                100.0
                * sigma_s
                * np.sqrt(np.mean(relative_covariance_traces))
            )
            pred_list.append(float(pred_rel_rmse_pct))

            sq_errs = []
            for true_rad, h_true, norm_true in trial_data:
                noise = rng.normal(0.0, sigma_s, size=h_true.shape)
                h_noisy = np.abs(h_true + noise)
                # Compute r0 with noisy measurements
                r0_noisy = [select_best_octant(h_noisy[i], pos_n[i], moment, c_m) for i in range(n)]
                alpha_hat, _, _, _, _, _ = calibrate_misalignment_angles(pos_n, r0_noisy, moment, c_m)

                e_rel = np.linalg.norm(alpha_hat - true_rad) / norm_true
                sq_errs.append(e_rel**2)

            rel_rmse_pct = 100.0 * np.sqrt(np.mean(sq_errs))
            rmse_list.append(float(rel_rmse_pct))

        results["relative_rmse_pct"][str(n)] = rmse_list
        results["predicted_relative_rmse_pct"][str(n)] = pred_list

    # Save raw results
    with open(RAW_DIR / "experiment_a_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot Figure A: Angular Calibration RMSE vs Measurement SNR
    plt.figure(figsize=(8, 5.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for idx, n in enumerate(n_cal_list):
        c = colors[idx % len(colors)]
        plt.semilogy(snr_list, results["relative_rmse_pct"][str(n)], "o-", color=c, lw=2, label=f"N = {n} (Monte Carlo)")
        #plt.semilogy(snr_list, results["predicted_relative_rmse_pct"][str(n)], "--", color=c, alpha=0.6, label=f"N = {n} (Linear Covariance)")
        # Horizontal line for noise-free limit
        nf_val = results["noise_free_relative_error_pct"][str(n)]
        plt.axhline(nf_val, color=c, linestyle=":", alpha=0.4)

    plt.xlabel("Measurement SNR [dB] ($20\\log_{10}(B_{\\mathrm{ref}}/\\sigma_s)$)", fontsize=11)
    plt.ylabel("Relative Angular Calibration RMSE [%]", fontsize=11)
    plt.title("Relative Angular Calibration RMSE vs. Measurement SNR", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=9, loc="upper right")
    plt.tight_layout()

    plt.savefig(FIG_DIR / "fig_expA_relative_rmse_vs_snr_mc.png", dpi=300)
    plt.savefig(FIG_DIR / "fig_expA_relative_rmse_vs_snr.pdf")
    plt.close()
    print("Saved Figure A: fig_expA_rmse_vs_snr (PNG & PDF)")

    return results


def run_experiment_b(config: dict, rng: np.random.Generator) -> dict:
    """Experiment B: Angular calibration accuracy versus coil misalignment magnitude."""
    print("--- Running Experiment B: Accuracy vs Misalignment Magnitude ---")
    phys = config["physical_parameters"]
    exp_cfg = config["experiment_B"]
    moment = phys["moment_magnitude_A_m2"]
    c_m = phys["C_m_T_m3"]
    b_ref = phys["B_ref_Tesla"]
    r_range = tuple(phys["calibration_distance_range_m"])

    max_angle_list = exp_cfg["max_angle_deg_list"]
    snr_list = exp_cfg["evaluated_snr_db"]
    n_cal = exp_cfg["N_cal"]
    mc_trials = exp_cfg["mc_trials"]

    # Fixed normalized angular pattern
    base_pattern = np.array([0.5, -0.3, 0.7, 0.2, -0.4, 0.6])
    norm_pattern = base_pattern / np.max(np.abs(base_pattern))

    pos_n = generate_nested_positions(n_cal, "volume", r_range, rng)

    results = {
        "max_angle_deg": max_angle_list,
        "snr_db": snr_list,
        "n_cal": n_cal,
        "rmse_deg": {},
        "rel_error_pct": {},
        "noise_free_rmse_deg": [],
        "noise_free_rel_error_pct": [],
    }

    # Evaluate noise-free case across misalignments
    for max_deg in max_angle_list:
        angles_deg = max_deg * norm_pattern
        angles_rad = np.radians(angles_deg)
        dirs = moment_directions(angles_rad)

        h_true = field_magnitudes(pos_n, dirs, moment, c_m)
        r0_list = [select_best_octant(h_true[i], pos_n[i], moment, c_m) for i in range(n_cal)]
        alpha_hat, _, _, _, _, _ = calibrate_misalignment_angles(pos_n, r0_list, moment, c_m)

        err_rad = np.sqrt(np.mean((alpha_hat - angles_rad) ** 2))
        err_deg = np.degrees(err_rad)
        true_norm_rad = np.linalg.norm(angles_rad)
        rel_err = 100.0 * np.linalg.norm(alpha_hat - angles_rad) / true_norm_rad

        results["noise_free_rmse_deg"].append(float(err_deg))
        results["noise_free_rel_error_pct"].append(float(rel_err))

    # Evaluate noisy cases
    for snr in snr_list:
        sigma_s = b_ref * (10.0 ** (-snr / 20.0))
        rmse_list = []
        rel_list = []

        for max_deg in max_angle_list:
            angles_deg = max_deg * norm_pattern
            angles_rad = np.radians(angles_deg)
            dirs = moment_directions(angles_rad)
            true_norm_rad = np.linalg.norm(angles_rad)

            h_true = field_magnitudes(pos_n, dirs, moment, c_m)

            sq_errs = []
            rel_errs = []
            for _ in range(mc_trials):
                noise = rng.normal(0.0, sigma_s, size=h_true.shape)
                h_noisy = np.abs(h_true + noise)
                r0_noisy = [select_best_octant(h_noisy[i], pos_n[i], moment, c_m) for i in range(n_cal)]
                alpha_hat, _, _, _, _, _ = calibrate_misalignment_angles(pos_n, r0_noisy, moment, c_m)

                sq_errs.append(np.mean((alpha_hat - angles_rad) ** 2))
                rel_errs.append(100.0 * np.linalg.norm(alpha_hat - angles_rad) / true_norm_rad)

            rmse_deg = np.degrees(np.sqrt(np.mean(sq_errs)))
            rmse_list.append(float(rmse_deg))
            rel_list.append(float(np.mean(rel_errs)))

        results["rmse_deg"][str(snr)] = rmse_list
        results["rel_error_pct"][str(snr)] = rel_list

    with open(RAW_DIR / "experiment_b_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Figure B1: Absolute Angular RMSE vs Coil Misalignment
    plt.figure(figsize=(7.5, 5))
    plt.loglog(max_angle_list, results["noise_free_rmse_deg"], "k*--", lw=2, label="Noise-free (First-order limit)")
    colors = ["#d62728", "#ff7f0e", "#1f77b4"]
    for idx, snr in enumerate(snr_list):
        plt.loglog(max_angle_list, results["rmse_deg"][str(snr)], "o-", color=colors[idx], lw=2, label=f"SNR = {snr} dB")

    plt.xlabel("Maximum Coil Angular Misalignment [deg]", fontsize=11)
    plt.ylabel("Angular Calibration RMSE [deg]", fontsize=11)
    plt.title("Figure B1: Absolute Angular RMSE vs. Coil Misalignment", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_expB1_rmse_vs_misalignment.png", dpi=300)
    plt.savefig(FIG_DIR / "fig_expB1_rmse_vs_misalignment.pdf")
    plt.close()

    # Figure B2: Relative Angular Error vs Coil Misalignment
    plt.figure(figsize=(7.5, 5))
    plt.loglog(max_angle_list, results["noise_free_rel_error_pct"], "k*--", lw=2, label="Noise-free")
    for idx, snr in enumerate(snr_list):
        plt.loglog(max_angle_list, results["rel_error_pct"][str(snr)], "o-", color=colors[idx], lw=2, label=f"SNR = {snr} dB")

    plt.xlabel("Maximum Coil Angular Misalignment [deg]", fontsize=11)
    plt.ylabel("Relative Angular Error [%]", fontsize=11)
    plt.title("Figure B2: Relative Angular Error vs. Coil Misalignment", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_expB2_rel_err_vs_misalignment.png", dpi=300)
    plt.savefig(FIG_DIR / "fig_expB2_rel_err_vs_misalignment.pdf")
    plt.close()
    print("Saved Figures B1 & B2 (PNG & PDF)")

    return results


def run_experiment_c(config: dict, rng: np.random.Generator) -> dict:
    """Experiment C: Number and geometry of calibration positions."""
    print("--- Running Experiment C: Number and Geometry of Positions ---")
    phys = config["physical_parameters"]
    exp_cfg = config["experiment_C"]
    moment = phys["moment_magnitude_A_m2"]
    c_m = phys["C_m_T_m3"]
    b_ref = phys["B_ref_Tesla"]
    r_range = tuple(phys["calibration_distance_range_m"])

    n_list = exp_cfg["N_cal_list"]
    geometries = exp_cfg["geometries"]
    fixed_snr = exp_cfg["fixed_snr_db"]
    mc_trials = exp_cfg["mc_trials"]
    sigma_s = b_ref * (10.0 ** (-fixed_snr / 20.0))

    true_deg = np.array(config["ground_truth_angles_deg"])
    true_rad = np.radians(true_deg)
    dirs_true = moment_directions(true_rad)

    max_n = max(n_list)

    results = {
        "n_list": n_list,
        "geometries": geometries,
        "fixed_snr_db": fixed_snr,
        "rmse_deg": {},
        "cond_num": {},
        "min_singular_val": {},
        "rank": {},
        "failure_rate": {},
    }

    for geom in geometries:
        nested_pos = generate_nested_positions(max_n, geom, r_range, rng)
        rmse_list = []
        cond_list = []
        min_s_list = []
        rank_list = []
        fail_list = []

        for n in n_list:
            pos_n = nested_pos[:n]
            h_true = field_magnitudes(pos_n, dirs_true, moment, c_m)
            r0_noiseless = [select_best_octant(h_true[i], pos_n[i], moment, c_m) for i in range(n)]

            # Check noiseless matrix conditioning
            _, A_nom, _, rank_nom, s_nom, cond_nom = calibrate_misalignment_angles(pos_n, r0_noiseless, moment, c_m)
            cond_list.append(float(cond_nom))
            min_s_list.append(float(s_nom[-1]) if len(s_nom) == 6 else 0.0)
            rank_list.append(int(rank_nom))

            # Monte Carlo trials under noise
            sq_errs = []
            failures = 0
            for _ in range(mc_trials):
                noise = rng.normal(0.0, sigma_s, size=h_true.shape)
                h_noisy = np.abs(h_true + noise)
                r0_noisy = [select_best_octant(h_noisy[i], pos_n[i], moment, c_m) for i in range(n)]
                try:
                    alpha_hat, _, _, rk, _, cd = calibrate_misalignment_angles(pos_n, r0_noisy, moment, c_m)
                    if rk < 6 or cd > 1e8 or np.any(np.isnan(alpha_hat)):
                        failures += 1
                    else:
                        sq_errs.append(np.mean((alpha_hat - true_rad) ** 2))
                except Exception:
                    failures += 1

            fail_rate = float(failures / mc_trials)
            fail_list.append(fail_rate)
            rmse_val = np.degrees(np.sqrt(np.mean(sq_errs))) if len(sq_errs) > 0 else float("nan")
            rmse_list.append(float(rmse_val))
            print(f"Geom={geom}, N={n}: Rank={rank_nom}, Cond={cond_nom:.1e}, RMSE={rmse_val:.4f} deg, FailRate={fail_rate:.1%}")

        results["rmse_deg"][geom] = rmse_list
        results["cond_num"][geom] = cond_list
        results["min_singular_val"][geom] = min_s_list
        results["rank"][geom] = rank_list
        results["failure_rate"][geom] = fail_list

    with open(RAW_DIR / "experiment_c_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot Figure C1: Angular RMSE vs N for different geometries
    plt.figure(figsize=(7.5, 5))
    geom_styles = {"volume": ("#2ca02c", "o-", "3D Volume (Oblique)"),
                   "plane": ("#1f77b4", "s--", "Planar"),
                   "line": ("#d62728", "^:", "Collinear")}

    for geom in geometries:
        c, ls, lbl = geom_styles[geom]
        # Filter valid points
        valid_idx = [i for i, v in enumerate(results["rmse_deg"][geom]) if not np.isnan(v)]
        if valid_idx:
            valid_n = [n_list[i] for i in valid_idx]
            valid_rmse = [results["rmse_deg"][geom][i] for i in valid_idx]
            plt.semilogy(valid_n, valid_rmse, ls, color=c, lw=2, label=lbl)

    plt.xlabel("Number of Calibration Positions $N$", fontsize=11)
    plt.ylabel("Angular Calibration RMSE [deg]", fontsize=11)
    plt.title(f"Angular Calibration Accuracy vs. $N$ (SNR = {fixed_snr} dB)", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_expC1_rmse_vs_N_geometry.png", dpi=300)
    plt.savefig(FIG_DIR / "fig_expC1_rmse_vs_N_geometry.pdf")
    plt.close()

    # Plot Figure C2: Condition Number vs N
    plt.figure(figsize=(7.5, 5))
    for geom in geometries:
        c, ls, lbl = geom_styles[geom]
        plt.semilogy(n_list, results["cond_num"][geom], ls, color=c, lw=2, label=lbl)

    plt.xlabel("Number of Calibration Positions $N$", fontsize=11)
    plt.ylabel("Condition Number of Calibration Matrix $A$", fontsize=11)
    plt.title("Condition Number vs. $N$ Across Geometries", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_expC2_cond_vs_N_geometry.png", dpi=300)
    plt.savefig(FIG_DIR / "fig_expC2_cond_vs_N_geometry.pdf")
    plt.close()
    print("Saved Figures C1 & C2 (PNG & PDF)")

    return results


def run_experiment_d(config: dict, rng: np.random.Generator) -> dict:
    """Experiment D: Noise-free first-order approximation order validation O(||alpha||^2)."""
    print("--- Running Experiment D: First-Order Order Verification ---")
    phys = config["physical_parameters"]
    exp_cfg = config["experiment_D"]
    moment = phys["moment_magnitude_A_m2"]
    c_m = phys["C_m_T_m3"]
    r_range = tuple(phys["calibration_distance_range_m"])

    scale_list = exp_cfg["angle_scale_list"]
    n_cal = exp_cfg["N_cal"]

    base_pattern = np.array([0.5, -0.3, 0.7, 0.2, -0.4, 0.6])
    base_rad = np.radians(base_pattern)
    norm_base = base_rad / np.linalg.norm(base_rad)

    pos_n = generate_nested_positions(n_cal, "volume", r_range, rng)

    alpha_norm_list = []
    error_norm_list = []

    for s in scale_list:
        true_alpha = s * norm_base
        dirs = moment_directions(true_alpha)
        h_true = field_magnitudes(pos_n, dirs, moment, c_m)
        r0_list = [select_best_octant(h_true[i], pos_n[i], moment, c_m) for i in range(n_cal)]

        alpha_hat, _, _, _, _, _ = calibrate_misalignment_angles(pos_n, r0_list, moment, c_m)
        err = np.linalg.norm(alpha_hat - true_alpha)

        alpha_norm_list.append(float(np.linalg.norm(true_alpha)))
        error_norm_list.append(float(err))

    # Numerical slope estimation in log-log space (over the linear range)
    log_x = np.log10(alpha_norm_list)
    log_y = np.log10(error_norm_list)

    # Use scales where precision and conditioning don't saturate (e.g. 1e-3 to 0.5 rad)
    fit_mask = (np.array(alpha_norm_list) >= 1e-3) & (np.array(alpha_norm_list) <= 0.2)
    slope, intercept = np.polyfit(log_x[fit_mask], log_y[fit_mask], 1)
    print(f"Fitted slope in log-log space: {slope:.3f} (theoretical prediction for first-order truncation: 2.000)")

    results = {
        "alpha_norm_rad": alpha_norm_list,
        "error_norm_rad": error_norm_list,
        "fitted_slope": float(slope),
        "fitted_intercept": float(intercept),
    }

    with open(RAW_DIR / "experiment_d_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Plot Figure D: Log-log verification of quadratic truncation error
    plt.figure(figsize=(7, 5))
    plt.loglog(alpha_norm_list, error_norm_list, "bo-", lw=2, label="Observed Calibration Error $\\|\\hat{\\boldsymbol{\\alpha}} - \\boldsymbol{\\alpha}\\|$")
    fit_line = 10.0 ** (slope * log_x + intercept)
    label_fit = f"Fitted Slope = {slope:.2f} " + r"(Theory $O(\|\boldsymbol{\alpha}\|^2) \to 2$)"
    plt.loglog(alpha_norm_list, fit_line, "r--", lw=1.5, label=label_fit)

    plt.xlabel("Ground-Truth Misalignment Magnitude $\\|\\boldsymbol{\\alpha}\\|$ [rad]", fontsize=11)
    plt.ylabel("Calibration Residual Error $\\|\\hat{\\boldsymbol{\\alpha}} - \\boldsymbol{\\alpha}\\|$ [rad]", fontsize=11)
    plt.title("Figure D: First-Order Truncation Error Validation (Noise-Free)", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_expD_first_order_slope.png", dpi=300)
    plt.savefig(FIG_DIR / "fig_expD_first_order_slope.pdf")
    plt.close()
    print("Saved Figure D (PNG & PDF)")

    return results


def export_summary_tables(res_a: dict, res_b: dict, res_c: dict, res_d: dict):
    """Generate Markdown and CSV summary tables of the experimental campaign."""
    # Table A: SNR vs RMSE for different N
    table_a_path = TABLE_DIR / "table_expA_snr_vs_rmse.csv"
    with open(table_a_path, "w", encoding="utf-8") as f:
        f.write("SNR_dB,Sigma_nT," + ",".join([f"Relative_RMSE_N{n}_pct,Pred_N{n}_pct" for n in res_a["n_cal"]]) + "\n")
        for i, snr in enumerate(res_a["snr_db"]):
            sig_nT = res_a["sigma_nT"][str(snr)]
            row = [str(snr), f"{sig_nT:.3f}"]
            for n in res_a["n_cal"]:
                rmse = res_a["relative_rmse_pct"][str(n)][i]
                pred = res_a["predicted_relative_rmse_pct"][str(n)][i]
                row.extend([f"{rmse:.5f}", f"{pred:.5f}"])
            f.write(",".join(row) + "\n")

    # Table C: Geometry comparison
    table_c_path = TABLE_DIR / "table_expC_geometry.csv"
    with open(table_c_path, "w", encoding="utf-8") as f:
        f.write("Geometry,N,Rank,CondNum,MinSingularVal,RMSE_deg,FailureRate\n")
        for geom in res_c["geometries"]:
            for i, n in enumerate(res_c["n_list"]):
                rk = res_c["rank"][geom][i]
                cd = res_c["cond_num"][geom][i]
                ms = res_c["min_singular_val"][geom][i]
                rm = res_c["rmse_deg"][geom][i]
                fr = res_c["failure_rate"][geom][i]
                f.write(f"{geom},{n},{rk},{cd:.2e},{ms:.2e},{rm:.4f},{fr:.2%}\n")

    print(f"Exported summary tables to {TABLE_DIR}")


if __name__ == "__main__":
    print("=== STARTING COMPLETE ANGULAR CALIBRATION SIMULATION ===")
    cfg = load_config()
    seed = cfg.get("random_seed", 42)
    rng_main = np.random.default_rng(seed)

    res_A = run_experiment_a(cfg, rng_main)
    res_B = run_experiment_b(cfg, rng_main)
    res_C = run_experiment_c(cfg, rng_main)
    res_D = run_experiment_d(cfg, rng_main)

    export_summary_tables(res_A, res_B, res_C, res_D)
    print("=== ANGULAR CALIBRATION EXPERIMENTS COMPLETE! ===")
