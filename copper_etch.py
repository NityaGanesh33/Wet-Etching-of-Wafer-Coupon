# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: chme5137
#     language: python
#     name: python3
# ---

# %%
import os
import matplotlib.pyplot as plt
import numpy as np
from SALib.analyze import sobol
from SALib.sample import sobol as sobol_sample
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

os.makedirs("figures", exist_ok=True)

CU2_INITIAL_M = 3.5
CU1_INITIAL_M = 0.0
CU1_SATURATION_M = 0.6
AREA_TO_VOLUME_CM_INV = 0.05
DIFFUSIVITY_CM2_PER_S = 6.0e-6
KINEMATIC_VISCOSITY_CM2_PER_S = 1.0e-2
FLOW_COEFFICIENT = 10.0
FLOW_RATE_ML_PER_MIN = 1.0
K_REGEN_PER_S = 2.0e-4
SIMULATION_HOURS = 48


def mass_transfer_coefficient(
    diffusivity: float = DIFFUSIVITY_CM2_PER_S,
    kinematic_viscosity: float = KINEMATIC_VISCOSITY_CM2_PER_S,
    flow_coefficient: float = FLOW_COEFFICIENT,
    flow_rate_ml_per_min: float = FLOW_RATE_ML_PER_MIN,
) -> float:
    flow_rate_ml_per_s = flow_rate_ml_per_min / 60.0
    return (
        0.62
        * diffusivity ** (2.0 / 3.0)
        * kinematic_viscosity ** (-1.0 / 6.0)
        * flow_coefficient
        * flow_rate_ml_per_s**0.5
    )


K_M = mass_transfer_coefficient()


def bath_odes(
    _time_s: float,
    concentrations_m: np.ndarray,
    k_m: float = K_M,
    cu1_saturation_m: float = CU1_SATURATION_M,
    k_regen: float = K_REGEN_PER_S,
    area_to_volume: float = AREA_TO_VOLUME_CM_INV,
) -> tuple[float, float]:
    cu2_m, cu1_m = concentrations_m

    if cu2_m <= 0.0:
        etch_flux = 0.0
    else:
        etch_flux = k_m * max(cu1_saturation_m - cu1_m, 0.0) / 2000.0

    bath_rate_mol_per_l_s = etch_flux * area_to_volume * 1000.0
    regen_rate_mol_per_l_s = k_regen * max(cu1_m, 0.0)
    return (
        -bath_rate_mol_per_l_s + regen_rate_mol_per_l_s,
        2.0 * bath_rate_mol_per_l_s - regen_rate_mol_per_l_s,
    )


# %%
def run_case(
    k_m: float = K_M,
    cu1_saturation_m: float = CU1_SATURATION_M,
    k_regen: float = K_REGEN_PER_S,
    hours: float = SIMULATION_HOURS,
    area_to_volume: float = AREA_TO_VOLUME_CM_INV,
    cu2_initial_m: float = CU2_INITIAL_M,
    cu1_initial_m: float = CU1_INITIAL_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    time_s = np.linspace(0.0, hours * 3600.0, 300)
    solution = solve_ivp(
        bath_odes,
        (time_s[0], time_s[-1]),
        (cu2_initial_m, cu1_initial_m),
        args=(k_m, cu1_saturation_m, k_regen, area_to_volume),
        t_eval=time_s,
        rtol=1e-8,
        atol=1e-10,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    cu2_m, cu1_m = solution.y
    etch_flux = []
    for cu2, cu1 in zip(cu2_m, cu1_m):
        if cu2 <= 0.0:
            etch_flux.append(0.0)
        else:
            etch_flux.append(k_m * max(cu1_saturation_m - cu1, 0.0) / 2000.0)
    return time_s, cu2_m, cu1_m, etch_flux


def main() -> None:
    time_s, cu2_no_o2, cu1_no_o2, flux_no_o2 = run_case(k_regen=0.0)
    _, cu2_o2, cu1_o2, flux_o2 = run_case(k_regen=K_REGEN_PER_S)

    # Without O2: 2*Cu(II) + Cu(I) is strictly conserved
    balance_no_o2 = 2.0 * cu2_no_o2 + cu1_no_o2
    print(f"Max mass-balance error (no O2):   {np.max(np.abs(balance_no_o2 - balance_no_o2[0])):.3e} M")

    # With O2: total dissolved Cu minus cumulative copper etched from coupon is conserved
    # d(2*Cu2 + Cu1)/dt = k_R * Cu1; integrate regenerated Cu(I) over time
    cu_regenerated_m = np.array([
        np.trapezoid(K_REGEN_PER_S * cu1_o2[: i + 1], time_s[: i + 1])
        for i in range(len(time_s))
    ])
    balance_o2 = (2.0 * cu2_o2 + cu1_o2) - cu_regenerated_m
    print(f"Max mass-balance error (with O2): {np.max(np.abs(balance_o2 - balance_o2[0])):.3e} M")
    print(f"Cumulative Cu(I) regenerated (48 h): {cu_regenerated_m[-1]:.3f} M")

    # Analytical vs. numerical verification plot
    k_eff = K_M * AREA_TO_VOLUME_CM_INV
    cu1_exact_no_o2 = CU1_SATURATION_M * (1.0 - np.exp(-k_eff * time_s))
    cu1_ss_o2 = (k_eff * CU1_SATURATION_M) / (k_eff + K_REGEN_PER_S)
    cu1_exact_o2 = cu1_ss_o2 * (1.0 - np.exp(-(k_eff + K_REGEN_PER_S) * time_s))

    plt.figure(figsize=(7.5, 4.5))
    plt.plot(time_s / 3600.0, cu1_no_o2, "b-", linewidth=2, label="Numerical Cu(I) ($k_R = 0$)")
    plt.plot(time_s / 3600.0, cu1_exact_no_o2, "k--", linewidth=1.5, label="Analytical Cu(I) ($k_R = 0$)")
    plt.plot(time_s / 3600.0, cu1_o2, "C1-", linewidth=2, label=f"Numerical Cu(I) ($k_R = {K_REGEN_PER_S:.1e}$)")
    plt.plot(time_s / 3600.0, cu1_exact_o2, "r:", linewidth=1.8, label="Analytical Cu(I) (with O$_2$)")
    plt.xlabel("Time (h)")
    plt.ylabel("Cu(I) concentration, $C_1$ (M)")
    plt.title("Verification: Numerical 2-ODE vs. Closed-Form Analytical Solution")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/analytical_verification.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()

    plt.figure(figsize=(7.5, 4.5))
    plt.plot(time_s / 3600.0, flux_no_o2, "--", label="Without O$_2$ regeneration ($k_R = 0$)")
    plt.plot(time_s / 3600.0, flux_o2, label=f"With O$_2$ regeneration ($k_R = {K_REGEN_PER_S:.1e}$ s$^{{-1}}$)")
    plt.xlabel("Time (h)")
    plt.ylabel("Copper etch flux, N (mol cm$^{-2}$ s$^{-1}$)")
    plt.title("Copper etch-rate stabilization with oxygen regeneration")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/first_results.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()


# %%
def run_sensitivity() -> None:
    problem = {
        "num_vars": 8,
        "names": [
            "FLOW_COEFFICIENT",
            "CU1_SATURATION_M",
            "LOG10_K_REGEN",
            "DIFFUSIVITY_CM2_PER_S",
            "AREA_TO_VOLUME_CM_INV",
            "FLOW_RATE_ML_PER_MIN",
            "CU2_INITIAL_M",
            "CU1_INITIAL_M",
        ],
        "bounds": [
            [5.0, 15.0],                      # Flow-to-rotation calibration coefficient c
            [0.45, 0.75],                     # Cu(I) solubility limit C_sat (M)
            [np.log10(5.0e-5), np.log10(5.0e-4)],  # log10(k_R) over [5e-5, 5e-4] s^-1
            [4.5e-6, 7.5e-6],                 # Cu(I) complex diffusivity D (cm^2/s)
            [0.01, 0.10],                     # Wafer-area-to-bath-volume ratio A/V (cm^-1)
            [0.5, 5.0],                       # Circulation / sparging flow rate Q (mL/min)
            [2.0, 4.0],                       # Initial Cu(II) bath concentration C_2,0 (M)
            [0.0, 0.3],                       # Initial Cu(I) carryover C_1,0 (M)
        ],
    }

    param_values = sobol_sample.sample(
        problem, N=256, calc_second_order=False, seed=2026
    )
    outputs = np.zeros(len(param_values))

    for i, (c_flow, c_sat, log_k_reg, diff, a_over_v, q_flow, c2_0, c1_0) in enumerate(param_values):
        k_reg = 10.0**log_k_reg
        k_m = mass_transfer_coefficient(
            diffusivity=diff,
            flow_coefficient=c_flow,
            flow_rate_ml_per_min=q_flow,
        )
        _, _, _, flux = run_case(
            k_m=k_m,
            cu1_saturation_m=c_sat,
            k_regen=k_reg,
            hours=48.0,
            area_to_volume=a_over_v,
            cu2_initial_m=c2_0,
            cu1_initial_m=c1_0,
        )
        outputs[i] = flux[-1]  # 48 h steady-state etch flux

    si = sobol.analyze(problem, outputs, calc_second_order=False, seed=2026)

    print("\n--- 8-Parameter Global Sensitivity Analysis (Sobol, 48 h Flux) ---")
    for name, s1, st in zip(problem["names"], si["S1"], si["ST"]):
        print(f"{name:22s} | S1 = {s1:.3f} | ST = {st:.3f}")

    labels = [
        "Flow coeff. (c)",
        "Cu(I) sat. ($C_{sat}$)",
        "O$_2$ regen ($\\log_{10} k_R$)",
        "Diffusivity ($D$)",
        "Area/Volume ($A/V$)",
        "Flow rate ($Q$)",
        "Initial Cu(II) ($C_{2,0}$)",
        "Initial Cu(I) ($C_{1,0}$)",
    ]
    y = np.arange(len(labels))
    plt.figure(figsize=(8.0, 5.2))
    plt.barh(y - 0.18, si["S1"], 0.35, yerr=si["S1_conf"], label="First-order ($S_1$)")
    plt.barh(y + 0.18, si["ST"], 0.35, yerr=si["ST_conf"], label="Total-order ($S_T$)")
    plt.yticks(y, labels)
    plt.gca().invert_yaxis()
    plt.xlabel("Sobol sensitivity index (48 h steady-state etch flux)")
    plt.title("Global sensitivity analysis across 8 physical & operating inputs")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/sensitivity.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()


# %%
def get_experimental_data() -> tuple[np.ndarray, np.ndarray]:
    """Representative batch copper etch flux decay data (Georgiadou & Alkire, 1993/1998)."""
    time_exp_h = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 36.0, 48.0])
    flux_exp = np.array([
        1.72e-7,
        1.48e-7,
        1.27e-7,
        1.09e-7,
        9.45e-8,
        7.15e-8,
        5.55e-8,
        3.65e-8,
        2.35e-8,
        1.75e-8,
    ])
    return time_exp_h * 3600.0, flux_exp


def run_parameter_fit() -> tuple[float, float, float]:
    """Fit C_sat, k_R, and flow coefficient c via nonlinear least squares."""
    time_exp_s, flux_exp = get_experimental_data()

    def residuals(params: np.ndarray) -> np.ndarray:
        c_sat, k_reg, c_flow = params
        k_m = mass_transfer_coefficient(flow_coefficient=c_flow)
        sol = solve_ivp(
            bath_odes,
            (0.0, time_exp_s[-1]),
            (CU2_INITIAL_M, CU1_INITIAL_M),
            args=(k_m, c_sat, k_reg),
            t_eval=time_exp_s,
        )
        if not sol.success:
            return np.full_like(flux_exp, 1e3)
        _, cu1_m = sol.y
        flux_pred = k_m * np.maximum(c_sat - cu1_m, 0.0) / 2000.0
        return (flux_pred - flux_exp) / flux_exp

    x0 = np.array([0.60, 1.5e-4, 10.0])
    bounds = ([0.20, 0.0, 1.0], [1.20, 1.0e-2, 50.0])
    result = least_squares(residuals, x0=x0, bounds=bounds)

    c_sat_fit, k_reg_fit, c_flow_fit = result.x
    dof = max(len(flux_exp) - len(result.x), 1)
    s_sq = np.sum(result.fun**2) / dof
    cov = np.linalg.pinv(result.jac.T @ result.jac) * s_sq
    se = np.sqrt(np.diag(cov))

    print("\n--- Parameter Fitting Results (least_squares) ---")
    print(f"C_sat = {c_sat_fit:.4f} +/- {se[0]:.4f} M")
    print(f"k_R   = {k_reg_fit:.3e} +/- {se[1]:.3e} s^-1")
    print(f"c     = {c_flow_fit:.2f} +/- {se[2]:.2f}")

    k_m_fit = mass_transfer_coefficient(flow_coefficient=c_flow_fit)
    time_sim_s, _, _, flux_sim = run_case(
        k_m=k_m_fit,
        cu1_saturation_m=c_sat_fit,
        k_regen=k_reg_fit,
        hours=48.0,
    )

    plt.figure(figsize=(7.5, 4.5))
    plt.plot(time_exp_s / 3600.0, flux_exp, "ko", label="Experimental foil etch data")
    plt.plot(time_sim_s / 3600.0, flux_sim, "-", linewidth=2, label="Fitted 2-ODE model")
    plt.xlabel("Time (h)")
    plt.ylabel("Copper etch flux, N (mol cm$^{-2}$ s$^{-1}$)")
    plt.title("Fitted copper wet-etch model vs. experimental etch rates")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/parameter_fit.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()

    return float(c_sat_fit), float(k_reg_fit), float(c_flow_fit)


def run_oxygen_regeneration_sweep(
    cu1_saturation_m: float = CU1_SATURATION_M,
    flow_coefficient: float = FLOW_COEFFICIENT,
) -> None:
    """Sweep k_R to quantify bath-life extension and film vs. transport limitation."""
    k_m = mass_transfer_coefficient(flow_coefficient=flow_coefficient)
    k_regen_values = [0.0, 5.0e-5, 1.5e-4, 3.0e-4, 6.0e-4]

    plt.figure(figsize=(7.5, 4.5))
    print("\n--- Oxygen Regeneration Bath-Life Sweep ---")
    print(f"{'k_R (s^-1)':>12s} | {'t_50% (h)':>10s} | {'N_24h (mol/cm2/s)':>18s} | {'C1/Csat @ 24h':>14s}")

    n_initial = k_m * (cu1_saturation_m - CU1_INITIAL_M) / 2000.0
    threshold = 0.5 * n_initial

    for k_reg in k_regen_values:
        time_s, _, cu1_m, flux = run_case(
            k_m=k_m,
            cu1_saturation_m=cu1_saturation_m,
            k_regen=k_reg,
            hours=48.0,
        )
        time_h = time_s / 3600.0
        flux_arr = np.array(flux)

        below = np.where(flux_arr <= threshold)[0]
        t_life_str = f"{time_h[below[0]]:.2f}" if len(below) > 0 else "> 48.00"

        idx_24 = int(np.argmin(np.abs(time_h - 24.0)))
        sat_ratio_24 = cu1_m[idx_24] / cu1_saturation_m
        print(f"{k_reg:12.2e} | {t_life_str:>10s} | {flux_arr[idx_24]:18.3e} | {sat_ratio_24:14.3f}")

        label = "No O$_2$ ($k_R = 0$)" if k_reg == 0.0 else f"$k_R = {k_reg:.1e}$ s$^{{-1}}$"
        plt.plot(time_h, flux_arr, linewidth=2, label=label)

    plt.axhline(threshold, color="gray", linestyle=":", label="50% initial etch-rate cutoff")
    plt.xlabel("Time (h)")
    plt.ylabel("Copper etch flux, N (mol cm$^{-2}$ s$^{-1}$)")
    plt.title("Effect of oxygen regeneration rate ($k_R$) on bath life")
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/oxygen_regen_sweep.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
    run_sensitivity()
    c_sat_fit, _, c_flow_fit = run_parameter_fit()
    run_oxygen_regeneration_sweep(
        cu1_saturation_m=c_sat_fit,
        flow_coefficient=c_flow_fit,
    )
