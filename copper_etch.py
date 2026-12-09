# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: base
#     language: python
#     name: python3
# ---

# %%
import matplotlib.pyplot as plt
import numpy as np
from SALib.analyze import sobol
from SALib.sample import sobol as sobol_sample
from scipy.integrate import solve_ivp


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
) -> tuple[float, float]:
    cu2_m, cu1_m = concentrations_m

    if cu2_m <= 0.0:
        etch_flux = 0.0
    else:
        etch_flux = k_m * max(cu1_saturation_m - cu1_m, 0.0) / 2000.0

    bath_rate_mol_per_l_s = etch_flux * AREA_TO_VOLUME_CM_INV * 1000.0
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    time_s = np.linspace(0.0, hours * 3600.0, 300)
    solution = solve_ivp(
        bath_odes,
        (time_s[0], time_s[-1]),
        (CU2_INITIAL_M, CU1_INITIAL_M),
        args=(k_m, cu1_saturation_m, k_regen),
        t_eval=time_s,
    )
    if not solution.success:
        raise RuntimeError(solution.message)

    cu2_m, cu1_m = solution.y
    etch_flux = []
    for cu2, cu1 in zip(cu2_m, cu1_m):
        if cu2 <= 0.0:
            etch_flux.append(0.0)
        else:
            etch_flux.append(
                k_m * max(cu1_saturation_m - cu1, 0.0) / 2000.0
            )
    return time_s, cu2_m, cu1_m, etch_flux


def main() -> None:
    time_s, cu2_no_o2, cu1_no_o2, flux_no_o2 = run_case(k_regen=0.0)
    _, cu2_o2, cu1_o2, flux_o2 = run_case(k_regen=K_REGEN_PER_S)

    balance_no_o2 = 2.0 * cu2_no_o2 + cu1_no_o2
    balance_o2 = 2.0 * cu2_o2 + cu1_o2
    print(f"Max mass-balance error (no O2):   {np.max(np.abs(balance_no_o2 - balance_no_o2[0])):.3e} M")
    print(f"Max mass-balance error (with O2): {np.max(np.abs(balance_o2 - balance_o2[0])):.3e} M")

    plt.figure(figsize=(7.5, 4.5))
    plt.plot(time_s / 3600.0, flux_no_o2, "--", label="Without O$_2$ regeneration ($k_R = 0$)")
    plt.plot(time_s / 3600.0, flux_o2, label=f"With O$_2$ regeneration ($k_R = {K_REGEN_PER_S:.1e}$ s$^{{-1}}$)")
    plt.xlabel("Time (h)")
    plt.ylabel("Copper etch flux, N (mol cm$^{-2}$ s$^{-1}$)")
    plt.title("Copper etch-rate stabilization with oxygen regeneration")
    plt.legend()
    plt.tight_layout()
    plt.savefig("first_results.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()


# %%
def run_sensitivity() -> None:

    problem = {

        "num_vars": 4,

        "names": [

            "FLOW_COEFFICIENT",

            "CU1_SATURATION_M",

            "K_REGEN_PER_S",

            "DIFFUSIVITY_CM2_PER_S",

        ],

        "bounds": [

            [5.0, 15.0],       # Flow-to-rotation calibration range

            [0.45, 0.75],      # Cu(I) solubility range across [Cl-] and T

            [5.0e-5, 5.0e-4],  # O2 sparging regeneration rate constant (s^-1)

            [4.5e-6, 7.5e-6],  # Cu(I) complex diffusivity uncertainty (cm^2/s)

        ],

    }
 
    param_values = sobol_sample.sample(

        problem, N=256, calc_second_order=False, seed=2026

    )

    outputs = np.zeros(len(param_values))
 
    for i, (c_flow, c_sat, k_reg, diff) in enumerate(param_values):

        k_m = mass_transfer_coefficient(

            diffusivity=diff, flow_coefficient=c_flow

        )

        _, _, _, flux = run_case(

            k_m=k_m,

            cu1_saturation_m=c_sat,

            k_regen=k_reg,

            hours=24.0,

        )

        outputs[i] = flux[-1]  # Steady-state etch flux at t = 24 h
 
    si = sobol.analyze(problem, outputs, calc_second_order=False, seed=2026)
 
    for name, s1, st in zip(problem["names"], si["S1"], si["ST"]):

        print(f"{name:22s} | S1 = {s1:.3f} | ST = {st:.3f}")
 
    labels = [

        "Flow coeff. (c)",

        "Cu(I) sat. (C_sat)",

        "O2 regen (k_R)",

        "Diffusivity (D)",

    ]

    y = np.arange(len(labels))

    plt.figure(figsize=(7.5, 4.2))

    plt.barh(y - 0.18, si["S1"], 0.35, yerr=si["S1_conf"], label="First-order ($S_1$)")

    plt.barh(y + 0.18, si["ST"], 0.35, yerr=si["ST_conf"], label="Total-order ($S_T$)")

    plt.yticks(y, labels)

    plt.gca().invert_yaxis()

    plt.xlabel("Sobol sensitivity index (24 h steady-state etch flux)")

    plt.title("Global sensitivity analysis of copper etch flux")

    plt.legend()

    plt.tight_layout()

    plt.savefig("sensitivity.png", dpi=150)

    if plt.get_backend().lower() != "agg":

        plt.show()
 
 
if __name__ == "__main__":

    main()

    run_sensitivity()
 
