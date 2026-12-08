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
def main() -> None:
    time_s = np.linspace(0.0, SIMULATION_HOURS * 3600.0, 300)
    solution = solve_ivp(
        bath_odes,
        (time_s[0], time_s[-1]),
        (CU2_INITIAL_M, CU1_INITIAL_M),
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
                K_M * max(CU1_SATURATION_M - cu1, 0.0) / 2000.0
            )

    balance = 2.0 * cu2_m + cu1_m
    print(f"Maximum mass-balance error: {np.max(np.abs(balance - balance[0])):.3e} M")

    plt.plot(time_s / 3600.0, etch_flux)
    plt.xlabel("Time (h)")
    plt.ylabel("Copper etch flux, N (mol cm$^{-2}$ s$^{-1}$)")
    plt.title("Copper etch-rate decay without oxygen regeneration")
    plt.tight_layout()
    plt.savefig("etch_rate.png", dpi=150)
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()

# %%
K_R_PER_S = 5.0e-5   # regeneration rate constant (placeholder, to be fitted)

def bath_odes(_time_s: float, concentrations_m: np.ndarray) -> tuple[float, float]:
    cu2_m, cu1_m = concentrations_m

    if cu2_m <= 0.0:
        etch_flux = 0.0
    else:
        etch_flux = K_M * max(CU1_SATURATION_M - cu1_m, 0.0) / 2000.0

    bath_rate_mol_per_l_s = etch_flux * AREA_TO_VOLUME_CM_INV * 1000.0
    regen_rate_mol_per_l_s = K_R_PER_S * cu1_m          # R = kR * C1

    d_cu2 = -bath_rate_mol_per_l_s + regen_rate_mol_per_l_s
    d_cu1 = 2.0 * bath_rate_mol_per_l_s - regen_rate_mol_per_l_s
    return d_cu2, d_cu1


# %%
def etch_flux_at(cu2_m: float, cu1_m: float) -> float:
    if cu2_m <= 0.0:
        return 0.0
    return K_M * max(CU1_SATURATION_M - cu1_m, 0.0) / 2000.0


def plot_regeneration_sweep(k_r_values=(0.0, 1.0e-5, 5.0e-5, 1.0e-4)) -> None:
    global K_R_PER_S

    time_s = np.linspace(0.0, SIMULATION_HOURS * 3600.0, 300)

    for k_r in k_r_values:
        K_R_PER_S = k_r
        solution = solve_ivp(
            bath_odes,
            (time_s[0], time_s[-1]),
            (CU2_INITIAL_M, CU1_INITIAL_M),
            t_eval=time_s,
            rtol=1e-8,
            atol=1e-10,
        )
        if not solution.success:
            raise RuntimeError(solution.message)

        cu2_m, cu1_m = solution.y
        flux = [etch_flux_at(a, b) for a, b in zip(cu2_m, cu1_m)]
        plt.plot(time_s / 3600.0, flux, label=f"$k_R$ = {k_r:g} s$^{{-1}}$")

    plt.xlabel("Time (h)")
    plt.ylabel("Copper etch flux, N (mol cm$^{-2}$ s$^{-1}$)")
    plt.title("Etch-rate decay with oxygen regeneration")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("etch_rate_regen.png", dpi=150)
    plt.show()


plot_regeneration_sweep()
