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
