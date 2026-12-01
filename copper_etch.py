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
from scipy.integrate import solve_ivp
 
 
CU2_INITIAL_M = 3.5
CU1_INITIAL_M = 0.0
CU1_SATURATION_M = 0.6
AREA_TO_VOLUME_CM_INV = 0.05
DIFFUSIVITY_CM2_PER_S = 6.0e-6
KINEMATIC_VISCOSITY_CM2_PER_S = 1.0e-2
FLOW_COEFFICIENT = 10.0
FLOW_RATE_ML_PER_MIN = 1.0
SIMULATION_HOURS = 48
 
 
def mass_transfer_coefficient() -> float:
    flow_rate_ml_per_s = FLOW_RATE_ML_PER_MIN / 60.0
    return (
        0.62
        * DIFFUSIVITY_CM2_PER_S ** (2.0 / 3.0)
        * KINEMATIC_VISCOSITY_CM2_PER_S ** (-1.0 / 6.0)
        * FLOW_COEFFICIENT
        * flow_rate_ml_per_s**0.5
    )
 
 
K_M = mass_transfer_coefficient()
 
 
def bath_odes(_time_s: float, concentrations_m: np.ndarray) -> tuple[float, float]:
    cu2_m, cu1_m = concentrations_m
 
    if cu2_m <= 0.0:
        etch_flux = 0.0
    else:
        etch_flux = K_M * max(CU1_SATURATION_M - cu1_m, 0.0) / 2000.0
 
    bath_rate_mol_per_l_s = etch_flux * AREA_TO_VOLUME_CM_INV * 1000.0
    return -bath_rate_mol_per_l_s, 2.0 * bath_rate_mol_per_l_s
