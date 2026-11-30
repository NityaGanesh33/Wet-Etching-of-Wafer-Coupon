"""Baseline, no-regeneration model for a copper etching bath."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


# Baseline inputs; flow and viscosity values are provisional until checked
# against the source tables and the flow-to-rotation calibration.
CU2_INITIAL_M = 3.5
CU1_INITIAL_M = 0.0
CU1_SATURATION_M = 0.6
AREA_TO_VOLUME_CM_INV = 0.05
DIFFUSIVITY_CM2_PER_S = 6.0e-6
KINEMATIC_VISCOSITY_CM2_PER_S = 1.0e-2
FLOW_COEFFICIENT = 10.0
FLOW_RATE_ML_PER_MIN = 1.0

MAX_DURATION_S = 7 * 24 * 60 * 60
SATURATION_TOLERANCE_M = 1.0e-6

COPPER_MOLAR_MASS_G_PER_MOL = 63.546
COPPER_DENSITY_G_PER_CM3 = 8.96


def mass_transfer_coefficient_cm_per_s() -> float:
    """Return the team-plan modified Levich coefficient."""
    flow_rate_ml_per_s = FLOW_RATE_ML_PER_MIN / 60.0
    return (
        0.62
        * DIFFUSIVITY_CM2_PER_S**(2.0 / 3.0)
        * KINEMATIC_VISCOSITY_CM2_PER_S**(-1.0 / 6.0)
        * FLOW_COEFFICIENT
        * flow_rate_ml_per_s**0.5
    )


def simulate(
    initial_cu2_m: float = CU2_INITIAL_M,
    initial_cu1_m: float = CU1_INITIAL_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Integrate the no-oxygen two-species balances until near saturation.

    Concentrations are in mol/L. The flux conversion accounts for 1000 cm^3
    per liter so that the returned copper flux is in mol/(cm^2 s).
    """
    if initial_cu2_m <= 0.0:
        raise ValueError("Initial Cu(II) concentration must be positive.")
    if not 0.0 <= initial_cu1_m < CU1_SATURATION_M - SATURATION_TOLERANCE_M:
        raise ValueError("Initial Cu(I) must be below the saturation threshold.")

    km = mass_transfer_coefficient_cm_per_s()

    def copper_flux(cu1_m: float, cu2_m: float) -> float:
        if cu2_m <= 0.0:
            return 0.0
        concentration_difference_m = max(CU1_SATURATION_M - cu1_m, 0.0)
        return km * concentration_difference_m / 2000.0

    def species_balances(_time_s: float, concentrations_m: np.ndarray) -> tuple[float, float]:
        cu2_m, cu1_m = concentrations_m
        flux_mol_per_cm2_s = copper_flux(cu1_m, cu2_m)
        bath_rate_mol_per_l_s = (
            flux_mol_per_cm2_s * AREA_TO_VOLUME_CM_INV * 1000.0
        )
        return -bath_rate_mol_per_l_s, 2.0 * bath_rate_mol_per_l_s

    def saturation_event(_time_s: float, concentrations_m: np.ndarray) -> float:
        return (
            concentrations_m[1]
            - (CU1_SATURATION_M - SATURATION_TOLERANCE_M)
        )

    saturation_event.terminal = True
    saturation_event.direction = 1

    def depletion_event(_time_s: float, concentrations_m: np.ndarray) -> float:
        return concentrations_m[0]

    depletion_event.terminal = True
    depletion_event.direction = -1

    solution = solve_ivp(
        species_balances,
        (0.0, MAX_DURATION_S),
        (initial_cu2_m, initial_cu1_m),
        events=(saturation_event, depletion_event),
        dense_output=True,
        rtol=1.0e-9,
        atol=1.0e-12,
    )
    if not solution.success or solution.sol is None:
        raise RuntimeError(f"ODE integration failed: {solution.message}")

    event_times = [times[0] for times in solution.t_events if times.size]
    stop_time_s = min(event_times) if event_times else solution.t[-1]
    time_s = np.linspace(0.0, stop_time_s, 600)
    cu2_m, cu1_m = solution.sol(time_s)
    flux_mol_per_cm2_s = np.array(
        [copper_flux(cu1, cu2) for cu1, cu2 in zip(cu1_m, cu2_m)]
    )
    return time_s, cu2_m, cu1_m, flux_mol_per_cm2_s, km


def main() -> None:
    time_s, cu2_m, cu1_m, flux, km = simulate()
    initial_mass_balance = 2.0 * CU2_INITIAL_M + CU1_INITIAL_M
    mass_balance_error_m = np.max(
        np.abs((2.0 * cu2_m + cu1_m) - initial_mass_balance)
    )
    if mass_balance_error_m > 1.0e-7:
        raise RuntimeError(
            f"Copper mass balance error is too large: {mass_balance_error_m:.3e} M"
        )

    etch_rate_um_per_min = (
        flux
        * COPPER_MOLAR_MASS_G_PER_MOL
        / COPPER_DENSITY_G_PER_CM3
        * 10_000.0
        * 60.0
    )

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(time_s / 3600.0, etch_rate_um_per_min, color="tab:blue")
    axis.set_yscale("log")
    axis.set_xlabel("Time (h)")
    axis.set_ylabel("Copper etch rate (µm/min)")
    axis.set_title("Baseline copper etch-rate decay (no oxygen regeneration)")
    axis.grid(True, which="both", alpha=0.3)
    figure.tight_layout()

    output_path = Path(__file__).with_name("etch_rate.png")
    figure.savefig(output_path, dpi=160)

    print(f"Modified Levich mass-transfer coefficient: {km:.3e} cm/s")
    print(f"Cu(I) at end of run: {cu1_m[-1]:.6f} M")
    print(f"Cu(II) at end of run: {cu2_m[-1]:.6f} M")
    print(f"Maximum mass-balance error: {mass_balance_error_m:.3e} M")
    print(f"Plot saved to {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
