# Copper Wet Etching Bath Dynamics & Regeneration Model

## Run the model

Use Python 3.10 or newer. From the repository root in an Anaconda Prompt or a
terminal where `python` is available, create a virtual environment, install
the packages, and run the script:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe copper_etch.py
```

`copper_etch.py` (paired with `copper_etch.ipynb` via Jupytext) integrates the
two bath concentration balances with and without oxygen regeneration, verifies
copper mass conservation and analytical limits, runs an 8-parameter Sobol
global sensitivity analysis, calibrates parameters against published foil etch
data, and sweeps oxygen regeneration rates (`k_R`). All generated figures are
saved to `figures/` (`analytical_verification.png`, `first_results.png`,
`sensitivity.png`, `parameter_fit.png`, and `oxygen_regen_sweep.png`).
NumPy, SciPy, Matplotlib, and SALib are the required packages.

The baseline 48-hour run uses nominal values: `D = 6.0 × 10⁻⁶ cm²/s`,
`C_sat = 0.60 M`, `ν = 0.01 cm²/s`, `c = 10.0`, `Q = 1.0 mL/min`,
`A/V = 0.05 cm⁻¹`, and `k_R = 2.0 × 10⁻⁴ s⁻¹` (which yields an un-aerated
half-life `t_1/2 = 6.80 h`; using the least-squares calibrated `c = 7.38`
yields `t_1/2 = 9.31 h`).

## Project status & model limitations
- **Completed:** Implemented the 2-ODE `solve_ivp` bath model, closed-form analytical and stoichiometric verification, 8-parameter Sobol sensitivity analysis (`N = 256`, 2,560 runs), nonlinear least-squares calibration against Georgiadou & Alkire (1993, 1998) batch foil data, and `k_R` bath-life sweep.
- **Physical limits noted in the final report:**
  1. **Acid exhaustion:** Regeneration (`4 Cu⁺ + O₂ + 4 H⁺ → 4 Cu²⁺ + 2 H₂O`) consumes 1 mol `H⁺` per mol `Cu⁺` regenerated; in a 0.5 M HCl bath, acid depletes after 0.5 M of regeneration (~9 h at `k_R = 2 × 10⁻⁴ s⁻¹`), bounding practical bath life unless HCl is replenished.
  2. **Gas-liquid O₂ transfer:** Sustaining `R ≈ 4 × 10⁻⁶ M/s` against ~0.25 mM dissolved `O₂` requires volumetric mass transfer `k_L a ≳ 0.015 s⁻¹`.
  3. **Coupon thickness:** At ~0.64 µm/min, 48 h at constant surface area removes ~1.8 mm of copper (valid for thick coupons/plates ≥ 2 mm).
- **Final Report (Overleaf):** `<ADD_YOUR_OVERLEAF_LINK_HERE>`

## The system and the question
We are modeling the batch etching of a flat copper surface in an acidic cupric chloride bath (3.5 M CuCl₂ + 0.5 M HCl) with oxygen-assisted regeneration at room temperature. We want to determine how cuprous ion (Cu(I)) accumulation and CuCl surface film formation throttle the etch rate over time, whether mass transport or film solubility limits the process, and how much dissolved oxygen regeneration extends bath lifetime before replacement is needed.

## Inputs → physics → outputs
- **Inputs:** Solution flow rate (`Q`), empirical flow calibration coefficient (`c`), initial Cu(II) and Cu(I) concentrations (`C₂,₀`, `C₁,₀`), first-order oxygen regeneration rate (`k_R`), Cu(I) saturation solubility (`C_sat`), diffusivity (`D`), and copper area-to-bath volume ratio (`A/V`).
- **Physics:**
  - Convective mass transport of cuprous chloride complexes away from the CuCl surface layer via a modified Levich correlation: `k_m = 0.62 · D^(2/3) · ν^(-1/6) · c · Q^(1/2)`
  - Film-limited surface etch rate: `N = k_m · (C_sat − C₁) / 2`
  - Well-mixed bath species balances with first-order oxygen regeneration (`R = k_R · C₁`):
    - `dC₂/dt = −N · (A/V) + R`
    - `dC₁/dt = 2N · (A/V) − R`
- **Outputs:** Instantaneous copper etch rate `N(t)`, bath concentration profiles `C₁(t)` and `C₂(t)`, bath half-life `t_50%` (time until `N(t)` drops to 50% of its initial value), and 48-hour steady-state etch flux, compared against experimental foil etch rates from Georgiadou & Alkire (1993, 1998).

## Uncertain inputs & Sobol sensitivity ranges
- **Effective flow calibration coefficient (`c`):** `5.0 – 15.0` (benchtop cell hydrodynamic spread around nominal `10.0`; fitted `7.38 ± 0.12`).
- **Circulation / sparging flow rate (`Q`):** `0.5 – 5.0 mL/min` (benchtop pump operating range around nominal `1.0 mL/min`).
- **Cu(I) saturation concentration (`C_sat`):** `0.45 – 0.75 M` (chloride solubility range around nominal `0.60 M`; fitted `0.8118 ± 0.0086 M`).
- **Oxygen regeneration rate constant (`k_R`):** `5.0 × 10⁻⁵ – 5.0 × 10⁻⁴ s⁻¹` (sampled log-uniformly across moderate-to-strong aeration rates around nominal `2.0 × 10⁻⁴ s⁻¹`; residual air fit `2.013 × 10⁻⁶ s⁻¹`).
- **Cuprous complex diffusivity (`D`):** `4.5 × 10⁻⁶ – 7.5 × 10⁻⁶ cm²/s` (literature spread around Table III in Georgiadou & Alkire, 1993).
- **Area-to-volume ratio (`A/V`):** `0.01 – 0.10 cm⁻¹` (coupon-to-batch loading range around nominal `0.05 cm⁻¹`).
- **Initial concentrations:** Initial Cu(II) `C₂,₀` (`2.0 – 4.0 M`) and initial Cu(I) carryover `C₁,₀` (`0.0 – 0.3 M`).

## Three key references
1. **Georgiadou, M.; Alkire, R. *J. Electrochem. Soc.* 1993, 140 (5), 1340–1347.** Gives the CuCl surface-film reaction mechanism, physical properties (`D`, `ν` in Table III), and experimental copper foil etch rates (Table II) used for parameter fitting and validation.
2. **Georgiadou, M.; Alkire, R. *J. Appl. Electrochem.* 1998, 28, 127–134.** Provides the kinetic model for oxygen-driven regeneration of Cu(I) back to Cu(II) and dissolved oxygen solubility data (Table 2).
3. **Lee, H. P.; Nobe, K. *J. Electrochem. Soc.* 1986, 133 (10), 2035–2043.** Supplies the chloride complexation equilibria and CuCl solubility limits used to bound `C_sat`.

## Team contributions
- **Nitya Ganesh Pavanasam Mohanavel:** Set up GitHub repository and Jupytext workflow, digitized experimental tables from Georgiadou & Alkire (1993, 1998), and implemented `scipy.optimize.least_squares` parameter estimation.
- **Conor Licklider:** Implemented the core 2-ODE `solve_ivp` bath simulation, verified mass-balance and analytical limits, and built the `SALib` Sobol global sensitivity analysis pipeline.
- **MohanBalaji Karuturi:** Implemented the oxygen regeneration (`k_R`) bath-life sweep analysis, evaluated diminishing returns vs. mass-transfer limits, and synthesized report conclusions and physical limitations.

## Use of AI
- **Tools used:** Claude (NEU Subscription), Gemini, and GitHub Copilot in VS Code (for code structure, Jupytext synchronization, and documentation).
- **Purpose:** Used to clarify copper-chloride complexation mechanisms, locate peer-reviewed references, identify identifiability trade-offs between `c` and `C_sat`, and structure the modeling and reporting workflow.
- **Verification:** All reaction stoichiometries, Levich scaling exponents, analytical limits, and parameter ranges are cross-checked directly against primary experimental tables in Georgiadou & Alkire (1993, 1998) and Lee & Nobe (1986).
