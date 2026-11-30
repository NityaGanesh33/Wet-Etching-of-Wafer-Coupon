# Copper Wet Etching Bath Dynamics & Regeneration Model

## Run the baseline model

Use Python 3.10 or newer. From the repository root in an Anaconda Prompt or a
terminal where `python` is available, create a virtual environment, install
the packages, and run the script:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe model.py
```

`model.py` integrates the two bath concentration balances with oxygen
regeneration disabled, checks copper mass conservation, and plots the copper
etch rate against time. The plot is shown and saved as `etch_rate.png`.
NumPy, SciPy, and Matplotlib are the only required packages.

The starter values are illustrative: `D = 6.0 × 10⁻⁶ cm²/s`,
`C_sat = 0.6 M`, `ν = 0.01 cm²/s`, `c = 10`, and `Q = 1 mL/min`.
The plan does not specify numerical values for `ν` or `Q`, so those inputs
and the resulting rate are not yet experimentally validated. The script stops
when Cu(I) is within `10⁻⁶ M` of `C_sat`; this avoids waiting for an
asymptotic approach to exact saturation.

Run the focused checks with `python -m unittest discover -s tests`.

## Next steps and blockers

Next we will add oxygen-driven regeneration, digitize the cited experimental
etch-rate data, and fit the uncertain parameters before building the planned
SALib sensitivity analysis. We still need to verify the effective flow-to-
rotation conversion and consistent units for the empirical coefficient `c`;
the cited data are also needed to address the `c`/`C_sat` identifiability
trade-off.

## The system and the question
We are modeling the batch etching of a flat copper surface in an acidic cupric chloride bath (3.5 M CuCl₂ + 0.5 M HCl) with oxygen-assisted regeneration at room temperature. We want to determine how cuprous ion (Cu(I)) accumulation and CuCl surface film formation throttle the etch rate over time, whether mass transport or film solubility limits the process, and how much dissolved oxygen regeneration extends bath lifetime before replacement is needed.

## Inputs → physics → outputs
- **Inputs:** Solution flow rate (`Q`), initial Cu(II) and Cu(I) concentrations (`C₂,₀`, `C₁,₀`), dissolved oxygen concentration (`[O₂]`), and copper area-to-bath volume ratio (`A/V`).
- **Physics:**
  - Convective mass transport of cuprous chloride complexes away from the CuCl surface layer via a modified Levich correlation: `k_m = 0.62 · D^(2/3) · ν^(-1/6) · c · Q^(1/2)`
  - Film-limited surface etch rate: `N = k_m · (C_sat − C₁) / 2`
  - Well-mixed bath species balances with first-order oxygen regeneration (`R = k_R · C₁`):
    - `dC₂/dt = −N · (A/V) + R`
    - `dC₁/dt = 2N · (A/V) − R`
- **Outputs:** Instantaneous copper etch rate `N(t)`, bath concentration profiles `C₁(t)` and `C₂(t)`, and bath half-life (time until `N(t)` drops to 50% of its initial value), compared against experimental foil etch rates from Georgiadou & Alkire (1993, 1998).

## Uncertain inputs
- **Cu(I) saturation concentration (`C_sat`):** 0.2 – 1.0 M (initial estimate from CuCl solubility constants in Lee & Nobe, 1986; refined via least-squares fit).
- **Effective flow-to-rotation constant (`c`):** 10 – 500 rad^(1/2)·s^(1/2)·mL^(-3/2) (fitted to channel etch rate data in Georgiadou & Alkire, 1993).
- **Oxygen regeneration rate constant (`k_R`):** 10⁻⁵ – 10⁻² s⁻¹ (fitted to aerated etch rate data in Georgiadou & Alkire, 1998).
- **Cuprous complex diffusivity (`D`):** 4.0 × 10⁻⁶ – 8.0 × 10⁻⁶ cm²/s (literature spread around Table III in Georgiadou & Alkire, 1993).
- **Operating ranges:** Initial Cu(II) `C₂,₀` (2.0 – 4.0 M), initial Cu(I) `C₁,₀` (0.0 – 0.5 M), dissolved `O₂` (0 – 8 ppm), and `A/V` ratio (0.01 – 0.1 cm⁻¹).

## Three key references
1. **Georgiadou, M.; Alkire, R. *J. Electrochem. Soc.* 1993, 140 (5), 1340–1347.** Gives the CuCl surface-film reaction mechanism, physical properties (`D`, `ν` in Table III), and experimental copper foil etch rates (Table II) used for parameter fitting and validation.
2. **Georgiadou, M.; Alkire, R. *J. Appl. Electrochem.* 1998, 28, 127–134.** Provides the kinetic model for oxygen-driven regeneration of Cu(I) back to Cu(II) and dissolved oxygen solubility data (Table 2).
3. **Lee, H. P.; Nobe, K. *J. Electrochem. Soc.* 1986, 133 (10), 2035–2043.** Supplies the chloride complexation equilibria and CuCl solubility limits used to bound `C_sat`.

## The first thing you’ll compute
A baseline Python script using `scipy.integrate.solve_ivp` that integrates the two bath ODEs (`C₁(t)` and `C₂(t)`) at fixed room temperature with nominal literature parameters (no oxygen regeneration, `R = 0`), verifying strict copper mass conservation (`2ΔC₂ + ΔC₁ = 0`) and plotting etch rate decay `N(t)` until Cu(I) reaches `C_sat`.

## Who does what, for now
- **Nitya Ganesh:** Set up GitHub repository, digitize experimental tables from Georgiadou & Alkire (1993, 1998), and implement `scipy.optimize.least_squares` parameter estimation.
- **Conor Licklider:** Implement the core 2-ODE `solve_ivp` bath simulation, verify mass-balance edge cases (such as Cu(II) depletion guards), and build the `SALib` Morris/Sobol sensitivity analysis pipeline.

## Use of AI
- **Tools used:** Claude (NEU Subscription), Gemini, and GitHub Copilot in VS Code (for the baseline implementation and run instructions).
- **Purpose:** Used to clarify copper-chloride complexation mechanisms, locate peer-reviewed references, identify identifiability trade-offs between `c` and `C_sat`, and structure the Milestone 0 plan.
- **Verification:** All reaction stoichiometries, Levich scaling exponents, and parameter ranges are cross-checked directly against primary experimental tables in Georgiadou & Alkire (1993, 1998) and Lee & Nobe (1986).
