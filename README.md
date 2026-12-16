# Emigration and labor-market hysteresis

Standalone Julia reproduction code for `revised_bifurcation_trimmed.tex`. It covers the revised three-state model, equilibrium continuation, bifurcation diagrams, basin-switching experiments, Greece calibration, holdout exercise, and all figures used in the paper.

## Run

Use Julia 1.13.4 with the supplied `Code/Project.toml` and `Code/Manifest.toml`. From the repository root:

```sh
julia Code/run_all.jl
```

The master script activates and instantiates the local environment, runs every analysis in the required order, and finishes by checking the regenerated results against the paper. First-time package installation may require internet access. The Greece optimization makes the full run substantially longer than the figure-only calculations.

All paths are relative to this repository. No files from the original project workspace are required.

## Validation

The complete pipeline was run with Julia 1.13.4 on Apple Silicon. All 201 paper-verification checks passed. The master run took 106.5 seconds after dependencies were installed and precompiled; first-time setup and runtimes on other machines will vary.

## Contents

- `Code/models/revised_bifurcation_model.jl`: differential system, Jacobians, equilibrium maps, and equilibrium solvers.
- `Code/parameters/`: illustrative baseline parameters and Greece scenario inputs.
- `Code/analysis/revised_basin_switching.jl`: temporary hiring and revenue disturbances, no-shock controls, basin classification, and crossing-time calculations.
- `Code/analysis/revised_bifurcation_visuals.jl`: revised-model phase planes, trajectories, and disturbance inputs.
- `Code/analysis/bifurcation_continuation.jl`: equilibrium continuation and fold refinement.
- `Code/analysis/revised_bifurcation_diagrams.jl`: F, I, and B bifurcation diagrams for revenue, hiring, and job loss.
- `Code/estimation/fit_revised_greece.jl`: baseline calibration, crisis-amplitude search, scenario fits, and retrospective holdout.
- `Code/analysis/greece_revised_fitted_visuals.jl`: fitted Greece state paths and phase planes.
- `Code/analysis/emigration_series.jl`: gross Greek emigration figure.
- `Code/analysis/verify_paper_outputs.jl`: automated comparison with the paper's figures and numerical claims.
- `Code/run_all.jl`: master runner.

The Julia source files are intentionally free of comments and docstrings.

## Data

The three files under `Code/data/` are the complete inputs:

- `elstat_migration_annual.csv`: annual Greek immigration, emigration, net migration, and population. The paper uses gross emigration of usual residents.
- `revised_greece_monthly_2004_2019.csv`: 192 monthly seasonally adjusted employment observations, indexed to January 2004 = 100, with decimal-time coordinates.
- `revised_greece_annual_2004_2019.csv`: annual employment and emigration measures used by the calibration, including integration endpoints.

The underlying sources are the Hellenic Statistical Authority's Labour Force Survey and Estimated Population and Migration Flows tables, as cited in the paper. Gross emigration includes usual residents of all ages, whereas employment is a survey stock. Their ratio is a descriptive calibration target, not a directly observed worker hazard. The model has no unemployment or inactivity state.

## Outputs

Generated files are written under `Code/results/`:

| Paper material | Main generated files |
|---|---|
| Greek emigration series | `greek_emigration_series.pdf`, `.svg`, `.png` |
| Equilibrium and basin analysis | `revised_bifurcation/revised_equilibria.csv`, `revised_basin_switching_summary.csv` |
| F–I and F–B phase planes | `revised_FI_phase_planes.*`, `revised_FB_phase_planes.*` |
| Disturbed and undisturbed solution | `revised_solution.pdf`, `.svg` |
| Bifurcation diagrams | `revised_bifurcation_R*`, `revised_bifurcation_J*`, `revised_bifurcation_delta*` |
| Greece fit | `greece_revised_calibration.csv`, `greece_revised_fit_summary.csv`, `greece_revised_holdout.csv` |
| Greece fitted path and figures | `greece_base_fitted_phase_path.csv`, `greece_base_fitted_outcomes.*`, `greece_base_fitted_FI_phase_plane.*`, `greece_base_fitted_FB_phase_plane.*` |

Files for the phase planes and bifurcation diagrams are in `Code/results/revised_bifurcation/`. The remaining files are directly in `Code/results/`. PNG previews for the fitted Greece figures are also written under `validation/greece-fitted-previews/`.

## Verification

The final master-script stage writes `Code/results/paper_verification_report.txt`. It checks:

- all required figure files;
- baseline states, stability, and full-Jacobian spectra;
- fold values, nondegeneracy calculations, residuals, and the lower-revenue-fold Jacobian;
- basin-switching inputs and crossing times;
- Greece calibration values, fitted amplitudes, RMSEs, and holdout errors;
- the reported turning points, final 2020 allocation, and remaining allocation gaps.

The runner raises an error if any check fails. Numerical comparisons use tolerances based on the precision displayed in the paper; exact optimizer agreement can vary slightly across Julia versions, platforms, and numerical libraries.
