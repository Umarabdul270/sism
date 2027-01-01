# SISM research-proposal alignment assessment

**Source document:** `REVISED STRUDCTURED CHAPTER ONE - THREE FOR SIMULATION.docx`  
**Google Drive file ID:** `1xlD4Xxtw1RKvVOVVlxA5TBzeA2f2a-66`  
**Document title in the file:** *Development of a Field-Scale Simulation Model for Hydraulic Design and Evaluation of Surface Irrigation Systems*  
**Assessment date:** 2026-12-09  
**Canonical implementation root:** `src/sism` (the legacy `site/src/sism` copy was not used)

## Executive assessment

The Drive document is a thesis/proposal excerpt containing Chapters One–Three,
not a field-data archive. SISM already contained the main hydraulic and
infiltration formulations. This review found and remediated several gaps between
that implementation and the proposal:

- the five shipped field CSV templates could not be read by the repository's own
  loader;
- `spatial_field` was declared in configuration but was not loaded or used;
- infiltration parameter estimation, hydraulic calibration, scenario sweeps,
  sensitivity analysis, and design optimization were absent;
- implicit-solver iteration counts were absent from diagnostic output; and
- the notebook documentation did not distinguish implemented computational
  capabilities from field validation that still requires measurements.

The computational framework is now substantially aligned with the proposal.
**It is not scientifically validated against the IAR Samaru field trial yet.**
The document does not supply the required field observations, randomized block
replicates, or an independent validation dataset. No such data or validation
claim has been fabricated.

Status labels below mean:

- **Implemented** — code and a reproducible check are present.
- **Partial** — the computational interface exists, but a scientific or numerical
  limitation remains.
- **Field-data required** — the proposal requires measurements that are not in the
  Drive document.
- **Not implemented** — no claim of coverage is made.

## Requirements matrix

| Proposal requirement | SISM evidence | Status / remaining action |
|---|---|---|
| Python scientific, open, modular implementation | Layered package under `src/sism`; NumPy/SciPy/Pandas/Matplotlib/Numba dependencies; notebook executes module cells without materializing `.py` files | **Implemented** |
| Full 1D Saint-Venant hydrodynamics | `FullHydrodynamicSolver`, conservative Rusanov flux, source terms, CFL control, dry/wet treatment | **Implemented**; analytic and event verification tests pass |
| Zero-inertia, kinematic-wave, and volume-balance alternatives | `ZeroInertiaSolver`, `KinematicWaveSolver`, `VolumeBalanceSolver` behind a common solver interface | **Partial** for zero-inertia level-basin step control; see limitations |
| Furrow, border, and basin geometry | Triangular, power-law/parabolic, and rectangular sections; level-basin validation | **Implemented** |
| Free, blocked, cutback, and basin boundaries | Boundary handlers and configuration capability checks | **Implemented** for the stated scope |
| Surge irrigation | Related literature discusses surge, but it is not one of the proposal's stated scope conditions | **Optional hydrograph workflow**, not a dedicated surge solver |
| Finite-volume Rusanov scheme and adaptive CFL stepping | Implemented in the full-HD solver and time-integration layer | **Implemented** |
| Wetting/drying, positivity, and conservative mass accounting | Area floor, velocity limiter, opportunity-time update, and auditable mass ledger | **Implemented**; numerical terms are reported rather than hidden |
| Kostiakov, Kostiakov–Lewis, Green–Ampt, and Swartzendruber infiltration | Four model implementations with rate, cumulative, and inverse relations | **Implemented** |
| Cell-specific/spatial infiltration variability | `spatial_field` CSV now loads into `SpatiallyVaryingInfiltration`; full-HD and volume-balance paths use per-cell factors | **Implemented** as relative response multipliers; parameter-level spatial calibration remains field-data dependent |
| Five field input files | `geometry.csv`, `infiltration.csv`, `inflow.csv`, `boundary.csv`, and `control.csv`; both key/value and shipped wide layouts are accepted | **Implemented**; templates corrected and load-checked |
| Measured advance/recession and infiltration observations | Observation readers, nearest-cell pairing, and fit metrics; cumulative infiltration CSV reader with mm-to-m conversion | **Implemented** |
| Calibration using field measurements | Bounded nonlinear infiltration fitting (`estimate_parameters`/`calibrate_parameters`) and hydraulic fitting against advance/recession (`calibrate_simulation`) | **Implemented computationally**; **field-data required** for actual calibration |
| Independent validation and NSE/RMSE/MAE | `compare`, `fit_metrics`, and `error_metrics.csv`; calibration docstring requires a separate validation series | **Implemented computationally**; **field-data required** for independent validation |
| R², RMSE, and AIC model-selection criteria | Calibration results include all three; `rank_infiltration_models` and `select_infiltration_model` make the selection criterion explicit | **Implemented** |
| Sensitivity to hydraulic, infiltration, and field variables | One-at-a-time sensitivity over dotted configuration paths | **Implemented** |
| Scenario analysis and design optimization | Full-factorial scenarios, parallel joblib sweeps, and bounded differential-evolution optimization | **Implemented** |
| Parallel execution for scenario studies | `run_scenario_sweep(..., n_workers>1)` and parallel OAT sensitivity with joblib | **Implemented**; process workers require an importable installed package |
| AE, DU, DP, and TL performance indicators | `compute_performance` and `performance.csv` | **Implemented** |
| Required output tables | Advance/recession, depth, infiltration, performance, error metrics, diagnostics, mass ledger, and manifest | **Implemented** |
| Diagnostic mass error, CFL, wet cells, velocity, and implicit iterations | Per-step diagnostics now include `n_iterations` in addition to the existing health fields | **Implemented** |
| Randomized complete block field experiment, three replications, 0.522 ha, treatment/inflow levels | No field protocol dataset or observations are present in the Drive document | **Field-data required**; cannot be completed by software alone |
| Local Nigerian calibration/validation benchmarks | APIs are ready, but no IAR measurements or independent validation set are supplied | **Field-data required** |
| Global uncertainty analysis (Sobol/Monte Carlo) | OAT sensitivity and scenario sampling are available; SALib is only an optional dependency | **Not implemented**; do not claim global uncertainty quantification |

## Remediation made in this review

1. **Field input interoperability** — `src/sism/infrastructure/inputs.py` now
   accepts both the original key/value sheets and the wide templates under
   `input/`. It also handles cutback settings, numerical controls, thesis
   Kostiakov aliases (`a`,`b`,`is`), and spatial-field paths. `input/control.csv`
   now includes the required regime and a stable SSP-RK2 CFL setting.
2. **Spatial infiltration** — `SpatiallyVaryingInfiltration` in
   `src/sism/domain/infiltration/base.py` scales rate and cumulative infiltration
   per cell. `src/sism/application/setup.py` validates cell-index, distance, or
   row-ordered CSV tables. The volume-balance quadrature integrates the spatial
   field along the wetted length.
3. **Calibration and model selection** — `src/sism/application/observed.py` adds
   bounded least-squares infiltration estimation, cumulative-infiltration input,
   R²/AIC, and model ranking. `src/sism/application/runner.py` adds hydraulic
   calibration against observed advance/recession series.
4. **Scenario and sensitivity workflows** — the application runner now provides
   validated dotted-path scenario generation, factorial sweeps, OAT sensitivity,
   optional parallel execution, and bounded design optimization.
5. **Diagnostics** — `DiagnosisRow` and `diagnostic.csv` now carry implicit
   solver iteration counts.
6. **Numerical controls** — an optional `dt_max` control is available for the
   proposal's 1 s setting. The verified adaptive default is retained because a
   1 s default caused a regression in the existing velocity-limiter verification.
   The CFL safety limit for SSP-RK2 remains 0.4; Euler can use the higher stable
   range. The default velocity ceiling remains 5 m/s rather than silently changing
   verified behavior to the proposal's nominal 10 m/s.
7. **Notebook-only execution** — the existing Colab notebook's embedded module
   cells were synchronized with the edited root source files. No new Python
   source files were created or materialized. All 51 original files under
   `src/sism`, including `py.typed`, remain present.

## Verification record

The following checks were run with `PYTHONPATH=src` in
`/tmp/sism-colab-venv` (not system Python):

- Final `pytest -q -m 'not slow'` regression: **354 passed, 1 warning**.
- Affected configuration/I/O/full-furrow tests: **71 passed, 1 warning**.
- Ruff and Black checks on every edited source file: **passed**.
- Mypy on the edited domain files, including the geometry type-only cleanup:
  **passed**.
- Shipped `input/` directory: successfully loaded as a 400-cell full-HD scenario.
- Synthetic Kostiakov–Lewis fit: bounded least squares completed and returned
  finite RMSE, NSE, R², and AIC values.
- Synthetic hydraulic fit: Manning roughness was recovered from observed advance
  times in a short event.
- Two-case factorial sweep and OAT sensitivity: completed real simulations.
- Spatial full-HD and spatial volume-balance smoke runs: completed with finite
  per-cell infiltration outputs.
- Optional `dt_max = 0.2` smoke run: every accepted step respected the cap;
  `diagnostic.csv` included `n_iterations`.
- Two-worker factorial sweep: both cases completed; bounded optimization smoke
  test also executed (its deliberately tiny iteration budget is not a claim of
  convergence).
- Full notebook execution: **80 cells, 66 code cells**, including **8/8 proposal
  contract checks**, the field CSV test, and synthetic calibration. The optional
  two-case scenario/sensitivity cell also passed when enabled.

These are software checks, not field validation. The notebook's checked-in copy
has optional outputs disabled; the execution results above were produced from an
in-memory execution copy so generated outputs did not become repository artifacts.

## Required next scientific work

1. Supply the IAR Samaru geometry, soils, hydrographs, boundary treatments,
   advance/recession measurements, cumulative infiltration, and soil-moisture
   observations, including block/replicate identifiers.
2. Split observations into calibration and independent validation sets before
   fitting; report the split and all fit statistics.
3. Run the three-replication randomized block treatments and three inflow levels
   described in the proposal, then compare formulations under identical inputs.
4. Add Monte Carlo or variance-based uncertainty analysis if global uncertainty
   quantification is required; OAT sensitivity alone does not provide it.
5. Resolve or explicitly accept the known zero-inertia level-basin step-control
   limitation before claiming complete four-formulation verification.
6. Decide whether the proposal's nominal numerical controls (CFL 0.8, 10 m/s,
   and 1 s maximum step) should be used for a specific solver/scheme combination;
   retain the documented safety deviations where they are necessary for stability.

Drive handling: the source proposal was read only. At the user's direction, a
separate assessment copy is created as a new Google Doc; no existing document is
modified.
