# SISM — Surface Irrigation Simulation Model

A field-scale, physics-based simulator for the **hydraulic design and evaluation of
surface (furrow, border and basin) irrigation systems**, built on the one-dimensional
Saint-Venant equations with optional zero-inertia, kinematic-wave and volume-balance
approximations.

Developed as the computational component of a PhD thesis:

> *Development of a Field-Scale Simulation Model for Hydraulic Design and Evaluation
> of Surface Irrigation Systems*
> Aliyu Salisu Ibrahim — Department of Agricultural and Bio-Resources Engineering,
> Ahmadu Bello University, Zaria, Nigeria.

## Status

| Phase | Sprint | State |
|---|---|---|
| Foundations (repo, packaging, config contracts, CLI, CI) | S0 | ✅ complete |
| Geometry + infiltration models | S1 | ✅ complete |
| Hydraulic core (Rusanov flux, source terms, CFL) | S2 | ✅ complete |
| Full-HD finite-volume solver (event assembly, mass ledger) | S3 | ✅ complete |
| Simplified formulations (kinematic, volume balance) | S4 | ✅ complete |
| Zero-inertia solver (draining furrow) | S4.1 | ⚠️ partial |
| I/O contracts, performance metrics, `sism run` | S5 | ✅ complete |
| Field data, calibration, validation | S6 | ⚠️ computational workflows added; field validation pending |
| Sweeps, sensitivity, documentation | S7 | ⚠️ sweeps, sensitivity and optimization added; uncertainty/field studies pending |
| Hardening and `v1.0.0-thesis` release | S8 | ⬜ |

See [`docs/SIRM_SOFTWARE_DEVELOPMENT_PLAN.md`](docs/SIRM_SOFTWARE_DEVELOPMENT_PLAN.md)
for the full architecture and roadmap, and
[`docs/research_proposal_assessment.md`](docs/research_proposal_assessment.md)
for the Drive-document requirements matrix, remediation, verification, and remaining
field-data limitations.

## Install

```bash
# Recommended: reproducible conda environment
conda env create -f environment.yml
conda activate sism
pip install -e ".[dev]"

# Or with pip only
python -m pip install -e ".[dev]"
```

## Google Colab

A ready-to-run notebook is available at [`colab/SISM_Colab.ipynb`](colab/SISM_Colab.ipynb).
It contains executable in-memory cells for every tracked file from `src/sism`
(50 Python files plus the `py.typed` marker), runs a shortened example, plots the
results, and exports the standard CSV/JSON outputs without creating SISM `.py`
files. Open it in Colab with:

```text
https://colab.research.google.com/github/Umarabdul270/sism/blob/main/colab/SISM_Colab.ipynb
```

See [`colab/README.md`](colab/README.md) for branch selection, optional
comparison/test cells, custom scenarios, and output downloads.

## Quick start

```bash
sism version                 # package + numerical library versions
sism info                    # modelling capability space
sism validate examples/furrow_blocked.toml
sism run examples/furrow_blocked.toml --out runs/furrow
sism run data/samaru_2024/ --observed observations/advance.csv   # field-data folder
```

## What is currently implemented

**Sprints S0–S5** establish the software foundation, the geometry and
infiltration layers, the hydraulic core, a working full hydrodynamic event
solver, the kinematic-wave and volume-balance formulations, and the I/O and
analysis layer that turns a run into the tables a validation chapter needs.
Zero-inertia is assembled but is **not yet usable on a draining furrow, and it
stalls on a level basin** (see the CHANGELOG); both are the first item of S4.1.

- **Layered architecture** (`interfaces → application → domain ← infrastructure`)
  with the dependency rule enforced by `import-linter` in CI.
- **Capability enumerations** (`sism.domain.enums`) — sections, infiltration models,
  flow regimes, boundary conditions — so the modelling space is closed and documented.
- **State vector** with positivity invariants (Eq. 3.88 dry-bed initial condition).
- **Configuration contracts** (`sism.infrastructure.config`) using pydantic: every
  physically impossible setup is rejected *before* the time loop, including basins with
  slope, volume-balance runs with free outflow, and mismatched upstream conditions.
- **Provenance manifest** — code version, library versions, git commit and a stable
  SHA-256 config digest, so that any reported result is reproducible.
- **Field-data I/O** (`sism.infrastructure.inputs`) — the five input files of
  thesis Sec. 3.3.3, as `key,value` sheets or the shipped wide CSV layout, plus a
  `time_s,q_m3s` hydrograph, or as a single TOML scenario. Missing keys, stray
  units, non-monotonic times and negative discharges are named, not defaulted.
- **Spatial infiltration** — an optional per-cell response table is loaded and
  applied by the cell-based solvers and integrated by the volume-balance solver.
- **Research workflows** — bounded infiltration and advance/recession calibration,
  R²/RMSE/AIC model ranking, factorial scenario sweeps, OAT sensitivity, optional
  parallel execution, and bounded scenario optimization are available from
  `sism.application`. Actual field calibration and independent validation still
  require the IAR measurements; see `docs/research_proposal_assessment.md`.
- **Output contract** (`sism.application.outputs`) — eight files
  (`advance_recession`, `depth_profiles`, `infiltration_profiles`,
  `performance`, `error_metrics`, `diagnostic`, `mass_ledger`,
  `run_manifest.json`) in long format, with the ledger written as auditable rows
  rather than in a log line.
- **Irrigation metrics** (`sism.domain.metrics`) — AE (2.19), DU by low-quarter
  (2.20), DP (2.26), TL (2.28), and RMSE / MAE / NSE / PBIAS. `AE + DP + TL = 1`
  holds exactly; any shortfall is reported as `unaccounted` rather than absorbed.
- **CLI** (`sism`) with `version`, `info`, `validate`, `run`. `run` accepts a
  scenario TOML or a field-data directory and exits `0` closed, `1` outside
  tolerance, `2` bad input, `3` diverged.
- **Cross-sections** (`sism.domain.geometry`): triangular, power-law, parabolic and
  rectangular, each with closed-form area, top width, wetted perimeter, first moment
  of area `I1`, and an exact `depth(A)` inversion. `I1` is verified against Simpson
  quadrature — it is the term most hand-rolled finite-volume codes get wrong.
- **Infiltration models** (`sism.domain.infiltration`): Kostiakov, Kostiakov–Lewis,
  Green–Ampt and Swartzendruber, each with rate, cumulative depth, and an inverse
  relation for the volume-balance advance. Every inverse converges to machine
  precision.
- **Hydraulic core** (`sism.domain.hydraulics`): Rusanov flux with the
  hydrostatic term from the true first moment of area, Manning friction with a
  velocity limiter, gravity and infiltration sources, wetting/drying treatment,
  and adaptive CFL time stepping.
- **Boundary conditions** (`sism.domain.boundary`): ghost-cell implementation, so
  the flux loop has no branch on boundary type — blocked end (Eq. 3.86), free
  outflow (Eq. 3.87), upstream hydrograph, and enclosed basin.
- **Verification benchmarks**: Ritter dam-break against the analytic solution,
  lake-at-rest well-balancing, and normal-depth friction/slope balance.
- **Full hydrodynamic solver** (`sism.domain.solvers.FullHydrodynamicSolver`) —
  Rusanov flux, Manning friction and gravity sources, split infiltration, ghost
  cell boundaries with prescribed face fluxes, adaptive CFL stepping.
- **Mass ledger** that closes to round-off, reporting the volume manufactured by
  the positivity machinery (`numerical_m3`) rather than hiding it, so a
  non-conservative run is visible instead of merely plausible.
- **Four formulations behind one interface** (`sism.domain.solvers`): full HD,
  zero-inertia, kinematic wave and volume balance, selectable by `regime` in the
  configuration and sharing the wetting/drying, infiltration and ledger
  machinery so that a difference between them is only ever the momentum closure.
- **Test suite**: 354 tests, 94.4 % coverage, including property-based tests
  (`hypothesis`) and a `verification` marker for the analytic benchmarks that gate
  every release.

### Running an event

```python
from sism.application.runner import run_simulation
from sism.infrastructure.config import SimulationConfig

result = run_simulation(SimulationConfig.model_validate({...}))
result.ledger.summary(storage_volume)   # closed volume balance
result.advance_time, result.recession_time
```

Switching formulation is one field:

```python
cfg["regime"] = "kinematic_wave"   # or "volume_balance", "zero_inertia", "full_hd"
```

A solver declares the boundaries it can represent, and the run driver rejects a
combination it cannot honour rather than producing a plausible wrong answer - a
kinematic wave cannot reflect off a blocked end, so that pairing fails loudly.

All four formulations run the examples and produce the complete output contract.
Zero-inertia was repaired in S4.1: the divergence was a diverging Picard
iteration rather than a physical instability, and the stalled level-basin front
was a dry-front gradient special case that removed the only driving force on a
zero slope. Both fixes are in `CHANGELOG.md`.

**Zero-inertia now solves each step exactly.** The damped Picard sweep has been
replaced by Newton's method on the discrete balance: an analytic Jacobian, a
tridiagonal Thomas solve, and a backtracking line search. On the dashboard's three
cases the step count fell by an order of magnitude and the mass-balance error from
1e-06 to 1e-15, and the shipped 3600 s border example now finishes in 33 s.
One shipped example still stops short - the 5400 s level basin reaches t = 4670 s
and is then limited by its step control rather than by correctness. See
`CHANGELOG.md`.

## Running it in the browser

A Streamlit front end drives the simulator end to end:

```bash
pip install "streamlit>=1.40"
python3 dashboard/build_data.py     # once: bakes the review page's artifacts (~90 s)
streamlit run dashboard/Home.py
```

* **Run a simulation** - field, soil, water and numerical settings, validated by the
  model's own `SimulationConfig`, then run and inspected: depth profiles, advance and
  recession, the mass ledger, AE/DU/DP/TL, the step history, and the seven output files.
* **Compare regimes** - the same event under every formulation that can honour its
  boundaries, with an outcome table showing the water each one had to *manufacture*.
* **Run history** - reopen any run in `runs/`, or upload one zipped from elsewhere.
* **Repair review** - the S4.1 zero-inertia evidence, from baked artifacts.

The app computes no hydraulics: every number it shows comes from `run_simulation` or
from a file the model wrote. See `dashboard/README.md`.

## Architecture at a glance

```
interfaces/     CLI, programmatic API
application/    runners, sweeps, calibration, sensitivity
domain/         PURE PHYSICS: geometry, infiltration, hydraulics, boundary,
                solvers, time integration, metrics
infrastructure/ config, CSV/TOML I/O, logging, provenance, plotting
```

The `domain` layer performs no I/O and imports nothing from the layers above it. That
is what allows the four hydraulic formulations to be run under *identical* boundary
conditions and input data — the central comparative claim of the thesis.

## Quality gates

```bash
ruff check .                # lint
black --check .             # format
mypy src/sism/domain        # strict typing on the physics layer
lint-imports                # architectural boundaries
pytest -m "not slow" --cov=sism
pytest -m verification      # analytic benchmarks
```

## Citation

```bibtex
@phdthesis{ibrahim_sism,
  author = {Ibrahim, Aliyu Salisu},
  title  = {Development of a Field-Scale Simulation Model for Hydraulic Design
            and Evaluation of Surface Irrigation Systems},
  school = {Ahmadu Bello University, Zaria},
  note   = {SISM software, version 0.1.0}
}
```

## Licence

MIT — see `pyproject.toml`. The model is intended to remain open and extensible so
that other researchers in data-scarce regions can adopt and extend it.
