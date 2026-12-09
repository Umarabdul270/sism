# Software Architecture & Development Plan
## Field-Scale Surface Irrigation Simulation Model (SISM)
### "Development of a Field-Scale Simulation Model for Hydraulic Design and Evaluation of Surface Irrigation Systems"

| Item | Detail |
|---|---|
| Document type | Software architecture + development plan |
| Version | 1.0 (draft for supervisory review) |
| Scope | Chapter 3 §3.3, §3.5–3.10 and the Equation-to-Python Traceability Specification |
| Target release | v1.0.0 (thesis-defensible build), preceded by v0.1–v0.9 internal releases |
| Stack | Python 3.11+, NumPy, SciPy, Pandas, Matplotlib, Numba, pytest, pydantic |
| Author context | PhD research, ABU Zaria — Department of Agricultural & Bio-Resources Engineering |

---

## 1. Purpose and guiding principles

The thesis commits to a **modular, transparent, open-source, extensible** model. Software that grows out of research code usually fails on three fronts: it becomes a single 2,000-line script, the physics becomes unreadable, and results cannot be reproduced. The architecture below is designed to structurally prevent those failures.

Six governing principles, in priority order:

1. **Physics first, then speed.** Every numerical kernel states the equation it implements (equation number in the docstring) and has a unit test against an analytical or benchmark result. Optimisation (Numba) is applied only *after* the pure-Python reference implementation passes verification.
2. **Separate "what" from "how".** The domain layer (physics) knows nothing about files, plots, or the CLI. This is what makes the four flow-regime solvers swappable under *identical* boundary conditions — the core scientific contribution of the study.
3. **Two implementations of every kernel.** A slow, readable `reference` implementation and a `@njit` fast path, both tested against each other (`np.testing.assert_allclose`). Numerical trust comes from agreement, not from cleverness.
4. **Determinism and provenance.** Every run writes a machine-readable manifest (inputs hash, code version, library versions, solver settings). Re-running must produce bit-identical results.
5. **Fail loudly, diagnose richly.** Silent numerical failure is the worst outcome. Mass-balance violations, CFL breaches, and non-physical depths raise or are logged with cell index, time, and state.
6. **Data contracts are explicit.** Typed config objects validate physics at the boundary (e.g. `a ∈ (0,1)`, `n > 0`, `Δx > 0`, `CFL ∈ (0,1]`). No unpacking of raw dicts deep inside the solver.

---

## 2. Architectural decisions (ADR summary)

| # | Decision | Rationale | Consequence |
|---|---|---|---|
| ADR-01 | **Layered (hexagonal) architecture**: `interfaces → application → domain ← infrastructure` | Domain physics must be usable from CLI, notebooks, and future GUI unchanged | One extra indirection layer; enforced by import-linter in CI |
| ADR-02 | **Strategy pattern** for infiltration models and flux/solver families | Thesis requires Kostiakov-Lewis / Green-Ampt / Swartzendruber × HD / ZI / KW / VB selectable at run time | One `Protocol` per axis; new model = new class, zero edits elsewhere |
| ADR-03 | **Cell-centred finite volume, ghost-cell boundaries** | Conservative, handles wetting/drying, matches §3.10 scheme | Boundary conditions become *state assignments* on ghost cells, not special cases in the flux loop |
| ADR-04 | **Method-of-lines with explicit SSP-RK2 by default, Euler available** | Explicit Euler (as written in §3.10.4) is only 1st order and marginal at CFL 0.9; RK2 gives 2nd order for the same CFL budget | Slight cost per step; strictly better accuracy in benchmarks. Euler retained for exact reproduction of the thesis specification |
| ADR-05 | **Semi-implicit (sub-stepped) treatment of infiltration source term** | Explicit infiltration can drive `A < A_min` at small depths — the single most common source of instability in surface-irrigation codes | Infiltration removed analytically/iteratively within the step; positivity guaranteed |
| ADR-06 | **SI units internally, unit-labelled fields** | Mixed mm/min and m/s in the literature is a classic bug source | Conversion only in the input layer; all domain objects in m, s, m³/s |
| ADR-07 | **Single declarative scenario file (TOML) with CSV override** | Your §3.3.3 specifies five CSVs; that is 5 files per scenario × dozens of scenarios | Backwards-compatible loader that accepts both; TOML for scenario sweeps |
| ADR-08 | **Numba `@njit(cache=True, fastmath=False)` kernels, pure-Python fallback** | 100–1000× speedup needed for calibration (thousands of runs); `fastmath=False` protects mass conservation | Dual implementation discipline (§1.3) |
| ADR-09 | **No global mutable state; config is frozen dataclass** | Enables parallel scenario execution with `joblib`/`multiprocessing` | Config passed explicitly through call chain |
| ADR-10 | **Golden-file regression tests** | Numerical schemes drift subtly under refactoring | Small canonical runs stored as `.npz` with tolerances |

---

## 3. System context

```
                    ┌──────────────────────────────────────────────┐
   Field data  ───► │  INPUT LAYER   (validation, units, presets)  │
   (geometry,       └────────────────────┬─────────────────────────┘
    inflow, soil)                        │ SimulationConfig (frozen dataclass)
                                         ▼
   ┌──────────────────────────────────────────────────────────────────────────┐
   │  APPLICATION LAYER                                                       │
   │  SimulationRunner · ScenarioSweep · CalibrationEngine · BatchReporter    │
   └────────────────────────────────────┬─────────────────────────────────────┘
                                        │
   ┌────────────────────────────────────▼─────────────────────────────────────┐
   │  DOMAIN LAYER  (pure, testable, no I/O)                                  │
   │                                                                          │
   │  geometry ──► infiltration ──► hydraulics ──► solver ──► boundary        │
   │      │             │               │            │                        │
   │      └─────────────┴───────────────┴────────────┴──► performance metrics │
   └────────────────────────────────────┬─────────────────────────────────────┘
                                        │ SimulationResult + Diagnostics
   ┌────────────────────────────────────▼─────────────────────────────────────┐
   │  INFRASTRUCTURE LAYER                                                    │
   │  CSV/TOML reader-writer · NetCDF/HDF5 writer · Matplotlib plots ·        │
   │  logging · manifest/provenance · diagnostics ledger                      │
   └──────────────────────────────────────────────────────────────────────────┘
                                        │
   ┌────────────────────────────────────▼─────────────────────────────────────┐
   │  INTERFACES:  CLI (typer) · Python API · notebook · [future] web GUI     │
   └──────────────────────────────────────────────────────────────────────────┘
```

**Dependency rule:** arrows point inward only. `domain` may import `numpy`/`numba` and nothing of yours outside `domain`. Enforce with `import-linter`.

---

## 4. Repository and package structure

```
surface_irrigation_model/
├── pyproject.toml                  # PEP 621 metadata, deps, ruff/black/mypy/pytest config
├── README.md
├── CHANGELOG.md
├── environment.yml                 # reproducible conda env for thesis committee
├── src/
│   └── sism/                       # the importable package
│       ├── __init__.py             # public API: run_simulation, SimulationConfig
│       ├── version.py
│       │
│       ├── domain/                 # ── PURE PHYSICS ──────────────────────
│       │   ├── types.py            # enums: FlowRegime, InfiltrationKind, BCKind, SectionKind
│       │   ├── state.py            # StateVector (A, Q, tau) + invariant checks
│       │   ├── geometry/
│       │   │   ├── base.py         # CrossSection Protocol + registry
│       │   │   ├── furrow.py       # triangular (3.1–3.6), power-law/parabolic (3.7–…)
│       │   │   ├── border.py       # wide-rectangular sheet flow
│       │   │   └── basin.py        # level ponded, zero-velocity
│       │   ├── infiltration/
│       │   │   ├── base.py         # InfiltrationModel Protocol + registry
│       │   │   ├── kostiakov.py    # Kostiakov, Kostiakov-Lewis (2.6–2.9)
│       │   │   ├── green_ampt.py   # (2.10), F(t) implicit inversion
│       │   │   ├── swartzendruber.py  # rate + cumulative (2.16)
│       │   │   └── spatial.py      # per-cell parameter fields (θ, Ks multipliers)
│       │   ├── hydraulics/
│       │   │   ├── flux.py         # Rusanov / Lax-Friedrichs (reference + njit)
│       │   │   ├── sources.py      # friction (Manning), gravity, infiltration sink
│       │   │   ├── wave_speeds.py  # c = sqrt(gD), λ = |V|+c, Froude
│       │   │   └── eigen.py        # (reserved: HLL/HLLC for comparison studies)
│       │   ├── boundary/
│       │   │   ├── base.py         # BoundaryHandler Protocol
│       │   │   ├── upstream.py     # Q(t) hydrograph, cutback, time-varying
│       │   │   └── downstream.py   # blocked (3.86), free outflow (3.87), basin
│       │   ├── solvers/
│       │   │   ├── base.py         # Solver Protocol; StepResult
│       │   │   ├── full_hd.py      # full Saint-Venant, FV-Rusanov (2.1–2.2)
│       │   │   ├── zero_inertia.py # (2.3)
│       │   │   ├── kinematic.py    # (2.4)
│       │   │   └── volume_balance.py  # (2.5)–(2.8)
│       │   ├── time_integration/
│       │   │   ├── cfl.py          # adaptive Δt (2.14)
│       │   │   └── schemes.py      # Euler, SSP-RK2, source splitting
│       │   └── metrics/
│       │       ├── performance.py  # AE, DU, DP, TL (2.26–2.28)
│       │       └── errors.py       # RMSE, MAE, NSE, PBIAS, RSR
│       │
│       ├── application/
│       │   ├── runner.py           # SimulationRunner: orchestrate one event
│       │   ├── sweep.py            # ScenarioSweep: Cartesian/design grid
│       │   ├── calibration.py      # scipy least_squares / differential_evolution
│       │   ├── sensitivity.py      # OAT + Sobol (SALib, optional extra)
│       │   └── validation.py       # obs-vs-sim comparison workflow
│       │
│       ├── infrastructure/
│       │   ├── config.py           # pydantic models + loader (TOML & CSV)
│       │   ├── io_csv.py           # the 5 input / 6 output CSV contracts
│       │   ├── io_package.py       # optional HDF5/JSON single-file results
│       │   ├── logging_conf.py     # structured logging
│       │   ├── manifest.py         # provenance + input hashing
│       │   └── plotting.py         # advance/recession, hydrographs, profiles
│       │
│       └── interfaces/
│           ├── cli.py              # `sism run | sweep | calibrate | validate | plot`
│           └── api.py              # documented programmatic entry points
│
├── tests/
│   ├── unit/                       # geometry, infiltration, flux, CFL, metrics
│   ├── verification/               # analytic benchmarks (§11.1)
│   ├── integration/                # full events, all 4 regimes
│   ├── regression/                 # golden files
│   └── data/                       # small fixtures, benchmarks
├── examples/
│   ├── furrow_free.py / .toml
│   ├── border_blocked.py / .toml
│   ├── basin_level.py / .toml
│   └── compare_flow_regimes.py     # the thesis's comparative study
├── input/                          # geometry.csv, infiltration.csv, inflow.csv,
│                                   # boundary.csv, control.csv
├── docs/
│   ├── theory/                     # equation-to-code mapping (auto-checked)
│   ├── user_manual.md
│   └── developer_guide.md
└── runs/                           # output root (git-ignored)
```

---

## 5. Domain data contracts

Frozen, validated, unit-explicit. This is the boundary the rest of the code trusts.

```python
# domain/types.py
from enum import Enum, auto

class SectionKind(Enum):        TRIANGULAR = auto(); POWER_LAW = auto(); PARABOLIC = auto(); RECTANGULAR = auto()
class InfiltrationKind(Enum):   KOSTIAKOV = auto(); KOSTIAKOV_LEWIS = auto(); GREEN_AMPT = auto(); SWARTZENDRUBER = auto()
class FlowRegime(Enum):         FULL_HD = auto(); ZERO_INERTIA = auto(); KINEMATIC_WAVE = auto(); VOLUME_BALANCE = auto()
class UpstreamKind(Enum):       CONSTANT_Q = auto(); HYDROGRAPH = auto(); CUTBACK = auto()
class DownstreamKind(Enum):     BLOCKED = auto(); FREE_OUTFLOW = auto(); BASIN = auto()
```

```python
# infrastructure/config.py  (all SI: m, s, m³/s; infiltration K in m/s^a)
from pydantic import BaseModel, Field, field_validator, model_validator
from typing import Literal

class FieldGeometry(BaseModel):
    length_m: float = Field(gt=0)
    width_m: float = Field(gt=0)
    slope: float                                   # m/m, may be 0 (basin)
    section: SectionKind
    params: dict[str, float]                       # z (side slope) | rho1, rho2 (power law)
    manning_n: float = Field(gt=0)

class InfiltrationSpec(BaseModel):
    kind: InfiltrationKind
    params: dict[str, float]                       # a,b,K | Ks,psi,dtheta | Ss,As,Ks
    spatial_field: str | None = None               # path to per-cell multiplier CSV

class InflowSpec(BaseModel):
    upstream: UpstreamKind
    q_in_m3s: float = Field(ge=0)
    cutback_time_s: float | None = None
    cutback_factor: float | None = Field(default=None, gt=0, le=1.0)
    hydrograph_path: str | None = None             # time, discharge CSV

class BoundarySpec(BaseModel):
    upstream: UpstreamKind
    downstream: DownstreamKind
    cutoff_time_s: float = Field(gt=0)

class NumericalControls(BaseModel):
    dx_m: float = Field(default=0.5, gt=0)
    cfl: float = Field(default=0.8, gt=0, le=1.0)
    t_end_s: float = Field(gt=0)
    scheme: Literal["euler", "ssp_rk2"] = "ssp_rk2"
    output_interval_s: float = Field(gt=0)
    min_area_m2: float = Field(default=1e-6, gt=0)
    max_velocity_ms: float = 5.0
    mass_balance_tol: float = 1e-3

class SimulationConfig(BaseModel):
    geometry: FieldGeometry
    infiltration: InfiltrationSpec
    inflow: InflowSpec
    boundary: BoundarySpec
    numerics: NumericalControls
    regime: FlowRegime

    @model_validator(mode="after")
    def _physical_consistency(self): ...          # basin⇒slope≈0 & downstream=BASIN; VB⇒no momentum
```

**Rule:** if a configuration is physically impossible, it must fail *here* — never inside the time loop.

---

## 6. Core physics interfaces (the strategy layer)

```python
# domain/geometry/base.py
class CrossSection(Protocol):
    def area(self, y): ...                 # A(y)          eq. 3.1 / 3.7
    def depth(self, A): ...                # inverse A → y  (Newton + bracket, njit)
    def top_width(self, y): ...            # T(y)
    def wetted_perimeter(self, y): ...     # P(y)
    def hydraulic_radius(self, y): ...     # R = A/P
    def hydraulic_depth(self, y): ...      # D = A/T   → wave speed
    def first_moment(self, y): ...         # I1 = ∫A dA'  (pressure flux, eq. 2.2)
    def volume_per_cell(self, y, dx): ...  # storage for the mass ledger

# domain/infiltration/base.py
class InfiltrationModel(Protocol):
    def rate(self, t_s, cum_m, **p): ...        # i(t) [m/s]
    def cumulative(self, t_s, **p): ...         # Z(t) [m]
    def inverse_cumulative(self, z_m, **p): ... # needed for VB advance; may raise NotImplementedError
```

Design notes that matter for correctness:

- **`depth(A)` is the hot path.** A vectorised Newton solve with a bracketing safeguard and a closed-form option for triangular/rectangular sections; must return `0` when `A <= A_min`.
- **`first_moment` for the pressure term** — this is where most hand-rolled FV codes for non-rectangular channels go wrong. Derive and unit-test against numerical quadrature of `A(y)`.
- **Green–Ampt requires inverting an implicit equation** for `F(t)`. Provide `inverse_cumulative` via Newton with a robust initial guess, and expose an "advance–time" solver used by volume balance.
- **`inverse_cumulative` returning `NotImplementedError`** is intentional: it lets VB/KW solvers declare their requirement and lets the config validator reject unsupported pairs early.

Solvers implement one interface so the comparison study is a one-line change:

```python
# domain/solvers/base.py
@dataclass
class StepResult:
    state: StateVector
    dt_s: float
    mass_balance_error: float
    dt_next_s: float

class Solver(Protocol):
    def initialise(self, cfg) -> StateVector: ...
    def step(self, state, geometry, infiltration, boundary, t, dt) -> StepResult: ...
    def required_boundary_data(self) -> set[str]: ...   # capability declaration
```

`required_boundary_data()` is the mechanism that makes "same boundary conditions across regimes" *verifiable* rather than aspirational: a solver that silently ignores cutback is caught by a test, not by a reviewer.

---

## 7. Numerical design

### 7.1 Spatial discretisation
- Cell-centred FV, `N = round(L/Δx)`, interface fluxes `F_{i±1/2}`, Rusanov:
  `F_{i+1/2} = ½(F_i + F_{i+1}) − ½ α (U_{i+1} − U_i)`, `α = max(|V_i|+c_i, |V_{i+1}|+c_{i+1})`.
- **Ghost cells** (2 on each side) hold boundary states → BCs never appear as `if` branches inside the flux loop. Blocked end (§3.8.1) = reflective ghost (`Q_ghost = −Q_0`); free outflow = zero-gradient extrapolation; upstream = prescribed `Q(t)` with a depth from the characteristic/normal-depth relation.
- Source terms: friction via Manning `S_f = n²Q|Q| / (A²R^{4/3})`, gravity `gA·S₀`, infiltration sink `i(τ)·P`.
- **Friction-limit safeguard:** cap `S_f` such that the implied velocity decrement cannot exceed the local velocity in one step (prevents the classic Manning sign-flip). Log every activation.

### 7.2 Wetting/drying (§3.9)
Ordered protocol per cell after each update: `A < A_min → A = A_min, Q = 0, τ frozen`; velocity limit `|V| ≤ V_max`; opportunity time `τ += Δt` **only** when `A > A_min`. Tests assert that no cell ever reports `A < 0` and that `Σ τ·Δx` is consistent with the wetted-length history.

### 7.3 Time integration
- Δt from CFL (eq. 2.14) with a 5 % decay on growth (`Δt_next = min(1.05·Δt_CFL, 2·Δt_prev)`) to avoid oscillation. Cap by `output_interval` so output times land exactly.
- Default **SSP-RK2**; `euler` selected for faithful reproduction of §3.10.4.
- **Source splitting (ADR-05):** advective update → then solve infiltration over `Δt` semi-implicitly (fixed-point on `i(τ+Δt)`, 2–3 iterations, bounded to leave `A ≥ A_min`). Remaining infiltration demand is tracked as *deficit* and reported in diagnostics rather than silently discarded — this is the honest way to handle a cell drying out mid-step.

### 7.4 Per-step sequence

```
t = 0; state = dry bed with A = A_min
while t < t_end:
    dt = cfl_dt(state, cfl, dx); dt = min(dt, output_interval - t_partial)
    state_bc  = apply_boundaries(state, hydrograph(t))          # ghost cells
    U_half    = advect(state_bc, dt/2, flux=Rusanov, sources=gravity+friction)
    U_half    = enforce_positivity(U_half)
    U_full    = advect(U_half, dt,   flux=Rusanov, sources=gravity+friction)
    U_full    = split_sources(U_full, dt, infiltration)          # semi-implicit, Δτ sub-stepped
    U_full    = enforce_positivity(U_full); clamp_velocity(U_full)
    update_opportunity_time(U_full, dt)
    ledger.record(t, dt, mass_balance(U_full, inflow=trapezoid(Qin(t))))
    if t hits output grid: emit profile snapshot
    t += dt
compute performance indicators from final + intermediate fields
```

The **mass ledger** (`InfiltrationLedger`/`MassLedger`) accumulates inflow, storage, infiltration, runoff and loss. It closes the loop of eq. 2.5 and is the primary trust signal for the whole model: if it does not balance to < 0.1 % over an event at Δx = 0.5 m, the simulation is declared invalid regardless of how good the advance curve looks.

---

## 8. Application layer

| Component | Responsibility | Key methods |
|---|---|---|
| `SimulationRunner` | One irrigation event: config → engine → result | `run(cfg) -> SimulationResult` |
| `ScenarioSweep` | Factorial/design grid over length, slope, Q, t_co, soil, regime | `run(grid) -> pd.DataFrame` |
| `CalibrationEngine` | Fit `(a, b, K_s, n)` to observed advance/recession | `least_squares`, `differential_evolution`, bounds from field data |
| `SensitivityAnalysis` | OAT ±% and Sobol indices | `oat()`, `sobol()` on AE/DU/DP/TL |
| `ValidationWorkflow` | Pair observations with simulation output, stats, plots | `compare(obs, sim) -> dict` |

Parallelism: `joblib.Parallel(n_jobs=-1, backend="loky")` at the **scenario** level only (each run is independent and stateless by ADR-09). Never parallelise inside a time loop.

---

## 9. I/O contracts

### 9.1 Inputs — keep the five CSVs, add one scenario file
Both are supported. CSV for hand-entered field data (your §3.3.3); TOML for programmatic sweeps.

| File | Columns / keys | Validation |
|---|---|---|
| `geometry.csv` | `length_m, width_m, slope, section, z, rho1, rho2, manning_n` | `section ∈ enum`; required params per section |
| `infiltration.csv` | `kind, a, b, K, is, Ks, psi, dtheta, Ss, As` | params required by `kind` only |
| `inflow.csv` | `time_s, q_m3s` | monotonic time; `q ≥ 0` |
| `boundary.csv` | `upstream, downstream, cutoff_time_s, cutback_factor` | method/boundary compatibility |
| `control.csv` | `dx_m, cfl, t_end_s, scheme, output_interval_s, min_area_m2` | ranges |

### 9.2 Outputs — the six files you specified, plus two
`advance_recession.csv`, `depth_profiles.csv`, `infiltration_profiles.csv`, `performance.csv`, `error_metrics.csv`, `diagnostic.csv` — **plus** `run_manifest.json` (provenance) and `mass_ledger.csv` (auditable closure). Output is append-friendly long format so `pandas` analysis in the thesis is trivial.

---

## 10. Testing, verification, validation strategy

### 10.1 Verification (code solves the equations correctly)
| Benchmark | Checks | Target tolerance |
|---|---|---|
| Ritter dam-break (analytic) | HD solver, shock capturing, `L1` error | `< 2 %` at Δx = 0.5 m |
| Macdonald et al. steady-flow test cases | Friction/slope balance, sub/supercritical | water depth `< 1 %` |
| Lake-at-rest (flat bed) | Well-balancing, no spurious flow | `|Q| < 1e-10` |
| Mass conservation, closed basin | Ledger closure | `< 0.1 %` of applied volume |
| Volume-balance vs analytic Kostiakov advance | VB solver across `a`, `K` | `< 3 %` advance time |
| Grid convergence study | Order of accuracy (expect ≈2 with RK2) | observed order ≥ 1.7 |
| Infiltration model parity | Numeric `dZ/dt` vs analytic `i(t)` | `< 1e-8` relative |
| Numba vs pure Python | Every kernel | bitwise-close (`rtol 1e-12`) |

### 10.2 Validation (model matches the field)
- Furrow/border/basin events at IAR Samaru; observed advance, recession, runoff volume, soil moisture.
- Metrics: **RMSE, MAE, NSE, PBIAS** for advance/recession; **% error** on AE, DU, DP, TL. Report per method and per boundary condition, not pooled.

### 10.3 Test pyramid and CI gates
- Unit tests per module (target ≥ 90 % coverage on `domain/`).
- Property-based tests with `hypothesis`: `depth(area(y)) ≈ y`, monotonicity, `Z(t)` monotone increasing.
- Integration: one full event per regime × per section type (12 combinations).
- Regression: golden `.npz` for three canonical runs.
- CI (GitHub Actions): `ruff`, `black --check`, `mypy --strict` on `domain/`, `pytest -m "not slow"`, doc example execution. **Thesis-critical gate:** tagged commit `v1.0.0-thesis` only when the full benchmark suite passes on a clean environment.

---

## 11. Performance plan

| Stage | Action | Expectation |
|---|---|---|
| Baseline | Pure NumPy, verdict on a 1,000 m border at Δx = 0.5 m | ~10–60 s/event |
| Kernels | `@njit` on flux, source, positivity, wave speeds | 50–500× on hot loops |
| Allocation | Pre-allocated buffers, in-place ops, `parallel=False` (determinism) | −20 % memory churn |
| Output | Buffered writers, snapshot-only storage | O(snapshots) not O(steps) |
| Sweeps | Process-level parallelism | ≈ linear to core count |
| Budget | Calibration (500 evals) < 10 min; 200-scenario sweep < 20 min on 8 cores | Acceptance criterion |

Profile with `scalene`; commit a benchmark script and record timings in `docs/benchmarks.md` so the thesis can report computational performance as a finding.

---

## 12. Error handling, diagnostics, logging

```
SismError
├── ConfigurationError      (bad/contradictory inputs — raised before compute)
├── NumericalInstability    (CFL breach beyond tolerance, A < 0 after all safeguards)
├── MassBalanceViolation    (ledger error > tol; carries event, index, volume)
├── ConvergenceFailure      (depth inversion, Green-Ampt inversion)
└── UnsupportedCombination  (e.g. VB solver + required free-outflow regime)
```

Structured logging (`structlog`-style key/values) with `run_id`; every run emits `diagnostic.csv` columns: `t, dt, max_cfl, max_velocity, n_wet_cells, mass_error, friction_limits_hit, infiltration_deficit`. These become the tables that show the model is behaving, not just producing numbers.

---

## 13. Development roadmap

Eight sprints of ≈1 week plus a buffer; parallelisable where noted. Each sprint ends with a demonstrable artefact and a green CI run.

| Sprint | Theme | Deliverables | Acceptance criteria | Est. |
|---|---|---|---|---|
| **S0** | Foundations | repo, `pyproject.toml`, package skeleton, CI, pre-commit, logging, config schemas, ADRs recorded | `pip install -e .`; `sism --version`; CI green | 1 wk |
| **S1** | Geometry + infiltration | `CrossSection` implementations, `InfiltrationModel` implementations, unit + property tests | `depth(area(y))=y` to 1e-12; infiltration parity tests pass | 1.5 wk |
| **S2** | Hydraulic core | flux, wave speeds, source terms, state invariants, CFL module, Rusanov reference + njit | Dam-break & lake-at-rest pass; njit≈reference | 1.5 wk |
| **S3** | Solver v1 (Full HD) | FV engine, ghost-cell BCs, positivity, SSP-RK2/Euler, mass ledger, diagnostics | Mass balance < 0.1 % on closed basin; Macdonald cases pass | 1.5 wk |
| **S4** | Simplified regimes | zero-inertia, kinematic wave, volume balance solvers on the same interface | All four run on identical config; VB within 3 % of analytic advance | 1.5 wk |
| **S5** | I/O + metrics + CLI | CSV/TOML loaders, six output files, AE/DU/DP/TL, RMSE/MAE/NSE, `sism run` | End-to-end run from a folder of CSVs; outputs match spec | 1 wk |
| **S6** | Field data, calibration, validation | observation loaders, calibration engine, validation workflow, plots | Advance/recession calibration converges; NSE reported | 1.5 wk |
| **S7** | Sweeps, sensitivity, docs | scenario sweep, OAT/Sobol, user manual, developer guide, theory doc with equation mapping | 200-scenario sweep completes within budget; docs build | 1.5 wk |
| **S8** | Hardening + release | regression goldens, benchmark report, packaging, `v1.0.0-thesis` | Full suite green on clean env; thesis chapter 3 updated to match | 1 wk |

Total ≈ **12–13 working weeks**, with S6–S7 partially depending on when field data are complete. S2–S3 are the critical path; the field campaign can run in parallel with S0–S2.

---

## 14. Risk register

| Risk | L | I | Mitigation |
|---|---|---|---|
| Instability at the wetting front (most common failure) | H | H | Ghost cells + `A_min` + semi-implicit infiltration + friction limiting; benchmark test in CI |
| Friction term sign-flip at small depth | H | M | Velocity-based limiting + logging; regression fixture reproducing it |
| Green-Ampt inversion fails to converge | M | M | Bracketed Newton + bisection fallback; explicit failure with diagnostic |
| Scope creep (2D, GUI, remote sensing) | H | M | Frozen v1.0 feature list; extensions go to a post-thesis backlog |
| Performance insufficient for calibration | M | H | Numba from S2 onward; scenario-level parallelism; budget test in S8 |
| Field data arrive late or incomplete | M | H | Synthetic + literature-parameterised scenarios keep the pipeline testable; calibration designed against a small observation set |
| Numba/pure-Python divergence | L | H | Parity tests on every kernel; `fastmath=False` |
| Reproducibility for examiners | L | H | `environment.yml`, run manifests, golden files, tagged release |

---

## 15. Equation-to-code traceability matrix

Maintained as `docs/theory/traceability.csv` and **tested** by a script that asserts every equation ID cited in the thesis appears in at least one docstring or test name.

| Eq. | Meaning | Code location | Verified by |
|---|---|---|---|
| 2.1–2.2 | Saint-Venant continuity & momentum | `hydraulics/flux.py`, `solvers/full_hd.py` | Ritter dam-break |
| 2.3 | Zero-inertia momentum | `solvers/zero_inertia.py` | basin advance vs analytic |
| 2.4 | Kinematic wave | `solvers/kinematic.py` | steady normal-depth test |
| 2.5–2.8 | Volume balance, advance, recession, opportunity time | `solvers/volume_balance.py` | analytic advance |
| 2.6–2.9 | Kostiakov / Kostiakov-Lewis | `infiltration/kostiakov.py` | dZ/dt vs i(t) |
| 2.10 | Green-Ampt | `infiltration/green_ampt.py` | implicit inversion test |
| 2.14 | CFL condition | `time_integration/cfl.py` | stability sweep |
| 2.16 | Swartzendruber | `infiltration/swartzendruber.py` | parity |
| 2.19 | Froude number / regime | `hydraulics/wave_speeds.py` | transcritical test |
| 2.26–2.28 | AE, DP, TL (+DU) | `metrics/performance.py` | hand-computed fixtures |
| 3.1–3.8 | Section geometry | `geometry/furrow.py` | quadrature check |
| 3.86 | Blocked end | `boundary/downstream.py` | closed-basin mass test |
| 3.87 | Free outflow | `boundary/downstream.py` | outflow continuity test |
| 3.88 | Dry initial bed | `solvers/base.py` (`initialise`) | all integration tests |

---

## 16. Engineering standards and definition of done

- **Style:** `ruff` + `black` (line 100), `mypy --strict` on `domain/`, NumPy docstrings with `Eq.` references, type hints everywhere on public APIs.
- **Git:** trunk-based, `feat/`, `fix/` branches, Conventional Commits, PR checklist (tests, docs, equation reference, changelog).
- **Docs:** MkDocs + mkdocstrings; every module page shows the equation it solves and a minimal example. `user_manual.md` is written for a field engineer, `developer_guide.md` for a future MSc student continuing the work.
- **Definition of done for any component:** (1) implements a protocol, (2) has unit tests including a failure-mode test, (3) has a docstring citing the equation, (4) appears in the traceability matrix, (5) runs in an end-to-end example.

---

## 17. Extension points (post-thesis backlog)

1. **2D basin/border** — swap the 1D mesh for a 2D `Mesh` object; flux and source kernels generalise unchanged.
2. **HLL/HLLC flux** — add beside Rusanov for a numerical-method comparison paper; same `FluxScheme` protocol.
3. **Coupling to subsurface (Richards/SWAP)** — the mass ledger already isolates deep percolation as a boundary term.
4. **Uncertainty quantification** — Sobol/Monte Carlo over infiltration parameter fields, reusing `ScenarioSweep`.
5. **GUI / web** — `interfaces` layer is the only thing that changes; domain untouched.
6. **Remote sensing inputs** — microtopography and soil moisture ingestion into `infrastructure/config.py`.

---

## 18. Immediate next actions (first 5 working days)

1. Create the repo and `pyproject.toml`; pin versions; commit `environment.yml`.
2. Implement `domain/types.py`, `state.py`, `infrastructure/config.py` with validation — nothing else until config is locked.
3. Implement triangular + power-law `CrossSection` with quadrature-verified `first_moment` and a vectorised `depth(A)`.
4. Implement Kostiakov-Lewis and Green-Ampt with parity tests.
5. Raise the first PR with CI (ruff/black/mypy/pytest) green and the theory/traceability skeleton populated.

---

*Prepared as the software-engineering companion to Chapter Three. Once approved, §3.3–3.10 and the Traceability Specification can be rewritten to match this document exactly, closing the "Module Specifications / Function Specifications" placeholders noted in the chapter.*
