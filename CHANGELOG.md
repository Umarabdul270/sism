# Changelog

All notable changes to SISM are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed — zero-inertia solves each step by Newton, not Picard

The Picard sweep is gone. Each backward-Euler step is now the root of the discrete
balance, found by Newton's method with an analytically assembled Jacobian and an
exact Thomas solve. Same closure, same boundary conditions, same ledger.

Measured, zero-inertia only:

| case | Picard | Newton |
|---|---|---|
| furrow, 120 m, 600 s | 12 472 steps, rel 2.7e-06 | **909 steps, rel 4.7e-15** |
| border, 150 m, 600 s | 6 516 steps, rel 2.0e-08 | **1 672 steps, rel 3.3e-14** |
| basin, level, 900 s | 9 217 steps, rel 1.2e-06 | **1 263 steps, rel 1.5e-15** |
| shipped `border_free.toml`, 3600 s | did not finish | **33 s, 300/300 cells, rel 2.3e-08** |

**The Jacobian is tridiagonal, not bidiagonal.** The conveyance is taken from the
donor cell, which makes the *flux* depend on the upstream area only - but the donor's
derivative also carries the water-surface tangent through the receiving cell, because
`S = ((z_i + y_i) - (z_{i+1} + y_{i+1}))/dx` and `dy/dA = 1/T`. Row `i-1` therefore
depends on `A_i`, and the spurious band is exactly one cell wide. Assuming otherwise
made Newton's direction wrong by that band, so the line search never reduced the
residual and every step was rejected with zero forward progress. The lesson is
recorded in the module docstring: **assume nothing about the sparsity of a Jacobian
you have not finite-differenced.** `_jacobian` is now checked against central
differences over every column (median relative error 4e-06, and the only outliers are
the outlet cell, which carries a boundary term).

Three more defects surfaced because Newton made them observable, each of which had
been hidden by the loose Picard convergence:

* **The free outlet was stuck at zero.** `interior[-1]` is the interface *between the
  last two cells*, not the boundary face, so every free-outflow zero-inertia run
  booked exactly zero runoff. It now discretises the outlet face like any other.
* **The inlet flux disagreed with the booked volume across a cutoff.** The face read
  `inflow(t)` at the step start while the ledger booked `dt * q`, so the first step
  after cutoff injected 1.34e-03 m3 from nothing - a third of a percent of the whole
  120 m event. The inlet now carries the **step-averaged** prescribed flux, and the
  applied volume is the exact hydrograph integral (the same `_integrate_inflow` the
  volume-balance solver uses). Per-step gain-versus-booked is now exact to 1e-16.
* **The step controller had no surface bound.** With convergence no longer the limit,
  steps grew until the surface translated many cells per step. A `dx/sqrt(gD)` bound
  caps that.

`NEWTON_CFL_SAFETY = 1.0` replaces the old `PICARD_CFL_SAFETY = 0.25`. The quarter-CFL
was an *iteration-stability* envelope for the damped sweep; a converged Newton step is
a root, so there is no such envelope to respect.

### Fixed — `sism.version` was reporting the wrong number

`src/sism/version.py` still said `0.6.0` after the `0.7.0` release, so `sism version`
and every run manifest recorded the wrong version. It now reads `0.7.0`.

### Known limitation — one shipped example still stops short

`examples/basin_level.toml` (5400 s) now reaches **t = 4670 s** - the application phase
and most of the recession - and then stops with "the step is no longer growing". About
one step in nine is rejected, and the growth damping recovers only ~87 % of each
halving, so the step settles at ~1.5 % of its unlimited value. It neither diverges nor
collapses; it simply never earns back the rejections. Every accepted step is a
converged root and the balance closes to 1e-15, so this is a **step-control**
limitation. The remedy is to retry the damping ladder before halving `dt`, and it is
not done.

### Added — Streamlit application UI

`dashboard/` is now a full front end, not just the repair review:

* **Run a simulation** - build a furrow, border or basin from widgets, run it, and
  inspect profiles, advance/recession, ledger, performance, step history and the
  written files. Validation is the model's own `SimulationConfig`, so an impossible
  combination is rejected with the model's message and nothing is run.
* **Compare regimes** - one event under every formulation that can honour its
  boundaries, with an outcome table that includes `numerical_m3` (the water each
  formulation had to manufacture) beside the depth profiles and advance curves.
* **Run history** - reopen any run in `runs/`, or upload a run folder zipped from
  another machine.
* **Repair review** - the S4.1 evidence, unchanged.

Formulation choices are filtered by the solver capability declaration, and the run
button cannot save a diverged run: a `DivergenceError` is reported and nothing is
written, matching the CLI's exit-code-3 behaviour.

One bug found and fixed while building it, recorded because it is the exact mistake the
"no physics in the UI" rule exists to prevent: the first version derived final storage
for the ledger as `inflow - infiltration - runoff`, i.e. from the ledger itself, so the
page reported a mass-balance error of 1.4e-15 while the `mass_ledger.csv` it had just
written said 2.7e-04. Storage now comes from the state, `sum(area(y)) * dx`, and the
file agrees with the screen.

### Added — review dashboard

`dashboard/` holds a Streamlit page that renders a fixed set of scenarios side by
side (zero-inertia against full HD) straight from the repository's own output
contract: depth profiles, advance and recession, the mass ledger, the performance
indicators and the per-step cost. `python3 dashboard/build_data.py` bakes the
artifacts; `streamlit run dashboard/app.py` serves them. The app computes no
physics itself, so it cannot drift from the model.

The dashboard also records a caveat found while reviewing the figures: full HD
marks the whole furrow "wet" within the first second at a uniform 1.4 mm depth,
which is exactly the `min_area` floor - a smeared precursor film ahead of the real
front. Zero-inertia produces no such film, so advance times and wetted fractions
are **not** like-for-like between the two at the floor threshold. This is a
pre-existing property of the front detection, not of the repair.

### Fixed — zero-inertia (was the S4.1 defect)

Zero-inertia now runs both cases it previously failed: it no longer diverges on
the draining furrow, and it no longer stalls on a level basin. Neither was a
physics problem in the end; both were defects in the discrete closure and in the
iteration that solves it.

**The divergence was a diverging Picard iteration, not an instability.** The
interface conveyance was evaluated at the current iterate, and the closure's
discharge goes like the square root of a gradient *between neighbours*, so the
Picard map coupled adjacent cells with a spectral radius near 2.5. The odd/even
eigenvector is its most amplified mode, so a one-cell wobble grew by 2.5x per
sweep and reached 1e49 in twenty of them. That is why reducing ``dt``, tightening
the sweeps and capping the velocity all failed: they address the scheme, not the
iteration. Worse, the non-converged sweep was then *accepted* - the solver
recorded ``last_iteration_converged = False`` and used the iterate anyway.

Fixes, in the order they mattered:

* the closure is upwind in the **donor cell**: ``q = (1/n) A R^(2/3) sqrt(S_f)``
  on the upstream cell's geometry. This makes the Picard map one-directional -
  cell ``i`` responds to ``i-1`` only - so the checkerboard mode has no structure
  to grow in, and it is continuous in the wet cell, which ``max(.)``/``min(.)``
  face depths are not;
* the update is under-relaxed, with the relaxation applied *inside* the update
  and the convergence test applied to the **unrelaxed** defect. Both details are
  load-bearing: relaxing between sweeps, or testing the relaxed increment, makes
  the converged state depend on the relaxation factor, and the ledger caught it
  immediately - exactly ``(1 - w)`` of the inflow was vanishing;
* an unsolved step is now *reported*, not used: ``StepResult.rejected`` tells the
  runner to halve ``dt`` and retry, and a step that cannot be solved at any
  relaxation factor fails loudly. The runner also aborts a run whose step has
  stopped growing instead of grinding to the step cap;
* the closure is vectorised, which alone is a factor of five.

**The basin stall was a special case that should not have existed.** The old
closure set the surface gradient to zero whenever one side of an interface was
dry, to keep the checkerboard mode in check - and on a level bed (``S_0 = 0``)
that removes the only force there is, so the front wet one cell and stopped while
120 m^3 piled into 0.25 m^2 of surface. The driving gradient is now the water
surface, ``S_f = (eta_up - eta_dn)/dx``, which reduces to the thesis form
``S_0 - dy/dx`` for a uniform bed, needs no dry-front special case, and on a level
bed correctly lets a ponded surface spread.

**Also fixed while in here** (each one hid the others):

* ``BasinBoundary`` wrote the *upstream* face flux although it is the downstream
  handler, so ``basin`` + full-HD raised ``AttributeError`` at the first boundary
  step;
* the runner applied its dry-start step cap to **every** step, silently capping
  ``dt`` at 1 s and overriding each solver's own step control;
* the zero-inertia step was bounded by ``sqrt(g A/T)`` - the hydraulic depth -
  which for a triangular furrow *shrinks* as the flow deepens, i.e. exactly
  backwards; deep flow then collapsed the step to ~1e-3 s.

### Known limitation — zero-inertia cost

The formulation is now stable and conservative, but it is **slow**: the damped
Picard iteration needs tens of sweeps per step, and ``StepResult.rejected`` costs
a halved step that the CFL growth damping does not fully earn back. Measured on a
120 m furrow (``dx = 2 m``, 600 s event): 12 445 steps, 740 rejections, 55 of 60
cells wetted, mass balance closed. The 200 m border in ``examples/`` therefore
takes minutes to tens of minutes of wall clock rather than seconds, and a
correctly-sized 5400 s basin event hits the runner's progress guard before it
finishes.

This is a performance limitation, not a correctness one, and it is reported as
such. The fix is a Newton or full-matrix Picard linearisation (the Jacobian is
tridiagonal, so one Thomas solve per step would replace the sweeps entirely);
that is the natural next piece of work, and it is stated here rather than hidden
behind a smaller example.

## [0.6.0] — 2026-11-23

### Added — Sprint S5: I/O contracts, performance metrics, `sism run`

The model can now be fed from field data and scored against field measurements,
which turns it from a library into a tool that produces the tables a validation
chapter needs.

I/O layer
- `sism.infrastructure.inputs` - the five field-data files of thesis Sec. 3.3.3
  (`geometry.csv`, `infiltration.csv`, `inflow.csv`, `boundary.csv`,
  `control.csv`). Four are `key,value` sheets; `inflow.csv` is a real
  `time_s,q_m3s` series. A missing file, a missing key, a non-numeric cell, a
  non-monotonic hydrograph and a negative discharge are each reported by name.
- `sism.application.outputs` - the eight output files: `advance_recession.csv`,
  `depth_profiles.csv`, `infiltration_profiles.csv`, `performance.csv`,
  `error_metrics.csv`, `diagnostic.csv`, `mass_ledger.csv`, `run_manifest.json`.
  Long format throughout, so `n_cells` in the thousands stays analysable.
- `sism.application.observed` - observed advance/recession CSVs, paired to the
  nearest cell and only inside the domain; `error_metrics.csv` carries real
  numbers only when `--observed` is supplied and is header-only otherwise, so an
  unvalidated run is visibly unvalidated.

Metrics (thesis Sec. 2.9-2.10)
- `sism.domain.metrics.performance` - AE (2.19), DU by the low-quarter method
  (2.20), DP (2.26), TL (2.28), plus RMSE, MAE, NSE and PBIAS.
- The identity `AE + DP + TL = 1` holds exactly; any shortfall is reported as
  `unaccounted` rather than folded into one of the three.

CLI
- `sism run CONFIG` accepts a scenario TOML *or* a field-data directory, with
  `--out`, `--observed`, `--root-zone` and `--quiet`. Exit codes are now
  meaningful: `0` closed, `1` completed but outside the balance tolerance,
  `2` bad input, `3` the formulation diverged.

### Fixed — three defects found by wiring the CLI to the examples

1. **Infiltration was reported in two incompatible units.** The solvers remove
   `z * P` of flow *area* (intake acts on the wetted perimeter) but published it
   as a depth, which the runner then re-integrated with `dx` alone. The reported
   field and the ledger differed by the perimeter, and `performance.csv`
   consequently reported an application efficiency derived from metres compared
   against cubic metres. `SimulationResult.cumulative_infiltration` is now a
   per-cell **volume** that sums to the ledger exactly; `infiltration_depth()`
   and `cell_area` give the depth over the field surface that Sec. 2.10 needs.
   A test now asserts both routes reproduce `ledger.infiltrated`.
2. **`BasinBoundary` wrote the upstream face flux.** It is the *downstream*
   handler, but it also set the left face and read a discharge callable it never
   held, so full-HD with a basin raised `AttributeError` at the first boundary
   step and, worse, would have discharged the inflow over the far levee. It now
   closes the far levee only; the inlet belongs to `UpstreamSource`.
3. **A diverged run was reported as a completed one.** `examples/border_free.toml`
   (zero-inertia on a draining border, the S4.1 defect) consumed two million
   steps at `dt = 1e-6` s to advance 0.03 s of simulated time, and would have
   finished with a closed mass balance on a state holding 1e50 m^2 of water. The
   runner now raises `DivergenceError` when the peak flow area leaves the
   physical range or the step collapses, and the CLI maps it to exit code 3 with
   no output files written.

### Known limitation at 0.6.0 — superseded, see Unreleased

At the time of release, zero-inertia was unstable on a free-draining furrow and
stalled on a level basin. Both are fixed in the unreleased section above. The
original note is preserved here because it records the two tempting shortcuts
that were tried and **reverted** - taking the interface conveyance from the
upstream cell with no other change, and letting the upstream depth drive the dry
face - both of which reproduced the checkerboard blow-up immediately (1e57 m^2 in
one step). The lesson stands: the donor-cell closure only works together with the
relaxation and convergence fixes, and no single piece can be spliced in alone.

## [0.5.0] — 2026-11-23

### Added — Sprint S4: the simplified formulations

Four hydraulic models now run behind one interface on identical inputs, which is
the comparison the thesis exists to make.

Solvers (`sism.domain.solvers`)
- `KinematicWaveSolver` - Godunov/upwind scalar law (Eqs. 3.63-3.71) with the
  kinematic exponent `m = dK/dA` evaluated from the *section*, so a triangular
  furrow gives 4/3 and a wide rectangular sheet approaches 5/3 without a table.
- `ZeroInertiaSolver` - implicit backward Euler with Picard sweeps and interface
  conveyance (Eqs. 3.52-3.62). **Partial:** correct on a basin, divergent on a
  draining furrow; see the known limitation above.
- `VolumeBalanceSolver` - Lewis-Milne volume balance with an Elliott-Walker
  advance trajectory (Eqs. 3.72-3.84), exact hydrograph integration, and a
  prescribed wedge profile whose mean is the surface shape factor.
- `common` - the post-update sequence (positivity, infiltration split,
  opportunity time) shared by all four formulations, so that a difference between
  them can only ever be the momentum closure.
- `Solver.next_dt` - each formulation owns its stability speed (gravity waves,
  `dQ/dA`, surface celerity, or none) while the controller that applies growth
  damping, event landing and the floor stays shared.

### Fixed
- **Kinematic flux direction.** The interface flux is `K(A_L)` for a convex
  increasing `K` with `K(0) = 0`. Taking the faster side sent water backwards
  into drier cells (3.5 m^3 manufactured); taking `K(min(A_L, A_R))` froze the
  front at `K(0) = 0` and stopped the advance dead. Both were caught by the
  ledger.
- **Kinematic outlet.** Leaving the downstream face at zero made the outlet a
  wall; the tail cell accumulated the whole inflow and overflowed.
- **Kinematic storage condition.** The wave-speed Courant number alone does not
  keep a dry front positive; the step is now also bounded by the cell-filling
  rate computed from the *interface* fluxes.
- **Volume-balance hydrograph integral.** A fixed-grid trapezoid cannot land on
  the cutoff and overstated the intake by 0.5 %; the integral is now adaptively
  subdivided at discontinuities and exact to round-off.
- **Volume-balance profile.** The state array was a uniform slab of the inlet
  depth where the balance assumed `sigma_y A_0 x_f`; it now carries the linear
  wedge whose mean is `sigma_y`, so the ledger closes (rel. error 1e-4).
- **Volume-balance after cutoff.** The inlet depth was taken from the *current*
  hydrograph, so the whole surface depth collapsed to zero at cutoff; the
  advance-phase discharge is now retained.
- **Zero-inertia double infiltration.** The sink was removed inside the Picard
  sweep and again by the shared post-update step - the same defect found and
  fixed in the full-HD solver in S3.
- `config`: the volume-balance free-outflow ban was withdrawn (runoff closes the
  balance, Eq. d6); the remaining check is the physically impossible pairing
  (a ponded basin), and capability checks live in the solver registry alone.
- `cfl_timestep` gained `max_speed` and `step_limit` so the simplified regimes can
  share the controller without pretending to have gravity waves.

### Verification
- `tests/verification/test_cross_formulation.py` - the same event on every
  runnable formulation: exact inflow volume, closed ledger, negligible numerical
  volume, advance over 300+ cells, and advance times within a factor of 2.5.
- `tests/unit/test_simplified_solvers.py` - 30 unit tests pinning the kinematic
  exponent per section family, the Godunov donor rule, the zero-inertia sign and
  caps, and the exact volume-balance integral.
- 284 tests, 92.2 % coverage.

## [0.4.0] — 2026-11-23

### Added — Sprint S3: full hydrodynamic solver assembly

Solver (`sism.domain.solvers`)
- `FullHydrodynamicSolver`: Rusanov flux + friction/gravity sources + ghost-cell
  boundaries + adaptive CFL stepping, wired end to end on the thesis furrow.
- `run_event`: the event loop, producing snapshots, advance and recession
  curves, per-step diagnostics and the mass ledger.
- `MassLedger`: closed volume balance `V_in + V_num = dV + V_inf + V_run`.
- `split_infiltration`: exact-in-the-cumulative-curve, positivity-safe
  infiltration split, reporting the water actually removed.
- `sism.application.runner` / `setup`: config to simulation, one call.

Physics and numerics fixed during assembly
- **Prescribed face-flux boundaries.** `BoundaryHandler.prescribe_face_flux`
  makes the physical boundary face carry the flux the modeller asked for.
  Ghost cells alone cannot do this: the Rusanov flux adds a diffusive term
  proportional to the ghost/interior area jump, so the admitted discharge
  differs from the prescribed one and mass conservation fails. The inlet now
  admits `Q_in dt` exactly; the blocked end admits exactly zero.
- **Infiltration was being applied twice** - once as a source in the RHS bundle
  and once by the split operator - removing more water than the opportunity time
  allowed. The RHS continuity source is now identically zero.
- **Gravity was in the continuity equation.** `g A S_0` belongs only in the
  momentum source; in continuity it created water at a rate of `g A S_0 / dx`.
- **A dry cell kept its residual discharge**, so `|Q| / A_min` produced
  fictitious velocities of 10-20 m/s and fired the velocity ceiling on thousands
  of dry cells per event. Floored cells now have `Q = 0`.
- **`N_GHOST` reduced from 2 to 1.** With two layers the reflective wall lands
  either on the wrong face or one cell outside the domain, where mass collects
  invisibly; with one layer the wall face *is* `f1[N_GHOST]`.
- **Advance/recession are defined on depth, not on the area floor.** For a
  triangular section `A_min = 1e-6 m^2` is already a 1.4 mm depth, so a
  floor-based criterion declared the whole furrow wet on the first step.
- **Inflow bootstrap on a dry bed.** A mirrored dry ghost carries no water and
  would keep the inlet shut forever; the ghost now receives half the area at
  Manning normal depth, superseded by zero-gradient as soon as the head cell is
  wet. The prescribed face flux, not the ghost, fixes the inflow.

### Changed
- `NumericalControls.cfl` defaults to **0.4**, and the admissible maximum is now
  per scheme (0.4 for `ssp_rk2`, 0.9 for `euler`). The limits were measured on
  the furrow fixture by watching the volume manufactured by the dry-cell floor.
- `MassLedger` gained a fourth term, `numerical`, and `summary()` reports
  `numerical_m3`. The balance closes to round-off including it, so any residual
  is a genuine bookkeeping error; the *physical* claim of the model is that
  `numerical` is negligible, which the S3 acceptance test asserts.
- `PositivityReport` gained `area_injected`, so floor-manufactured volume is
  observable instead of implicit.

### Verification
- `tests/verification/test_furrow_event.py`: the 200 m furrow event, asserting
  ledger closure (< 1e-10), negligible numerical volume (< 0.1 % of inflow),
  exact inlet volume, monotone advance over all 400 cells, a plausible mean
  front speed, confined velocity-ceiling activity, and captured recession.
- 240 tests, coverage 90.4 %.

## [0.3.0] — 2026-11-23

### Added — Sprint S2: hydraulic core and verification benchmarks

Hydraulics (`sism.domain.hydraulics`)
- `wave_speeds`: celerity `sqrt(gD)`, characteristic speed `|u| + c`, Froude
  number (Eq. 2.19), regime classifiers, rectangular critical depth.
- `flux`: Rusanov (local Lax-Friedrichs) interface flux with reference and
  `@njit` implementations; physical flux; interface divergence. The hydrostatic
  term uses `g * I1` from the cross-section, never the rectangular `g A y / 2`
  shortcut.
- `sources`: Manning friction slope, `friction_slope_limited` (caps the per-step
  velocity change so friction can stop a cell but never reverse it), gravity
  source, infiltration sink `-i P`, and a bundled `source_terms`.
- `positivity`: area floor, velocity ceiling, and opportunity-time accounting per
  Sec. 3.9, with a `PositivityReport` of observed extrema.

Boundaries (`sism.domain.boundary`)
- Ghost-cell design: two ghosts each side, so the flux loop contains no branch on
  boundary type and all regimes share one kernel.
- `UpstreamFlux` (prescribed `Q(t)` hydrograph), `DownstreamBlocked` (reflective,
  Eq. 3.86), `DownstreamZeroGradient` (free outflow, Eq. 3.87), `BasinBoundary`.
- Padding helpers and capability declarations (`required_boundary_data`).

Time integration (`sism.domain.time_integration`)
- `cfl_timestep` (Eq. 2.14) with 5 % damped growth, exact landing on event
  boundaries, a `min_dt` floor, and a `TimeStepControl` diagnostic record.

Verification (54 new tests, 221 total, 94.3 % coverage)
- **Ritter dam-break** against the analytic solution: front bounded by `2 c0 t`,
  rarefaction head, `L1` error below bound and decreasing with refinement,
  mass conserved to 1e-6 relative, no negative depths.
- **Lake at rest**: exact on a flat bed to machine precision; the pressure-flux
  gradient balances `g A S0` to 5e-4 on a 0.2 % slope.
- **Normal-depth steady flow**: `S_f = S0` recovered from Manning root-finding
  for rectangular and triangular sections; `S2` vanishes at normal depth.
- JIT/reference parity for the Rusanov kernel; conservation checked by
  telescoping; wet/dry interfaces carry no spurious flux.

### Fixed
- Verification benchmarks initially zero-filled the outer interface fluxes,
  which blocks outflow but admits inflow and made water accumulate at the
  boundary. They now use the ghost-cell reflective walls, which give zero mass
  flux *and* the correct hydrostatic momentum flux; mass is then conserved
  exactly.

### Changed
- `CrossSection.froude` renamed to `froude_from_discharge` to remove an
  ambiguity with `wave_speeds.froude`, which takes velocity. Two functions with
  the same name and different first arguments were a defect waiting to happen.
- Coverage configuration excludes `@njit` kernel bodies: Numba removes them from
  the trace after compilation, so they would otherwise show as unmeasured despite
  being exercised by the parity and verification tests.

## [0.2.0] — 2026-11-23

### Added — Sprint S1: geometry and infiltration models

Geometry (`sism.domain.geometry`)
- `CrossSection` abstract base with derived hydraulic radius `R = A/P`, hydraulic
  depth `D = A/T`, velocity, and Froude number (Eq. 2.19).
- `TriangularSection` — Eq. 3.1–3.6, closed-form `A`, `T`, `P`, `I1`, and `depth(A)`.
- `PowerLawSection` — Eq. 3.7–3.9 with Walker–Skogerboe shape parameters `rho1`,
  `rho2`; wetted perimeter by fixed-order Gauss–Legendre quadrature.
- `ParabolicSection` — the power-law family at `rho2 = 3/2` (a parabola has
  `T ∝ sqrt(y)`); includes `from_parabola_coefficient(k)`.
- `RectangularSection` — Eq. 3.10–3.21 for border and basin surfaces, with both
  levees in the wetted perimeter and the `P → B` limiting case.
- `build_section` registry so the solver never branches on section type.

Infiltration (`sism.domain.infiltration`)
- `InfiltrationModel` abstract base with `rate`, `cumulative`,
  `inverse_cumulative` and `rate_from_cumulative`.
- `KostiakovModel` — Eq. 2.6–2.7 / 3.22–3.23, closed-form inverse.
- `KostiakovLewisModel` — Eq. 2.8–2.9; vectorised safeguarded Newton inversion
  (bisection fallback, machine-precision convergence).
- `GreenAmptModel` — Eq. 2.10; implicit `F* - ln(1 + F*) = t*` relation solved by
  bracketed Newton, with an exact closed-form inverse (`t` from `F`).
- `SwartzendruberModel` — Eq. 2.16 with the `As` coefficient retained for
  traceability; exact quadratic inverse.
- `build_infiltration` registry.

Verification (139 new tests, 167 total, 93.1 % coverage)
- `I1` checked against Simpson quadrature for every section (the term most
  hand-written finite-volume codes get wrong).
- `depth(area(y)) == y` to machine precision; limiting behaviour at `y → 0`;
  property-based monotonicity of `A(y)` and `P(y)`.
- Analytic cross-check: the power-law section at `rho2 = 2` must reproduce the
  triangular closed forms exactly, which validates the perimeter quadrature.
- Infiltration: `i(t) == dZ/dt`; `inverse_cumulative(cumulative(t)) == t` across
  four decades of time; monotone decrease of rate; each model's defining equation
  re-satisfied numerically.
- Registry completeness: every advertised enum member is constructible.

### Changed
- `InfiltrationSpec` now rejects unused parameters for the selected model, so a
  typo cannot be silently ignored.
- Geometry and infiltration public signatures use `ArrayLike` and return
  `float64` arrays, keeping implementations substitutable under mypy strict.

### Fixed
- `PowerLawSection.wetted_perimeter` returned a 1-element array for scalar input;
  it now preserves the input shape.
- Kostiakov–Lewis inverse bracketing was inverted (`Z ≥ i_s·t` gives an *upper*
  bound of `Z/i_s`), which produced wrong inversion times; corrected.

## [0.1.0] — 2026-11-23

### Added — Sprint S0: foundations
- Package skeleton `sism` with layered architecture
  (`interfaces → application → domain ← infrastructure`).
- `pyproject.toml` (PEP 621) with pinned compatible-release runtime dependencies and
  `dev` / `docs` / `sensitivity` / `hdf5` / `all` optional extras; console entry point
  `sism`.
- `environment.yml` frozen against Python 3.13 with conda-forge only, exact pins for
  the numerical stack (numpy 2.3.5, scipy 1.17.1, numba 0.66.0, pandas 2.2.3) and all
  quality tooling.
- `sism.domain.enums`: `SectionKind`, `InfiltrationKind`, `FlowRegime`, `UpstreamKind`,
  `DownstreamKind` — the documented modelling capability space.
- `sism.domain.state.StateVector` with co-located area / discharge / opportunity time,
  dry-bed constructor (Eq. 3.88) and positivity invariants.
- `sism.infrastructure.config`: frozen pydantic contracts (`SimulationConfig`,
  `FieldGeometry`, `InfiltrationSpec`, `InflowSpec`, `BoundarySpec`,
  `NumericalControls`) with layered validation, including cross-field physical
  consistency rules.
- `sism.infrastructure.manifest`: reproducible provenance records with stable SHA-256
  configuration digests.
- `sism.infrastructure.logging_conf`: structured logging with `run_id` correlation and
  automatic JSON output when redirected.
- `sism.interfaces.cli`: `version`, `info`, `validate` commands; `run` stubbed for S5.
- Example scenarios: `examples/furrow_blocked.toml`, `border_free.toml`,
  `basin_level.toml`.
- Test suite: 28 tests (config contracts, state invariants, manifest digests,
  environment/verification smoke tests), 93.9 % coverage.
- Tooling: ruff, black, mypy (strict on `domain`), import-linter architectural
  contracts, pytest with `slow` / `verification` / `regression` / `integration`
  markers, pre-commit hooks, and GitHub Actions CI across Python 3.10–3.13.

### Notes
- Renamed `domain/types.py` to `domain/enums.py`: a module named `types` inside a
  package shadows the standard-library `types` module during bootstrap, which broke
  `dataclasses` import in certain import orders.
