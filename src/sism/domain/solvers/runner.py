r"""Event driver: run one irrigation event to completion.

The runner owns the event loop, the mass ledger, snapshot storage and the
advance/recession bookkeeping. It is deliberately separate from the solver:

* the **solver** knows how to take one step (physics),
* the **runner** knows when to stop, what to record, and whether the result is
  trustworthy (bookkeeping).

That separation is what lets the four formulations be swapped without touching
event logic, and it keeps the mass ledger honest: it is computed from the
numbers the solver actually produced, not from the input specification.

Advance and recession definition
--------------------------------
``advance_time[i]``
    The first time cell ``i`` became wet (``A > A_min``). ``nan`` if never wet.
``recession_time[i]``
    The last time cell ``i`` stopped being wet, recorded only after it had been
    wet. ``nan`` if still wet at ``t_end``.

This matches the field measurement convention: advance is when the water
arrives, recession is when the surface water disappears.
"""

from __future__ import annotations

import numpy as np

from sism.domain.solvers.base import (
    DiagnosisRow,
    FloatArray,
    ModelSetup,
    SimulationResult,
    Solver,
)
from sism.domain.solvers.mass_ledger import MassLedger

#: Depth above which a cell counts as irrigated for the advance/recession curves
#: [m]. See the comment in :func:`run_event`.
WET_DEPTH = 5e-3

#: A flow area larger than this is not water, it is a diverged solution [m^2].
#: A 200 m furrow at 1 m depth on a 1:1 section carries about 1 m^2; three orders
#: of magnitude above that cannot be a physical state of a field-scale event.
DIVERGENCE_AREA = 1.0e3

#: Step length below which progress has stopped [s]. A run that reaches this has
#: a time step limited by something other than the CFL condition.
MIN_USEFUL_DT = 1.0e-9

#: Steps between progress checkpoints.
PROGRESS_CHECKPOINT = 50_000

#: Minimum fraction of ``t_end`` that must be covered between two checkpoints.
#: A formulation that is merely slow still advances; one caught in a step
#: collapse advances by microseconds per thousand steps and would otherwise run
#: until the step cap - indistinguishable, from the outside, from a long run.
MIN_PROGRESS_FRACTION = 1.0e-2


class DivergenceError(RuntimeError):
    """Raised when the solution leaves the physical range instead of being run on.

    An unstable formulation does not usually crash: the dry-cell floor and the
    velocity ceiling keep the arithmetic finite while the depth grows without
    bound, and the time step collapses. Left alone, the runner then spends
    millions of steps advancing a few milliseconds of simulated time and finally
    reports a mass balance that closes - because it closes on a state that is not
    water.

    Reporting this as a named failure is the honest alternative. ``mass_ledger.csv``
    cannot express "the state is not physical", and it should not have to.
    """


def run_event(
    solver: Solver,
    setup: ModelSetup,
    max_steps: int = 2_000_000,
) -> SimulationResult:
    """Run one irrigation event from ``t = 0`` to ``setup.t_end``.

    Parameters
    ----------
    solver
        Hydraulic formulation to advance.
    setup
        Model setup.
    max_steps
        Safety cap on the number of steps; exceeding it is an error, not a
        silent truncation.

    Returns
    -------
    SimulationResult
        Snapshots, advance/recession arrays, ledger and diagnostics.

    Raises
    ------
    RuntimeError
        If the step cap is exceeded (a symptom of a collapsed time step).
    """
    state = solver.initialise(setup)
    n = setup.n_cells
    # "Wet" for the advance and recession curves must mean a film deep enough to
    # irrigate, not merely "above the dry-cell floor". The floor is an area, and
    # for a triangular section ``A_min = 1e-6 m^2`` is already a 1.4 mm depth, so
    # a floor-based criterion declares the whole furrow wet on the first step and
    # collapses every advance time to the first output interval. The threshold is
    # therefore taken in depth (5 mm, an order of magnitude below the smallest
    # advance-front depth of interest) and floored at ten dry-cell areas.
    wet_threshold = max(
        float(np.asarray(setup.section.area(WET_DEPTH)).reshape(-1)[0]),
        10.0 * setup.min_area,
    )

    ledger = MassLedger()
    ledger.initial_storage = float(np.sum(state.area) * setup.dx)

    advance_time = np.full(n, np.nan)
    recession_time = np.full(n, np.nan)
    ever_wet = np.zeros(n, dtype=bool)
    # Cumulative infiltration per cell, accumulated as a *volume* [m^3]. The
    # solvers remove ``z * P`` of flow area (intake acts on the wetted perimeter,
    # Sec. 3.9), so the only per-cell quantity that can be summed to the ledger
    # term is the volume itself. Storing a depth instead made the reported field
    # and the ledger disagree by the perimeter, which is exactly the kind of
    # silent inconsistency a validation chapter cannot survive.
    cumulative_infiltration_volume = np.zeros(n, dtype=np.float64)
    infiltrated_volume = 0.0

    times: list[float] = []
    depths: list[FloatArray] = []
    discharges: list[FloatArray] = []
    diagnostics: list[DiagnosisRow] = []
    rejected = 0

    t = 0.0
    dt: float | None = None
    next_output = 0.0
    steps = 0
    progress_mark = 0.0
    # A dry domain has no wave speed, so the CFL estimate is unbounded and the
    # first step would jump the whole output interval, injecting the entire
    # inflow volume into the first cell at once. Cap the initial step by the
    # cell filling time and by the output interval.
    q_initial = abs(float(setup.inflow(0.0)))
    fill_time = (
        setup.dx * float(np.asarray(setup.section.area(1.0)).reshape(-1)[0]) / q_initial
        if q_initial > 0.0
        else 1.0
    )
    max_first_step = max(min(fill_time, setup.output_interval, 1.0), 1e-4)

    while t < setup.t_end - 1e-12:
        if steps >= max_steps:  # pragma: no cover - defensive
            raise RuntimeError(
                f"step cap ({max_steps}) exceeded at t = {t:.3f} s; the time step "
                "has collapsed, check dx, cfl and min_area"
            )

        # Each formulation owns its own stability speed: gravity waves for the
        # full-HD solver, dK/dA for the kinematic wave, the surface celerity for
        # zero-inertia and nothing at all for volume balance. The controller
        # itself (growth damping, event landing, floor) is shared.
        control = solver.next_dt(
            state,
            setup,
            t,
            dt,
            min(next_output, setup.t_end),
        )
        dt = min(control.dt, setup.t_end - t)
        if setup.dt_max is not None:
            dt = min(dt, setup.dt_max)
        # The dry-start cap applies to the **first** step only. Leaving it in the
        # loop meant no step could ever exceed ``max_first_step`` (1 s), which
        # silently overrode every solver's own step control: the zero-inertia
        # examples then needed millions of steps and appeared to "crawl" for
        # reasons no amount of work on the solver itself could fix.
        if steps == 0:
            dt = min(dt, max_first_step)

        result = solver.step(state, setup, t, dt)

        # A solver reports ``rejected`` when it could not solve the step (an
        # implicit iteration that did not converge). The state is unchanged, so
        # the honest response is to retry shorter - not to advance on an unsolved
        # iterate, which is how a diverging Picard sweep used to become a
        # "converged" run.
        while result.rejected:
            dt *= 0.5
            if dt < MIN_USEFUL_DT:
                raise DivergenceError(
                    f"{type(solver).__name__} could not solve a step at t = {t:.4g} s "
                    f"even after halving dt to {dt:.3g} s: the implicit iteration "
                    "does not converge. This is a stability failure of the "
                    "formulation, not an input error."
                )
            rejected += 1
            result = solver.step(state, setup, t, dt)

        state = result.state
        t += dt
        steps += 1

        if steps % PROGRESS_CHECKPOINT == 0:
            covered = t - progress_mark
            if covered < MIN_PROGRESS_FRACTION * setup.t_end:
                raise DivergenceError(
                    f"{type(solver).__name__} stalled: {PROGRESS_CHECKPOINT} steps "
                    f"advanced {covered:.4g} s of the {setup.t_end:g} s event "
                    f"(t = {t:.4g} s, dt = {dt:.3g} s). The time step is no longer "
                    "growing, so the run cannot reach t_end in reasonable time."
                )
            progress_mark = t

        # Physical plausibility, checked every step. The floor and ceiling keep
        # the arithmetic finite, so a diverged solution otherwise looks like a
        # slow one.
        peak_area = float(np.max(state.area)) if n else 0.0
        if not np.isfinite(peak_area) or peak_area > DIVERGENCE_AREA:
            raise DivergenceError(
                f"{type(solver).__name__} diverged at t = {t:.4g} s: peak flow area "
                f"{peak_area:.3g} m2 (limit {DIVERGENCE_AREA:g} m2). The step length "
                f"was {dt:.3g} s. This is a stability failure of the formulation, "
                "not an input error; see CHANGELOG.md known limitations."
            )
        if steps % PROGRESS_CHECKPOINT == 0:
            covered = t - progress_mark
            if covered < MIN_PROGRESS_FRACTION * setup.t_end:
                raise DivergenceError(
                    f"{type(solver).__name__} stalled: {PROGRESS_CHECKPOINT} steps "
                    f"advanced {covered:.4g} s of the {setup.t_end:g} s event "
                    f"(t = {t:.4g} s, dt = {dt:.3g} s). The step is no longer "
                    "growing, so the run cannot finish in reasonable time."
                )
            progress_mark = t
        if dt < MIN_USEFUL_DT:
            raise DivergenceError(
                f"{type(solver).__name__} stalled at t = {t:.4g} s: the step length "
                f"collapsed to {dt:.3g} s, so the run cannot reach t_end = "
                f"{setup.t_end:g} s. The time step is limited by something other "
                "than the CFL condition; check the state for an instability."
            )

        # Boundary volumes as reported by the solver, computed from the same
        # interface fluxes and the same RK weights as the state update.
        ledger.record_inflow(float(getattr(solver, "last_inflow_volume", 0.0)))
        ledger.record_runoff(float(getattr(solver, "last_runoff_volume", 0.0)))
        # Infiltration volume is the exact amount the split operator removed this
        # step (not a re-integration of the cumulative curve, which would double
        # count across steps).
        infiltrated_volume += float(getattr(solver, "last_infiltrated_volume", 0.0))
        ledger.record_infiltration(float(getattr(solver, "last_infiltrated_volume", 0.0)))
        # Reported cumulative infiltration is accumulated from the water actually
        # removed, so it agrees with the ledger cell by cell.
        removed = getattr(solver, "last_removed_volume", None)
        if removed is not None:
            removed_array = np.asarray(removed, dtype=np.float64)
            if removed_array.shape == cumulative_infiltration_volume.shape:
                cumulative_infiltration_volume += removed_array
        # Volume manufactured by the positivity machinery (dry floor and
        # infiltration clip). Booked, not hidden: see MassLedger.
        ledger.record_numerical(float(getattr(solver, "last_floor_volume", 0.0)))

        storage = float(np.sum(state.area) * setup.dx)
        mass_error = ledger.relative_error(storage)

        wet = state.area > wet_threshold
        newly_wet = wet & ~ever_wet
        advance_time[newly_wet] = t
        ever_wet |= wet
        dried = ever_wet & ~wet
        recession_time[dried] = t

        n_fric = int(getattr(solver, "last_n_friction_limited", 0))
        n_deficit = int(getattr(solver, "last_n_deficit_limited", 0))
        diagnostics.append(
            DiagnosisRow(
                t=t,
                dt=dt,
                courant=float(result.courant),
                max_velocity=float(np.max(state.velocity())) if n else 0.0,
                n_wet=int(np.count_nonzero(wet)),
                mass_error=mass_error,
                n_floored=int(getattr(solver, "last_n_floored", 0)),
                n_velocity_limited=int(getattr(solver, "last_n_velocity_limited", 0)),
                n_friction_limited=n_fric,
                n_deficit_limited=n_deficit,
                n_iterations=int(getattr(solver, "last_iterations", 0)),
            )
        )

        if t >= next_output - 1e-12 or t >= setup.t_end - 1e-12:
            times.append(t)
            depths.append(setup.section.depth(state.area))
            discharges.append(state.discharge.copy())
            next_output += setup.output_interval
            while next_output <= t + 1e-12:
                next_output += setup.output_interval

    # Reported cumulative infiltration is what was actually removed, not the
    # value the curve would predict from opportunity time. The two differ only
    # for cells that run dry mid-step, and only the former is consistent with
    # the ledger.
    cumulative = np.where(ever_wet, cumulative_infiltration_volume, 0.0)

    return SimulationResult(
        setup=setup,
        times=times,
        depths=np.vstack(depths) if depths else np.empty((0, n)),
        discharges=np.vstack(discharges) if discharges else np.empty((0, n)),
        cumulative_infiltration=np.asarray(cumulative, dtype=np.float64),
        opportunity_time=np.asarray(state.opportunity_time, dtype=np.float64),
        advance_time=advance_time,
        recession_time=recession_time,
        ledger=ledger,
        diagnostics=diagnostics,
    )
