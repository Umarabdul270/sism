"""Narrative content for the review dashboard.

The numbers here are the measured ones recorded in ``CHANGELOG.md`` and the
commit message for the S4.1 repair. They live in one module so that the UI has a
single source of truth and so that nothing on screen is retyped from memory.
"""

from __future__ import annotations

TITLE = "SISM - Surface Irrigation Simulation Model"
SUBTITLE = (
    "Zero-inertia repair (S4.1): what was broken, what was fixed, "
    "and the Newton solve that made it fast"
)

INTRO = """
Zero-inertia was deferred at S4 because it diverged on a draining furrow and stalled
on a level basin. This dashboard is the evidence for the repair: every number below is
read from a simulation this repository just ran, written through the same output
contract the `sism run` CLI uses.

The short version: **neither failure was a physics problem.** One was a diverging
Picard iteration that was then silently accepted, the other a dry-front special case
that removed the only driving force on a zero slope. Both are fixed. The iteration
itself was then replaced by a Newton solve on the discrete balance, which cut the step
count by an order of magnitude and drove the mass-balance error from 1e-06 to 1e-15.

One shipped example still stops short of its end time, for a step-control reason rather
than a correctness one; that is on the Limitation tab, not hidden.
"""

#: The three defects, in the order they mattered.
ROOT_CAUSES = [
    {
        "defect": "Diverging Picard iteration, silently accepted",
        "symptom": "Peak flow area reached 1e49 m2 in twenty sweeps; the run 'completed'.",
        "cause": (
            "The face conveyance was evaluated at the current iterate, and the discharge "
            "depends on a gradient *between neighbours*. The Picard map therefore coupled "
            "adjacent cells with a spectral radius near 2.5, and the odd/even eigenvector is "
            "its most amplified mode: a one-cell wobble grew 2.5x per sweep. Shrinking dt, "
            "tightening sweeps and capping velocity all failed because they address the "
            "scheme, not the iteration."
        ),
        "fix": (
            "Donor-cell (upwind) conveyance, which makes the map one-directional and leaves "
            "the checkerboard mode no structure to grow in. An unsolved step now reports "
            "`StepResult.rejected` and is retried shorter instead of being used."
        ),
    },
    {
        "defect": "Relaxation that changed the answer",
        "symptom": "Exactly (1 - omega) of the inflow vanished; the border ledger lost 89 %.",
        "cause": (
            "The relaxation was applied between sweeps, and the convergence test was applied "
            "to the relaxed increment. Both make the converged state depend on the relaxation "
            "factor: the fixed point is no longer the discrete balance."
        ),
        "fix": (
            "Relax the correction inside the update, and test the *unrelaxed* defect "
            "`max |new_area - area_iter|` normalised by `max |new_area|`. The fixed point is "
            "then the balance itself, independent of omega."
        ),
    },
    {
        "defect": "Dry-front special case with no driving force",
        "symptom": "The basin front wetted one cell and stopped while 120 m3 piled onto 0.25 m2.",
        "cause": (
            "The closure zeroed the surface gradient whenever one side of an interface was "
            "dry, to control the checkerboard mode. On a level bed (S0 = 0) that removes the "
            "only force there is."
        ),
        "fix": (
            "Drive the closure with the water-surface slope (eta_up - eta_dn)/dx. It reduces "
            "to the thesis form S0 - dy/dx for a uniform bed, needs no dry-front special case, "
            "and lets a ponded surface spread on a level bed. No boundary or gradient hack was "
            "introduced."
        ),
    },
]

#: Defects found *while* fixing the above, each of which had been hiding the others.
BONUS_FIXES = [
    (
        "`BasinBoundary` wrote the upstream face",
        "It is the downstream handler, so `basin` + full HD raised `AttributeError` at the "
        "first boundary step.",
    ),
    (
        "The runner capped every step at 1 s",
        "The dry-start cap was applied inside the time loop, silently overriding each "
        "solver's own step control.",
    ),
    (
        "The zero-inertia step bound was inverted",
        "It used the hydraulic depth sqrt(g A/T), which for a triangular furrow *shrinks* as "
        "the flow deepens. Deep flow then collapsed the step to ~1e-3 s.",
    ),
]

#: Measured before/after on the 600 s border probe recorded in the changelog.
BEFORE_AFTER = [
    ("Border ledger, relative error", "0.893", "1.75e-07"),
    ("Furrow steps to 600 s", "12 472", "909"),
    ("Furrow ledger, relative error", "2.7e-06", "4.7e-15"),
    ("Furrow steps to 600 s", "12 472", "909"),
    ("Furrow ledger, relative error", "2.7e-06", "4.7e-15"),
    ("Border cells wetted (of 300)", "1", "201"),
    ("Volume booked as manufactured (m3)", "0.0, unreported", "0.0, reported"),
    ("Furrow outcome", "diverged", "converges, 53/60 cells"),
    ("Basin outcome", "stalled after 1 cell", "fills, 50/50 cells"),
]

LIMITATION = """
### Newton has replaced the Picard sweep

The limitation recorded at v0.6.1 - that the damped Picard sweep needed tens of
iterations per step, making long events impractical - is **fixed**. Each step is now
solved by Newton's method on the discrete balance, with the Jacobian assembled
analytically and the tridiagonal system solved exactly by Thomas elimination.

The Jacobian is tridiagonal, not bidiagonal, and saying so matters: the conveyance is
taken from the donor cell, but the donor's derivative includes the water-surface
tangent through the receiving cell's depth derivative `dy/dA = 1/T`. That third band
is what the first attempt got wrong, and the line search then refused every step.

Measured on the three cases in this dashboard:

| case | Picard | Newton |
|---|---|---|
| furrow, 120 m | 12 472 steps, rel 2.7e-06 | **909 steps, rel 4.7e-15** |
| border, 150 m | 6 516 steps, rel 2.0e-08 | **1 672 steps, rel 3.3e-14** |
| basin, level | 9 217 steps, rel 1.2e-06 | **1 263 steps, rel 1.5e-15** |

### What is still not finished

The shipped 5400 s level-basin example still does not reach `t_end`. It now advances
to about **t = 4670 s of 5400** - the whole application phase and most of the
recession - and then stops with "the step is no longer growing". The cause is in the
diagnostics: roughly one step in nine is rejected, the growth damping recovers only
about 87 % of each halving, and the step therefore settles at ~1.5 % of its unlimited
value. It does not collapse and it does not diverge, but it never earns back what the
rejections cost.

That is a **step-control** limitation, not a correctness one: every accepted step is a
converged Newton root and the mass balance closes to 1e-15. The remedy is a better
rejection policy - retry the damping ladder before halving `dt` - and it is not done.

The shipped 3600 s border, by contrast, now completes: 300/300 cells wetted, runoff
35.57 m3 of 43.20 m3 applied, relative error 2.3e-08, in 33 s.
"""

METHOD = """
### How these figures were produced

* Every scenario is run by `dashboard/build_data.py` through `run_simulation`, then
  written with the repository's own output writers - the identical seven CSVs and
  manifest that `sism run` produces.
* The page reads those files and nothing else. It cannot show a number the model did
  not emit.
* Rebake any scenario with `python3 dashboard/build_data.py <key>`; the whole set takes
  about 90 s.
* "Full HD" is the complete Saint-Venant solve on the same grid, boundary conditions and
  infiltration - the reference the simplified formulation is judged against.
"""

#: Shown beside the advance comparison. This is a real subtlety found while
#: reviewing the figures, not a display setting.
FRONT_CAVEAT = """
**Read the advance times with care: they are not like-for-like at the front.**

"Wetted" means the cell area exceeds the dry-cell floor `min_area = 1e-6 m2`. In the
full-HD run that floor is reached everywhere within the first second, because the
Rusanov flux smears a **precursor film** ahead of the real front - on this furrow the
film is 1.4 mm deep, which is exactly the floor depth for a triangular section. So
full HD reports 60/60 cells wetted at t = 1 s and an advance time of 11 s, while its
actual wave is the profile shown, not that film.

Zero-inertia does not produce the film: its flux is zero unless there is a water-surface
difference to drive it, so its front is sharp and its advance time (589 s) is the real
one. The two numbers therefore measure different things, and the honest reading is that
**front position should be compared at a meaningful depth threshold**, not at the floor.

This is a pre-existing property of the wetting-front detection and the metrics, not
something introduced by the zero-inertia repair. It is reported here because it changes
how the figure should be read, and because it inflates the full-HD wetted fraction (and
therefore its AE and DU) relative to zero-inertia.
"""
