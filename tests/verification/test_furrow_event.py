"""Field-scale furrow event: the S3 acceptance fixture.

These tests are the acceptance criteria of sprint S3. They run the actual
advance/recession event on the thesis configuration (triangular furrow, 200 m,
blocked end, Kostiakov-Lewis infiltration) and assert the properties that make
the result usable:

* the mass ledger closes to round-off once the volume manufactured by the
  positive-definiteness machinery is booked (**not** hidden);
* that numerical volume stays negligible, i.e. the run is genuinely
  conservative rather than merely self-consistent;
* the inlet admits exactly the prescribed discharge;
* the wetting front advances monotonically and wets the whole furrow;
* recession is captured before ``t_end``.

Three defects were found by exactly these assertions and are now guarded here:

1. the infiltration sink was applied twice (once in the RHS bundle, once by the
   split operator), which removed more water than the opportunity time allowed;
2. gravity ``g A S_0`` was added to the *continuity* equation, creating water;
3. the reported cumulative infiltration was the curve value, not the water
   actually removed, so ``infiltrated`` and ``storage`` disagreed.
"""

from __future__ import annotations

import numpy as np
import pytest

from sism.application.runner import run_simulation
from sism.infrastructure.config import SimulationConfig

# The thesis S3 furrow: Walker & Skogerboe geometry, Kostiakov-Lewis intake.
FURROW = {
    "name": "furrow-s3",
    "regime": "full_hd",
    "geometry": {
        "length": 200.0,
        "width": 0.75,
        "slope": 0.002,
        "section": "triangular",
        "params": {"z": 0.5},
        "manning_n": 0.04,
    },
    "infiltration": {"kind": "kostiakov_lewis", "params": {"k": 2.5e-5, "a": 0.45, "i_s": 4.0e-7}},
    "inflow": {"kind": "constant_q", "q_in": 0.0015},
    "boundary": {"upstream": "constant_q", "downstream": "blocked", "cutoff_time": 1200.0},
    "numerics": {"t_end": 3600.0, "output_interval": 300.0},
}


@pytest.fixture(scope="module")
def event():
    """Run the furrow event once and share it across the assertions."""
    return run_simulation(SimulationConfig.model_validate(FURROW))


def test_ledger_closes(event) -> None:
    """The volume balance must close to round-off against the booked terms."""
    storage = float(np.sum(event.setup.section.area(event.depths[-1])) * event.setup.dx)
    summary = event.ledger.summary(storage)
    assert summary["relative_error"] < 1e-10, summary


def test_numerical_volume_is_negligible(event) -> None:
    """Manufactured volume must be a tiny fraction of the inflow.

    A run can be *self-consistently* non-conservative: booking the floor volume
    makes the ledger close even when the scheme is manufacturing water. This
    assertion is what separates "the books balance" from "the physics is right".
    """
    storage = float(np.sum(event.setup.section.area(event.depths[-1])) * event.setup.dx)
    summary = event.ledger.summary(storage)
    assert summary["numerical_m3"] < 1e-3 * summary["inflow_m3"], summary


def test_inlet_admits_the_prescribed_discharge(event) -> None:
    """Inflow volume equals ``q_in * cutoff_time`` to within a step."""
    expected = 0.0015 * 1200.0
    assert event.ledger.inflow == pytest.approx(expected, rel=2e-3)


def test_advance_is_monotone_and_completes(event) -> None:
    """Every cell wets, and the advance time increases down the furrow."""
    advance = event.advance_time
    assert np.all(np.isfinite(advance)), "the front did not reach the tail"
    assert np.all(np.diff(advance) >= 0.0), "negative advance: the front went backwards"
    # Mean front speed must be a plausible furrow advance rate: a few metres a
    # minute on a 0.2 % slope, and well below the inviscid bore speed.
    mean_speed = event.setup.length / float(advance[-1])
    assert 0.05 < mean_speed < 1.0, f"implausible mean advance speed {mean_speed:.3f} m/s"


def test_velocity_ceiling_is_confined_to_the_inlet_transient(event) -> None:
    """The ceiling may clip the inlet jet, but must not police the whole furrow.

    ``max_velocity`` is a transient guard, not a scheme. Early in the event the
    prescribed inflow enters a shallow head reach and the model's kinetic
    boundary flux produces a genuine slosh (measured 8-18 m/s over cells 2-40 in
    the first few hundred seconds). Clipping that is physical.

    What must *not* happen is the ceiling firing across the furrow every step:
    that was the signature of the wetting front losing positivity, and it
    truncated the advance curve. The check below therefore bounds both the
    number of affected cell-steps and the step fraction on which it fires.
    """
    steps = len(event.diagnostics)
    limited = sum(row.n_velocity_limited for row in event.diagnostics)
    firing_steps = sum(1 for row in event.diagnostics if row.n_velocity_limited > 0)
    assert firing_steps < 0.25 * steps, f"ceiling fired on {firing_steps} of {steps} steps"
    assert limited < 2 * steps, f"ceiling clipped {limited} cell-steps"


def test_recession_is_captured(event) -> None:
    """Cutoff precedes t_end, so cells must record a recession time."""
    assert np.any(np.isfinite(event.recession_time))
    assert np.nanmax(event.recession_time) <= event.setup.t_end


def test_reported_infiltration_is_the_water_removed(event) -> None:
    """Per-cell cumulative depth must reflect removals, not the curve alone.

    A cell that dries out cannot infiltrate the rest of the depth its
    opportunity time demands. Reporting the curve value would overstate
    infiltration and break the link between the reported field and the ledger.
    """
    cumulative = np.asarray(event.cumulative_infiltration)
    tau = np.asarray(event.opportunity_time)
    curve = np.asarray(event.setup.infiltration.cumulative(np.maximum(tau, 0.0)))
    wet = np.isfinite(event.advance_time)
    # Never more than the curve allows, cell by cell.
    assert np.all(cumulative[wet] <= curve[wet] * (1.0 + 1e-9) + 1e-12)
    # And it must be a real field, not all zeros.
    assert float(np.max(cumulative)) > 0.0
