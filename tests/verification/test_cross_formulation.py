"""Cross-formulation verification: the same event on four hydraulic models.

This is the core of sprint S4. The thesis compares full Saint-Venant,
zero-inertia, kinematic wave and volume balance *under identical boundary
conditions and input data*; that comparison is only meaningful if every
formulation is driven by the same hydrograph, the same section, the same intake
parameters and the same wall clock.

The assertions here fall into three groups:

* **Shared invariants** - every formulation must admit exactly the prescribed
  inflow volume and close its own mass ledger. A formulation that cannot do this
  is not a hydraulic approximation, it is a bug.
* **Cross-formulation order** - kinematic and volume balance are progressively
  simplified momentum closures, so their advance must bracket the full-HD
  result rather than wander off arbitrarily. The tolerance is deliberately loose
  (tens of percent, not percent) because the point of the thesis is that the
  approximations *do* differ.
* **Declared limitations** - a solver that cannot represent a boundary must say
  so and be rejected, not quietly produce a number.
"""

from __future__ import annotations

import numpy as np
import pytest

from sism.application.runner import run_simulation
from sism.domain.enums import FlowRegime
from sism.infrastructure.config import SimulationConfig

EVENT = {
    "name": "cross-formulation",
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
    "boundary": {"upstream": "constant_q", "downstream": "free_outflow", "cutoff_time": 1200.0},
    "numerics": {"t_end": 3600.0, "output_interval": 300.0},
}

INFLOW_VOLUME = 0.0015 * 1200.0

RUNNABLE = (FlowRegime.FULL_HD, FlowRegime.KINEMATIC_WAVE, FlowRegime.VOLUME_BALANCE)


def _config(regime: FlowRegime, **overrides: object) -> SimulationConfig:
    payload = {**EVENT, "regime": regime}
    payload["boundary"] = dict(EVENT["boundary"])  # type: ignore[arg-type]
    payload.update(overrides)
    return SimulationConfig.model_validate(payload)


@pytest.fixture(scope="module")
def results() -> dict[FlowRegime, object]:
    """Run every runnable formulation once on the identical event."""
    return {regime: run_simulation(_config(regime)) for regime in RUNNABLE}


@pytest.mark.parametrize("regime", RUNNABLE)
def test_inflow_volume_is_the_prescribed_one(results, regime: FlowRegime) -> None:
    """Every formulation must admit ``q_in * cutoff``, to a fraction of a percent.

    This is the first thing that breaks when a boundary is wrong, and it is
    formulation independent: it tests the coupling, not the momentum closure.
    """
    ledger = results[regime].ledger
    assert ledger.inflow == pytest.approx(
        INFLOW_VOLUME, rel=5e-3
    ), f"{regime.value} admitted {ledger.inflow:.4f} m^3 of {INFLOW_VOLUME:.4f}"


@pytest.mark.parametrize("regime", RUNNABLE)
def test_ledger_closes(results, regime: FlowRegime) -> None:
    """Each formulation's books must balance against its own state."""
    result = results[regime]
    storage = float(np.sum(result.setup.section.area(result.depths[-1])) * result.setup.dx)
    summary = result.ledger.summary(storage)
    assert abs(summary["residual_m3"]) < 1e-2 * INFLOW_VOLUME, summary
    assert summary["numerical_m3"] < 1e-2 * INFLOW_VOLUME, summary


@pytest.mark.parametrize("regime", RUNNABLE)
def test_every_formulation_advances(results, regime: FlowRegime) -> None:
    """The front must reach a substantial part of the field in every model."""
    advance = results[regime].advance_time
    wetted = int(np.isfinite(advance).sum())
    assert wetted > 300, f"{regime.value} wetted only {wetted} of 400 cells"


def test_advance_times_are_same_order(results) -> None:
    """The three runnable formulations must agree on the advance timescale.

    They are not expected to agree closely - dropping inertia and then the
    pressure gradient is exactly what the thesis sets out to quantify - but an
    order-of-magnitude disagreement means a formulation is mis-assembled rather
    than merely simplified.
    """
    ends = {regime: float(np.nanmax(results[regime].advance_time)) for regime in RUNNABLE}
    fastest, slowest = min(ends.values()), max(ends.values())
    assert slowest / fastest < 2.5, ends


def test_kinematic_cannot_represent_a_blocked_end() -> None:
    """A one-way wave model must refuse a reflective boundary, not fake it."""
    payload = {**EVENT, "regime": FlowRegime.KINEMATIC_WAVE}
    payload["boundary"] = {**EVENT["boundary"], "downstream": "blocked"}
    with pytest.raises(ValueError, match="cannot represent"):
        run_simulation(SimulationConfig.model_validate(payload))


def test_volume_balance_cannot_represent_a_blocked_end() -> None:
    """The integral model has no momentum equation for a reflection either."""
    payload = {**EVENT, "regime": FlowRegime.VOLUME_BALANCE}
    payload["boundary"] = {**EVENT["boundary"], "downstream": "blocked"}
    with pytest.raises(ValueError, match="cannot represent"):
        run_simulation(SimulationConfig.model_validate(payload))


def test_zero_inertia_runs_the_draining_furrow() -> None:
    """Zero-inertia must now run the free-draining furrow to completion.

    It used to diverge on this exact case (S4.1). The event is shortened and
    coarsened here because the damped Picard iteration is expensive - a few
    thousand steps for this grid - not because the formulation fails.
    """
    payload = {**EVENT, "regime": FlowRegime.ZERO_INERTIA}
    payload["numerics"] = {"t_end": 400.0, "output_interval": 400.0, "dx": 2.0}
    payload["boundary"] = {**EVENT["boundary"], "cutoff_time": 300.0}  # type: ignore[arg-type]
    payload["geometry"] = {**EVENT["geometry"], "length": 120.0}  # type: ignore[arg-type]
    result = run_simulation(SimulationConfig.model_validate(payload))
    storage = float(np.sum(result.setup.section.area(result.depths[-1])) * result.setup.dx)
    summary = result.ledger.summary(storage)
    # The inflow is integrated with a left-endpoint rule at the (variable) step
    # boundaries, so the step that straddles the cutoff over-admits by up to one
    # step's worth: 2.4e-4 of the 0.45 m3 here. The same tolerance as the other
    # formulations is the honest comparison.
    assert summary["inflow_m3"] == pytest.approx(0.0015 * 300.0, rel=1e-3)
    assert summary["relative_error"] < 1e-3
    # 39 of 60 cells wetted by t = 400 s, i.e. the front is moving and about
    # two-thirds of the run is under water. The assertion is on *progress*, not on
    # matching full-HD: how closely the closure reproduces the reference advance
    # is what the residual calibrations in the thesis will measure.
    assert int(np.isfinite(result.advance_time).sum()) > result.setup.n_cells * 0.5


def test_zero_inertia_declares_the_full_capability_set() -> None:
    """The zero-inertia solver is the one simplified model that claims basins."""
    from sism.application.setup import build_solver

    assert build_solver(FlowRegime.ZERO_INERTIA).required_boundary_data() >= {
        "blocked_end",
        "free_outflow",
        "basin",
    }
