r"""Building blocks shared by the four hydraulic formulations.

The comparison study only means something if every formulation treats the
*non-hydraulic* parts of the problem identically. Wetting and drying, the
opportunity-time clock, the infiltration split and the dry-cell floor are
physics-neutral bookkeeping: they must not vary with the momentum closure.

This module exists so those pieces are written once, and so that a difference
in behaviour between two formulations can be attributed to the momentum
approximation *and nothing else*.

Contents
--------
``cell_discharges_from_faces``
    Maps interface discharges (what the simplified formulations compute
    directly from a momentum closure) onto cell-centred discharges.
``finalise_step``
    The post-update sequence of thesis Sec. 3.9 - positivity, infiltration
    split, opportunity time - shared by every solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sism.domain.hydraulics.positivity import PositivityReport, enforce_positivity
from sism.domain.solvers.base import ModelSetup
from sism.domain.solvers.infiltration_operator import split_infiltration
from sism.domain.state import StateVector

FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class StepBookkeeping:
    """Everything a solver must publish about one completed step.

    Attributes
    ----------
    state
        Finished state vector.
    positivity
        Report from the area-floor / velocity-ceiling pass.
    infiltrated_volume
        Volume removed by infiltration during the step [m^3].
    removed_volume
        Infiltration volume removed per cell [m^3].
    n_deficit_limited
        Cells that ran dry mid-step.
    inflow_volume
        Volume admitted at the upstream boundary [m^3].
    runoff_volume
        Volume leaving at the downstream boundary [m^3].
    """

    state: StateVector
    positivity: PositivityReport
    infiltrated_volume: float
    removed_volume: FloatArray
    n_deficit_limited: int
    inflow_volume: float = 0.0
    runoff_volume: float = 0.0


def cell_discharges_from_faces(face_q: NDArray[np.float64], n_cells: int) -> FloatArray:
    """Average interface discharges onto cells.

    Parameters
    ----------
    face_q
        Interface discharges of length ``n_cells + 1``; face ``k`` separates
        cell ``k - 1`` from cell ``k``.
    n_cells
        Number of physical cells.

    Returns
    -------
    FloatArray
        Cell-centred discharge ``Q_i = (q_{i-1/2} + q_{i+1/2}) / 2``.

    Notes
    -----
    The arithmetic mean is deliberate: it is the cell-average discharge implied
    by the finite-volume update, so the reported velocity field stays consistent
    with the fluxes that moved the water. Using a single face would misstate the
    velocity that the friction closure and the velocity ceiling depend on.
    """
    q = np.asarray(face_q, dtype=np.float64)
    if q.size != n_cells + 1:
        raise ValueError(f"expected {n_cells + 1} interface discharges, got {q.size}")
    return np.asarray(0.5 * (q[:-1] + q[1:]), dtype=np.float64)


def finalise_step(
    setup: ModelSetup,
    area: FloatArray,
    discharge: FloatArray,
    tau_before: FloatArray,
    dt: float,
) -> StepBookkeeping:
    """Apply the Sec. 3.9 post-update sequence to a provisional state.

    Parameters
    ----------
    setup
        Model setup.
    area, discharge
        Provisional area and discharge after the hydraulic update. Modified in
        place by the positivity pass, exactly as in the full-HD solver.
    tau_before
        Opportunity time at the *start* of the step.
    dt
        Step taken [s].

    Returns
    -------
    StepBookkeeping
        The finished state plus the volumes the ledger needs.
    """
    positivity = enforce_positivity(
        area, discharge, min_area=setup.min_area, max_velocity=setup.max_velocity
    )

    y = setup.section.depth(area)
    perimeter = setup.section.wetted_perimeter(y)
    split = split_infiltration(
        area,
        tau_before,
        perimeter,
        setup.infiltration,
        dt,
        setup.dx,
        setup.min_area,
    )
    area = np.maximum(split.area, setup.min_area)
    discharge = np.where(area > setup.min_area, discharge, 0.0)

    tau = tau_before + dt * split.effective_wet_fraction
    state = StateVector(
        area=area,
        discharge=discharge,
        opportunity_time=tau,
        min_area=setup.min_area,
    )
    return StepBookkeeping(
        state=state,
        positivity=positivity,
        infiltrated_volume=split.infiltrated_volume,
        removed_volume=split.removed_volume,
        n_deficit_limited=split.n_deficit_limited,
    )
