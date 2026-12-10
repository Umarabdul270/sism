r"""Semi-implicit infiltration splitting (ADR-05).

Infiltration is applied as an operator split after the advective update:

.. math::

    \frac{dA}{dt} = -i(\tau)\,P

applied over the step with the *cell's own* opportunity time. Treated
explicitly this is the most common source of instability in surface irrigation
codes: at shallow depth the demand ``i P dt`` can exceed the available area and
drive ``A`` negative, and a "repair" hides the failure.

The scheme used here is an implicit solve on each cell. Over a step, with
``tau`` advancing at the same rate as ``t``:

.. math::

    A^{n+1} = A^{n} - P \int_{\tau}^{\tau + \Delta t} i(\tau')\,d\tau'
            = A^{n} - P \left[Z(\tau + \Delta t) - Z(\tau)\right]

using the infiltration model's **cumulative** function, which is exact for the
step (not a first-order rate approximation) and requires no iteration at all.
This is why :class:`~sism.domain.infiltration.base.InfiltrationModel` exposes
``cumulative``: the operator needs an integral, not a pointwise rate.

Positivity is then guaranteed structurally: the removed depth is
``min(available_area / P, demand)``. A cell that cannot supply the full demand
is *deficit-limited*, and the shortfall is recorded rather than discarded,
because it is a physical statement: the cell dried out part-way through the
step. That count is reported in ``diagnostic.csv``.

Consequence for interpretation
------------------------------
Because a deficit-limited cell is dry at the end of the step, its opportunity
time must not be advanced by the full ``dt`` - it should advance only to the
moment it dried. :func:`split_infiltration` returns the per-cell effective
wet fraction so the caller can advance ``tau`` correctly instead of over-
crediting infiltration on the next step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from sism.domain.infiltration.base import InfiltrationModel

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class InfiltrationResult:
    """Outcome of one infiltration split.

    Attributes
    ----------
    area
        Updated flow area per cell [m^2].
    infiltrated_volume
        Volume removed by infiltration this step [m^3].
    effective_wet_fraction
        Per-cell fraction of the step during which the cell remained wet, in
        ``[0, 1]``. Multiply by ``dt`` to advance opportunity time correctly.
    n_deficit_limited
        Cells that could not supply the full infiltration demand.
    removed_volume
        Volume actually removed from each cell this step [m^3]. Summing it over
        cells reproduces ``infiltrated_volume`` exactly, which is what lets the
        runner accumulate a reported cumulative figure that agrees with the
        ledger. A cell that runs out of water mid-step removes less than the
        curve demands, so the reported figure is the honest one.

        This is a *volume*, not a depth, on purpose. Infiltration in a furrow is
        applied over the wetted perimeter (``z * P`` of flow area per unit
        length), so dividing back by the perimeter would produce a depth that
        cannot be re-integrated with ``dx`` alone to recover the ledger term.
        Keeping the volume makes the inconsistency impossible rather than
        merely unlikely.
    """

    area: FloatArray
    infiltrated_volume: float
    effective_wet_fraction: FloatArray
    n_deficit_limited: int
    removed_volume: FloatArray


def split_infiltration(
    area: FloatArray,
    opportunity_time: FloatArray,
    wetted_perimeter: FloatArray,
    infiltration: InfiltrationModel,
    dt: float,
    dx: float,
    min_area: float = 1e-6,
) -> InfiltrationResult:
    """Apply the infiltration sink over ``dt`` with guaranteed positivity.

    Parameters
    ----------
    area
        Flow area per cell at the start of the split [m^2].
    opportunity_time
        Cumulative opportunity time per cell at the start of the split [s].
    wetted_perimeter
        Wetted perimeter per cell [m].
    infiltration
        Infiltration model supplying ``cumulative``.
    dt
        Step length [s].
    dx
        Cell length [m] (used for the volume integral).
    min_area
        Dry-cell area floor [m^2].

    Returns
    -------
    InfiltrationResult
        Updated area, removed volume, and per-cell wet fraction.
    """
    a = np.asarray(area, dtype=np.float64)
    tau = np.asarray(opportunity_time, dtype=np.float64)
    perim = np.asarray(wetted_perimeter, dtype=np.float64)

    wet = a > min_area
    if not np.any(wet):
        return InfiltrationResult(
            area=a.copy(),
            infiltrated_volume=0.0,
            effective_wet_fraction=np.zeros_like(a),
            n_deficit_limited=0,
            removed_volume=np.zeros_like(a),
        )

    # Exact incremental depth from the cumulative infiltration curve.
    z_before = np.asarray(infiltration.cumulative(tau), dtype=np.float64)
    z_after = np.asarray(infiltration.cumulative(tau + dt), dtype=np.float64)
    demand_depth = np.where(wet, np.maximum(z_after - z_before, 0.0), 0.0)

    # Demand expressed as area loss, and the area actually available.
    demand_area = demand_depth * perim
    available = np.maximum(a - min_area, 0.0)

    deficit_limited = wet & (demand_area > available)
    removed_area = np.where(deficit_limited, available, demand_area)
    new_area = np.maximum(a - removed_area, min_area)

    # A deficit-limited cell dries part-way through the step; the remaining
    # fraction of the step must not be credited as opportunity time.
    with np.errstate(divide="ignore", invalid="ignore"):
        wet_fraction = np.where(
            deficit_limited,
            np.where(
                demand_area > 0.0, available / np.where(demand_area > 0.0, demand_area, 1.0), 0.0
            ),
            np.where(wet, 1.0, 0.0),
        )
    wet_fraction = np.clip(wet_fraction, 0.0, 1.0)

    removed_volume = removed_area * dx
    volume = float(np.sum(removed_volume))

    return InfiltrationResult(
        area=new_area,
        infiltrated_volume=volume,
        effective_wet_fraction=wet_fraction,
        n_deficit_limited=int(np.count_nonzero(deficit_limited)),
        removed_volume=removed_volume,
    )


def cumulative_infiltration_depth(
    opportunity_time: FloatArray,
    infiltration: InfiltrationModel,
    wet: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Return cumulative infiltration depth per cell [m].

    Parameters
    ----------
    opportunity_time
        Opportunity time per cell [s].
    infiltration
        Infiltration model.
    wet
        Optional mask; dry cells report zero cumulative infiltration.
    """
    depth = np.asarray(infiltration.cumulative(opportunity_time), dtype=np.float64)
    if wet is not None:
        depth = np.where(wet, depth, 0.0)
    return depth
