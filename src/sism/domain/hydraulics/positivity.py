r"""Wetting and drying treatment (thesis Sec. 3.9).

The numerical treatment of the dry/wet transition is what determines whether a
surface irrigation simulation reaches the recession phase at all. Three
operations are applied to the state after every update, in this order:

1. **Area floor.** Any cell with ``A < A_min`` is set to ``A_min`` with
   ``Q = 0``. Physically this is a dry cell; numerically it keeps ``A`` away
   from zero so that ``R = A/P`` and the friction slope stay finite.
2. **Velocity ceiling.** If ``|V| > V_max`` the discharge is rescaled. A
   spurious velocity spike is the usual precursor to an area going negative on
   the next step, so limiting here is cheaper than repairing later.
3. **Opportunity-time accounting.** ``tau`` advances only where the cell is wet
   (``A > A_min``). This is the definition of opportunity time and it is what
   makes the infiltration sink correct for cells that wet, dry and re-wet.

Why this order
--------------
Floor first (so that wetness is well defined), then limit velocity (using the
floored area), then account time. Reversing steps 1 and 3 would credit
infiltration to cells that the scheme has just declared dry.

The operations report counts rather than silently acting, and those counts go
into ``diagnostic.csv``. A simulation in which ``n_floored`` is a large
fraction of the domain is not wrong in the sense of crashing - but it is a
signal that ``dx`` or ``A_min`` need revisiting, and the reviewer should be able
to see it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sism.domain._compat import njit

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PositivityReport:
    """Counts produced by one enforcement pass.

    Attributes
    ----------
    n_floored
        Cells whose area was raised to the floor.
    n_velocity_limited
        Cells whose discharge was rescaled by the velocity ceiling.
    min_area_observed
        Smallest area present *before* enforcement [m^2].
    max_velocity_observed
        Largest velocity present *before* enforcement [m/s].
    area_injected
        Total area created by the floor, ``sum(max(A_min - A, 0))`` [m^2].
        Multiplied by ``dx`` this is the volume the floor manufactures; it is
        reported so that a non-conservative run is visible rather than tacit.
    """

    n_floored: int
    n_velocity_limited: int
    min_area_observed: float
    max_velocity_observed: float
    area_injected: float = 0.0


@njit(cache=True, fastmath=False)
def _enforce_kernel(
    area: FloatArray, discharge: FloatArray, min_area: float, max_velocity: float
) -> tuple[int, int, float, float, float]:
    """Enforce the area floor and velocity ceiling in place (JIT kernel)."""
    n = area.shape[0]
    n_floored = 0
    n_limited = 0
    min_area_seen = np.inf
    max_vel_seen = 0.0
    injected = 0.0

    for i in range(n):
        a = area[i]
        if a < min_area_seen:
            min_area_seen = a

        # Residual negative area is a scheme failure; record it as observed and
        # repair, so the diagnostic shows how bad it was.
        if a < min_area:
            injected += min_area - a
            area[i] = min_area
            discharge[i] = 0.0
            n_floored += 1
            continue

        # A cell whose area has been driven down to the floor holds no water, so
        # whatever discharge the update left in it describes no flow. Keeping it
        # is what made the velocity ceiling fire on thousands of dry cells (their
        # residual Q divided by the floor area is a huge fictitious velocity);
        # zeroing it is the same statement the floor makes, applied to momentum.
        if a <= min_area:
            discharge[i] = 0.0
            continue

        v = abs(discharge[i]) / a
        if v > max_vel_seen:
            max_vel_seen = v
        if v > max_velocity:
            discharge[i] = discharge[i] * (max_velocity / v)
            n_limited += 1

    return n_floored, n_limited, min_area_seen, max_vel_seen, injected


def enforce_positivity(
    area: FloatArray,
    discharge: FloatArray,
    min_area: float = 1e-6,
    max_velocity: float = 5.0,
) -> PositivityReport:
    """Apply the area floor and velocity ceiling **in place**.

    Parameters
    ----------
    area
        Flow area per cell [m^2]; modified in place.
    discharge
        Discharge per cell [m^3/s]; modified in place.
    min_area
        Dry-cell area floor [m^2].
    max_velocity
        Velocity ceiling [m/s].

    Returns
    -------
    PositivityReport
        Counts and observed extrema from before enforcement.

    Notes
    -----
    Modifying in place is deliberate: the solver calls this on every step and
    allocating three arrays per step would dominate the cost at ``dx = 0.5 m``
    over a full event.
    """
    if area.shape != discharge.shape:
        raise ValueError("area and discharge must share a shape")
    a = np.ascontiguousarray(area, dtype=np.float64)
    q = np.ascontiguousarray(discharge, dtype=np.float64)
    n_f, n_v, a_min, v_max, injected = _enforce_kernel(a, q, float(min_area), float(max_velocity))
    return PositivityReport(
        n_floored=int(n_f),
        n_velocity_limited=int(n_v),
        min_area_observed=float(a_min),
        max_velocity_observed=float(v_max),
        area_injected=float(injected),
    )


def advance_opportunity_time(
    opportunity_time: FloatArray,
    area: ArrayLike,
    dt: float,
    min_area: float = 1e-6,
) -> None:
    """Advance opportunity time on wet cells only, in place.

    Parameters
    ----------
    opportunity_time
        Cumulative opportunity time per cell [s]; modified in place.
    area
        Flow area per cell [m^2].
    dt
        Time step [s].
    min_area
        Dry-cell area floor [m^2].
    """
    wet = np.asarray(area, dtype=np.float64) > float(min_area)
    opportunity_time += np.where(wet, float(dt), 0.0)


def wetted_mask(area: ArrayLike, min_area: float = 1e-6) -> NDArray[np.bool_]:
    """Return the mask of cells that are numerically wet.

    Parameters
    ----------
    area
        Flow area per cell [m^2].
    min_area
        Dry-cell area floor [m^2].
    """
    return np.asarray(area, dtype=np.float64) > float(min_area)
