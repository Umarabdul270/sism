r"""Adaptive time step from the Courant-Friedrichs-Lewy condition.

For an explicit scheme the time step is bounded by (thesis Eq. 2.14)

.. math::

    \Delta t \le \mathrm{CFL} \cdot \frac{\Delta x}{\max_i\left(|u_i| + c_i\right)}

where :math:`\max_i` is taken over the whole domain. Rearranged, the Courant
number is

.. math::

    C = \Delta t \frac{\max_i \lambda_i}{\Delta x}

and the scheme is stable for ``C <= CFL_max``.

Implementation notes
--------------------
* **Growth is damped.** ``dt`` is allowed to increase by at most 5 % per step.
  Letting it jump to the CFL limit after a recession slows the flow produces a
  sawtooth in ``dt`` that shows up as noise in the mass balance.
* **Event bounds are honoured.** ``dt`` is clipped so that the next step lands
  exactly on the next output time and on the cutoff time; otherwise the
  advance/recession curves are interpolated between inexact sample times.
* **A floor prevents stalling.** If the CFL estimate collapses (a nearly dry
  domain with a tiny ``A_min``), ``dt`` is floored at ``min_dt`` and a warning
  counter is raised rather than looping forever.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

CFL_GROWTH = 1.05
"""Maximum permitted relative growth of ``dt`` between steps."""


@dataclass(frozen=True, slots=True)
class TimeStepControl:
    """Result of a time-step calculation.

    Attributes
    ----------
    dt
        Time step to use [s].
    dt_cfl
        Raw CFL-limited step before event clipping [s].
    courant
        Courant number that will result from ``dt`` [-].
    max_wave_speed
        Domain maximum of ``|u| + c`` [m/s].
    limited_by_event
        True if ``dt`` was clipped to land on an event boundary.
    dt_floor_active
        True if the ``min_dt`` floor was applied.
    """

    dt: float
    dt_cfl: float
    courant: float
    max_wave_speed: float
    limited_by_event: bool
    dt_floor_active: bool


def courant_number(max_wave_speed: float, dt: float, dx: float) -> float:
    """Return the Courant number ``C = dt * lambda_max / dx``.

    Parameters
    ----------
    max_wave_speed
        Domain maximum of ``|u| + c`` [m/s].
    dt
        Time step [s].
    dx
        Cell length [m].
    """
    return float(dt) * float(max_wave_speed) / float(dx)


def max_wave_speed(velocity: ArrayLike, hyd_depth: ArrayLike, g: float = 9.81) -> float:
    """Return the domain maximum of ``|u| + sqrt(g D)`` [m/s].

    Parameters
    ----------
    velocity
        Velocity per cell [m/s].
    hyd_depth
        Hydraulic depth per cell [m].
    g
        Gravitational acceleration [m/s^2].
    """
    from sism.domain.hydraulics.wave_speeds import wave_speed

    lam = wave_speed(velocity, hyd_depth, g)
    return float(np.max(lam)) if lam.size else 0.0


def cfl_timestep(
    velocity: ArrayLike,
    hyd_depth: ArrayLike,
    dx: float,
    cfl: float,
    dt_previous: float | None = None,
    next_event_time: float | None = None,
    now: float = 0.0,
    min_dt: float = 1e-6,
    g: float = 9.81,
    max_speed: float | None = None,
    step_limit: float | None = None,
) -> TimeStepControl:
    """Compute the next time step.

    Parameters
    ----------
    velocity, hyd_depth
        Cell-centred velocity [m/s] and hydraulic depth [m].
    dx
        Cell length [m].
    cfl
        Target Courant number in ``(0, 1]``.
    dt_previous
        Previous step [s]; used to damp growth. ``None`` on the first step.
    next_event_time
        Absolute time of the next event boundary (output or cutoff) [s].
        ``dt`` is clipped so the step lands exactly on it.
    now
        Current simulation time [s].
    min_dt
        Floor for the step [s].
    g
        Gravitational acceleration [m/s^2].
    max_speed
        Override for the stability speed. The simplified formulations do not
        carry gravity waves: the kinematic wave moves at ``dQ/dA`` and the
        volume-balance model has no wave at all, so a gravity-wave Courant
        number would be meaningless for them. Supplying the speed here keeps a
        single implementation of the growth damping, event clipping and floor
        logic across all four regimes.
    step_limit
        Absolute cap on the step [s], applied after growth damping and before
        event clipping. The zero-inertia solver uses it to bound its implicit
        linearisation by the shallow-water celerity, which its own wave speed
        (zero) does not see.

    Returns
    -------
    TimeStepControl
        Step size and diagnostics.

    Raises
    ------
    ValueError
        If ``cfl`` is outside ``(0, 1]`` or ``dx`` is not positive.
    """
    if not 0.0 < cfl <= 1.0:
        raise ValueError(f"cfl must lie in (0, 1]; got {cfl!r}")
    if dx <= 0.0:
        raise ValueError(f"dx must be positive; got {dx!r}")

    lam = max_wave_speed(velocity, hyd_depth, g) if max_speed is None else float(max_speed)
    if lam <= 0.0:
        # Completely dry domain: take a large step bounded by the event only.
        dt_cfl = next_event_time - now if next_event_time is not None else 1.0
        dt_cfl = max(dt_cfl, min_dt)
    else:
        dt_cfl = cfl * dx / lam

    dt = dt_cfl
    if dt_previous is not None and dt_previous > 0.0:
        dt = min(dt, CFL_GROWTH * dt_previous)

    if step_limit is not None and dt > step_limit:
        dt = float(step_limit)

    limited_by_event = False
    if next_event_time is not None:
        remaining = next_event_time - now
        if remaining > 0.0 and dt > remaining:
            dt = remaining
            limited_by_event = True

    floor_active = dt < min_dt
    if floor_active:
        dt = min_dt

    return TimeStepControl(
        dt=dt,
        dt_cfl=dt_cfl,
        courant=courant_number(lam, dt, dx),
        max_wave_speed=lam,
        limited_by_event=limited_by_event,
        dt_floor_active=floor_active,
    )


def is_stable(courant: float, tolerance: float = 1.0) -> bool:
    """Return whether a Courant number satisfies the CFL condition.

    Parameters
    ----------
    courant
        Courant number to test.
    tolerance
        Upper bound; the raw CFL estimate is stable at ``C <= 1``, and this
        allows a small numerical margin.
    """
    return bool(courant <= tolerance + 1e-12)
