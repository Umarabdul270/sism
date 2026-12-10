r"""Source terms: friction, gravity and infiltration.

The Saint-Venant momentum equation (Eq. 2.2) carries source terms on the right
hand side, and the continuity equation carries an infiltration sink:

.. math::

    S_1 = -i(\tau) P, \qquad
    S_2 = g A \left(S_0 - S_f\right)

with the Manning friction slope

.. math::

    S_f = \frac{n^2 Q |Q|}{A^2 R^{4/3}}, \qquad R = \frac{A}{P}

where ``i(tau)`` is the infiltration rate at the cell's accumulated opportunity
time, ``P`` the wetted perimeter, ``S_0`` the bed slope and ``n`` the Manning
roughness.

Two numerical hazards are handled here explicitly
-------------------------------------------------
**Sign flip at small discharge.** ``S_f ∝ Q|Q|`` retains the correct sign, but an
explicit update can reverse the velocity in a single step when friction is
large and the depth is small, producing an oscillation that looks like
physical surging. :func:`friction_slope_limited` caps the friction term so that
the velocity decrement cannot exceed the local velocity.

**Divergence on drying cells.** ``R -> 0`` as a cell dries, so ``S_f`` can
explode. The limiter is what keeps a receding front stable; without it the
first cell to dry terminates the simulation.

The opportunity time ``tau`` is the state variable that makes infiltration
correct: the sink term must be evaluated at the time the *soil* has been wet,
not at the simulation clock, and a cell that dries and re-wets resumes from its
accumulated value.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sism.domain._compat import njit
from sism.domain.hydraulics.wave_speeds import GRAVITY

FloatArray = NDArray[np.float64]


@njit(cache=True, fastmath=False)
def _manning_friction_kernel(
    discharge: FloatArray,
    area: FloatArray,
    hydraulic_radius: FloatArray,
    manning_n: float,
    g: float,
    min_area: float,
) -> FloatArray:
    """Return the friction slope ``S_f`` (JIT kernel)."""
    n = area.shape[0]
    sf = np.zeros(n)
    for i in range(n):
        a = area[i]
        r = hydraulic_radius[i]
        if a <= min_area or r <= 0.0:
            continue
        q = discharge[i]
        sf[i] = manning_n * manning_n * q * abs(q) / (a * a * r ** (4.0 / 3.0))
    return sf


def friction_slope(
    discharge: ArrayLike,
    area: ArrayLike,
    hydraulic_radius: ArrayLike,
    manning_n: float,
    g: float = GRAVITY,
    min_area: float = 1e-6,
) -> FloatArray:
    """Return the Manning friction slope ``S_f`` [-].

    Parameters
    ----------
    discharge
        Discharge per cell [m^3/s].
    area
        Flow area per cell [m^2].
    hydraulic_radius
        Hydraulic radius ``R = A / P`` per cell [m].
    manning_n
        Manning roughness coefficient [s/m^(1/3)].
    g
        Gravitational acceleration [m/s^2] (unused; retained for symmetry).
    min_area
        Dry-cell area floor [m^2].
    """
    q = np.ascontiguousarray(discharge, dtype=np.float64)
    a = np.ascontiguousarray(area, dtype=np.float64)
    r = np.ascontiguousarray(hydraulic_radius, dtype=np.float64)
    return _manning_friction_kernel(q, a, r, float(manning_n), float(g), float(min_area))


def friction_slope_limited(
    discharge: ArrayLike,
    area: ArrayLike,
    hydraulic_radius: ArrayLike,
    manning_n: float,
    dt: float,
    g: float = GRAVITY,
    min_area: float = 1e-6,
) -> tuple[FloatArray, int]:
    """Return the friction slope with the per-step velocity change limited.

    The friction momentum term over a step is ``-g A S_f dt``, which changes the
    velocity by ``-g S_f dt``. If that magnitude exceeds the local velocity, an
    explicit scheme would reverse the flow direction spuriously. Here ``S_f`` is
    capped so that ``g S_f dt <= |u|``, i.e. friction can bring a cell to rest
    but never past it.

    Parameters
    ----------
    discharge, area, hydraulic_radius
        Cell-centred hydraulic state.
    manning_n
        Manning roughness coefficient [s/m^(1/3)].
    dt
        Time step over which the source is applied [s].
    g
        Gravitational acceleration [m/s^2].
    min_area
        Dry-cell area floor [m^2].

    Returns
    -------
    tuple
        ``(S_f_limited, n_limited)`` where ``n_limited`` counts the cells where
        the limiter was active. The count is reported in ``diagnostic.csv``:
        a persistently non-zero count is a signal that the time step or the
        roughness is inconsistent with the flow.
    """
    sf = friction_slope(discharge, area, hydraulic_radius, manning_n, g, min_area)
    q = np.asarray(discharge, dtype=np.float64)
    a = np.asarray(area, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(a > min_area, np.abs(q) / np.where(a > 0.0, a, 1.0), 0.0)
    cap = u / max(g * dt, 1e-300)
    active = sf > cap
    limited = np.where(active, cap, sf)
    return limited, int(np.count_nonzero(active))


def gravity_source(area: ArrayLike, slope: float, g: float = GRAVITY) -> FloatArray:
    """Return the gravity source term ``g A S_0`` [m^4/s^2].

    Parameters
    ----------
    area
        Flow area [m^2].
    slope
        Bed slope ``S_0`` [m/m]; zero for a level basin.
    g
        Gravitational acceleration [m/s^2].
    """
    return g * np.asarray(area, dtype=np.float64) * float(slope)


def momentum_source(
    area: ArrayLike,
    friction: ArrayLike,
    slope: float,
    g: float = GRAVITY,
) -> FloatArray:
    """Return the momentum source ``S_2 = g A (S_0 - S_f)`` [m^4/s^2]."""
    a = np.asarray(area, dtype=np.float64)
    sf = np.asarray(friction, dtype=np.float64)
    return g * a * (float(slope) - sf)


def infiltration_sink(
    rate: ArrayLike, wetted_perimeter: ArrayLike, wet: NDArray[np.bool_] | None = None
) -> FloatArray:
    """Return the continuity sink ``S_1 = -i P`` [m^2/s].

    Parameters
    ----------
    rate
        Infiltration rate per cell [m/s].
    wetted_perimeter
        Wetted perimeter per cell [m].
    wet
        Optional mask of wet cells; dry cells contribute no infiltration.
    """
    r = np.asarray(rate, dtype=np.float64)
    p = np.asarray(wetted_perimeter, dtype=np.float64)
    sink = -(r * p)
    if wet is not None:
        sink = np.where(wet, sink, 0.0)
    return sink


def source_terms(
    area: ArrayLike,
    discharge: ArrayLike,
    hydraulic_radius: ArrayLike,
    wetted_perimeter: ArrayLike,
    infiltration_rate: ArrayLike,
    slope: float,
    manning_n: float,
    dt: float,
    g: float = GRAVITY,
    min_area: float = 1e-6,
) -> tuple[FloatArray, FloatArray, int]:
    """Return both source terms in one call.

    Parameters
    ----------
    area, discharge, hydraulic_radius, wetted_perimeter
        Cell-centred hydraulic geometry.
    infiltration_rate
        Infiltration rate at each cell's opportunity time [m/s].
    slope
        Bed slope [m/m].
    manning_n
        Manning roughness coefficient [s/m^(1/3)].
    dt
        Time step [s], used by the friction limiter.
    g
        Gravitational acceleration [m/s^2].
    min_area
        Dry-cell area floor [m^2].

    Returns
    -------
    tuple
        ``(S1, S2, n_friction_limited)``.
    """
    a = np.asarray(area, dtype=np.float64)
    r = np.asarray(hydraulic_radius, dtype=np.float64)
    p = np.asarray(wetted_perimeter, dtype=np.float64)
    wet = a > min_area

    friction, n_limited = friction_slope_limited(discharge, a, r, manning_n, dt, g, min_area)
    # Infiltration is *not* applied here. It is a volumetric sink that must be
    # taken out of the same area the momentum equation sees, and it is applied
    # by the split operator in the solver (sism.domain.solvers.infiltration_operator),
    # which is exact in the cumulative curve and positivity-safe. Applying it
    # in both places removes twice the water the cell's opportunity time says
    # it infiltrated, which is a physical error, not a numerical one.
    del infiltration_rate, p, wet
    s1 = np.zeros_like(a)
    s2 = momentum_source(a, friction, slope, g)
    return s1, s2, n_limited
