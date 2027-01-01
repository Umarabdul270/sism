r"""Gravity-wave celerity, wave speeds and flow-regime classification.

The Saint-Venant system (Eq. 2.1-2.2) is hyperbolic: information travels along
characteristics with speeds

.. math::

    \lambda_\pm = u \pm c, \qquad c = \sqrt{g D}, \qquad D = \frac{A}{T}

where ``D`` is the hydraulic depth. The maximum absolute characteristic speed
at a cell,

.. math::

    \lambda = |u| + c

controls both the Rusanov dissipation coefficient and the CFL time step
(Eq. 2.14), so this module is the single place where those quantities are
computed.

Flow regime (Eq. 2.19) is classified by the Froude number
``Fr = |u| / c``:

======  ==============  =========================================
``Fr``  Regime          Numerical consequence
======  ==============  =========================================
< 1     subcritical     downstream disturbances propagate upstream
= 1     critical        transition; characteristic degenerates
> 1     supercritical   disturbances travel downstream only
======  ==============  =========================================

Surface irrigation routinely crosses regimes: steep furrows at the inflow end
are supercritical, developing a hydraulic jump into subcritical flow. A scheme
that cannot survive transcritical flow is unusable here, which is why the
Rusanov solver is used rather than an upwind scheme requiring regime-dependent
stencils.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

GRAVITY = 9.81
"""Gravitational acceleration [m/s^2], fixed to the SI standard value."""


def celerity(hydraulic_depth: ArrayLike, g: float = GRAVITY) -> FloatArray:
    """Return the gravity-wave celerity ``c = sqrt(g D)`` [m/s].

    Parameters
    ----------
    hydraulic_depth
        Hydraulic depth ``D = A / T`` [m]; negative values are treated as dry.
    g
        Gravitational acceleration [m/s^2].
    """
    d = np.maximum(np.asarray(hydraulic_depth, dtype=np.float64), 0.0)
    return np.asarray(np.sqrt(g * d), dtype=np.float64)


def wave_speed(velocity: ArrayLike, hyd_depth: ArrayLike, g: float = GRAVITY) -> FloatArray:
    """Return the maximum absolute characteristic speed ``|u| + c`` [m/s].

    Parameters
    ----------
    velocity
        Flow velocity [m/s].
    hyd_depth
        Hydraulic depth [m].
    g
        Gravitational acceleration [m/s^2].
    """
    return np.asarray(
        np.abs(np.asarray(velocity, dtype=np.float64)) + celerity(hyd_depth, g),
        dtype=np.float64,
    )


def froude(velocity: ArrayLike, hyd_depth: ArrayLike, g: float = GRAVITY) -> FloatArray:
    """Return the Froude number ``Fr = |u| / c`` (Eq. 2.19).

    A dry cell returns zero rather than infinity; that convention keeps masks
    and ranges well defined when most of the domain is dry.
    """
    c = celerity(hyd_depth, g)
    u = np.abs(np.asarray(velocity, dtype=np.float64))
    out = np.zeros_like(u, dtype=np.float64)
    np.divide(u, c, out=out, where=c > 0.0)
    return out


def is_supercritical(velocity: ArrayLike, hyd_depth: ArrayLike, g: float = GRAVITY) -> BoolArray:
    """Return a mask of cells where ``Fr > 1`` (supercritical flow)."""
    return froude(velocity, hyd_depth, g) > 1.0


def is_critical(
    velocity: ArrayLike, hyd_depth: ArrayLike, g: float = GRAVITY, tol: float = 1e-3
) -> BoolArray:
    """Return a mask of cells within ``tol`` of critical flow.

    Parameters
    ----------
    tol
        Relative tolerance on the Froude number.
    """
    return np.abs(froude(velocity, hyd_depth, g) - 1.0) <= tol


def critical_depth(unit_discharge: ArrayLike, g: float = GRAVITY) -> FloatArray:
    """Return the critical depth for a rectangular section, ``(q^2/g)^(1/3)``.

    Parameters
    ----------
    unit_discharge
        Discharge per unit width ``q = Q / B`` [m^2/s].
    """
    q = np.maximum(np.asarray(unit_discharge, dtype=np.float64), 0.0)
    return np.asarray(np.cbrt(q * q / g), dtype=np.float64)
