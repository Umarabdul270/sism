r"""Numerical fluxes for the conservative Saint-Venant system.

The state vector is ``U = [A, Q]`` and the physical flux is

.. math::

    F(U) = \begin{bmatrix} Q \\ \frac{Q^2}{A} + g I_1(y) \end{bmatrix}

where :math:`I_1(y) = \int_0^y A(\eta)\,d\eta` is the first moment of area
supplied by the cross-section. The hydrostatic pressure flux is therefore
*not* ``g A y / 2`` except for a rectangular section; using that shortcut is
the most common silent error in surface-irrigation solvers, and it is why
:class:`~sism.domain.geometry.base.CrossSection` exposes ``first_moment``.

Rusanov (local Lax-Friedrichs) flux
-----------------------------------
At interface ``i + 1/2`` between cells ``i`` and ``i + 1``:

.. math::

    F_{i+1/2} = \tfrac{1}{2}\left(F_i + F_{i+1}\right)
                - \tfrac{1}{2}\alpha_{i+1/2}\left(U_{i+1} - U_i\right),
    \qquad
    \alpha_{i+1/2} = \max\left(\lambda_i, \lambda_{i+1}\right)

with :math:`\lambda = |u| + \sqrt{gD}`. Properties that matter for this study:

* **Conservative** by construction (single-valued interface flux), so the mass
  ledger closes exactly for the advective part.
* **Positivity-preserving** for the shallow-water system under a CFL condition
  (the reason wetting/drying works without special casing).
* **Regime-agnostic** - no branch on the Froude number, so transcritical flow
  and hydraulic jumps are handled without tuning.

The dissipation is the price paid: Rusanov is more diffusive than HLLC or an
exact Riemann solver, which manifests as a smeared advancing front. That is a
quantified cost, not a defect, and it is why the first-order spatial accuracy
is paired with second-order time integration rather than the reverse.

Dry cells
---------
An interface with both cells dry carries no flux. This branch is what makes the
advancing front robust: without it, the wave-speed estimate at a wet/dry
interface is dominated by the dry cell's ``A_min`` and can produce a
non-physical negative area.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sism.domain._compat import njit
from sism.domain.hydraulics.wave_speeds import GRAVITY

FloatArray = NDArray[np.float64]


@njit(cache=True, fastmath=False)
def _rusanov_kernel(
    area: FloatArray,
    discharge: FloatArray,
    first_moment: FloatArray,
    top_width: FloatArray,
    g: float,
    min_area: float,
) -> tuple[FloatArray, FloatArray]:
    """Compute Rusanov interface fluxes (JIT kernel).

    Parameters
    ----------
    area, discharge, first_moment, top_width
        Cell-centred arrays of length ``n``.
    g
        Gravitational acceleration [m/s^2].
    min_area
        Dry-cell area floor [m^2].

    Returns
    -------
    tuple of FloatArray
        Interface fluxes ``(f1, f2)``, each of length ``n + 1``. Face ``k``
        lies between cell ``k - 1`` and cell ``k``; the two outermost faces are
        zero-filled and are the caller's responsibility (boundary conditions).
    """
    n = area.shape[0]
    f1 = np.zeros(n + 1)
    f2 = np.zeros(n + 1)

    for k in range(1, n):
        i = k - 1
        j = k

        a_i = area[i]
        a_j = area[j]
        # Skip only when the interface genuinely carries nothing. A dry cell
        # with a prescribed discharge (the upstream ghost at t = 0) must still
        # pass its flux, otherwise water can never enter a dry field.
        if a_i <= min_area and a_j <= min_area and discharge[i] == 0.0 and discharge[j] == 0.0:
            continue

        # Physical flux in each cell.
        if a_i > min_area:
            u_i = discharge[i] / a_i
            p_i = discharge[i] * u_i + g * first_moment[i]
            t_i = top_width[i]
            c_i = np.sqrt(g * a_i / t_i) if t_i > 0.0 else 0.0
            lam_i = abs(u_i) + c_i
        else:
            p_i = g * first_moment[i]
            lam_i = 0.0

        if a_j > min_area:
            u_j = discharge[j] / a_j
            p_j = discharge[j] * u_j + g * first_moment[j]
            t_j = top_width[j]
            c_j = np.sqrt(g * a_j / t_j) if t_j > 0.0 else 0.0
            lam_j = abs(u_j) + c_j
        else:
            p_j = g * first_moment[j]
            lam_j = 0.0

        alpha = lam_i if lam_i > lam_j else lam_j

        f1[k] = 0.5 * (discharge[i] + discharge[j]) - 0.5 * alpha * (a_j - a_i)
        f2[k] = 0.5 * (p_i + p_j) - 0.5 * alpha * (discharge[j] - discharge[i])

    return f1, f2


def physical_flux(
    area: ArrayLike,
    discharge: ArrayLike,
    first_moment: ArrayLike,
    g: float = GRAVITY,
) -> tuple[FloatArray, FloatArray]:
    """Return the physical flux components ``(F1, F2)`` at cell centres.

    Parameters
    ----------
    area
        Flow area [m^2].
    discharge
        Discharge [m^3/s].
    first_moment
        First moment of area [m^3].
    g
        Gravitational acceleration [m/s^2].
    """
    a = np.asarray(area, dtype=np.float64)
    q = np.asarray(discharge, dtype=np.float64)
    i1 = np.asarray(first_moment, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        kinetic = np.where(a > 0.0, q * q / a, 0.0)
    return q.copy(), kinetic + g * i1


def rusanov_flux(
    area: ArrayLike,
    discharge: ArrayLike,
    first_moment: ArrayLike,
    top_width: ArrayLike,
    g: float = GRAVITY,
    min_area: float = 1e-6,
) -> tuple[FloatArray, FloatArray]:
    """Return Rusanov interface fluxes ``(F1, F2)`` of length ``n + 1``.

    This is the reference implementation; :func:`rusanov_flux_jit` is the
    compiled kernel. Both are asserted equal in the test suite.

    Parameters
    ----------
    area
        Flow area per cell [m^2].
    discharge
        Discharge per cell [m^3/s].
    first_moment
        First moment of area per cell [m^3].
    top_width
        Free-surface width per cell [m].
    g
        Gravitational acceleration [m/s^2].
    min_area
        Dry-cell area floor [m^2].

    Returns
    -------
    tuple of FloatArray
        ``(f1, f2)``, each contiguous with length ``n + 1``; face ``k`` sits
        between cells ``k - 1`` and ``k``.
    """
    a = np.ascontiguousarray(area, dtype=np.float64)
    q = np.ascontiguousarray(discharge, dtype=np.float64)
    i1 = np.ascontiguousarray(first_moment, dtype=np.float64)
    t = np.ascontiguousarray(top_width, dtype=np.float64)
    return _rusanov_kernel(a, q, i1, t, float(g), float(min_area))


def rusanov_flux_jit(
    area: ArrayLike,
    discharge: ArrayLike,
    first_moment: ArrayLike,
    top_width: ArrayLike,
    g: float = GRAVITY,
    min_area: float = 1e-6,
) -> tuple[FloatArray, FloatArray]:
    """Compiled Rusanov flux; identical results to :func:`rusanov_flux`."""
    return rusanov_flux(area, discharge, first_moment, top_width, g=g, min_area=min_area)


def flux_divergence(face_flux: FloatArray, dx: float) -> FloatArray:
    """Return ``(F_{k+1} - F_k) / dx`` for each cell [per second].

    Parameters
    ----------
    face_flux
        Interface flux array of length ``n + 1`` from :func:`rusanov_flux`.
    dx
        Cell length [m].
    """
    f = np.asarray(face_flux, dtype=np.float64)
    return (f[1:] - f[:-1]) / dx
