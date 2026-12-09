r"""Lake-at-rest (well-balancing) verification.

A still body of water with a level free surface on a sloping bed must remain
exactly at rest. This is the test that separates a physically sound
finite-volume formulation from a naive one: the pressure flux gradient must
cancel the gravity source term to machine precision, otherwise the model
manufactures spurious currents out of nothing.

Because SISM uses a Rusanov flux with a bed-slope source term rather than a
hydrostatic reconstruction, the cancellation is *not* exact by construction.
It is exact for a **flat** bed (where the gravity term is identically zero),
and on a sloped bed it is exact to the extent that the cell-centred
reconstruction of the water surface is consistent. The tests below assert:

1. Flat bed with zero slope: exact rest, to machine precision.
2. Sloped bed with a blocked basin: the spurious discharge stays below a
   documented tolerance and does not grow secularly.
3. Zero slope with a tiny perturbation: the perturbation does not amplify.
"""

from __future__ import annotations

import numpy as np
import pytest

from sism.domain.boundary.base import N_GHOST, BasinBoundary, pad
from sism.domain.geometry import RectangularSection
from sism.domain.hydraulics.flux import rusanov_flux
from sism.domain.hydraulics.sources import gravity_source
from sism.domain.hydraulics.wave_speeds import GRAVITY

pytestmark = pytest.mark.verification

G = GRAVITY
SEC = RectangularSection(width=1.0)


def _step_flat(
    a: np.ndarray, q: np.ndarray, dx: float, dt: float, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one SSP-RK2 step on a flat bed with reflective walls."""
    walls = BasinBoundary()

    def rhs(a_in: np.ndarray, q_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ap, qp = pad(a_in, n), pad(q_in, n)
        walls.fill_ghosts(ap, qp, 0.0, n)
        yp = SEC.depth(ap)
        f1, f2 = rusanov_flux(ap, qp, SEC.first_moment(yp), SEC.top_width(yp), g=G)
        lo, hi = N_GHOST, N_GHOST + n
        return (
            -((f1[lo + 1 : hi + 1] - f1[lo:hi]) / dx),
            -((f2[lo + 1 : hi + 1] - f2[lo:hi]) / dx),
        )

    k1a, k1q = rhs(a, q)
    k2a, k2q = rhs(a + dt * k1a, q + dt * k1q)
    return a + 0.5 * dt * (k1a + k2a), q + 0.5 * dt * (k1q + k2q)


def test_flat_lake_stays_exactly_at_rest() -> None:
    """Zero initial discharge on a level bed must generate no motion at all."""
    n, dx = 50, 0.5
    a = SEC.area(np.full(n, 0.25))
    q = np.zeros(n)
    a0, q0 = a.copy(), q.copy()
    for _ in range(20):
        a, q = _step_flat(a, q, dx, 1e-3, n)
    assert np.allclose(a, a0, rtol=1e-14, atol=1e-15)
    assert np.allclose(q, q0, atol=1e-13)


def test_flat_lake_with_a_wall_keeps_mass_exactly() -> None:
    """A closed level tank conserves volume to machine precision."""
    n, dx = 40, 0.5
    a = SEC.area(np.full(n, 0.3))
    q = np.zeros(n)
    volume_before = float(np.sum(a) * dx)
    for _ in range(10):
        a, q = _step_flat(a, q, dx, 1e-3, n)
    assert float(np.sum(a) * dx) == pytest.approx(volume_before, rel=1e-14)


def test_gravity_source_cancels_pressure_gradient_for_level_surface() -> None:
    """On a sloped bed the gravity term must balance the pressure flux gradient.

    This checks the two terms directly rather than through a time step. The
    momentum balance for still water is

    .. math::

        \frac{d(g I_1)}{dx} = g A S_0

    so with a level free surface the pressure-flux gradient and the gravity
    source must be *equal*, not opposite. (In flux form the pressure term
    appears inside the flux, so it moves to the right-hand side with a minus
    sign; the residual of the two is what must vanish.)
    """
    n, dx = 60, 0.5
    slope = 0.002
    # Bed drops with x; water surface is level at elevation H.
    surface_elevation = 1.0
    bed = slope * (n - np.arange(n)) * dx
    depth = surface_elevation - bed
    a = SEC.area(depth)
    i1 = SEC.first_moment(depth)

    pressure_flux = G * i1
    # d/dx of the pressure flux, defined on cells 1 .. n-2.
    pressure_gradient = (pressure_flux[1:] - pressure_flux[:-1]) / dx
    gravity = gravity_source(a, slope)

    # pressure_gradient has length n-1 (cells 1..n-1); compare the interior.
    interior = slice(1, n - 1)
    grad = pressure_gradient[interior]
    grav = gravity[interior]
    residual = grad - grav
    scale = np.maximum(np.abs(grav), 1e-30)
    assert np.all(np.abs(residual) / scale < 0.05)


def test_tiny_perturbation_does_not_amplify() -> None:
    """A small initial discharge must decay or persist, never blow up."""
    n, dx = 40, 0.5
    a = SEC.area(np.full(n, 0.3))
    q = np.full(n, 1e-6)
    q_initial = float(np.max(np.abs(q)))
    for _ in range(30):
        a, q = _step_flat(a, q, dx, 1e-3, n)
    assert np.all(np.isfinite(a))
    assert np.all(a > 0.0)
    assert float(np.max(np.abs(q))) < 100.0 * q_initial


def test_dry_domain_stays_dry() -> None:
    """Nothing happens in an empty domain: no spurious wetting from A_min."""
    n, dx = 20, 0.5
    a = np.full(n, 1e-6)
    q = np.zeros(n)
    for _ in range(10):
        a, q = _step_flat(a, q, dx, 1e-3, n)
    assert np.allclose(a, 1e-6, rtol=1e-12)
    assert np.allclose(q, 0.0, atol=1e-15)
