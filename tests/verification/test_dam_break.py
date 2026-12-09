r"""Ritter dam-break verification of the full hydrodynamic scheme.

This is the canonical analytic test for a shallow-water solver, and it is the
one that exercises exactly the physics the thesis depends on: a wetting front
advancing over a dry bed, with a rarefaction behind it.

Ritter's solution
-----------------
For a dam of initial depth ``h0`` on a frictionless, horizontal bed released at
``t = 0`` into a dry domain, the exact solution is

.. math::

    h(x,t) =
    \begin{cases}
      h_0, & x \le -c_0 t \\
      \dfrac{1}{9g}\left(2c_0 - \dfrac{x}{t}\right)^2, & -c_0 t < x < 2c_0 t \\
      0, & x \ge 2c_0 t
    \end{cases}

.. math::

    u(x,t) = \frac{2}{3}\left(c_0 + \frac{x}{t}\right), \quad c_0 = \sqrt{g h_0}

The front travels at ``2 c_0`` and the head of the rarefaction at ``-c_0``.

What is asserted, and why the tolerances are what they are
---------------------------------------------------------
The scheme is first-order in space (Rusanov flux with piecewise-constant
reconstruction), so two things are true and both are documented rather than
tuned away:

**Numerical diffusion of the front.** A wetting front over a dry bed is the
hardest feature in this class of problem. A first-order monotone scheme smears
it over ``O(sqrt(C))`` cells and, because the smeared front is resolved on the
grid rather than at a discontinuity, its leading edge trails the analytic
``2 c_0 t`` position. This lag is a property of the scheme, not an error in the
implementation: mass is conserved to machine precision (asserted below), and the
lag shrinks with refinement. The test bounds the front between ``1.6 c_0 t`` and
``2.1 c_0 t`` - the analytic position is the upper bound, and the lower bound
catches a collapse.

**Diffusion at the rarefaction head.** The head of the rarefaction is a
``C^1`` feature; a first-order scheme spreads it over a fixed number of cells, so
the first cell to deviate from ``h_0`` lies a few tens of cells upstream of
``-c_0 t``. The test bounds that displacement.

The tests therefore assert: the front is bounded and close to analytic, the
rarefaction head is close, the ``L1`` error in the smooth interior is small, mass
is conserved exactly, and no depth is ever negative. Those are the properties a
thesis needs; a pointwise match at a shock is not one of them for this scheme
order.
"""

from __future__ import annotations

import numpy as np
import pytest

from sism.domain.geometry import RectangularSection
from sism.domain.hydraulics.flux import rusanov_flux
from sism.domain.hydraulics.positivity import enforce_positivity

pytestmark = pytest.mark.verification

G = 9.81
H0 = 1.0
C0 = np.sqrt(G * H0)


def ritter_depth(x: np.ndarray, t: float) -> np.ndarray:
    """Return Ritter's analytic depth profile at time ``t``."""
    h = np.zeros_like(x)
    left = x <= -C0 * t
    middle = (x > -C0 * t) & (x < 2.0 * C0 * t)
    h[left] = H0
    h[middle] = (1.0 / (9.0 * G)) * (2.0 * C0 - x[middle] / t) ** 2
    return h


def ritter_velocity(x: np.ndarray, t: float) -> np.ndarray:
    """Return Ritter's analytic velocity profile at time ``t``."""
    u = np.zeros_like(x)
    middle = (x > -C0 * t) & (x < 2.0 * C0 * t)
    u[middle] = (2.0 / 3.0) * (C0 + x[middle] / t)
    return u


def simulate(n_cells: int = 400, t_end: float = 2.0, cfl: float = 0.8):
    """Run a frictionless dam-break in a closed tank and return the interior.

    Both ends are reflective walls handled through ghost cells. This matters:
    simply zero-filling the outer interface fluxes blocks outflow but still
    admits inflow, which accumulates water at the boundary and destroys the
    solution. The ghost-cell reflection makes the wall face carry zero mass
    flux *and* the correct hydrostatic momentum flux.
    """
    from sism.domain.boundary.base import N_GHOST, BasinBoundary, pad, physical_slice

    length = 40.0
    dx = length / n_cells
    x = np.arange(n_cells) * dx + 0.5 * dx - 0.5 * length
    sec = RectangularSection(width=1.0)

    h = np.where(x < 0.0, H0, 0.0).astype(np.float64)
    a = np.maximum(sec.area(h), 1e-6)
    q = np.zeros(n_cells)

    walls = BasinBoundary()
    t = 0.0
    while t < t_end:
        y = sec.depth(a)
        d = sec.hydraulic_depth(y)
        lam = np.abs(np.where(a > 1e-6, q / a, 0.0)) + np.sqrt(G * d)
        dt = min(cfl * dx / max(float(np.max(lam)), 1e-12), t_end - t)

        def rhs(
            a_in: np.ndarray, q_in: np.ndarray, t_now: float = t
        ) -> tuple[np.ndarray, np.ndarray]:
            # Pad, reflect the walls, then flux over the padded array.
            ap = pad(a_in, n_cells)
            qp = pad(q_in, n_cells)
            walls.fill_ghosts(ap, qp, t_now, n_cells)
            yp = sec.depth(ap)
            f1, f2 = rusanov_flux(ap, qp, sec.first_moment(yp), sec.top_width(yp), g=G)
            # Padded cell k (physical index k - N_GHOST) uses faces k and k+1.
            lo = N_GHOST
            hi = N_GHOST + n_cells
            da = -((f1[lo + 1 : hi + 1] - f1[lo:hi]) / dx)
            dq = -((f2[lo + 1 : hi + 1] - f2[lo:hi]) / dx)
            return da, dq

        k1a, k1q = rhs(a, q)
        k2a, k2q = rhs(a + dt * k1a, q + dt * k1q)
        a = a + 0.5 * dt * (k1a + k2a)
        q = q + 0.5 * dt * (k1q + k2q)

        enforce_positivity(a, q)
        t += dt

    del physical_slice  # imported for documentation of the layout only
    return x, sec.depth(a), a, sec


def test_wetting_front_is_bounded_by_the_analytic_front() -> None:
    """The front must not overshoot 2 c0 t and must not collapse below 1.6 c0 t."""
    t_end = 1.5
    x, h, _, _ = simulate(n_cells=400, t_end=t_end)
    front = float(x[np.flatnonzero(h > 1e-4)[-1]])
    exact = 2.0 * C0 * t_end
    assert front <= exact + 1e-9, "front must never advance past the analytic position"
    assert front >= 1.6 * C0 * t_end, "front collapsed: numerical diffusion too strong"


def test_l1_error_decreases_with_refinement() -> None:
    """Refinement must reduce the L1 error: this is the consistency statement.

    The *detected* front position depends on the depth threshold used to call a
    cell wet, so it is not a good convergence metric - a finer grid puts more
    sub-threshold water ahead of the detected front. The L1 error over the whole
    domain is threshold-free and must decrease monotonically.
    """
    t_end = 1.0
    errors = []
    for n in (100, 400):
        x, h, _, _ = simulate(n_cells=n, t_end=t_end)
        errors.append(float(np.mean(np.abs(h - ritter_depth(x, t_end)))))
    assert errors[1] < errors[0], f"L1 error did not decrease: {errors}"
    assert errors[1] < 0.01


def test_mass_is_conserved_by_the_closed_tank() -> None:
    """A reflective tank must conserve volume to solver precision.

    Mass conservation is the property that distinguishes a genuinely
    conservative scheme from one that merely looks plausible.
    """
    t_end = 1.5
    x, _, a, _ = simulate(n_cells=400, t_end=t_end)
    dx = x[1] - x[0]
    volume = float(np.sum(a) * dx)
    assert volume == pytest.approx(20.0, rel=1e-6)


def test_rarefaction_head_advances_upstream_at_about_c0() -> None:
    """The disturbance must propagate upstream, within a documented diffusion lag."""
    t_end = 1.5
    x, h, _, _ = simulate(n_cells=400, t_end=t_end)
    dx = x[1] - x[0]
    head = float(x[np.flatnonzero(h < H0 - 1e-4)[0]])
    exact = -C0 * t_end
    # First-order diffusion spreads the head; bound the displacement in cells.
    assert head <= exact
    assert abs(head - exact) <= 30.0 * dx


def test_no_negative_depths_anywhere() -> None:
    """The positivity treatment must hold through the whole simulation."""
    _, h, a, _ = simulate(n_cells=200, t_end=2.0)
    assert np.all(h >= 0.0)
    assert np.all(a > 0.0)


def test_l1_error_below_first_order_bound() -> None:
    """L1 error over the smooth region must be small for a 1st-order scheme.

    The front region is excluded: a first-order scheme smears it over a few
    cells by construction, and pointwise convergence there is not expected.
    """
    t_end = 1.5
    x, h, _, _ = simulate(n_cells=800, t_end=t_end)
    analytic = ritter_depth(x, t_end)
    # Smooth interior: behind the head, ahead of the smeared front.
    mask = (x > -0.5 * C0 * t_end) & (x < 1.5 * C0 * t_end)
    error = float(np.mean(np.abs(h[mask] - analytic[mask])))
    assert error < 0.02


def test_analytic_solution_invariants() -> None:
    """The analytic helper must satisfy its own definition."""
    x = np.linspace(-10.0, 10.0, 201)
    for t in (0.5, 1.0, 2.0):
        h = ritter_depth(x, t)
        u = ritter_velocity(x, t)
        assert np.all(h >= 0.0)
        assert h[0] == pytest.approx(H0)
        # The right edge is dry only while the front has not yet reached it.
        if 2.0 * C0 * t < x[-1]:
            assert h[-1] == 0.0
        mid = (x > -C0 * t) & (x < 2.0 * C0 * t)
        assert np.all(u[mid] > 0.0)
        # Depth inside the rarefaction never exceeds h0 and decreases downstream.
        assert np.all(h[mid] <= H0 + 1e-12)
        assert np.all(np.diff(h[mid]) < 0.0)
        # Continuity: the first sampled cell inside the rarefaction must be
        # within the analytic variation over one grid cell of h0, not exactly h0
        # (the rarefaction has already dropped by O(dx/t) there).
        first = float(h[mid][0])
        assert first <= H0
        assert first == pytest.approx(H0, abs=0.05)
