r"""Steady-state friction/slope balance (normal-depth) verification.

For uniform flow on a slope, gravity and friction must balance exactly:

.. math::

    S_0 = S_f = \frac{n^2 Q^2}{A^2 R^{4/3}}

which is Manning's equation rearranged. A solver that conserves mass but
mis-scales friction will drift away from the normal depth; this test isolates
that balance from the advective terms.

The test does three things:

1. Confirms the friction slope computed by :func:`friction_slope` reproduces
   Manning's normal-depth relation for a rectangular channel, using the
   analytic normal depth obtained by root-finding on Manning's equation
   independently of the solver.
2. Confirms the momentum source vanishes at normal depth (``S_2 = 0``).
3. Confirms a uniform flow field is preserved by the flux divergence alone
   (a uniform state has no net flux gradient, so uniform flow is a steady
   solution of the advective operator).
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.optimize

from sism.domain.geometry import RectangularSection, TriangularSection
from sism.domain.hydraulics.flux import rusanov_flux
from sism.domain.hydraulics.sources import friction_slope, momentum_source

pytestmark = pytest.mark.verification

G = 9.81


def normal_depth_rectangular(
    discharge: float, width: float, slope: float, manning_n: float
) -> float:
    """Return the normal depth by root-finding on Manning's equation.

    Parameters
    ----------
    discharge
        Total discharge [m^3/s].
    width
        Channel width [m].
    slope
        Bed slope [m/m].
    manning_n
        Manning roughness [s/m^(1/3)].

    Returns
    -------
    float
        Normal depth [m].
    """

    def residual(y: float) -> float:
        a = width * y
        p = width + 2.0 * y
        r = a / p
        q_pred = (1.0 / manning_n) * a * r ** (2.0 / 3.0) * np.sqrt(slope)
        return q_pred - discharge

    return float(scipy.optimize.brentq(residual, 1e-6, 5.0))


def test_friction_slope_reproduces_manning_normal_depth() -> None:
    """At the analytic normal depth, the Manning relation S_f = S_0 must hold."""
    width, slope, n = 2.0, 0.001, 0.03
    discharge = 0.8
    y_n = normal_depth_rectangular(discharge, width, slope, n)

    sec = RectangularSection(width=width)
    a = sec.area(np.array([y_n]))
    r = sec.hydraulic_radius(np.array([y_n]))
    sf = friction_slope(np.array([discharge]), a, r, n)

    assert float(sf[0]) == pytest.approx(slope, rel=1e-6)


def test_momentum_source_vanishes_at_normal_depth() -> None:
    """Uniform flow is a steady state: S_0 = S_f gives S_2 = 0."""
    width, slope, n = 1.5, 0.002, 0.04
    discharge = 0.5
    y_n = normal_depth_rectangular(discharge, width, slope, n)

    sec = RectangularSection(width=width)
    y = np.array([y_n])
    a = sec.area(y)
    r = sec.hydraulic_radius(y)
    sf = friction_slope(np.array([discharge]), a, r, n)

    s2 = momentum_source(a, sf, slope)
    assert float(abs(s2[0])) < 1e-12 * float(a[0])


def test_uniform_flow_has_zero_advective_divergence() -> None:
    """A uniform state has identical interface fluxes, so the divergence is zero."""
    n_cells = 30
    width, slope, n = 2.0, 0.001, 0.03
    discharge = 0.8
    y_n = normal_depth_rectangular(discharge, width, slope, n)

    sec = RectangularSection(width=width)
    a = np.full(n_cells, float(sec.area(np.array([y_n]))[0]))
    q = np.full(n_cells, discharge)
    y = sec.depth(a)
    f1, f2 = rusanov_flux(a, q, sec.first_moment(y), sec.top_width(y))

    # Faces 0 and n are the boundary faces and are zero-filled here (boundary
    # conditions are the caller's job). Interior faces must all carry the
    # physical flux, so the divergence vanishes on cells 1 .. n-2.
    # Face k lies between cells k-1 and k, so interior faces are 1 .. n-1.
    assert np.allclose(f1[1:n_cells], discharge, rtol=1e-14)
    # Interior faces only: faces 1 .. n-1 all carry the same physical flux.
    assert np.allclose(f1[2:n_cells] - f1[1 : n_cells - 1], 0.0, atol=1e-14)
    assert np.allclose(f2[2:n_cells] - f2[1 : n_cells - 1], 0.0, atol=1e-10)


def test_normal_depth_increases_with_roughness_and_discharge() -> None:
    """Physical sanity: deeper flow needs more roughness or more discharge."""
    width, slope = 2.0, 0.001
    y_low = normal_depth_rectangular(0.5, width, slope, 0.02)
    y_high_q = normal_depth_rectangular(1.0, width, slope, 0.02)
    y_high_n = normal_depth_rectangular(0.5, width, slope, 0.05)
    assert y_high_q > y_low
    assert y_high_n > y_low


def test_friction_slope_scales_with_square_of_discharge() -> None:
    """S_f is quadratic in Q at fixed geometry, as Manning's equation requires."""
    sec = RectangularSection(width=2.0)
    y = np.array([0.2])
    a, r = sec.area(y), sec.hydraulic_radius(y)
    sf1 = float(friction_slope(np.array([0.1]), a, r, 0.03)[0])
    sf2 = float(friction_slope(np.array([0.2]), a, r, 0.03)[0])
    assert sf2 / sf1 == pytest.approx(4.0, rel=1e-12)


def test_triangular_furrow_normal_depth_consistency() -> None:
    """The same balance must hold for a non-rectangular section."""
    z, slope, n = 0.5, 0.002, 0.04
    discharge = 0.02
    sec = TriangularSection(z=z)

    def residual(y: float) -> float:
        a = float(sec.area(np.array([y]))[0])
        r = float(sec.hydraulic_radius(np.array([y]))[0])
        return (1.0 / n) * a * r ** (2.0 / 3.0) * np.sqrt(slope) - discharge

    y_n = float(scipy.optimize.brentq(residual, 1e-6, 2.0))
    a = sec.area(np.array([y_n]))
    r = sec.hydraulic_radius(np.array([y_n]))
    sf = friction_slope(np.array([discharge]), a, r, n)
    assert float(sf[0]) == pytest.approx(slope, rel=1e-6)
