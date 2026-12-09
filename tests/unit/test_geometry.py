"""Verification of cross-section geometry (thesis Eq. 3.1-3.21, Sec. 3.5.4).

The thesis specifies four geometry verification criteria (Sec. 3.5.4):

1. Dimensional consistency - covered by the explicit units in properties.
2. Limiting behaviour as y -> 0.
3. Monotonicity of A(y) and P(y).
4. Inverse consistency: depth(area(y)) == y.

Criterion 5, added here, is the one that matters most for the momentum
equation: the first moment of area I1 must agree with numerical quadrature of
A(y). A wrong I1 produces a plausible-looking simulation with the wrong
pressure gradient, so it is checked independently for every section.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.integrate
from hypothesis import given, settings
from hypothesis import strategies as st

from sism.domain.enums import SectionKind
from sism.domain.geometry import (
    CrossSection,
    ParabolicSection,
    PowerLawSection,
    RectangularSection,
    TriangularSection,
    build_section,
    supported_sections,
)

SECTIONS: list[CrossSection] = [
    TriangularSection(z=0.5),
    TriangularSection(z=1.5),
    PowerLawSection(rho1=1.2, rho2=1.5),
    PowerLawSection(rho1=0.8, rho2=3.0),
    ParabolicSection(rho1=2.0),
    RectangularSection(width=6.0),
]
IDS = ["tri_z0.5", "tri_z1.5", "power_r1.2_r1.5", "power_r0.8_r3", "parabolic", "rect_B6"]


# --------------------------------------------------------------------------
# Criterion 5: first moment against numerical quadrature
# --------------------------------------------------------------------------
@pytest.mark.parametrize("section", SECTIONS, ids=IDS)
@pytest.mark.parametrize("y", [0.01, 0.05, 0.1, 0.25, 0.5])
def test_first_moment_matches_quadrature(section: CrossSection, y: float) -> None:
    """I1(y) = integral_0^y A(eta) deta, checked by Simpson quadrature.

    Simpson is used rather than the trapezoid rule because the closed-form
    implementations are exact and the reference must not be the limiting
    error term.
    """
    eta = np.linspace(0.0, y, 20_001)
    reference = float(scipy.integrate.simpson(section.area(eta), x=eta))
    assert float(section.first_moment(y)) == pytest.approx(reference, rel=1e-11)


# --------------------------------------------------------------------------
# Criterion 4: inverse consistency
# --------------------------------------------------------------------------
@pytest.mark.parametrize("section", SECTIONS, ids=IDS)
def test_depth_inverts_area(section: CrossSection) -> None:
    """depth(area(y)) must return y to machine precision."""
    y = np.array([1e-3, 0.01, 0.05, 0.1, 0.5, 1.0])
    assert np.allclose(section.depth(section.area(y)), y, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("section", SECTIONS, ids=IDS)
def test_depth_of_zero_area_is_zero(section: CrossSection) -> None:
    """A dry cell inverts to zero depth, not to a small negative number."""
    assert float(section.depth(0.0)) == 0.0


# --------------------------------------------------------------------------
# Criterion 2: limiting behaviour
# --------------------------------------------------------------------------
@pytest.mark.parametrize("section", SECTIONS, ids=IDS)
def test_limits_at_zero_depth(section: CrossSection) -> None:
    """As y -> 0: A -> 0 and P -> 0 (zero-wetted-boundary convention)."""
    assert float(section.area(0.0)) == 0.0
    assert float(section.wetted_perimeter(0.0)) == 0.0
    assert float(section.first_moment(0.0)) == 0.0


def test_rectangular_perimeter_tends_to_width_for_wide_sheets() -> None:
    """Limiting case: for B >> y, P -> B (classical unit-width approximation)."""
    sec = RectangularSection(width=100.0)
    assert float(sec.wetted_perimeter(0.001)) == pytest.approx(100.0, rel=1e-4)


# --------------------------------------------------------------------------
# Criterion 3: monotonicity (property-based over a wide depth range)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("section", SECTIONS, ids=IDS)
@given(
    y1=st.floats(min_value=1e-4, max_value=2.0),
    y2=st.floats(min_value=1e-4, max_value=2.0),
)
@settings(max_examples=50, deadline=None)
def test_area_and_perimeter_are_monotone(section: CrossSection, y1: float, y2: float) -> None:
    """A(y) and P(y) increase with depth (thesis Sec. 3.5.4 criterion 3)."""
    lo, hi = min(y1, y2), max(y1, y2)
    assert float(section.area(hi)) >= float(section.area(lo))
    assert float(section.wetted_perimeter(hi)) >= float(section.wetted_perimeter(lo))


# --------------------------------------------------------------------------
# Derivation checks: hydraulic radius, depth, Froude
# --------------------------------------------------------------------------
def test_rectangular_derived_quantities() -> None:
    """R = A/P and D = A/T follow directly from the primitives."""
    sec = RectangularSection(width=2.0)
    y = 0.4
    assert float(sec.hydraulic_radius(y)) == pytest.approx(0.8 / 2.8)
    assert float(sec.hydraulic_depth(y)) == pytest.approx(0.4)


def test_froude_critical_depth_rectangular() -> None:
    """At Fr = 1 for a rectangular section, y = (q^2/g)^(1/3)."""
    sec = RectangularSection(width=1.0)
    q_unit = 0.5  # m^2/s per unit width
    y_trial = (q_unit**2 / 9.81) ** (1.0 / 3.0)
    discharge = q_unit * 1.0  # B = 1 m, so Q = q
    assert float(sec.froude_from_discharge(discharge, y_trial)) == pytest.approx(1.0, rel=1e-12)


# --------------------------------------------------------------------------
# Cross-model consistency: the power-law family must reproduce the triangle
# --------------------------------------------------------------------------
def test_power_law_with_exponent_two_equals_triangular() -> None:
    """rho2 = 2 gives a linear top width, i.e. a triangular section with z=rho1/2.

    This is the strongest available analytic check on the Gauss-Legendre
    wetted-perimeter quadrature: for rho2 = 2 the arc is straight, so the
    quadrature must reproduce the closed form exactly.
    """
    tri = TriangularSection(z=0.5)
    power = PowerLawSection(rho1=1.0, rho2=2.0)
    for y in (0.01, 0.05, 0.2, 0.6):
        assert float(power.area(y)) == pytest.approx(float(tri.area(y)), rel=1e-14)
        assert float(power.top_width(y)) == pytest.approx(float(tri.top_width(y)), rel=1e-14)
        assert float(power.wetted_perimeter(y)) == pytest.approx(
            float(tri.wetted_perimeter(y)), rel=1e-12
        )
        assert float(power.first_moment(y)) == pytest.approx(float(tri.first_moment(y)), rel=1e-14)


def test_parabolic_section_uses_fractional_exponent() -> None:
    """A parabola has T proportional to sqrt(y), i.e. rho2 = 3/2, not 2."""
    sec = ParabolicSection(rho1=2.0)
    assert sec.rho2 == pytest.approx(1.5)
    # T = rho1 * y^(1/2) => quadrupling depth doubles the top width.
    assert float(sec.top_width(0.4)) == pytest.approx(2.0 * float(sec.top_width(0.1)))


def test_parabolic_from_parabola_coefficient() -> None:
    """rho1 = 2/sqrt(k) for a parabola x^2 = k y."""
    sec = ParabolicSection.from_parabola_coefficient(k=1.0)
    assert sec.rho1 == pytest.approx(2.0)


# --------------------------------------------------------------------------
# Validation and registry
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "factory",
    [
        lambda: TriangularSection(z=0.0),
        lambda: TriangularSection(z=-1.0),
        lambda: PowerLawSection(rho1=1.0, rho2=1.0),
        lambda: PowerLawSection(rho1=1.0, rho2=0.5),
        lambda: RectangularSection(width=0.0),
    ],
)
def test_invalid_parameters_rejected(factory) -> None:
    """Non-physical geometry must fail at construction, not during a run."""
    with pytest.raises(ValueError):
        factory()


def test_registry_builds_every_supported_section() -> None:
    """Every advertised section kind must be constructible."""
    assert set(supported_sections()) == set(SectionKind)
    assert isinstance(build_section(SectionKind.TRIANGULAR, {"z": 0.5}), TriangularSection)
    assert isinstance(
        build_section(SectionKind.POWER_LAW, {"rho1": 1.0, "rho2": 2.0}), PowerLawSection
    )
    assert isinstance(build_section(SectionKind.PARABOLIC, {"rho1": 2.0}), ParabolicSection)
    assert isinstance(build_section(SectionKind.RECTANGULAR, {}, width=6.0), RectangularSection)


def test_registry_requires_width_for_rectangular() -> None:
    """A rectangular section without a width is an incomplete specification."""
    with pytest.raises(ValueError, match="width"):
        build_section(SectionKind.RECTANGULAR, {})


def test_arrays_and_scalars_agree() -> None:
    """Vectorised evaluation must match scalar evaluation elementwise."""
    tri = TriangularSection(z=0.7)
    y = np.array([0.0, 0.01, 0.3])
    assert np.allclose(tri.area(y), [float(tri.area(v)) for v in y])
