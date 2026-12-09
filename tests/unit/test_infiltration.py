"""Verification of infiltration models (thesis Eq. 2.6-2.16, 3.22-3.23).

Three properties must hold for every model before it may be used in a
simulation, and each is tested here:

1. **Rate/cumulative consistency**: ``i(t)`` equals ``dZ/dt`` to numerical
   precision. A model whose rate does not integrate to its cumulative form
   breaks mass conservation, and the failure is silent.
2. **Inverse consistency**: ``inverse_cumulative(cumulative(t)) == t``.
   Volume-balance and kinematic-wave advance depend on this to machine
   precision.
3. **Monotonicity**: ``Z(t)`` is strictly increasing with ``t`` and
   ``i(t)`` decreases for the transient models, which is the physical
   signature of a wetting soil.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sism.domain.enums import InfiltrationKind
from sism.domain.infiltration import (
    GreenAmptModel,
    InfiltrationModel,
    KostiakovLewisModel,
    KostiakovModel,
    SwartzendruberModel,
    build_infiltration,
    supported_models,
)

# Representative parameters. Kostiakov values match the thesis scenario
# templates; k = 2.5e-5 m/s^0.45 is ~1.0 mm/min^0.45 in field units.
MODELS: list[InfiltrationModel] = [
    KostiakovModel(k=2.5e-5, a=0.45),
    KostiakovLewisModel(k=2.5e-5, a=0.45, i_s=4.0e-7),
    KostiakovLewisModel(k=1.0e-5, a=0.30, i_s=1.0e-6),
    GreenAmptModel(ks=3.0e-7, psi=0.12, dtheta=0.22),
    SwartzendruberModel(ks=3.0e-7, ss=4.0e-4),
]
IDS = ["kostiakov", "kost_lewis", "kost_lewis_b", "green_ampt", "swartzendruber"]

TIME_GRID = np.array([1.0, 5.0, 30.0, 60.0, 300.0, 600.0, 1200.0, 3600.0, 7200.0])


# --------------------------------------------------------------------------
# 1. Rate is the derivative of cumulative infiltration
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model", MODELS, ids=IDS)
@pytest.mark.parametrize("t", [30.0, 300.0, 1200.0, 3600.0])
def test_rate_equals_cumulative_derivative(model: InfiltrationModel, t: float) -> None:
    """dZ/dt must equal i(t): the sink term and the mass ledger must agree."""
    h = max(1e-3, t * 1e-4)
    derivative = (float(model.cumulative(t + h)) - float(model.cumulative(t - h))) / (2 * h)
    assert float(model.rate(t)) == pytest.approx(derivative, rel=2e-5)


# --------------------------------------------------------------------------
# 2. Inverse consistency
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_inverse_cumulative_roundtrip(model: InfiltrationModel) -> None:
    """inverse_cumulative(cumulative(t)) == t across four decades of time."""
    z = model.cumulative(TIME_GRID)
    recovered = model.inverse_cumulative(z)
    assert np.allclose(recovered, TIME_GRID, rtol=1e-8)


@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_inverse_of_zero_is_zero(model: InfiltrationModel) -> None:
    """Zero cumulative infiltration corresponds to zero elapsed time."""
    assert float(model.inverse_cumulative(0.0)) == 0.0


# --------------------------------------------------------------------------
# 3. Monotonicity and physical shape
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_cumulative_is_monotone(model: InfiltrationModel) -> None:
    """Cumulative infiltration cannot decrease with time."""
    z = model.cumulative(np.linspace(0.0, 7200.0, 500))
    assert np.all(np.diff(z) > 0.0)


@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_rate_is_positive_and_decreasing(model: InfiltrationModel) -> None:
    """Rate must stay positive and decay as the soil wets."""
    t = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])
    i = model.rate(t)
    assert np.all(i > 0.0)
    assert np.all(np.diff(i) < 0.0)


@pytest.mark.parametrize("model", MODELS, ids=IDS)
def test_rate_at_zero_time_is_finite(model: InfiltrationModel) -> None:
    """A freshly wetted cell must not produce an infinite source term."""
    value = float(model.rate(0.0))
    assert np.isfinite(value)
    assert value >= 0.0


# --------------------------------------------------------------------------
# Model-specific analytic checks
# --------------------------------------------------------------------------
def test_kostiakov_reduces_to_closed_forms() -> None:
    """Kostiakov: Z = K t^a exactly, and i = K a t^(a-1)."""
    m = KostiakovModel(k=3.0e-5, a=0.4)
    t, k, a = 600.0, 3.0e-5, 0.4
    assert float(m.cumulative(t)) == pytest.approx(k * t**a, rel=1e-15)
    assert float(m.rate(t)) == pytest.approx(k * a * t ** (a - 1.0), rel=1e-15)


def test_kostiakov_lewis_with_zero_steady_rate_equals_kostiakov() -> None:
    """i_s = 0 must reduce Kostiakov-Lewis exactly to Kostiakov."""
    plain = KostiakovModel(k=2.5e-5, a=0.45)
    lewis = KostiakovLewisModel(k=2.5e-5, a=0.45, i_s=0.0)
    t = np.linspace(1.0, 3600.0, 50)
    assert np.allclose(plain.cumulative(t), lewis.cumulative(t), rtol=1e-14)
    assert np.allclose(plain.rate(t), lewis.rate(t), rtol=1e-14)


def test_kostiakov_lewis_tends_to_steady_rate() -> None:
    """At long time the rate approaches the basic infiltration rate i_s."""
    m = KostiakovLewisModel(k=2.5e-5, a=0.45, i_s=4.0e-7)
    assert float(m.rate(1e7)) == pytest.approx(4.0e-7, rel=0.01)


def test_green_ampt_satisfies_its_implicit_equation() -> None:
    """Green-Ampt: F = Ks t + psi dtheta ln(1 + F/(psi dtheta)) must hold."""
    m = GreenAmptModel(ks=3.0e-7, psi=0.12, dtheta=0.22)
    cap = m.parameters["psi"] * m.parameters["dtheta"]
    for t in (60.0, 600.0, 3600.0):
        f = float(m.cumulative(t))
        rhs = m.parameters["ks"] * t + cap * np.log1p(f / cap)
        assert f == pytest.approx(rhs, rel=1e-10)


def test_green_ampt_initial_rate_exceeds_steady_rate() -> None:
    """The capillary term must make early infiltration faster than Ks."""
    m = GreenAmptModel(ks=3.0e-7, psi=0.12, dtheta=0.22)
    assert float(m.rate(1.0)) > m.parameters["ks"]
    assert float(m.rate(1e8)) == pytest.approx(m.parameters["ks"], rel=1e-3)


def test_swartzendruber_closed_form_quadratic() -> None:
    """Swartzendruber: Z = Ks t + Ss sqrt(t), evaluated exactly."""
    m = SwartzendruberModel(ks=3.0e-7, ss=4.0e-4)
    t = 900.0
    expected = 3.0e-7 * 900.0 + 4.0e-4 * np.sqrt(900.0)
    assert float(m.cumulative(t)) == pytest.approx(expected, rel=1e-14)


def test_swartzendruber_as_scales_sorptivity() -> None:
    """The As coefficient rescales only the transient term."""
    base = SwartzendruberModel(ks=3.0e-7, ss=4.0e-4, as_=1.0)
    doubled = SwartzendruberModel(ks=3.0e-7, ss=4.0e-4, as_=2.0)
    t = 100.0
    steady = 3.0e-7 * 100.0
    assert float(doubled.cumulative(t)) == pytest.approx(
        steady + 2.0 * (float(base.cumulative(t)) - steady), rel=1e-13
    )


# --------------------------------------------------------------------------
# Property-based: monotone inverse across two decades of cumulative depth
# --------------------------------------------------------------------------
@pytest.mark.parametrize("model", MODELS, ids=IDS)
@given(
    z1=st.floats(min_value=1e-6, max_value=5e-2),
    z2=st.floats(min_value=1e-6, max_value=5e-2),
)
@settings(max_examples=40, deadline=None)
def test_inverse_is_monotone(model: InfiltrationModel, z1: float, z2: float) -> None:
    """More cumulative infiltration must require more time."""
    lo, hi = min(z1, z2), max(z1, z2)
    assert float(model.inverse_cumulative(hi)) >= float(model.inverse_cumulative(lo))


# --------------------------------------------------------------------------
# Validation and registry
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "factory",
    [
        lambda: KostiakovModel(k=0.0, a=0.4),
        lambda: KostiakovModel(k=1e-5, a=0.0),
        lambda: KostiakovModel(k=1e-5, a=1.0),
        lambda: KostiakovModel(k=1e-5, a=1.5),
        lambda: KostiakovLewisModel(k=1e-5, a=0.4, i_s=-1e-7),
        lambda: GreenAmptModel(ks=0.0, psi=0.1, dtheta=0.2),
        lambda: GreenAmptModel(ks=1e-7, psi=0.0, dtheta=0.2),
        lambda: GreenAmptModel(ks=1e-7, psi=0.1, dtheta=0.0),
        lambda: GreenAmptModel(ks=1e-7, psi=0.1, dtheta=1.5),
        lambda: SwartzendruberModel(ks=0.0, ss=1e-4),
        lambda: SwartzendruberModel(ks=1e-7, ss=0.0),
    ],
)
def test_invalid_parameters_rejected(factory) -> None:
    """Non-physical infiltration parameters must fail at construction."""
    with pytest.raises(ValueError):
        factory()


def test_registry_builds_every_supported_model() -> None:
    """Every advertised infiltration kind must be constructible."""
    assert set(supported_models()) == set(InfiltrationKind)
    assert isinstance(
        build_infiltration(InfiltrationKind.KOSTIAKOV, {"k": 1e-5, "a": 0.4}), KostiakovModel
    )
    assert isinstance(
        build_infiltration(InfiltrationKind.KOSTIAKOV_LEWIS, {"k": 1e-5, "a": 0.4, "i_s": 1e-7}),
        KostiakovLewisModel,
    )
    assert isinstance(
        build_infiltration(InfiltrationKind.GREEN_AMPT, {"ks": 1e-7, "psi": 0.1, "dtheta": 0.2}),
        GreenAmptModel,
    )
    assert isinstance(
        build_infiltration(InfiltrationKind.SWARTZENDRUBER, {"ks": 1e-7, "ss": 1e-4}),
        SwartzendruberModel,
    )


def test_rate_from_cumulative_agrees_with_rate_of_time() -> None:
    """The cumulative-domain rate must match the time-domain rate."""
    m = KostiakovLewisModel(k=2.5e-5, a=0.45, i_s=4.0e-7)
    t = np.array([10.0, 100.0, 1000.0])
    assert np.allclose(m.rate_from_cumulative(m.cumulative(t)), m.rate(t), rtol=1e-7)


def test_vectorised_shapes_preserved() -> None:
    """Scalar input yields a 0-d array; array input yields the same shape."""
    m = GreenAmptModel(ks=3.0e-7, psi=0.12, dtheta=0.22)
    assert np.asarray(m.cumulative(60.0)).shape == ()
    assert m.cumulative(np.zeros((3, 2))).shape == (3, 2)
