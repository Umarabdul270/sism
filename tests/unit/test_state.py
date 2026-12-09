"""Tests for the state vector and its invariants."""

from __future__ import annotations

import numpy as np
import pytest

from sism.domain.state import StateVector


def test_dry_bed_satisfies_contract() -> None:
    """Eq. 3.88: the initial condition is a dry bed at the area floor."""
    state = StateVector.dry_bed(10)
    assert state.n_cells == 10
    assert np.allclose(state.area, 1e-6)
    assert np.all(state.discharge == 0.0)
    assert np.all(state.opportunity_time == 0.0)
    assert not state.is_wet().any()


def test_negative_area_is_rejected() -> None:
    """A negative area means the scheme failed; it must not be repaired silently."""
    with pytest.raises(ValueError, match="Non-physical state"):
        StateVector(
            area=np.array([0.1, -0.2, 0.3]),
            discharge=np.zeros(3),
            opportunity_time=np.zeros(3),
        )


def test_mismatched_lengths_rejected() -> None:
    """Co-located arrays must agree in length."""
    with pytest.raises(ValueError, match="common length"):
        StateVector(
            area=np.ones(4),
            discharge=np.ones(3),
            opportunity_time=np.ones(4),
        )


def test_velocity_zero_on_dry_cells() -> None:
    """Velocity is defined as zero where the cell is dry (no division blow-up)."""
    state = StateVector(
        area=np.array([1e-6, 0.02]),
        discharge=np.array([0.0, 0.01]),
        opportunity_time=np.zeros(2),
    )
    v = state.velocity()
    assert v[0] == 0.0
    assert v[1] == pytest.approx(0.5)


def test_wet_mask_uses_area_floor() -> None:
    """The wet mask is strictly greater than the floor, matching Sec. 3.9."""
    state = StateVector(
        area=np.array([1e-6, 1.1e-6, 1e-3]),
        discharge=np.zeros(3),
        opportunity_time=np.zeros(3),
    )
    assert state.is_wet().tolist() == [False, True, True]
