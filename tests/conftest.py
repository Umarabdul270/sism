"""Shared pytest fixtures and helpers."""

from __future__ import annotations

from typing import Any

import pytest

from sism.domain.enums import (
    DownstreamKind,
    FlowRegime,
    InfiltrationKind,
    SectionKind,
    UpstreamKind,
)


@pytest.fixture
def furrow_config_payload() -> dict[str, Any]:
    """A valid blocked-end furrow scenario, as raw config data."""
    return {
        "name": "furrow_blocked_baseline",
        "regime": FlowRegime.FULL_HD,
        "geometry": {
            "length": 200.0,
            "width": 0.75,
            "slope": 0.002,
            "section": SectionKind.TRIANGULAR,
            "params": {"z": 0.5},
            "manning_n": 0.04,
        },
        "infiltration": {
            "kind": InfiltrationKind.KOSTIAKOV_LEWIS,
            "params": {"k": 2.5e-5, "a": 0.45, "i_s": 4.0e-7},
        },
        "inflow": {"kind": UpstreamKind.CONSTANT_Q, "q_in": 0.0015},
        "boundary": {
            "upstream": UpstreamKind.CONSTANT_Q,
            "downstream": DownstreamKind.BLOCKED,
            "cutoff_time": 1200.0,
        },
        "numerics": {
            "t_end": 3600.0,
            "output_interval": 60.0,
        },
    }


@pytest.fixture
def basin_config_payload() -> dict[str, Any]:
    """A valid level-basin scenario, as raw config data."""
    return {
        "name": "basin_level_baseline",
        "regime": FlowRegime.ZERO_INERTIA,
        "geometry": {
            "length": 50.0,
            "width": 40.0,
            "slope": 0.0,
            "section": SectionKind.RECTANGULAR,
            "params": {},
            "manning_n": 0.06,
        },
        "infiltration": {
            "kind": InfiltrationKind.GREEN_AMPT,
            "params": {"ks": 3.0e-7, "psi": 0.12, "dtheta": 0.22},
        },
        "inflow": {"kind": UpstreamKind.CONSTANT_Q, "q_in": 0.05},
        "boundary": {
            "upstream": UpstreamKind.CONSTANT_Q,
            "downstream": DownstreamKind.BASIN,
            "cutoff_time": 2400.0,
        },
        "numerics": {"t_end": 5400.0, "output_interval": 120.0},
    }
