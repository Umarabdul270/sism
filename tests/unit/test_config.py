"""Tests for the configuration contracts.

The purpose of these tests is to prove that invalid physics is rejected at the
boundary, before any computation, rather than producing plausible nonsense.
"""

from __future__ import annotations

from typing import Any

import pydantic
import pytest

from sism.domain.enums import DownstreamKind, FlowRegime, SectionKind, UpstreamKind
from sism.infrastructure.config import SimulationConfig


def test_valid_furrow_config_resolves(furrow_config_payload: dict[str, Any]) -> None:
    """A well-formed furrow scenario validates and reports cell count."""
    cfg = SimulationConfig.model_validate(furrow_config_payload)
    assert cfg.n_cells == 400  # 200 m / 0.5 m
    assert cfg.regime is FlowRegime.FULL_HD


def test_valid_basin_config_resolves(basin_config_payload: dict[str, Any]) -> None:
    """A level basin validates with zero slope and a rectangular section."""
    cfg = SimulationConfig.model_validate(basin_config_payload)
    assert cfg.geometry.slope == 0.0
    assert cfg.n_cells == 100  # 50 m / 0.5 m


def test_config_is_frozen(furrow_config_payload: dict[str, Any]) -> None:
    """Configuration must be immutable so it can be shared across processes."""
    cfg = SimulationConfig.model_validate(furrow_config_payload)
    with pytest.raises(pydantic.ValidationError):
        cfg.name = "mutated"  # type: ignore[misc]


def test_unknown_field_is_rejected(furrow_config_payload: dict[str, Any]) -> None:
    """Typos in field names must fail rather than being silently ignored."""
    furrow_config_payload["geometry"]["manning"] = 0.04
    with pytest.raises(pydantic.ValidationError, match="extra_forbidden"):
        SimulationConfig.model_validate(furrow_config_payload)


@pytest.mark.parametrize("bad_n", [0.0, -0.03])
def test_non_positive_roughness_rejected(
    furrow_config_payload: dict[str, Any], bad_n: float
) -> None:
    """Manning n must be strictly positive."""
    furrow_config_payload["geometry"]["manning_n"] = bad_n
    with pytest.raises(pydantic.ValidationError):
        SimulationConfig.model_validate(furrow_config_payload)


@pytest.mark.parametrize("bad_cfl", [0.0, 1.5])
def test_cfl_outside_unit_interval_rejected(
    furrow_config_payload: dict[str, Any], bad_cfl: float
) -> None:
    """The Courant number must lie in (0, 1] for explicit stability."""
    furrow_config_payload["numerics"]["cfl"] = bad_cfl
    with pytest.raises(pydantic.ValidationError):
        SimulationConfig.model_validate(furrow_config_payload)


def test_missing_section_parameter_rejected(furrow_config_payload: dict[str, Any]) -> None:
    """A triangular section without side slope z is not a section."""
    furrow_config_payload["geometry"]["params"] = {}
    with pytest.raises(pydantic.ValidationError, match="requires parameters"):
        SimulationConfig.model_validate(furrow_config_payload)


def test_missing_infiltration_parameter_rejected(
    furrow_config_payload: dict[str, Any],
) -> None:
    """Kostiakov-Lewis without a steady rate i_s must be rejected."""
    furrow_config_payload["infiltration"]["params"] = {"k": 2.5e-5, "a": 0.45}
    with pytest.raises(pydantic.ValidationError, match="requires"):
        SimulationConfig.model_validate(furrow_config_payload)


def test_basin_must_be_level(basin_config_payload: dict[str, Any]) -> None:
    """A basin with a slope is a contradiction; it must not simulate."""
    basin_config_payload["geometry"]["slope"] = 0.001
    with pytest.raises(pydantic.ValidationError, match="basin must be level"):
        SimulationConfig.model_validate(basin_config_payload)


def test_basin_must_be_rectangular(basin_config_payload: dict[str, Any]) -> None:
    """Basin surfaces are represented as wide rectangular sections."""
    basin_config_payload["geometry"]["section"] = SectionKind.TRIANGULAR
    basin_config_payload["geometry"]["params"] = {"z": 0.5}
    with pytest.raises(pydantic.ValidationError, match="RECTANGULAR"):
        SimulationConfig.model_validate(basin_config_payload)


def test_volume_balance_cannot_do_a_basin(furrow_config_payload: dict[str, Any]) -> None:
    """A ponded level surface needs a momentum equation; volume balance has none."""
    furrow_config_payload["regime"] = FlowRegime.VOLUME_BALANCE
    furrow_config_payload["boundary"]["downstream"] = DownstreamKind.BASIN
    furrow_config_payload["geometry"]["slope"] = 0.0
    furrow_config_payload["geometry"]["section"] = SectionKind.RECTANGULAR
    furrow_config_payload["geometry"]["params"] = {}
    with pytest.raises(pydantic.ValidationError, match="Volume-balance"):
        SimulationConfig.model_validate(furrow_config_payload)


def test_volume_balance_may_run_a_free_draining_furrow(
    furrow_config_payload: dict[str, Any],
) -> None:
    """Free outflow is admissible: runoff simply closes the balance (Eq. d6)."""
    furrow_config_payload["regime"] = FlowRegime.VOLUME_BALANCE
    furrow_config_payload["boundary"]["downstream"] = DownstreamKind.FREE_OUTFLOW
    cfg = SimulationConfig.model_validate(furrow_config_payload)
    assert cfg.boundary.downstream is DownstreamKind.FREE_OUTFLOW


def test_inflow_and_boundary_upstream_must_agree(furrow_config_payload: dict[str, Any]) -> None:
    """Two places describing the upstream condition must not disagree."""
    furrow_config_payload["boundary"]["upstream"] = UpstreamKind.CUTBACK
    with pytest.raises(pydantic.ValidationError, match="disagree"):
        SimulationConfig.model_validate(furrow_config_payload)


def test_cutback_requires_its_parameters(furrow_config_payload: dict[str, Any]) -> None:
    """CUTBACK without a time and factor is an incomplete specification."""
    furrow_config_payload["inflow"] = {"kind": UpstreamKind.CUTBACK, "q_in": 0.0015}
    furrow_config_payload["boundary"]["upstream"] = UpstreamKind.CUTBACK
    with pytest.raises(pydantic.ValidationError, match="CUTBACK"):
        SimulationConfig.model_validate(furrow_config_payload)


def test_cutoff_must_precede_end(furrow_config_payload: dict[str, Any]) -> None:
    """Recession must be captured: cutoff has to precede t_end."""
    furrow_config_payload["boundary"]["cutoff_time"] = 4000.0
    with pytest.raises(pydantic.ValidationError, match="earlier than t_end"):
        SimulationConfig.model_validate(furrow_config_payload)


def test_output_interval_must_fit_in_event(furrow_config_payload: dict[str, Any]) -> None:
    """An output interval longer than the event yields no snapshots."""
    furrow_config_payload["numerics"]["output_interval"] = 7200.0
    with pytest.raises(pydantic.ValidationError, match="output_interval"):
        SimulationConfig.model_validate(furrow_config_payload)


@pytest.mark.parametrize(
    ("scheme", "cfl"),
    [("ssp_rk2", 0.5), ("ssp_rk2", 0.8), ("euler", 1.0), ("euler", 0.95)],
)
def test_cfl_beyond_scheme_stability_limit_rejected(
    furrow_config_payload: dict[str, Any], scheme: str, cfl: float
) -> None:
    """The Courant number is capped per scheme, because the limit is per scheme.

    Exceeding it does not raise at runtime - the dry-cell floor quietly
    manufactures water instead, which is far worse than a refusal.
    """
    furrow_config_payload["numerics"]["scheme"] = scheme
    furrow_config_payload["numerics"]["cfl"] = cfl
    with pytest.raises(pydantic.ValidationError, match="exceeds the stable limit"):
        SimulationConfig.model_validate(furrow_config_payload)


@pytest.mark.parametrize(("scheme", "cfl"), [("ssp_rk2", 0.4), ("euler", 0.9)])
def test_cfl_at_scheme_stability_limit_accepted(
    furrow_config_payload: dict[str, Any], scheme: str, cfl: float
) -> None:
    """The documented limits themselves must be admissible."""
    furrow_config_payload["numerics"]["scheme"] = scheme
    furrow_config_payload["numerics"]["cfl"] = cfl
    assert SimulationConfig.model_validate(furrow_config_payload).numerics.cfl == cfl
