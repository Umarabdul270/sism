"""Tests for spatial infiltration and configuration-to-domain translation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sism.application.setup import (
    build_boundaries,
    build_inflow_function,
    build_setup,
    build_solver,
    load_spatial_infiltration,
)
from sism.domain.boundary.base import (
    BasinBoundary,
    DownstreamBlocked,
    DownstreamZeroGradient,
    UpstreamSource,
)
from sism.domain.enums import DownstreamKind, FlowRegime, UpstreamKind
from sism.domain.infiltration.base import SpatiallyVaryingInfiltration
from sism.domain.infiltration.kostiakov import KostiakovModel
from sism.domain.solvers.full_hd import FullHydrodynamicSolver
from sism.domain.solvers.kinematic import KinematicWaveSolver
from sism.domain.solvers.volume_balance import VolumeBalanceSolver
from sism.domain.solvers.zero_inertia import ZeroInertiaSolver
from sism.infrastructure.config import SimulationConfig


def _model() -> KostiakovModel:
    return KostiakovModel(k=1e-4, a=0.5)


def test_spatial_infiltration_scales_all_time_domains() -> None:
    """Cell factors preserve the wrapped model's rate and inverse contracts."""
    model = _model()
    spatial = SpatiallyVaryingInfiltration(model, [1.0, 2.0], positions=[1.0, 3.0])
    factors = np.array([1.0, 2.0])
    assert spatial.parameters == model.parameters
    assert np.allclose(spatial.rate(100.0), model.rate(100.0) * factors)
    assert np.allclose(spatial.cumulative(100.0), model.cumulative(100.0) * factors)
    times = np.array([[10.0, 20.0], [30.0, 40.0]])
    assert spatial.cumulative(times).shape == times.shape
    assert np.allclose(spatial.cumulative(times), model.cumulative(times) * factors)
    depths = spatial.cumulative(np.array([10.0, 20.0]))
    assert np.allclose(spatial.inverse_cumulative(depths), [10.0, 20.0])
    assert np.allclose(spatial.rate_from_cumulative(depths), spatial.rate(np.array([10.0, 20.0])))


def test_spatial_infiltration_interpolates_along_field() -> None:
    """Spatial response is interpolated between cell centres and held at ends."""
    model = _model()
    spatial = SpatiallyVaryingInfiltration(model, [1.0, 3.0], positions=[1.0, 3.0])
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    t = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    expected_factors = np.array([1.0, 1.0, 2.0, 3.0, 3.0])
    assert np.allclose(spatial.cumulative_along(x, t), model.cumulative(t) * expected_factors)
    default_positions = SpatiallyVaryingInfiltration(model, [1.0, 2.0])
    assert default_positions.positions.tolist() == [0.0, 1.0]


@pytest.mark.parametrize(
    "factors,positions,match",
    [
        ([], None, "non-empty"),
        ([[1.0, 2.0]], None, "one-dimensional"),
        ([1.0, 0.0], None, "positive"),
        ([1.0, np.nan], None, "finite"),
        ([1.0, 2.0], [1.0], "align"),
        ([1.0, 2.0], [1.0, np.nan], "align"),
        ([1.0, 2.0], [2.0, 1.0], "increase"),
    ],
)
def test_spatial_infiltration_rejects_invalid_arrays(
    factors: Any, positions: Any, match: str
) -> None:
    """Invalid spatial arrays fail at the model boundary."""
    with pytest.raises(ValueError, match=match):
        SpatiallyVaryingInfiltration(_model(), factors, positions)


def test_spatial_infiltration_rejects_incompatible_time_shape() -> None:
    """A time vector cannot be paired with a different number of cells."""
    spatial = SpatiallyVaryingInfiltration(_model(), [1.0, 2.0])
    with pytest.raises(ValueError, match="cannot be paired"):
        spatial.rate(np.array([1.0, 2.0, 3.0]))


def _write_spatial(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_load_spatial_infiltration_cell_table(tmp_path: Path) -> None:
    """Cell-indexed tables are reordered into computational-cell order."""
    path = _write_spatial(
        tmp_path / "field.csv",
        "cell,multiplier\n1,2\n0,1\n",
    )
    spatial = load_spatial_infiltration(_model(), path, 2, 1.0)
    assert spatial.factors.tolist() == [1.0, 2.0]
    assert spatial.positions.tolist() == [0.5, 1.5]


def test_load_spatial_infiltration_position_and_sequential_tables(
    tmp_path: Path,
) -> None:
    """Distance tables interpolate and plain tables retain row order."""
    by_position = _write_spatial(tmp_path / "position.csv", "x_m,factor\n0,1\n2,3\n")
    spatial = load_spatial_infiltration(
        _model(), by_position, 2, 1.0, cell_positions=np.array([0.5, 1.5])
    )
    assert spatial.factors.tolist() == [1.5, 2.5]
    sequential = _write_spatial(tmp_path / "sequential.csv", "multiplier\n1\n3\n")
    spatial = load_spatial_infiltration(_model(), sequential, 2, 1.0)
    assert spatial.factors.tolist() == [1.0, 3.0]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no header"),
        ("value\n1\n", "multiplier"),
        ("multiplier\n", "no data rows"),
        ("multiplier\nnope\n", "numeric"),
        ("multiplier\n0\n", "positive"),
        ("multiplier\nnan\n", "finite"),
        ("cell,multiplier\n0,1\n0,2\n", "duplicate"),
        ("cell,multiplier\n2,1\n", "in 0.."),
        ("cell,multiplier\n0,1\n", "every cell"),
        ("x_m,multiplier\n2,1\n1,2\n", "strictly increasing"),
        ("x_m,multiplier\n-1,1\n2,2\n", "within the field"),
        ("multiplier\n1\n", "expected 2 rows"),
    ],
)
def test_load_spatial_infiltration_rejects_bad_tables(
    tmp_path: Path, text: str, match: str
) -> None:
    """Malformed spatial field books are rejected with a useful message."""
    path = _write_spatial(tmp_path / "bad.csv", text)
    with pytest.raises(ValueError, match=match):
        load_spatial_infiltration(_model(), path, 2, 1.0)


def test_load_spatial_infiltration_validates_path_and_positions(tmp_path: Path) -> None:
    """Missing files and misaligned cell coordinates are input errors."""
    with pytest.raises(ValueError, match="does not exist"):
        load_spatial_infiltration(_model(), tmp_path / "missing.csv", 2, 1.0)
    path = _write_spatial(tmp_path / "field.csv", "multiplier\n1\n2\n")
    with pytest.raises(ValueError, match="one coordinate"):
        load_spatial_infiltration(_model(), path, 2, 1.0, cell_positions=[1.0])


def test_inflow_functions_cover_constant_cutback_and_hydrograph(
    furrow_config_payload: dict[str, Any], tmp_path: Path
) -> None:
    """All three upstream inflow forms honor their time and cutoff semantics."""
    constant = SimulationConfig.model_validate(furrow_config_payload)
    fn = build_inflow_function(constant)
    assert fn(0.0) == pytest.approx(0.0015)
    assert fn(constant.boundary.cutoff_time) == 0.0

    cutback_payload = dict(furrow_config_payload)
    cutback_payload["inflow"] = {
        "kind": UpstreamKind.CUTBACK,
        "q_in": 0.002,
        "cutback_time": 100.0,
        "cutback_factor": 0.25,
    }
    cutback_payload["boundary"] = dict(furrow_config_payload["boundary"])
    cutback_payload["boundary"]["upstream"] = UpstreamKind.CUTBACK
    cutback = SimulationConfig.model_validate(cutback_payload)
    fn = build_inflow_function(cutback)
    assert fn(50.0) == pytest.approx(0.002)
    assert fn(100.0) == pytest.approx(0.0005)
    assert fn(cutback.boundary.cutoff_time) == 0.0

    hydrograph_path = tmp_path / "inflow.csv"
    hydrograph_path.write_text("time_s,q_m3s\n0,0.1\n100,0.3\n200,0.5\n", encoding="utf-8")
    hydrograph_payload = dict(furrow_config_payload)
    hydrograph_payload["inflow"] = {
        "kind": UpstreamKind.HYDROGRAPH,
        "q_in": 0.3,
        "hydrograph_path": str(hydrograph_path),
    }
    hydrograph_payload["boundary"] = dict(furrow_config_payload["boundary"])
    hydrograph_payload["boundary"]["upstream"] = UpstreamKind.HYDROGRAPH
    hydrograph = SimulationConfig.model_validate(hydrograph_payload)
    fn = build_inflow_function(hydrograph)
    assert fn(-10.0) == pytest.approx(0.1)
    assert fn(50.0) == pytest.approx(0.2)
    assert fn(150.0) == pytest.approx(0.4)
    assert fn(250.0) == 0.0
    assert fn(hydrograph.boundary.cutoff_time) == 0.0


def test_build_boundaries_selects_each_downstream_handler(
    furrow_config_payload: dict[str, Any], basin_config_payload: dict[str, Any]
) -> None:
    """The downstream enum maps to the corresponding domain boundary object."""
    for kind, expected in [
        (DownstreamKind.BLOCKED, DownstreamBlocked),
        (DownstreamKind.FREE_OUTFLOW, DownstreamZeroGradient),
    ]:
        payload = dict(furrow_config_payload)
        payload["boundary"] = dict(furrow_config_payload["boundary"])
        payload["boundary"]["downstream"] = kind
        upstream, downstream = build_boundaries(SimulationConfig.model_validate(payload))
        assert isinstance(upstream, UpstreamSource)
        assert isinstance(downstream, expected)
    upstream, downstream = build_boundaries(SimulationConfig.model_validate(basin_config_payload))
    assert isinstance(upstream, UpstreamSource)
    assert isinstance(downstream, BasinBoundary)


def test_build_setup_and_solver_registry(
    furrow_config_payload: dict[str, Any], tmp_path: Path
) -> None:
    """Setup includes spatial fields and every advertised solver can be built."""
    field = _write_spatial(tmp_path / "spatial.csv", "multiplier\n1\n2\n")
    payload = dict(furrow_config_payload)
    payload["infiltration"] = dict(furrow_config_payload["infiltration"])
    payload["infiltration"]["spatial_field"] = str(field)
    payload["numerics"] = dict(furrow_config_payload["numerics"])
    payload["numerics"]["dx"] = 100.0
    cfg = SimulationConfig.model_validate(payload)
    setup = build_setup(cfg)
    assert isinstance(setup.infiltration, SpatiallyVaryingInfiltration)
    assert setup.n_cells == 2
    assert setup.inflow(0.0) == pytest.approx(0.0015)
    assert isinstance(build_solver(FlowRegime.FULL_HD), FullHydrodynamicSolver)
    assert isinstance(build_solver(FlowRegime.ZERO_INERTIA), ZeroInertiaSolver)
    assert isinstance(build_solver(FlowRegime.KINEMATIC_WAVE), KinematicWaveSolver)
    assert isinstance(build_solver(FlowRegime.VOLUME_BALANCE), VolumeBalanceSolver)
