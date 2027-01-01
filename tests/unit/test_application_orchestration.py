"""Unit tests for application orchestration and its validation boundaries."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sism.application import runner
from sism.application.observed import ObservedSeries
from sism.application.runner import (
    calibrate_simulation,
    one_at_a_time_sensitivity,
    optimize_scenario,
    run_scenario_sweep,
    scenario_config,
    scenario_configs,
)
from sism.infrastructure.config import SimulationConfig


def _config(payload: dict[str, Any]) -> SimulationConfig:
    return SimulationConfig.model_validate(payload)


def test_scenario_config_validates_dotted_overrides(
    furrow_config_payload: dict[str, Any],
) -> None:
    """A scenario copy changes only the requested nested values."""
    base = _config(furrow_config_payload)
    changed = scenario_config(base, {"geometry.manning_n": 0.03, "inflow.q_in": 0.002}, name="case")
    assert changed.geometry.manning_n == pytest.approx(0.03)
    assert changed.inflow.q_in == pytest.approx(0.002)
    assert changed.name == "case"
    assert base.geometry.manning_n == pytest.approx(0.04)
    assert base.inflow.q_in == pytest.approx(0.0015)


@pytest.mark.parametrize(
    "values",
    [
        {"geometry.missing": 1.0},
        {"geometry": 1.0},
        {"geometry..slope": 0.1},
    ],
)
def test_scenario_config_rejects_bad_paths(
    furrow_config_payload: dict[str, Any], values: dict[str, Any]
) -> None:
    """Typos and non-table path components fail before a simulation starts."""
    with pytest.raises(ValueError):
        scenario_config(_config(furrow_config_payload), values)


def test_scenario_configs_are_a_validated_full_factorial(
    furrow_config_payload: dict[str, Any],
) -> None:
    """Multiple variations produce every combination with distinct names."""
    configs = scenario_configs(
        _config(furrow_config_payload),
        {"geometry.manning_n": [0.03, 0.04], "inflow.q_in": [0.001, 0.002]},
    )
    assert len(configs) == 4
    assert len({cfg.name for cfg in configs}) == 4
    assert {(cfg.geometry.manning_n, cfg.inflow.q_in) for cfg in configs} == {
        (0.03, 0.001),
        (0.03, 0.002),
        (0.04, 0.001),
        (0.04, 0.002),
    }


@pytest.mark.parametrize("variations", [{}, {"geometry.manning_n": []}])
def test_scenario_configs_reject_empty_variations(
    furrow_config_payload: dict[str, Any], variations: dict[str, list[float]]
) -> None:
    """An empty factorial would silently produce no useful scenarios."""
    with pytest.raises(ValueError):
        scenario_configs(_config(furrow_config_payload), variations)


class _Handler:
    def __init__(self, required: set[str] | None = None) -> None:
        self.required_boundary_data = required or set()


class _Solver:
    def __init__(self, supported: set[str]) -> None:
        self.supported = supported

    def required_boundary_data(self) -> set[str]:
        return self.supported


def test_run_simulation_checks_boundaries_and_writes_manifest(
    furrow_config_payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The application runner delegates to the event driver and records provenance."""
    cfg = _config(furrow_config_payload)
    result = object()
    setup = SimpleNamespace(upstream=_Handler(), downstream=_Handler())
    monkeypatch.setattr(runner, "build_solver", lambda _regime: _Solver(set()))
    monkeypatch.setattr(runner, "build_setup", lambda _cfg: setup)
    monkeypatch.setattr(runner, "run_event", lambda _solver, _setup: result)
    monkeypatch.setattr(runner, "build_manifest", lambda *_args, **_kwargs: {"run": True})
    writes: list[Path] = []
    monkeypatch.setattr(runner, "write_manifest", lambda manifest, path: writes.append(path))

    assert runner.run_simulation(cfg, tmp_path) is result
    assert len(writes) == 1
    assert writes[0].parent == tmp_path


@pytest.mark.parametrize("side", ["upstream", "downstream"])
def test_run_simulation_rejects_unsupported_boundary(
    furrow_config_payload: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    side: str,
) -> None:
    """A solver cannot silently ignore a boundary capability it does not support."""
    cfg = _config(furrow_config_payload)
    handlers = {"upstream": _Handler(), "downstream": _Handler()}
    handlers[side] = _Handler({"needed"})
    monkeypatch.setattr(runner, "build_solver", lambda _regime: _Solver(set()))
    monkeypatch.setattr(runner, "build_setup", lambda _cfg: SimpleNamespace(**handlers))
    with pytest.raises(ValueError, match=side):
        runner.run_simulation(cfg)


def test_scenario_sweep_serial_and_parallel(
    furrow_config_payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sweeps preserve scenario order in both execution modes."""
    cfg = _config(furrow_config_payload)
    marker = object()
    monkeypatch.setattr(runner, "run_simulation", lambda _cfg: marker)
    serial = run_scenario_sweep(cfg, {"geometry.manning_n": [0.03, 0.04]})
    assert [run.result for run in serial] == [marker, marker]
    with pytest.raises(ValueError, match="at least one"):
        run_scenario_sweep(cfg, {"geometry.manning_n": [0.03]}, n_workers=0)

    import joblib

    class ImmediateParallel:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __call__(self, work: list[Any]) -> list[Any]:
            return [call() for call in work]

    monkeypatch.setattr(joblib, "Parallel", ImmediateParallel)
    monkeypatch.setattr(joblib, "delayed", lambda fn: lambda *args: lambda: fn(*args))
    parallel = run_scenario_sweep(cfg, {"geometry.manning_n": [0.03, 0.04]}, n_workers=2)
    assert [run.config.geometry.manning_n for run in parallel] == [0.03, 0.04]


def test_oat_sensitivity_custom_metric_and_parallel(
    furrow_config_payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """OAT rows retain their parameter metadata and use the supplied metric."""
    cfg = _config(furrow_config_payload)
    marker = object()
    monkeypatch.setattr(runner, "run_simulation", lambda _cfg: marker)
    rows = one_at_a_time_sensitivity(
        cfg,
        {"geometry.manning_n": [0.03, 0.04]},
        metric=lambda _result: 7.0,
    )
    assert [(row["parameter"], row["value"], row["output"]) for row in rows] == [
        ("geometry.manning_n", 0.03, 7.0),
        ("geometry.manning_n", 0.04, 7.0),
    ]
    with pytest.raises(ValueError, match="at least one"):
        one_at_a_time_sensitivity(cfg, {}, n_workers=0)

    import joblib

    class ImmediateParallel:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def __call__(self, work: list[Any]) -> list[Any]:
            return [call() for call in work]

    monkeypatch.setattr(joblib, "Parallel", ImmediateParallel)
    monkeypatch.setattr(joblib, "delayed", lambda fn: lambda *args: lambda: fn(*args))
    parallel = one_at_a_time_sensitivity(
        cfg,
        {"geometry.manning_n": [0.03]},
        metric=lambda _result: 8.0,
        n_workers=2,
    )
    assert parallel[0]["output"] == 8.0


def test_optimize_scenario_validates_bounds_and_returns_optimum(
    furrow_config_payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Optimization evaluates candidates and returns the best configuration."""
    import scipy.optimize

    cfg = _config(furrow_config_payload)
    marker = object()
    monkeypatch.setattr(runner, "run_simulation", lambda _cfg: marker)
    objective_values: list[float] = []

    def objective(candidate: SimulationConfig, _result: object) -> float:
        objective_values.append(candidate.geometry.manning_n)
        return candidate.geometry.manning_n

    def fake_de(evaluate_fn: Any, bounds: list[tuple[float, float]], **_kwargs: Any) -> Any:
        assert bounds == [(0.03, 0.04)]
        value = evaluate_fn(np.array([0.035]))
        return SimpleNamespace(x=np.array([0.035]), fun=value, success=True, message="ok")

    monkeypatch.setattr(scipy.optimize, "differential_evolution", fake_de)
    optimum = optimize_scenario(
        cfg,
        {"geometry.manning_n": (0.03, 0.04)},
        objective=objective,
        maxiter=1,
        popsize=1,
    )
    assert objective_values == [0.035]
    assert optimum.parameters == {"geometry.manning_n": 0.035}
    assert optimum.result is marker
    assert optimum.success

    with pytest.raises(ValueError, match="at least one"):
        optimize_scenario(cfg, {})
    with pytest.raises(ValueError, match="finite and increasing"):
        optimize_scenario(cfg, {"geometry.manning_n": (0.04, 0.03)})


def test_optimize_scenario_rejects_non_finite_objective(
    furrow_config_payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """NaN objectives cannot be allowed to select a design."""
    import scipy.optimize

    cfg = _config(furrow_config_payload)
    monkeypatch.setattr(runner, "run_simulation", lambda _cfg: object())

    def fake_de(evaluate_fn: Any, *_args: Any, **_kwargs: Any) -> Any:
        evaluate_fn(np.array([0.035]))
        return SimpleNamespace()

    monkeypatch.setattr(scipy.optimize, "differential_evolution", fake_de)
    with pytest.raises(ValueError, match="non-finite"):
        optimize_scenario(
            cfg,
            {"geometry.manning_n": (0.03, 0.04)},
            objective=lambda _cfg, _result: float("nan"),
        )


def _fake_result() -> SimpleNamespace:
    return SimpleNamespace(
        setup=SimpleNamespace(x=np.array([1.0, 2.0, 3.0]), t_end=100.0),
        advance_time=np.array([10.0, np.nan, 30.0]),
        recession_time=np.array([50.0, 60.0, np.nan]),
    )


def test_calibrate_simulation_residuals_and_result(
    furrow_config_payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Calibration keeps a fixed residual vector and penalizes unreachable points."""
    import scipy.optimize

    cfg = _config(furrow_config_payload)
    observed = ObservedSeries(
        x=np.array([1.0, 2.0, 4.0]),
        advance=np.array([10.0, 20.0, 40.0]),
        recession=np.array([np.nan, np.nan, np.nan]),
    )
    monkeypatch.setattr(runner, "run_simulation", lambda _cfg: _fake_result())
    captured: list[np.ndarray] = []

    def fake_least_squares(residuals: Any, initial: np.ndarray, **_kwargs: Any) -> Any:
        captured.append(residuals(initial))
        return SimpleNamespace(x=initial, success=True, message="ok", nfev=1)

    monkeypatch.setattr(scipy.optimize, "least_squares", fake_least_squares)
    fitted = calibrate_simulation(cfg, {"geometry.manning_n": (0.03, 0.05)}, observed, max_nfev=1)
    assert captured[0].shape == (3,)
    assert captured[0][-1] == pytest.approx(1000.0 - 40.0)
    assert fitted.rmse >= 0.0
    assert fitted.n_evaluations == 1
    assert fitted.parameters == {"geometry.manning_n": pytest.approx(0.04)}


@pytest.mark.parametrize(
    ("observed", "bounds", "initial", "match"),
    [
        (object(), {"geometry.manning_n": (0.03, 0.05)}, None, "ObservedSeries"),
        (
            ObservedSeries(np.array([1.0]), np.array([np.nan]), np.array([np.nan])),
            {"geometry.manning_n": (0.03, 0.05)},
            None,
            "no advance",
        ),
        (
            ObservedSeries(np.array([1.0]), np.array([10.0]), np.array([np.nan])),
            {},
            None,
            "at least one",
        ),
        (
            ObservedSeries(np.array([1.0]), np.array([10.0]), np.array([np.nan])),
            {"geometry.manning_n": (0.03, 0.05)},
            {},
            "same parameters",
        ),
        (
            ObservedSeries(np.array([1.0]), np.array([10.0]), np.array([np.nan])),
            {"geometry.manning_n": (0.05, 0.03)},
            None,
            "finite and increasing",
        ),
        (
            ObservedSeries(np.array([1.0]), np.array([10.0]), np.array([np.nan])),
            {"geometry.manning_n": (0.03, 0.05)},
            {"geometry.manning_n": 0.06},
            "outside its bounds",
        ),
    ],
)
def test_calibrate_simulation_validates_inputs(
    furrow_config_payload: dict[str, Any],
    observed: object,
    bounds: dict[str, tuple[float, float]],
    initial: dict[str, float] | None,
    match: str,
) -> None:
    """Invalid calibration requests fail before invoking the optimizer."""
    with pytest.raises((TypeError, ValueError), match=match):
        calibrate_simulation(_config(furrow_config_payload), bounds, observed, initial=initial)
