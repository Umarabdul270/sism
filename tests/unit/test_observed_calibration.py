"""Tests for field observations, infiltration fitting, and model selection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sism.application.observed import (
    InfiltrationObservation,
    ObservationError,
    ObservedSeries,
    calibrate_parameters,
    compare,
    estimate_parameters,
    rank_infiltration_models,
    read_infiltration_observations,
    read_observations,
    select_infiltration_model,
)
from sism.domain.enums import InfiltrationKind
from sism.domain.infiltration.kostiakov import KostiakovModel


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_read_observations_combines_series_and_blank_cells(tmp_path: Path) -> None:
    """Advance and recession columns share distances and preserve missing values."""
    path = _write(
        tmp_path / "observed.csv",
        "X_M,Advance_Time_S,Recession_Time_S\n" "10,100,\n" "20,,200\n" "\n",
    )
    observed = read_observations(path)
    assert observed.source == "observed.csv"
    assert observed.x.tolist() == [10.0, 20.0]
    assert observed.advance[0] == 100.0
    assert np.isnan(observed.advance[1])
    assert np.isnan(observed.recession[0])
    assert observed.recession[1] == 200.0
    assert observed.has_advance and observed.has_recession


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no data rows"),
        ("x_m,advance_time_s\n", "no data rows"),
        ("advance_time_s\n1\n", "header must contain"),
        ("x_m,notes\n10,a\n", "needs at least one"),
        ("x_m,advance_time_s\nnan,1\n", "every row"),
    ],
)
def test_read_observations_rejects_malformed_files(tmp_path: Path, text: str, match: str) -> None:
    """Malformed observation files fail at the input boundary."""
    with pytest.raises(ObservationError, match=match):
        read_observations(_write(tmp_path / "bad.csv", text))


def test_read_observations_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ObservationError, match="no such observation file"):
        read_observations(tmp_path / "missing.csv")


def _result() -> SimpleNamespace:
    return SimpleNamespace(
        setup=SimpleNamespace(x=np.array([1.0, 2.0, 3.0])),
        advance_time=np.array([10.0, np.nan, 30.0]),
        recession_time=np.array([50.0, 60.0, np.nan]),
    )


def test_compare_scores_only_finite_inside_pairs() -> None:
    """Dry simulated cells and observations outside the domain are not scored."""
    observed = ObservedSeries(
        x=np.array([1.0, 2.0, 3.0, 4.0]),
        advance=np.array([10.0, 20.0, 30.0, 40.0]),
        recession=np.array([50.0, 60.0, 70.0, 80.0]),
    )
    metrics = compare(_result(), observed)
    assert set(metrics) == {"advance", "recession"}
    assert metrics["advance"].rmse == pytest.approx(0.0)
    assert metrics["recession"].rmse == pytest.approx(0.0)


def test_compare_omits_series_without_enough_pairs() -> None:
    """A single usable pair and an entirely unmeasured series are omitted."""
    one_pair = ObservedSeries(
        x=np.array([1.0, 2.0]),
        advance=np.array([10.0, np.nan]),
        recession=np.array([np.nan, np.nan]),
    )
    assert compare(_result(), one_pair) == {}
    no_measurements = ObservedSeries(
        x=np.array([1.0, 2.0]),
        advance=np.array([np.nan, np.nan]),
        recession=np.array([np.nan, np.nan]),
    )
    assert compare(_result(), no_measurements) == {}


@pytest.mark.parametrize(
    ("header", "rows", "expected"),
    [
        (
            "time_s,cumulative_infiltration_m",
            "0,0\n10,0.001\n20,0.003\n",
            [0.0, 0.001, 0.003],
        ),
        (
            "time,infiltration_mm",
            "0,0\n10,1\n20,3\n",
            [0.0, 0.001, 0.003],
        ),
        (
            "time_s,i_m",
            "0,0\n10,0.002\n20,0.004\n",
            [0.0, 0.002, 0.004],
        ),
        (
            "time,i_mm",
            "0,0\n10,2\n20,4\n",
            [0.0, 0.002, 0.004],
        ),
    ],
)
def test_read_infiltration_observations_accepts_units_and_aliases(
    tmp_path: Path, header: str, rows: str, expected: list[float]
) -> None:
    """Supported column aliases are normalized to SI metres."""
    path = _write(tmp_path / "infiltration.csv", f"{header}\n{rows}\n")
    observed = read_infiltration_observations(path)
    assert isinstance(observed, InfiltrationObservation)
    assert observed.time.tolist() == [0.0, 10.0, 20.0]
    assert observed.cumulative.tolist() == pytest.approx(expected)
    assert observed.source == "infiltration.csv"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no header"),
        ("time_s,value\n0,0\n1,1\n", "expected time_s"),
        ("time_s,cumulative_infiltration_m\n0,nope\n1,1\n", "non-numeric"),
        (
            "time_s,cumulative_infiltration_m\n0,-1\n1,1\n",
            "finite and non-negative",
        ),
        (
            "time_s,cumulative_infiltration_m\n0,0\n",
            "at least two",
        ),
        (
            "time_s,cumulative_infiltration_m\n0,0\n1,1\n1,2\n",
            "increase strictly",
        ),
    ],
)
def test_read_infiltration_observations_rejects_bad_files(
    tmp_path: Path, text: str, match: str
) -> None:
    with pytest.raises(ObservationError, match=match):
        read_infiltration_observations(_write(tmp_path / "bad.csv", text))


def test_read_infiltration_observations_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ObservationError, match="no such infiltration"):
        read_infiltration_observations(tmp_path / "missing.csv")


def _fit_inputs() -> (
    tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, tuple[float, float]]]
):
    time = np.array([1.0, 10.0, 100.0])
    truth = KostiakovModel(k=1e-3, a=0.5)
    return (
        time,
        np.asarray(truth.cumulative(time), dtype=float),
        {"k": 5e-4, "a": 0.4},
        {"k": (1e-4, 2e-3), "a": (0.2, 0.8)},
    )


def test_estimate_parameters_fits_a_real_infiltration_curve() -> None:
    """Nonlinear least squares recovers a known Kostiakov curve."""
    time, observed, initial, bounds = _fit_inputs()
    fitted = estimate_parameters(
        time, observed, InfiltrationKind.KOSTIAKOV, initial, bounds, max_nfev=200
    )
    assert fitted.success
    assert fitted.parameters["k"] == pytest.approx(1e-3, rel=0.05)
    assert fitted.parameters["a"] == pytest.approx(0.5, abs=0.05)
    assert fitted.rmse < 1e-5
    assert set(fitted.metrics) == {"rmse", "mae", "nse", "r2", "aic"}
    assert np.isfinite(fitted.aic)


def test_estimate_parameters_supports_fixed_parameters_and_alias() -> None:
    """Equal bounds fix every parameter without invoking an optimizer."""
    time, observed, _initial, _bounds = _fit_inputs()
    truth = KostiakovModel(k=1e-3, a=0.5)
    fixed_initial = dict(truth.parameters)
    fixed_bounds = {name: (value, value) for name, value in fixed_initial.items()}
    fitted = calibrate_parameters(time, observed, "kostiakov", fixed_initial, fixed_bounds)
    assert fitted.success
    assert fitted.message == "all parameters were fixed"
    assert fitted.n_evaluations == 1
    assert fitted.parameters == fixed_initial
    assert fitted.rmse == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("time", "observed", "match"),
    [
        ([1.0], [1.0], "at least two"),
        ([1.0, 2.0], [1.0], "aligned"),
        ([1.0, np.nan], [1.0, 2.0], "finite"),
        ([1.0, 1.0], [1.0, 2.0], "increase strictly"),
        ([1.0, 2.0], [1.0, -1.0], "non-negative"),
    ],
)
def test_estimate_parameters_rejects_invalid_observations(
    time: list[float], observed: list[float], match: str
) -> None:
    with pytest.raises(ObservationError, match=match):
        estimate_parameters(
            time,
            observed,
            "kostiakov",
            {"k": 1e-3, "a": 0.5},
            {"k": (1e-4, 2e-3), "a": (0.2, 0.8)},
        )


@pytest.mark.parametrize(
    ("initial", "bounds", "match"),
    [
        ({}, {}, "same parameters"),
        ({"k": 1e-3}, {"k": (1e-4, 2e-3), "a": (0.2, 0.8)}, "same parameters"),
        (
            {"k": 1e-3, "a": 0.5},
            {"k": (2e-3, 1e-3), "a": (0.2, 0.8)},
            "invalid bounds",
        ),
        (
            {"k": 1e-3, "a": 0.5},
            {"k": (1e-4, np.nan), "a": (0.2, 0.8)},
            "invalid bounds",
        ),
        (
            {"k": 3e-3, "a": 0.5},
            {"k": (1e-4, 2e-3), "a": (0.2, 0.8)},
            "outside its bounds",
        ),
    ],
)
def test_estimate_parameters_rejects_invalid_parameter_bounds(
    initial: dict[str, float], bounds: dict[str, tuple[float, float]], match: str
) -> None:
    time, observed, _initial, _bounds = _fit_inputs()
    with pytest.raises(ValueError, match=match):
        estimate_parameters(time, observed, "kostiakov", initial, bounds)


def test_estimate_parameters_handles_optimizer_residual_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed candidate receives a finite penalty rather than NaN residuals."""
    import scipy.optimize

    import sism.domain.infiltration.registry as registry

    time, observed, initial, bounds = _fit_inputs()
    real_build = registry.build_infiltration
    calls = 0

    def flaky_build(kind: Any, params: dict[str, float]) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("candidate outside domain")
        return real_build(kind, params)

    def fake_least_squares(residual: Any, start: np.ndarray, **_kwargs: Any) -> Any:
        residual(start)
        return SimpleNamespace(x=start, success=True, message="ok", nfev=1)

    monkeypatch.setattr(registry, "build_infiltration", flaky_build)
    monkeypatch.setattr(scipy.optimize, "least_squares", fake_least_squares)
    fitted = estimate_parameters(time, observed, "kostiakov", initial, bounds)
    assert fitted.success
    assert np.isfinite(fitted.predicted).all()


def test_rank_and_select_infiltration_models() -> None:
    """Model selection honors AIC, RMSE, and R² without hiding disagreements."""
    time, observed, initial, _bounds = _fit_inputs()
    fitted = estimate_parameters(
        time,
        observed,
        "kostiakov",
        initial,
        {name: (value, value) for name, value in initial.items()},
    )
    other = replace(fitted, model="other", aic=1e9, rmse=1e9, r2=-1e9)
    assert rank_infiltration_models([other, fitted], "aic")[0] is fitted
    assert rank_infiltration_models([other, fitted], "rmse")[0] is fitted
    assert rank_infiltration_models([other, fitted], "r2")[0] is fitted
    assert select_infiltration_model([other, fitted], "aic") is fitted
    with pytest.raises(ValueError, match="at least one"):
        rank_infiltration_models([])
    with pytest.raises(ValueError, match="criterion"):
        rank_infiltration_models([fitted], "unknown")
