"""Application-level run orchestration with provenance.

Wraps the domain event driver, producing a run directory containing the
manifest and (in sprint S5) the six output files.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from sism.application.setup import build_setup, build_solver
from sism.domain.solvers.base import SimulationResult
from sism.domain.solvers.runner import run_event
from sism.infrastructure.config import SimulationConfig
from sism.infrastructure.manifest import build_manifest, write_manifest


def run_simulation(cfg: SimulationConfig, output_root: Path | None = None) -> SimulationResult:
    """Run one irrigation event described by ``cfg``.

    Parameters
    ----------
    cfg
        Validated simulation configuration.
    output_root
        Directory in which to create a run folder with the manifest. ``None``
        skips writing (useful for tests and sweeps).

    Returns
    -------
    SimulationResult
        Snapshots, advance/recession, ledger and diagnostics.
    """
    solver = build_solver(cfg.regime)
    setup = build_setup(cfg)

    # Fail fast on an incompatible solver/boundary combination rather than let
    # a formulation silently ignore a condition it cannot represent. The check
    # uses the *handler's* declared capability token, so the two declarations
    # are compared on the same vocabulary.
    def _check(handler: object, side: str) -> None:
        supported = solver.required_boundary_data()
        needed = handler.required_boundary_data  # type: ignore[attr-defined]
        if not needed <= supported:
            label = cfg.boundary.upstream if side == "upstream" else cfg.boundary.downstream
            raise ValueError(
                f"Solver '{cfg.regime.value}' cannot represent the {side} "
                f"'{label.value}' boundary (needs {sorted(needed)}); "
                f"it supports {sorted(supported)}"
            )

    _check(setup.upstream, "upstream")
    _check(setup.downstream, "downstream")

    result = run_event(solver, setup)

    if output_root is not None:
        run_id = f"{cfg.name}-{uuid4().hex[:8]}"
        manifest = build_manifest(cfg.model_dump(mode="json"), run_id=run_id)
        write_manifest(manifest, Path(output_root) / run_id)

    return result


@dataclass(slots=True)
class ScenarioRun:
    """One configuration and its completed simulation in a scenario study."""

    config: SimulationConfig
    result: SimulationResult


@dataclass(slots=True)
class OptimizationResult:
    """Best scenario found by a bounded derivative-free optimization."""

    config: SimulationConfig
    result: SimulationResult
    objective_value: float
    parameters: dict[str, float]
    success: bool
    message: str


def _get_dotted(payload: Mapping[str, Any], path: str) -> Any:
    """Read a nested configuration value using the same path grammar as a sweep."""
    target: Any = payload
    for part in path.split("."):
        if not isinstance(target, Mapping) or part not in target:
            raise ValueError(f"configuration path does not exist: {path!r}")
        target = target[part]
    return target


def _set_dotted(payload: dict[str, Any], path: str, value: Any) -> None:
    """Set a nested configuration value, rejecting ambiguous empty paths."""
    parts = path.split(".")
    if not all(parts):
        raise ValueError(f"invalid dotted configuration path: {path!r}")
    target = payload
    for part in parts[:-1]:
        child = target.get(part)
        if not isinstance(child, dict):
            raise ValueError(f"configuration path does not identify a table: {path!r}")
        target = child
    if parts[-1] not in target:
        raise ValueError(f"configuration path does not exist: {path!r}")
    target[parts[-1]] = value


def scenario_config(
    base: SimulationConfig,
    values: Mapping[str, Any],
    *,
    name: str | None = None,
) -> SimulationConfig:
    """Return a validated copy of ``base`` with dotted-path overrides."""
    payload = copy.deepcopy(base.model_dump(mode="json"))
    for path, value in values.items():
        _set_dotted(payload, path, value)
    if name is not None:
        payload["name"] = name[:120]
    return SimulationConfig.model_validate(payload)


def scenario_configs(
    base: SimulationConfig,
    variations: Mapping[str, Sequence[Any]],
) -> list[SimulationConfig]:
    """Build a full-factorial scenario set from dotted-path value sequences.

    For example ``{"geometry.slope": [0.001, 0.002], "inflow.q_in": [0.001]}``
    creates two scenarios. Every case is validated before any simulation starts.
    """
    if not variations:
        raise ValueError("at least one scenario variation is required")
    names = list(variations)
    value_sets = []
    for name in names:
        values = list(variations[name])
        if not values:
            raise ValueError(f"variation {name!r} has no values")
        value_sets.append(values)
    configs = []
    for index, combination in enumerate(itertools.product(*value_sets), start=1):
        values = dict(zip(names, combination, strict=True))
        configs.append(
            scenario_config(
                base,
                values,
                name=f"{base.name[:110]}-case-{index:04d}"[:120],
            )
        )
    return configs


def _run_one(cfg: SimulationConfig) -> ScenarioRun:
    """Top-level worker kept picklable for joblib process-based sweeps."""
    return ScenarioRun(config=cfg, result=run_simulation(cfg))


def run_scenario_sweep(
    base: SimulationConfig,
    variations: Mapping[str, Sequence[Any]],
    *,
    n_workers: int = 1,
) -> list[ScenarioRun]:
    """Run all factorial scenarios, optionally with joblib worker processes.

    ``n_workers=1`` is the default because it also works with notebook-defined
    in-memory modules. Use a value greater than one with an installed package
    and importable worker environment for parallel execution.
    """
    if n_workers < 1:
        raise ValueError("n_workers must be at least one")
    configs = scenario_configs(base, variations)
    if n_workers == 1:
        return [_run_one(cfg) for cfg in configs]
    from joblib import Parallel, delayed

    return list(
        Parallel(n_jobs=n_workers, prefer="processes")(delayed(_run_one)(cfg) for cfg in configs)
    )


def one_at_a_time_sensitivity(
    base: SimulationConfig,
    variations: Mapping[str, Sequence[float]],
    metric: Callable[[SimulationResult], float] | None = None,
    *,
    n_workers: int = 1,
) -> list[dict[str, Any]]:
    """Run OAT sensitivity cases and return parameter/value/output rows.

    The default output is application efficiency computed with the standard
    0.5 m root-zone assumption. A caller can supply any scalar metric, including
    advance time, runoff, or a custom loss measure.
    """
    if n_workers < 1:
        raise ValueError("n_workers must be at least one")
    if metric is None:
        from sism.application.outputs import compute_event_performance

        def metric(result: SimulationResult) -> float:
            return float(
                compute_event_performance(result, root_zone_depth=0.5).application_efficiency
            )

    cases = [
        (parameter, float(value), scenario_config(base, {parameter: float(value)}))
        for parameter, values in variations.items()
        for value in values
    ]
    if n_workers == 1:
        runs = [_run_one(cfg) for _parameter, _value, cfg in cases]
    else:
        from joblib import Parallel, delayed

        runs = list(
            Parallel(n_jobs=n_workers, prefer="processes")(
                delayed(_run_one)(cfg) for _parameter, _value, cfg in cases
            )
        )
    return [
        {
            "parameter": parameter,
            "value": value,
            "output": float(metric(run.result)),
            "config": run.config,
            "result": run.result,
        }
        for (parameter, value, _cfg), run in zip(cases, runs, strict=True)
    ]


def optimize_scenario(
    base: SimulationConfig,
    bounds: Mapping[str, tuple[float, float]],
    objective: Callable[[SimulationConfig, SimulationResult], float] | None = None,
    *,
    seed: int = 0,
    maxiter: int = 20,
    popsize: int = 8,
) -> OptimizationResult:
    """Minimize a scenario objective over bounded design/operating variables.

    The default objective maximizes application efficiency while penalizing
    deep percolation and tailwater loss. A custom objective receives the
    candidate configuration and its completed result and must return a scalar
    to minimize. Differential evolution is used because the simulation is
    nonlinear and need not be differentiable.
    """
    from scipy.optimize import differential_evolution

    if not bounds:
        raise ValueError("at least one optimization bound is required")
    names = list(bounds)
    limits = []
    for name in names:
        lo, hi = (float(value) for value in bounds[name])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            raise ValueError(f"optimization bounds for {name} must be finite and increasing")
        limits.append((lo, hi))

    if objective is None:
        from sism.application.outputs import compute_event_performance

        def objective(cfg: SimulationConfig, result: SimulationResult) -> float:
            del cfg
            performance = compute_event_performance(result, root_zone_depth=0.5)
            return float(
                -performance.application_efficiency
                + performance.deep_percolation_fraction
                + performance.tailwater_fraction
            )

    def evaluate(values: np.ndarray) -> float:
        params = dict(zip(names, (float(value) for value in values), strict=True))
        cfg = scenario_config(base, params)
        result = run_simulation(cfg)
        value = float(objective(cfg, result))
        if not np.isfinite(value):
            raise ValueError("scenario objective returned a non-finite value")
        return value

    optimum = differential_evolution(
        evaluate,
        limits,
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        polish=True,
        updating="immediate",
        workers=1,
    )
    params = dict(zip(names, (float(value) for value in optimum.x), strict=True))
    cfg = scenario_config(base, params)
    result = run_simulation(cfg)
    return OptimizationResult(
        config=cfg,
        result=result,
        objective_value=float(optimum.fun),
        parameters=params,
        success=bool(optimum.success),
        message=str(optimum.message),
    )


@dataclass(slots=True)
class HydraulicCalibrationResult:
    """Result of fitting scenario parameters to measured advance/recession data."""

    config: SimulationConfig
    result: SimulationResult
    parameters: dict[str, float]
    residuals: np.ndarray
    rmse: float
    success: bool
    message: str
    n_evaluations: int


def calibrate_simulation(
    base: SimulationConfig,
    bounds: Mapping[str, tuple[float, float]],
    observed: object,
    *,
    initial: Mapping[str, float] | None = None,
    max_nfev: int = 100,
) -> HydraulicCalibrationResult:
    """Calibrate hydraulic/design parameters against field observations.

    ``observed`` is an :class:`sism.application.observed.ObservedSeries` with
    measured advance and/or recession times. Dotted paths in ``bounds`` select
    configuration parameters (for example ``infiltration.params.k`` or
    ``geometry.manning_n``). The residual vector contains every finite observed
    time; an unreachable or out-of-domain simulated point receives a large
    finite penalty so the residual length remains fixed during optimization.

    Calibration and validation must use separate observations. This function
    fits the supplied series; call :func:`run_simulation` and
    :func:`sism.application.observed.compare` with an independent series for
    validation.
    """
    from scipy.optimize import least_squares

    from sism.application.observed import ObservedSeries, nearest_cells

    if not isinstance(observed, ObservedSeries):
        raise TypeError("observed must be an ObservedSeries")
    if not observed.has_advance and not observed.has_recession:
        raise ValueError("observed series contains no advance or recession measurements")
    if not bounds:
        raise ValueError("at least one calibration bound is required")
    names = list(bounds)
    payload = base.model_dump(mode="json")
    if initial is None:
        initial_values = {name: float(_get_dotted(payload, name)) for name in names}
    else:
        if set(initial) != set(names):
            raise ValueError("initial parameters and bounds must name the same parameters")
        initial_values = {name: float(initial[name]) for name in names}

    limits: list[tuple[float, float]] = []
    for name in names:
        lo, hi = (float(value) for value in bounds[name])
        value = initial_values[name]
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            raise ValueError(f"calibration bounds for {name} must be finite and increasing")
        if not lo <= value <= hi:
            raise ValueError(f"initial value for {name} lies outside its bounds")
        limits.append((lo, hi))

    # Keep the observation vector fixed even if a candidate changes field length.
    points: list[tuple[str, float, float]] = []
    for series_name, values in (("advance", observed.advance), ("recession", observed.recession)):
        for x, value in zip(observed.x, values, strict=True):
            if np.isfinite(value):
                points.append((series_name, float(x), float(value)))
    if not points:
        raise ValueError("observed series contains no finite measurement pairs")
    observed_values = np.asarray([point[2] for point in points], dtype=np.float64)

    def residuals_from_result(result: SimulationResult) -> np.ndarray:
        x_grid = np.asarray(result.setup.x, dtype=np.float64)
        indices = nearest_cells(np.asarray([point[1] for point in points]), x_grid)
        simulated = np.asarray(
            [
                (result.advance_time if series == "advance" else result.recession_time)[index]
                for (series, _x, _value), index in zip(points, indices, strict=True)
            ],
            dtype=np.float64,
        )
        inside = np.asarray([x_grid[0] <= point[1] <= x_grid[-1] for point in points], dtype=bool)
        penalty = max(float(result.setup.t_end), 1.0) * 10.0
        simulated = np.where(inside & np.isfinite(simulated), simulated, penalty)
        return simulated - observed_values

    def residuals_for(values: np.ndarray) -> np.ndarray:
        params = dict(zip(names, (float(value) for value in values), strict=True))
        cfg = scenario_config(base, params)
        return residuals_from_result(run_simulation(cfg))

    optimum = least_squares(
        residuals_for,
        np.asarray([initial_values[name] for name in names], dtype=np.float64),
        bounds=(
            np.asarray([limit[0] for limit in limits]),
            np.asarray([limit[1] for limit in limits]),
        ),
        x_scale="jac",
        max_nfev=max_nfev,
    )
    params = dict(zip(names, (float(value) for value in optimum.x), strict=True))
    cfg = scenario_config(base, params)
    result = run_simulation(cfg)
    residuals = residuals_from_result(result)
    return HydraulicCalibrationResult(
        config=cfg,
        result=result,
        parameters=params,
        residuals=residuals,
        rmse=float(np.sqrt(np.mean(residuals**2))),
        success=bool(optimum.success),
        message=str(optimum.message),
        n_evaluations=int(optimum.nfev),
    )
