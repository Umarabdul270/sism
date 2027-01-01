"""Read measured advance/recession data and score a run against it.

A model that is never scored against a field measurement is not a model, it is a
graph. This module is the only route by which ``error_metrics.csv`` receives any
content: without ``--observed`` the file is written header-only, and that is a
deliberate statement that the run is *unvalidated*, not that it was perfect.

Observation file
----------------
``observed_advance.csv`` - one row per measurement::

    x_m,advance_time_s
    0,0
    25,412
    50,806

and optionally ``observed_recession.csv`` with ``x_m,recession_time_s``. A single
file with both columns is also accepted.

Pairing rule
------------
An observation is paired with the simulated cell whose centre is nearest, and
only when the observation lies inside the modelled domain. Distances beyond the
furrow are dropped with a warning rather than extrapolated: reporting an RMSE
against cells that do not exist would flatter or damn the model arbitrarily.
Cells may be paired more than once if observations are denser than the grid - the
error metric is computed on the *measurements*, which are the independent sample,
not on the cells.
"""

from __future__ import annotations

import csv
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from sism.domain.enums import InfiltrationKind
from sism.domain.metrics.performance import FitMetrics, fit_metrics

if TYPE_CHECKING:  # pragma: no cover
    from sism.domain.solvers.base import SimulationResult

ADVANCE_COLUMNS = ("x_m", "advance_time_s")
RECESSION_COLUMNS = ("x_m", "recession_time_s")


class ObservationError(ValueError):
    """Raised when an observation file cannot be read."""


@dataclass(frozen=True, slots=True)
class ObservedSeries:
    """Measured advance and/or recession.

    Attributes
    ----------
    x
        Measurement distances [m].
    advance
        Observed advance times [s], aligned with ``x``; ``nan`` where unmeasured.
    recession
        Observed recession times [s], aligned with ``x``; ``nan`` where unmeasured.
    source
        Name of the file the data came from, for the report.
    """

    x: np.ndarray
    advance: np.ndarray
    recession: np.ndarray
    source: str = ""

    @property
    def has_advance(self) -> bool:
        """Whether any advance time was measured."""
        return bool(np.any(np.isfinite(self.advance)))

    @property
    def has_recession(self) -> bool:
        """Whether any recession time was measured."""
        return bool(np.any(np.isfinite(self.recession)))


def _column(rows: list[list[str]], header: list[str], name: str) -> np.ndarray | None:
    """Return column ``name`` as floats, or ``None`` if the header lacks it."""
    if name not in header:
        return None
    j = header.index(name)
    out = np.full(len(rows), np.nan)
    for i, row in enumerate(rows):
        cell = row[j].strip() if j < len(row) else ""
        if cell:
            out[i] = float(cell)
    return out


def read_observations(path: Path) -> ObservedSeries:
    """Read one observation file into an :class:`ObservedSeries`.

    Parameters
    ----------
    path
        CSV with an ``x_m`` column and an ``advance_time_s`` and/or
        ``recession_time_s`` column. Blank cells are treated as unmeasured.

    Raises
    ------
    ObservationError
        If the file has no usable column or no rows.
    """
    path = Path(path)
    if not path.exists():
        raise ObservationError(f"no such observation file: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = [c.strip().lower() for c in next(reader, [])]
        rows = [r for r in reader if r and any(c.strip() for c in r)]

    if not rows:
        raise ObservationError(f"{path.name}: no data rows")
    if "x_m" not in header:
        raise ObservationError(f"{path.name}: header must contain 'x_m'; got {header}")

    x = _column(rows, header, "x_m")
    advance = _column(rows, header, "advance_time_s")
    recession = _column(rows, header, "recession_time_s")
    assert x is not None  # guarded by the header check above

    if advance is None and recession is None:
        raise ObservationError(
            f"{path.name}: needs at least one of {ADVANCE_COLUMNS} or {RECESSION_COLUMNS}"
        )
    if not np.all(np.isfinite(x)):
        raise ObservationError(f"{path.name}: every row needs a distance in 'x_m'")

    n = x.size
    return ObservedSeries(
        x=np.asarray(x, dtype=np.float64),
        advance=np.full(n, np.nan) if advance is None else np.asarray(advance, dtype=np.float64),
        recession=(
            np.full(n, np.nan) if recession is None else np.asarray(recession, dtype=np.float64)
        ),
        source=path.name,
    )


def nearest_cells(x_observed: np.ndarray, x_grid: np.ndarray) -> np.ndarray:
    """Return the index of the grid cell nearest each observation.

    Parameters
    ----------
    x_observed
        Observation distances [m].
    x_grid
        Cell-centre distances [m].
    """
    return np.abs(np.asarray(x_observed)[:, None] - np.asarray(x_grid)[None, :]).argmin(axis=1)


def compare(result: SimulationResult, observed: ObservedSeries) -> dict[str, FitMetrics]:
    """Score a run against observations.

    Parameters
    ----------
    result
        Completed simulation.
    observed
        Measured series.

    Returns
    -------
    dict of str to FitMetrics
        Keyed ``"advance"`` and/or ``"recession"``. Series with no usable pairs
        are omitted rather than reported as zero error.
    """
    x_grid = np.asarray(result.setup.x, dtype=np.float64)
    inside = (observed.x >= x_grid[0]) & (observed.x <= x_grid[-1])
    idx = nearest_cells(observed.x, x_grid)

    out: dict[str, FitMetrics] = {}
    for name, sim_values, obs_values in (
        ("advance", result.advance_time, observed.advance),
        ("recession", result.recession_time, observed.recession),
    ):
        if not np.any(np.isfinite(obs_values)):
            continue
        simulated = np.asarray(sim_values, dtype=np.float64)[idx]
        mask = inside & np.isfinite(obs_values) & np.isfinite(simulated)
        if np.count_nonzero(mask) < 2:
            # One point gives an error but no informative statistic; two is the
            # minimum for NSE to mean anything.
            continue
        out[name] = fit_metrics(simulated[mask], obs_values[mask])
    return out


@dataclass(frozen=True, slots=True)
class InfiltrationObservation:
    """Measured cumulative infiltration at increasing opportunity times."""

    time: np.ndarray
    cumulative: np.ndarray
    source: str = ""


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Bounded infiltration fit and the statistics used to compare models.

    ``aic`` uses the Gaussian least-squares form ``n log(SSE/n) + 2p`` and
    omits constants shared by models fitted to the same observations. R² is
    reported separately because it can remain high while AIC favours a simpler
    model; no single number silently hides that distinction.
    """

    model: str
    parameters: dict[str, float]
    time: np.ndarray
    observed: np.ndarray
    predicted: np.ndarray
    rmse: float
    mae: float
    nse: float
    r2: float
    aic: float
    success: bool
    message: str
    n_evaluations: int

    @property
    def metrics(self) -> dict[str, float]:
        """Return the model-selection statistics as a flat mapping."""
        return {
            "rmse": self.rmse,
            "mae": self.mae,
            "nse": self.nse,
            "r2": self.r2,
            "aic": self.aic,
        }


def read_infiltration_observations(path: Path) -> InfiltrationObservation:
    """Read a cumulative-infiltration CSV in SI units.

    Accepted time columns are ``time_s`` (or ``time``). Depth columns may be
    ``cumulative_infiltration_m``/``infiltration_m`` or their ``_mm``
    counterparts; millimetres are converted to metres at this input boundary.
    Blank rows are omitted and invalid numeric cells are reported by name.
    """
    path = Path(path)
    if not path.exists():
        raise ObservationError(f"no such infiltration observation file: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ObservationError(f"{path.name}: infiltration CSV has no header")
        header = {name.strip().lower(): name for name in reader.fieldnames}
        time_key = next((header[name] for name in ("time_s", "time") if name in header), None)
        depth_key = next(
            (
                header[name]
                for name in (
                    "cumulative_infiltration_m",
                    "infiltration_m",
                    "cumulative_infiltration_mm",
                    "infiltration_mm",
                    "i_m",
                    "i_mm",
                )
                if name in header
            ),
            None,
        )
        if time_key is None or depth_key is None:
            raise ObservationError(
                f"{path.name}: expected time_s and cumulative_infiltration_m or _mm"
            )
        times: list[float] = []
        depths: list[float] = []
        for line_no, row in enumerate(reader, start=2):
            if not row or all(not (value or "").strip() for value in row.values()):
                continue
            try:
                t = float(row[time_key])
                z = float(row[depth_key])
            except (TypeError, ValueError) as exc:
                raise ObservationError(f"{path.name}:{line_no}: non-numeric observation") from exc
            if not np.isfinite(t) or not np.isfinite(z) or t < 0.0 or z < 0.0:
                raise ObservationError(
                    f"{path.name}:{line_no}: times and depths must be finite and non-negative"
                )
            times.append(t)
            depths.append(z / 1000.0 if depth_key.lower().endswith("_mm") else z)
    if len(times) < 2:
        raise ObservationError(f"{path.name}: at least two infiltration observations are required")
    if any(b <= a for a, b in itertools.pairwise(times)):
        raise ObservationError(f"{path.name}: observation times must increase strictly")
    return InfiltrationObservation(
        time=np.asarray(times, dtype=np.float64),
        cumulative=np.asarray(depths, dtype=np.float64),
        source=path.name,
    )


def estimate_parameters(
    time: ArrayLike,
    cumulative: ArrayLike,
    model_type: str | InfiltrationKind,
    initial: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    *,
    max_nfev: int = 2000,
) -> CalibrationResult:
    """Estimate bounded infiltration parameters by nonlinear least squares.

    Parameters follow :func:`sism.domain.infiltration.registry.build_infiltration`:
    Kostiakov uses ``k,a``; Kostiakov-Lewis uses ``k,a,i_s``; Green-Ampt uses
    ``ks,psi,dtheta``; Swartzendruber uses ``ks,ss,as``. ``bounds`` maps each
    fitted name to ``(lower, upper)``. Equal lower and upper bounds fix a
    parameter, which is useful when only a subset is being estimated.

    The objective is the sum of squared residuals between simulated and measured
    cumulative infiltration depths, as specified in thesis Sec. 3.6.5.
    """
    from scipy.optimize import least_squares

    # Imported lazily so the notebook can execute this module before the
    # registry's own in-memory cell without changing normal package imports.
    from sism.domain.infiltration.registry import build_infiltration

    t = np.asarray(time, dtype=np.float64).ravel()
    observed = np.asarray(cumulative, dtype=np.float64).ravel()
    if t.size != observed.size or t.size < 2:
        raise ObservationError(
            "calibration needs aligned time and depth arrays with at least two rows"
        )
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(observed)):
        raise ObservationError("calibration observations must be finite")
    if np.any(np.diff(t) <= 0.0) or np.any(t < 0.0) or np.any(observed < 0.0):
        raise ObservationError(
            "calibration times must increase strictly and depths must be non-negative"
        )
    kind = model_type if isinstance(model_type, InfiltrationKind) else InfiltrationKind(model_type)
    names = tuple(initial)
    if not names or set(names) != set(bounds):
        raise ValueError("initial parameters and bounds must name the same parameters")
    # Validate the starting point before invoking the optimizer.
    build_infiltration(kind, dict(initial))

    fixed: dict[str, float] = {}
    free: list[str] = []
    lower: list[float] = []
    upper: list[float] = []
    for name in names:
        lo, hi = (float(value) for value in bounds[name])
        value = float(initial[name])
        if not np.isfinite(value) or not np.isfinite(lo) or np.isnan(hi) or hi < lo:
            raise ValueError(f"invalid bounds for {name}: {(lo, hi)!r}")
        if value < lo or value > hi:
            raise ValueError(f"initial value for {name} lies outside its bounds")
        if hi == lo:
            fixed[name] = value
        else:
            free.append(name)
            lower.append(lo)
            upper.append(hi)

    def unpack(values: np.ndarray) -> dict[str, float]:
        params = dict(fixed)
        params.update({name: float(value) for name, value in zip(free, values, strict=True)})
        return params

    def residual(values: np.ndarray) -> np.ndarray:
        params = unpack(values)
        try:
            model = build_infiltration(kind, params)
            prediction = np.asarray(model.cumulative(t), dtype=np.float64)
        except (ValueError, FloatingPointError):
            return np.full(observed.size, 1e6, dtype=np.float64)
        if not np.all(np.isfinite(prediction)):
            return np.full(observed.size, 1e6, dtype=np.float64)
        return prediction - observed

    if free:
        optimum = least_squares(
            residual,
            np.asarray([initial[name] for name in free], dtype=np.float64),
            bounds=(np.asarray(lower), np.asarray(upper)),
            x_scale="jac",
            max_nfev=max_nfev,
        )
        params = unpack(optimum.x)
        success = bool(optimum.success)
        message = str(optimum.message)
        n_evaluations = int(optimum.nfev)
    else:
        params = dict(fixed)
        success = True
        message = "all parameters were fixed"
        n_evaluations = 1

    model = build_infiltration(kind, params)
    predicted = np.asarray(model.cumulative(t), dtype=np.float64)
    if not np.all(np.isfinite(predicted)):
        raise ObservationError("calibration produced non-finite predictions")
    stats = fit_metrics(predicted, observed)
    residual_values = predicted - observed
    sse = float(np.sum(residual_values**2))
    sst = float(np.sum((observed - np.mean(observed)) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0.0 else float("nan")
    # Keep AIC finite for an exact fit without changing model ordering in the
    # ordinary nonzero-residual case.
    aic = float(t.size * np.log(max(sse / t.size, np.finfo(np.float64).tiny)) + 2.0 * len(params))
    return CalibrationResult(
        model=kind.value,
        parameters=params,
        time=t,
        observed=observed,
        predicted=predicted,
        rmse=stats.rmse,
        mae=stats.mae,
        nse=stats.nse,
        r2=r2,
        aic=aic,
        success=success,
        message=message,
        n_evaluations=n_evaluations,
    )


def calibrate_parameters(
    time: ArrayLike,
    cumulative: ArrayLike,
    model_type: str | InfiltrationKind,
    initial: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
    **kwargs: Any,
) -> CalibrationResult:
    """Compatibility name for :func:`estimate_parameters` (thesis ANA-08/INF-06)."""
    return estimate_parameters(time, cumulative, model_type, initial, bounds, **kwargs)


def rank_infiltration_models(
    candidates: Sequence[CalibrationResult], criterion: str = "aic"
) -> list[CalibrationResult]:
    """Rank fitted infiltration models by R², RMSE, or AIC.

    The proposal lists all three criteria but does not define a priority when
    they disagree. Making the criterion explicit avoids hiding that scientific
    choice in a black-box ``best`` function. The default is AIC for parsimony;
    use ``r2`` or ``rmse`` when that is the intended selection rule.
    """
    if not candidates:
        raise ValueError("at least one fitted infiltration model is required")
    if criterion not in {"r2", "rmse", "aic"}:
        raise ValueError("criterion must be 'r2', 'rmse', or 'aic'")
    reverse = criterion == "r2"
    return sorted(candidates, key=lambda candidate: getattr(candidate, criterion), reverse=reverse)


def select_infiltration_model(
    candidates: Sequence[CalibrationResult], criterion: str = "aic"
) -> CalibrationResult:
    """Select the first model in :func:`rank_infiltration_models`."""
    return rank_infiltration_models(candidates, criterion)[0]
