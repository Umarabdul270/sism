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
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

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
