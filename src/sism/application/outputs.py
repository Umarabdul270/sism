"""Write a simulation result to the thesis output contract.

Thesis Sec. 3.3.3 specifies six output files; this module also writes the two
the sprint plan adds (provenance and an auditable mass balance):

======================  ====================================================
``advance_recession.csv``  advance and recession time at every cell
``depth_profiles.csv``     flow depth per cell at each snapshot
``infiltration_profiles.csv``  cumulative infiltration and opportunity time
``performance.csv``        AE, DU, DP, TL (thesis Eqs. 2.19-2.28)
``error_metrics.csv``      RMSE, MAE, NSE, PBIAS against observations
``diagnostic.csv``         per-step numerical health
``mass_ledger.csv``        auditable volume balance
``run_manifest.json``      provenance and configuration digest
======================  ====================================================

Format decisions
----------------
**Long format.** Every per-cell file is written as ``x_m, <value columns>`` with
one row per cell per snapshot, plus the snapshot time. Wide format would make the
files unreadable once ``n_cells`` runs to thousands, and `pandas` groupby is the
natural way to analyse them either way.

**CSV via the standard library, not pandas.** Writing a few hundred thousand rows
through `csv.writer` keeps the output layer free of a heavy runtime dependency
and keeps the files byte-reproducible; `pandas` is used only by the *analysis*
side, where it earns its place.

**No silent truncation.** If a run produced no snapshots or no diagnostics the
writer still creates the file with its header, so downstream analysis fails on an
empty frame rather than on a missing file.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from sism.domain.metrics.performance import (
    FitMetrics,
    IrrigationPerformance,
    compute_performance,
)

if TYPE_CHECKING:  # pragma: no cover
    from sism.domain.solvers.base import SimulationResult
    from sism.infrastructure.config import SimulationConfig

PERFORMANCE_COLUMNS = (
    "applied_m3",
    "stored_m3",
    "deep_percolation_m3",
    "tailwater_m3",
    "unaccounted_m3",
    "application_efficiency",
    "distribution_uniformity",
    "deep_percolation_fraction",
    "tailwater_fraction",
    "mean_infiltrated_depth_m",
    "low_quarter_depth_m",
    "opportunity_time_mean_s",
    "wetted_fraction",
    "root_zone_depth_m",
)

DIAGNOSTIC_COLUMNS = (
    "t_s",
    "dt_s",
    "courant",
    "max_velocity_m_s",
    "n_wet_cells",
    "mass_error",
    "n_floored",
    "n_velocity_limited",
    "n_friction_limited",
    "n_deficit_limited",
    "n_iterations",
)

LEDGER_COLUMNS = (
    "term",
    "volume_m3",
    "fraction_of_inflow",
    "note",
)

_LEDGER_NOTES = {
    "inflow_m3": "admitted at the inlet, from the interface fluxes",
    "storage_change_m3": "surface storage change, final minus initial",
    "infiltrated_m3": "removed by the infiltration operator",
    "runoff_m3": "left at the downstream boundary",
    "numerical_m3": "manufactured by the dry-cell floor and infiltration clip",
    "residual_m3": "inflow + numerical - (storage + infiltration + runoff)",
}


def _write_rows(path: Path, header: tuple[str, ...], rows: list[tuple[Any, ...]]) -> Path:
    """Write ``rows`` to ``path`` with ``header``; always creates the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def write_advance_recession(result: SimulationResult, directory: Path) -> Path:
    """Write ``advance_recession.csv``.

    Parameters
    ----------
    result
        Completed simulation.
    directory
        Output directory.
    """
    rows = [
        (
            i,
            float(result.setup.x[i]),
            _finite(result.advance_time[i]),
            _finite(result.recession_time[i]),
            bool(np.isfinite(result.advance_time[i])),
        )
        for i in range(result.setup.n_cells)
    ]
    return _write_rows(
        directory / "advance_recession.csv",
        ("cell", "x_m", "advance_time_s", "recession_time_s", "wetted"),
        rows,
    )


def _finite(value: float) -> str:
    """Return ``""`` for a NaN, else the number as text (CSV has no NaN)."""
    v = float(value)
    return "" if not np.isfinite(v) else repr(v)


def write_depth_profiles(result: SimulationResult, directory: Path) -> Path:
    """Write ``depth_profiles.csv``: depth per cell at each snapshot.

    Parameters
    ----------
    result
        Completed simulation.
    directory
        Output directory.
    """
    rows: list[tuple[Any, ...]] = []
    x = result.setup.x
    for k, t in enumerate(result.times):
        for i in range(result.setup.n_cells):
            rows.append((float(t), i, float(x[i]), float(result.depths[k][i])))
    return _write_rows(
        directory / "depth_profiles.csv",
        ("t_s", "cell", "x_m", "depth_m"),
        rows,
    )


def write_infiltration_profiles(result: SimulationResult, directory: Path) -> Path:
    """Write ``infiltration_profiles.csv``: cumulative intake and opportunity time.

    Both the per-cell **volume** and the **depth over the field surface** are
    written. The volume is what the mass ledger books; the depth is what the
    performance indicators of Sec. 2.10 are defined on. Writing only one of them
    invites the reader to convert with the wrong area.

    Parameters
    ----------
    result
        Completed simulation.
    directory
        Output directory.
    """
    depth = result.infiltration_depth()
    rows = [
        (
            i,
            float(result.setup.x[i]),
            float(result.cumulative_infiltration[i]),
            float(depth[i]),
            float(result.opportunity_time[i]),
            _finite(result.advance_time[i]),
        )
        for i in range(result.setup.n_cells)
    ]
    return _write_rows(
        directory / "infiltration_profiles.csv",
        (
            "cell",
            "x_m",
            "cumulative_infiltration_m3",
            "cumulative_infiltration_depth_m",
            "opportunity_time_s",
            "advance_time_s",
        ),
        rows,
    )


def write_diagnostic(result: SimulationResult, directory: Path) -> Path:
    """Write ``diagnostic.csv``: the per-step numerical health record.

    Parameters
    ----------
    result
        Completed simulation.
    directory
        Output directory.
    """
    rows = [
        (
            row.t,
            row.dt,
            row.courant,
            row.max_velocity,
            row.n_wet,
            row.mass_error,
            row.n_floored,
            row.n_velocity_limited,
            row.n_friction_limited,
            row.n_deficit_limited,
            row.n_iterations,
        )
        for row in result.diagnostics
    ]
    return _write_rows(directory / "diagnostic.csv", DIAGNOSTIC_COLUMNS, rows)


def write_mass_ledger(result: SimulationResult, directory: Path, storage_now: float) -> Path:
    """Write ``mass_ledger.csv``: every term of the balance, auditable.

    Parameters
    ----------
    result
        Completed simulation.
    directory
        Output directory.
    storage_now
        Final surface storage volume [m^3].
    """
    summary = result.ledger.summary(storage_now)
    inflow = float(summary["inflow_m3"]) or 1.0
    rows = [
        (term, float(summary[term]), float(summary[term]) / inflow, _LEDGER_NOTES.get(term, ""))
        for term in _LEDGER_NOTES
        if term in summary
    ]
    rows.append(
        (
            "relative_error",
            float(summary["relative_error"]),
            float("nan"),
            "|residual| / inflow; the run is trustworthy only when this is small",
        )
    )
    return _write_rows(directory / "mass_ledger.csv", LEDGER_COLUMNS, rows)


def compute_event_performance(
    result: SimulationResult, root_zone_depth: float
) -> IrrigationPerformance:
    """Compute the performance indicators for a completed run.

    Parameters
    ----------
    result
        Completed simulation.
    root_zone_depth
        Effective root-zone depth [m].
    """
    wetted = np.isfinite(result.advance_time)
    return compute_performance(
        infiltrated=result.infiltration_depth(),
        wetted=wetted,
        opportunity_time=result.opportunity_time,
        applied=float(result.ledger.inflow),
        tailwater=float(result.ledger.runoff),
        root_zone_depth=root_zone_depth,
        cell_area=result.cell_area,
    )


def write_performance(
    performance: IrrigationPerformance, directory: Path, cfg: SimulationConfig | None = None
) -> Path:
    """Write ``performance.csv``.

    Parameters
    ----------
    performance
        Indicators from :func:`compute_event_performance`.
    directory
        Output directory.
    cfg
        Optional configuration, recorded in an ``event`` column so that several
        runs can be concatenated without losing which is which.
    """
    rows: list[tuple[Any, ...]] = []
    event = cfg.name if cfg is not None else ""
    row = performance.as_row()
    for column in PERFORMANCE_COLUMNS:
        rows.append((event, column, row[column]))
    return _write_rows(
        directory / "performance.csv",
        ("event", "indicator", "value"),
        rows,
    )


def write_error_metrics(
    metrics: dict[str, FitMetrics] | None,
    directory: Path,
    event: str = "",
) -> Path:
    """Write ``error_metrics.csv``.

    Parameters
    ----------
    metrics
        Mapping of series name (``"advance"``, ``"recession"``) to statistics.
        ``None`` or empty writes a header-only file, because a validation run
        without observations is a legitimate state and must not fail.
    directory
        Output directory.
    event
        Event name recorded in each row.
    """
    rows: list[tuple[Any, ...]] = []
    for series, stats in (metrics or {}).items():
        row = stats.as_row()
        for column in ("n", "rmse", "mae", "nse", "pbias", "bias"):
            rows.append((event, series, column, row[column]))
    return _write_rows(
        directory / "error_metrics.csv",
        ("event", "series", "metric", "value"),
        rows,
    )


def write_all(
    result: SimulationResult,
    directory: Path,
    cfg: SimulationConfig | None = None,
    root_zone_depth: float = 0.5,
    error_metrics: dict[str, FitMetrics] | None = None,
    storage_now: float | None = None,
) -> dict[str, Path]:
    """Write the complete output set for one run.

    Parameters
    ----------
    result
        Completed simulation.
    directory
        Output directory (created if absent).
    cfg
        Configuration, used for the event name and recorded by the caller in the
        manifest.
    root_zone_depth
        Effective root-zone depth [m] for the efficiency split.
    error_metrics
        Optional fit statistics against observations.
    storage_now
        Final storage volume [m^3]; computed from the result when omitted.

    Returns
    -------
    dict of str to Path
        The files written, keyed by their contract name.
    """
    directory.mkdir(parents=True, exist_ok=True)
    if storage_now is None:
        final_depth = result.depths[-1] if result.n_times else np.zeros(result.setup.n_cells)
        storage_now = float(np.sum(result.setup.section.area(final_depth)) * result.setup.dx)

    performance = compute_event_performance(result, root_zone_depth)
    return {
        "advance_recession": write_advance_recession(result, directory),
        "depth_profiles": write_depth_profiles(result, directory),
        "infiltration_profiles": write_infiltration_profiles(result, directory),
        "performance": write_performance(performance, directory, cfg),
        "error_metrics": write_error_metrics(error_metrics, directory, cfg.name if cfg else ""),
        "diagnostic": write_diagnostic(result, directory),
        "mass_ledger": write_mass_ledger(result, directory, storage_now),
    }
