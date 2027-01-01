"""Load the five field-data CSVs into a validated configuration.

Thesis Sec. 3.3.3 specifies field data as five CSV files rather than one TOML
scenario, because that is how the field book is actually kept: one sheet of
geometry, one of soil, one of the inflow hydrograph, one of boundary conditions,
one of numerical controls.

Layout
------
``geometry.csv``, ``infiltration.csv``, ``boundary.csv`` and ``control.csv`` are
two-column ``key,value`` files - the same shape as a lab datasheet, and the shape
that survives being edited in a spreadsheet. ``inflow.csv`` is a genuine series
with columns ``time_s,q_m3s``.

Anything the CSVs do not state falls back to the scenario's defaults, so a field
file only has to carry what was measured.

Why key/value and not wide rows
-------------------------------
A wide row forces every section family and every infiltration model to share one
column set, so most cells are empty and the meaning of ``K`` depends on which
model is selected - a trap that produces silently wrong runs. A key/value file
names the parameters explicitly and the existing
:class:`~sism.infrastructure.config.SimulationConfig` validator then rejects a
missing or contradictory one before anything is computed.

This module is deliberately thin: it reads text and hands a mapping to the
configuration model. All the physics-aware validation stays in one place.
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import Any

from sism.infrastructure.config import SimulationConfig

REQUIRED_FILES = (
    "geometry.csv",
    "infiltration.csv",
    "inflow.csv",
    "boundary.csv",
    "control.csv",
)


class InputError(ValueError):
    """Raised when a field-data file is missing, malformed or inconsistent."""


def _read_key_value(path: Path) -> dict[str, str]:
    """Read a field sheet into a mapping of strings.

    Two layouts are accepted so that a field book can be kept in either form:

    * ``key,value`` rows, as used by the original loader; and
    * a header row plus one data row, as used by the templates in ``input/``.

    Blank lines and comment rows (``#``) are skipped. Empty cells in a wide
    sheet are omitted rather than being mistaken for numeric zeroes. The
    distinction is important: a missing optional parameter and a measured zero
    are not interchangeable.
    """
    if not path.exists():
        raise InputError(f"missing input file: {path}")
    rows: list[list[str]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if not row or all(not cell.strip() for cell in row):
                continue
            if row[0].strip().startswith("#"):
                continue
            rows.append([cell.strip() for cell in row])
    if not rows:
        return {}

    # A key/value sheet may have an explicit header. Wide field sheets have
    # more than two columns and exactly one data row; silently treating their
    # header as a key/value pair produced confusing errors such as trying to
    # parse ``width_m`` as a length.
    if [cell.lower() for cell in rows[0][:2]] == ["key", "value"]:
        rows = rows[1:]
    elif len(rows[0]) > 2:
        if len(rows) != 2:
            raise InputError(f"{path.name}: a wide field sheet needs one data row")
        header, values = rows
        if len(values) != len(header):
            raise InputError(f"{path.name}: wide header and data row have different lengths")
        return {key: value for key, value in zip(header, values, strict=True) if value}

    out: dict[str, str] = {}
    for row in rows:
        if len(row) < 2:
            raise InputError(f"{path.name}: key {row[0]!r} has no value")
        if row[1]:
            out[row[0]] = row[1]
    return out


def _require(table: dict[str, str], key: str, path: Path) -> str:
    """Return ``table[key]`` or raise a helpful :class:`InputError`."""
    if key not in table:
        raise InputError(f"{path.name}: required key {key!r} is missing")
    return table[key]


def _float(table: dict[str, str], key: str, path: Path, default: float | None = None) -> float:
    """Return ``table[key]`` as a float, or ``default`` when absent."""
    if key not in table:
        if default is None:
            raise InputError(f"{path.name}: required numeric key {key!r} is missing")
        return default
    try:
        return float(table[key])
    except ValueError as exc:
        raise InputError(f"{path.name}: {key!r} is not a number ({table[key]!r})") from exc


def read_inflow(path: Path) -> tuple[list[float], list[float]]:
    """Read ``inflow.csv`` into parallel time and discharge series.

    Parameters
    ----------
    path
        File with columns ``time_s,q_m3s``.

    Returns
    -------
    tuple of list of float
        ``(times, discharges)``.

    Raises
    ------
    InputError
        If the file is missing, mis-headered, non-monotonic in time, or contains
        a negative discharge.
    """
    if not path.exists():
        raise InputError(f"missing input file: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = [c.strip().lower() for c in next(reader, [])]
        if "time_s" not in header or "q_m3s" not in header:
            raise InputError(f"{path.name}: header must contain 'time_s' and 'q_m3s'; got {header}")
        t_col, q_col = header.index("time_s"), header.index("q_m3s")
        times: list[float] = []
        discharges: list[float] = []
        for line_no, row in enumerate(reader, start=2):
            if not row or all(not c.strip() for c in row):
                continue
            try:
                t = float(row[t_col])
                q = float(row[q_col])
            except (IndexError, ValueError) as exc:
                raise InputError(f"{path.name}:{line_no}: not a numeric row: {row}") from exc
            times.append(t)
            discharges.append(q)

    if len(times) < 2:
        raise InputError(f"{path.name}: an inflow hydrograph needs at least two rows")
    if any(b <= a for a, b in itertools.pairwise(times)):
        raise InputError(f"{path.name}: times must increase strictly")
    if any(q < 0.0 for q in discharges):
        raise InputError(f"{path.name}: discharges must be non-negative")
    return times, discharges


def build_config_from_directory(directory: Path, name: str | None = None) -> SimulationConfig:
    """Assemble a validated configuration from a directory of field CSVs.

    Parameters
    ----------
    directory
        Folder containing the five files listed in :data:`REQUIRED_FILES`.
    name
        Scenario name; defaults to the directory name.

    Returns
    -------
    SimulationConfig
        Validated configuration, ready to run.

    Raises
    ------
    InputError
        If a file or a required key is missing, or the values do not validate.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise InputError(f"not a directory: {directory}")

    geometry = _read_key_value(directory / "geometry.csv")
    infiltration = _read_key_value(directory / "infiltration.csv")
    boundary = _read_key_value(directory / "boundary.csv")
    control = _read_key_value(directory / "control.csv")
    _times, discharges = read_inflow(directory / "inflow.csv")

    # The thesis uses a and b for the Kostiakov coefficient and exponent,
    # whereas the Python API uses k and a to avoid two names with the same
    # meaning in different equations. Accept the thesis spelling at this
    # boundary, while keeping the existing TOML/API contract unchanged.
    if "b" in infiltration and "k" not in infiltration:
        infiltration["k"] = infiltration.get("a", "")
        infiltration["a"] = infiltration["b"]
    if "is" in infiltration and "i_s" not in infiltration:
        infiltration["i_s"] = infiltration["is"]
    infiltration = {key: value for key, value in infiltration.items() if value}

    g_path = directory / "geometry.csv"
    i_path = directory / "infiltration.csv"
    b_path = directory / "boundary.csv"
    c_path = directory / "control.csv"

    payload: dict[str, Any] = {
        "name": name or directory.name,
        "regime": _require(control, "regime", c_path),
        "geometry": {
            "length": _float(geometry, "length_m", g_path),
            "width": _float(geometry, "width_m", g_path, 1.0),
            "slope": _float(geometry, "slope", g_path),
            "section": _require(geometry, "section", g_path),
            "params": {},
            "manning_n": _float(geometry, "manning_n", g_path),
        },
        "infiltration": {
            "kind": _require(infiltration, "kind", i_path),
            "params": {},
        },
        "inflow": {
            "kind": _require(boundary, "upstream", b_path),
            "q_in": _float(boundary, "q_in", b_path, max(discharges)),
        },
        "boundary": {
            "upstream": _require(boundary, "upstream", b_path),
            "downstream": _require(boundary, "downstream", b_path),
            "cutoff_time": _float(boundary, "cutoff_time_s", b_path),
        },
        "numerics": {
            "dx": _float(control, "dx_m", c_path, 0.5),
            "cfl": _float(control, "cfl", c_path, 0.4),
            "t_end": _float(control, "t_end_s", c_path),
            "output_interval": _float(control, "output_interval_s", c_path, 300.0),
            "dt_max": _float(control, "dt_max_s", c_path) if "dt_max_s" in control else None,
            "scheme": control.get("scheme", "ssp_rk2"),
            "min_area": _float(control, "min_area_m2", c_path, 1e-6),
            "max_velocity": _float(control, "max_velocity_m_s", c_path, 5.0),
            "mass_balance_tol": _float(control, "mass_balance_tol", c_path, 1e-3),
        },
    }

    # Only the parameters the selected section family needs.
    for key in ("z", "rho1", "rho2", "width"):
        if key in geometry:
            payload["geometry"]["params"][key] = _float(geometry, key, g_path)

    if infiltration.get("spatial_field"):
        payload["infiltration"]["spatial_field"] = str(
            (directory / infiltration["spatial_field"]).resolve()
        )

    # Only the parameters the selected infiltration model needs.
    for key in ("k", "a", "i_s", "ks", "psi", "dtheta", "ss", "as_"):
        if key in infiltration:
            target = "as" if key == "as_" else key
            payload["infiltration"]["params"][target] = _float(infiltration, key, i_path)

    if payload["inflow"]["kind"] == "cutback":
        cutback_key = "cutback_time_s" if "cutback_time_s" in boundary else "cutback_time"
        payload["inflow"]["cutback_time"] = _float(boundary, cutback_key, b_path)
        payload["inflow"]["cutback_factor"] = _float(boundary, "cutback_factor", b_path)

    # The measured hydrograph is attached by path, so that the shape recorded in
    # ``inflow.csv`` survives validation and is what the solver actually sees. A
    # CONSTANT_Q hydrograph would discard it, which is the classic way a
    # well-designed field experiment gets quietly replaced by a rectangular
    # pulse.
    if payload["inflow"]["kind"] == "hydrograph":
        payload["inflow"]["hydrograph_path"] = str((directory / "inflow.csv").resolve())

    try:
        cfg = SimulationConfig.model_validate(payload)
    except ValueError as exc:  # pydantic.ValidationError subclasses ValueError
        raise InputError(f"{directory.name}: invalid configuration: {exc}") from exc

    return cfg


def inflow_series(directory: Path) -> tuple[list[float], list[float]]:
    """Return the measured hydrograph stored beside a scenario directory.

    Parameters
    ----------
    directory
        Folder containing ``inflow.csv``.
    """
    return read_inflow(Path(directory) / "inflow.csv")
