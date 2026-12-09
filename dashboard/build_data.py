"""Bake the scenario artifacts the dashboard reads.

Running the four formulations takes minutes, so the UI never runs a simulation on
a page load. This script runs a fixed set of scenarios once, writes each result
into ``dashboard/data/<key>/`` in the repository's own output contract (the same
seven CSVs and manifest that the ``sism run`` CLI produces), and writes a
``summary.json`` holding the scalars the header cards display.

The UI is then a pure reader: it cannot drift from the model's output format,
because it reads exactly the files the model writes.

Usage
-----
    python3 dashboard/build_data.py            # bake everything
    python3 dashboard/build_data.py border_zi  # bake one scenario

Adding a scenario means adding an entry to ``SCENARIOS``. Every scenario is a
``SimulationConfig`` payload plus a ``label`` and a one-line ``note`` for the UI.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# The dashboard is a consumer, not part of the package: import the library the
# way a user would.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sism.application.outputs import (  # noqa: E402
    compute_event_performance,
    write_advance_recession,
    write_diagnostic,
    write_infiltration_profiles,
    write_mass_ledger,
    write_performance,
)
from sism.application.runner import run_simulation  # noqa: E402
from sism.infrastructure.config import SimulationConfig  # noqa: E402

DATA = ROOT / "dashboard" / "data"

KOSTIAKOV_LEWIS = {"kind": "kostiakov_lewis", "params": {"k": 2.5e-5, "a": 0.45, "i_s": 4.0e-7}}


def _furrow(regime: str, **overrides: Any) -> dict[str, Any]:
    """Shared 120 m furrow fixture (the event used for the S4.1 measurements)."""
    payload: dict[str, Any] = {
        "name": f"furrow120_{regime}",
        "regime": regime,
        "geometry": {
            "length": 120.0,
            "width": 0.75,
            "slope": 0.002,
            "section": "triangular",
            "params": {"z": 0.5},
            "manning_n": 0.04,
        },
        "infiltration": dict(KOSTIAKOV_LEWIS),
        "inflow": {"kind": "constant_q", "q_in": 0.0015},
        "boundary": {"upstream": "constant_q", "downstream": "free_outflow", "cutoff_time": 300.0},
        "numerics": {"dx": 2.0, "cfl": 0.4, "t_end": 600.0, "output_interval": 100.0},
    }
    payload.update(overrides)
    return payload


def _border(regime: str) -> dict[str, Any]:
    """300-cell border with cutback inflow - the case that used to diverge."""
    return {
        "name": f"border_{regime}",
        "regime": regime,
        "geometry": {
            "length": 150.0,
            "width": 6.0,
            "slope": 0.004,
            "section": "rectangular",
            "params": {},
            "manning_n": 0.035,
        },
        "infiltration": {
            "kind": "green_ampt",
            "params": {"ks": 2.5e-6, "psi": 0.15, "dtheta": 0.25},
        },
        "inflow": {"kind": "cutback", "q_in": 0.03, "cutback_time": 240.0, "cutback_factor": 0.4},
        "boundary": {"upstream": "cutback", "downstream": "free_outflow", "cutoff_time": 400.0},
        "numerics": {"dx": 0.5, "cfl": 0.4, "t_end": 600.0, "output_interval": 100.0},
    }


def _basin(regime: str) -> dict[str, Any]:
    """Level, fully enclosed basin - the case that used to stall after one cell."""
    return {
        "name": f"basin_{regime}",
        "regime": regime,
        "geometry": {
            "length": 50.0,
            "width": 10.0,
            "slope": 0.0,
            "section": "rectangular",
            "params": {},
            "manning_n": 0.04,
        },
        "infiltration": {
            "kind": "swartzendruber",
            "params": {"ks": 2.0e-6, "ss": 1.0e-3, "as": 0.05},
        },
        "inflow": {"kind": "constant_q", "q_in": 0.02},
        "boundary": {"upstream": "constant_q", "downstream": "basin", "cutoff_time": 600.0},
        "numerics": {"dx": 1.0, "cfl": 0.4, "t_end": 900.0, "output_interval": 150.0},
    }


#: ``key -> (label, note, payload)``. ``note`` is shown in the UI so that the
#: figure carries the reason it exists.
SCENARIOS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "furrow_zi": (
        "Furrow - zero-inertia",
        "The event that used to diverge. Draining furrow, free outflow, inflow cut off at 300 s.",
        _furrow("zero_inertia"),
    ),
    "furrow_fh": (
        "Furrow - full HD",
        "Same furrow under the complete Saint-Venant solve: the reference the simplified "
        "formulation is judged against.",
        _furrow("full_hd"),
    ),
    "border_zi": (
        "Border - zero-inertia",
        "300 cells, cutback hydrograph, free outflow. The case whose ledger used to lose 89 % "
        "of the applied water.",
        _border("zero_inertia"),
    ),
    "border_fh": (
        "Border - full HD",
        "Same border under full HD.",
        _border("full_hd"),
    ),
    "basin_zi": (
        "Basin - zero-inertia",
        "Level, fully enclosed basin. The front used to stop after one cell because a zero bed "
        "slope left nothing to drive it.",
        _basin("zero_inertia"),
    ),
    "basin_fh": (
        "Basin - full HD",
        "Same basin under full HD.",
        _basin("full_hd"),
    ),
}


def bake(key: str, out_root: Path = DATA) -> dict[str, Any]:
    """Run one scenario and write its artifacts. Returns its summary record."""
    label, note, payload = SCENARIOS[key]
    started = time.perf_counter()
    result = run_simulation(SimulationConfig.model_validate(payload))
    wall = time.perf_counter() - started

    directory = out_root / key
    directory.mkdir(parents=True, exist_ok=True)

    storage = float(np.sum(result.setup.section.area(result.depths[-1])) * result.setup.dx)
    summary = result.ledger.summary(storage)

    write_advance_recession(result, directory)
    write_infiltration_profiles(result, directory)
    write_diagnostic(result, directory)
    write_mass_ledger(result, directory, storage)

    cfg = SimulationConfig.model_validate(payload)
    performance = compute_event_performance(result, root_zone_depth=1.0)
    write_performance(performance, directory, cfg)

    # Depth profiles are written here rather than by the shared writer because the
    # dashboard needs the snapshots as a dense matrix; the long-format file is
    # rebuilt from it so the on-disk contract still matches ``sism run``.
    x = np.asarray(result.setup.x, dtype=float)
    depths = np.asarray(result.depths, dtype=float)
    np.save(directory / "depth_matrix.npy", depths)
    np.save(directory / "x.npy", x)
    _write_depth_long(directory, np.asarray(result.times, dtype=float), x, depths)

    advance = np.asarray(result.advance_time, dtype=float)
    recession = np.asarray(result.recession_time, dtype=float)
    record = {
        "key": key,
        "label": label,
        "note": note,
        "regime": payload["regime"],
        "wall_seconds": round(wall, 2),
        "n_cells": int(result.setup.n_cells),
        "dx": float(result.setup.dx),
        "length": float(payload["geometry"]["length"]),
        "width": float(payload["geometry"]["width"]),
        "t_end": float(payload["numerics"]["t_end"]),
        "cutoff_time": float(payload["boundary"]["cutoff_time"]),
        "n_steps": len(result.diagnostics),
        "n_wet": int(np.isfinite(advance).sum()),
        "advance_max": _nan_to_none(np.nanmax(advance) if np.any(np.isfinite(advance)) else np.nan),
        "recession_max": _nan_to_none(
            np.nanmax(recession) if np.any(np.isfinite(recession)) else np.nan
        ),
        "max_depth": float(np.nanmax(depths)),
        "ledger": {k: float(v) for k, v in summary.items()},
        "performance": performance.as_row(),
        "times": [float(t) for t in result.times],
    }
    (directory / "summary.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def _nan_to_none(value: float) -> float | None:
    return None if not np.isfinite(value) else float(value)


def _write_depth_long(
    directory: Path, times: np.ndarray, x: np.ndarray, depths: np.ndarray
) -> None:
    """Write ``depth_profiles.csv`` in the long format the output contract uses."""
    from sism.application.outputs import _write_rows

    rows = [
        (float(t), i, float(x[i]), float(depths[k][i]))
        for k, t in enumerate(times)
        for i in range(x.size)
    ]
    _write_rows(directory / "depth_profiles.csv", ("t_s", "cell", "x_m", "depth_m"), rows)


def main(argv: list[str]) -> int:
    """Bake the requested scenarios (all of them when none are named)."""
    keys = argv or list(SCENARIOS)
    unknown = [k for k in keys if k not in SCENARIOS]
    if unknown:
        print(f"unknown scenario(s): {unknown}; choose from {list(SCENARIOS)}")
        return 2
    index: list[dict[str, Any]] = []
    for key in keys:
        print(f"running {key} ...", flush=True)
        record = bake(key)
        index.append(record)
        print(
            f"  {record['label']}: {record['wall_seconds']} s, "
            f"{record['n_steps']} steps, {record['n_wet']}/{record['n_cells']} cells wet, "
            f"relative_error {record['ledger']['relative_error']:.2e}",
            flush=True,
        )

    # Keep previously baked scenarios in the index when only some were rebuilt.
    existing = DATA / "index.json"
    if existing.is_file() and len(keys) < len(SCENARIOS):
        previous = {r["key"]: r for r in json.loads(existing.read_text(encoding="utf-8"))}
        previous.update({r["key"]: r for r in index})
        index = [previous[k] for k in SCENARIOS if k in previous]
    else:
        index = [
            json.loads((DATA / k / "summary.json").read_text(encoding="utf-8"))
            for k in SCENARIOS
            if (DATA / k / "summary.json").is_file()
        ]

    (DATA / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"wrote {DATA / 'index.json'} ({len(index)} scenarios)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
