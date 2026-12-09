"""Shared helpers for the SISM dashboard pages.

A Streamlit multi-page app re-executes each page as a fresh script, so anything the
pages share lives here. The only rule this module enforces is the one that matters:
**the UI never computes physics.** Every number a page shows comes from
``run_simulation`` or from a file the model wrote.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DATA = Path(__file__).resolve().parent / "data"

#: Capability declaration of each formulation, mirrored from the solver classes
#: for the *selector only*. The authoritative check is in the run driver, which
#: rejects a pairing it cannot honour; this table exists so the widget can grey
#: out an impossible choice before the user spends time on it. A drift here
#: produces a rejected run, never a wrong one.
SOLVER_CAPABILITIES: dict[str, set[str]] = {
    "full_hd": {"blocked_end", "free_outflow", "basin", "inflow_hydrograph"},
    "zero_inertia": {"blocked_end", "free_outflow", "basin", "inflow_hydrograph"},
    "kinematic_wave": {"free_outflow", "inflow_hydrograph"},
    "volume_balance": {"free_outflow", "inflow_hydrograph"},
}

REGIME_LABEL = {
    "full_hd": "Full hydrodynamic (Saint-Venant)",
    "zero_inertia": "Zero-inertia",
    "kinematic_wave": "Kinematic wave",
    "volume_balance": "Volume balance",
}

DOWNSTREAM_TOKEN = {
    "free_outflow": "free_outflow",
    "blocked": "blocked_end",
    "basin": "basin",
}

REGIME_COLOUR = {
    "zero_inertia": "#c1440e",
    "full_hd": "#1b6ca8",
    "kinematic_wave": "#3f7d20",
    "volume_balance": "#6b4c9a",
}


def page_setup(title: str) -> None:
    """Apply the shared page configuration and header."""
    st.set_page_config(page_title=f"{title} - SISM", page_icon="🌊", layout="wide")


def compatible_regimes(downstream: str, upstream: str) -> list[str]:
    """Return the regimes that can honour a boundary pairing."""
    needed = {DOWNSTREAM_TOKEN[downstream]}
    if upstream in {"hydrograph", "cutback"}:
        needed.add("inflow_hydrograph")
    return [r for r, caps in SOLVER_CAPABILITIES.items() if needed <= caps]


@dataclass(frozen=True)
class RunOutcome:
    """What one dashboard-triggered run produced."""

    ok: bool
    message: str
    directory: Path | None = None
    result: Any = None
    summary: dict[str, float] | None = None
    performance: dict[str, float] | None = None
    error_metrics: dict[str, Any] | None = None
    wall_seconds: float = 0.0


def summarise(result: Any, cfg: Any, root_zone: float) -> tuple[dict[str, float], dict[str, float]]:
    """Return the ledger summary and the performance row for a finished run."""
    from sism.application.outputs import compute_event_performance

    storage = float(np.sum(result.setup.section.area(result.depths[-1])) * result.setup.dx)
    summary = {k: float(v) for k, v in result.ledger.summary(storage).items()}
    performance = compute_event_performance(result, root_zone).as_row()
    del cfg
    return summary, performance


def storage_now(result: Any) -> float:
    """Return the final surface storage volume [m^3] from the state itself.

    Deliberately *not* derived from the ledger: the ledger is the thing being
    checked, so re-deriving storage from ``inflow - infiltration - runoff`` would
    report a perfect balance by construction. On the first run through this UI it
    did exactly that - 1.4e-15 on screen against 2.7e-04 in the file it wrote.
    """
    final = result.depths[-1] if result.n_times else None
    if final is None:
        return 0.0
    return float(np.sum(result.setup.section.area(final)) * result.setup.dx)


def latest_runs(limit: int = 12) -> list[dict[str, Any]]:
    """Return the most recent run folders, newest first, with their manifests."""
    if not RUNS.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for entry in sorted(RUNS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        manifest = entry / "run_manifest.json"
        if not entry.is_dir() or not manifest.is_file():
            continue
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        data["_dir"] = str(entry)
        data["_mtime"] = entry.stat().st_mtime
        found.append(data)
        if len(found) >= limit:
            break
    return found
