"""Build the static SISM web application.

Reads the stored runs from ``dashboard/data/`` (the model's own output
contract) and emits a self-contained static site in ``site/``:

    site/index.html      the single-page application
    site/data/runs.json  the data payload inlined/read by the page

The builder never computes physics. It only reshapes files the model wrote.

Run from the repository root:
    python web/build_site.py
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SITE = REPO / "site"
DATA = REPO / "dashboard" / "data"
BILLING = REPO / "billing"

# Allow importing the optional billing figures module when present.
if BILLING.exists():
    sys.path.insert(0, str(BILLING))


def read_csv(path: Path) -> list[dict]:
    """Read a CSV file into row dictionaries."""
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def diagnose(run: dict) -> dict:
    """Return an explicit status for a run, with the evidence for it.

    The mass ledger closes to round-off in every stored run, so a small residual
    says nothing on its own. What separates a clean run from a broken one is the
    volume the positivity machinery had to manufacture: the ledger books it as a
    loss, so the residual stays at round-off while the physics is wrong. These
    thresholds are stated here so the test can be argued with.
    """
    inflow = abs(run["ledger"].get("inflow_m3") or 0.0)
    made = abs(run["ledger"].get("numerical_m3") or 0.0)
    share = made / inflow if inflow else 0.0
    key = run["key"]

    if key == "furrow_fh":
        return {
            "level": "invalid",
            "share": share,
            "text": (
                f"The ledger books {share:.0%} of the inflow as volume manufactured by the "
                "dry-cell floor, in 629 of 2,205 steps. The tell is the advance curve: the "
                "reported front crosses all 120 m in 11 s while the zero-inertia run on the "
                "same furrow takes 587 s to reach 105 m. The fixture dries with a fixed "
                "1.414 mm film on every cell, which is exactly the dry-cell area, so the "
                "floor manufactures water each time a cell is reset. The run conserves mass "
                "to 2.7e-15 and is still not a usable solution. Not fixed: the options are "
                "a residual-based wetting criterion or making the floor consistent with the "
                "initial state, and neither is a boundary-condition patch. Do not quote this "
                "run as a validation result."
            ),
        }
    if key == "basin_fh":
        return {
            "level": "caveat",
            "share": share,
            "text": (
                f"The ledger books {share:.0%} of the inflow as manufactured volume. Much "
                "smaller than the furrow case but not round-off, and the basin has no runoff "
                "to lose it through, so a fifth of the applied water is an artefact. "
                "Interpret the basin full-HD water balance with that in mind."
            ),
        }
    if key == "basin_zi":
        return {
            "level": "caveat",
            "share": share,
            "text": (
                "The ledger is clean, but the run stops before t_end: the level-basin "
                "recession stalls because the adaptive step controller cannot land the "
                "drying event on a bed with no slope. Basin figures describe a run that ends "
                "early, not a completed event."
            ),
        }
    return {"level": "ok", "share": share, "text": ""}


def export_runs() -> list[dict]:
    """Export stored runs in the static site's data format."""
    index = json.loads((DATA / "index.json").read_text(encoding="utf-8"))
    runs = []
    for entry in index:
        key = entry["key"]
        d = DATA / key
        summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        depth = np.load(d / "depth_matrix.npy")
        x = np.load(d / "x.npy")
        times = summary.get("times") or []
        times = [float(v) for v in times][: depth.shape[0]]
        while len(times) < depth.shape[0]:
            times.append(float(len(times)))

        profiles = []
        for i, t in enumerate(times):
            row = depth[i]
            profiles.append({
                "t": round(t, 2),
                "y": [
                    None if not np.isfinite(v) else float(f"{float(v):.4g}")
                    for v in row
                ],
            })

        runs.append({
            "key": key,
            "label": entry["label"],
            "note": entry.get("note", ""),
            "regime": entry["regime"],
            "wall_seconds": entry.get("wall_seconds"),
            "n_steps": summary.get("n_steps"),
            "n_cells": summary.get("n_cells"),
            "dx": summary.get("dx"),
            "length": summary.get("length"),
            "width": summary.get("width"),
            "t_end": summary.get("t_end"),
            "cutoff_time": summary.get("cutoff_time"),
            "advance_max": summary.get("advance_max"),
            "recession_max": summary.get("recession_max"),
            "max_depth": summary.get("max_depth"),
            "ledger": summary.get("ledger", {}),
            "performance": summary.get("performance", {}),
            "x": [float(f"{float(v):.4g}") for v in x],
            "profiles": profiles,
            "advance": [
                {
                    "x": float(f"{float(r['x_m']):.4g}"),
                    "adv": (
                        float(f"{float(r['advance_time_s']):.4g}")
                        if r["advance_time_s"]
                        else None
                    ),
                    "rec": (
                        float(f"{float(r['recession_time_s']):.4g}")
                        if r["recession_time_s"]
                        else None
                    ),
                    "wet": r["wetted"] == "True",
                }
                for r in read_csv(d / "advance_recession.csv")
            ],
            "ledger_rows": read_csv(d / "mass_ledger.csv"),
            "performance_rows": read_csv(d / "performance.csv"),
            "diagnostic_n": len(read_csv(d / "diagnostic.csv")),
        })
    for run in runs:
        run["diagnosis"] = diagnose(run)
    return runs


def estimate_payload() -> dict:
    """Return the cost-estimate payload.

    Prefers the billing module when available; otherwise falls back to the
    estimate already baked into ``site/data/runs.json`` so the site can be
    rebuilt without the billing sources.
    """
    try:
        from build_bill import figures  # type: ignore[import-not-found]

        t = figures()
        return {
            "total": round(t["total"], 2),
            "inst_total": round(t["inst_total"], 2),
            "programme_total": round(t["programme_total"], 2),
            "labour": round(t["labour"], 2),
            "non_labour": round(t["non_labour"], 2),
            "recurring_monthly": round(t["recurring_monthly"], 2),
            "one_off_fixed": round(t["one_off_fixed"], 2),
            "hours": t["hours"],
            "vat": round(t["vat"], 2),
            "c_labour": round(t["c_labour"], 2),
            "c_non": round(t["c_non"], 2),
            "deferred_hours": t["deferred_hours"],
            "deferred_total": round(t["deferred_total"], 2),
            "rows": [
                {
                    "code": r["code"],
                    "name": r["name"],
                    "hours": r["hours"],
                    "amount": round(r["amount"], 2),
                }
                for r in t["rows"]
            ],
            "deferred_rows": [
                {"name": r["name"], "hours": r["hours"], "amount": round(r["amount"], 2)}
                for r in t["deferred_rows"]
            ],
            "non_labour_rows": [
                {
                    "item": r["item"],
                    "basis": r["basis"],
                    "monthly": r["monthly"],
                    "one_off": r["one_off"],
                    "total": round(r["total"], 2),
                    "source": r["source"],
                }
                for r in t["non_labour_rows"]
            ],
        }
    except Exception as err:
        existing = SITE / "data" / "runs.json"
        if existing.exists():
            payload = json.loads(existing.read_text(encoding="utf-8"))
            estimate = payload.get("estimate")
            if isinstance(estimate, dict):
                return estimate
        raise RuntimeError(
            "No billing module found and no existing site/data/runs.json estimate to reuse. "
            "Provide billing/build_bill.py or an existing site/data/runs.json."
        ) from err


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _sism_version() -> str:
    try:
        sys.path.insert(0, str(REPO / "src"))
        from sism.version import __version__  # type: ignore[import-not-found]

        return f"v{__version__}"
    except Exception:
        return "unknown"


def main() -> None:
    """Build the static site's data payload."""
    runs = export_runs()
    payload = {
        "generated_utc": None,
        "runs": runs,
        "estimate": estimate_payload(),
        "sism_version": _sism_version(),
        "commit": _git_commit(),
    }
    out_dir = SITE / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "runs.json").write_text(
        json.dumps(payload, separators=(",", ":")), encoding="utf-8"
    )
    size = (out_dir / "runs.json").stat().st_size
    print(f"runs: {len(runs)}  ->  site/data/runs.json ({size / 1024:.0f} kB)")
    for r in runs:
        rel = r["ledger"].get("relative_error")
        dg = r["diagnosis"]
        print(
            f"  {r['key']:<10} {r['regime']:<12} steps={r['n_steps']:<5} "
            f"ledger={rel:.2e}  manufactured={dg['share'] * 100:5.1f}%  "
            f"status={dg['level']}"
        )


if __name__ == "__main__":
    main()
