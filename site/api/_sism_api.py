"""Shared helpers for Vercel Python API functions.

These functions are imported by the /api/*.py serverless handlers. They keep the
HTTP layer thin: validate input, call the model, shape JSON.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Deploy from the repository root so the web API and CLI use the same package.
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
_CANONICAL_SRC = _REPO_ROOT / "src"
if not _CANONICAL_SRC.is_dir():
    raise RuntimeError(
        f"Canonical SISM package not found at {_CANONICAL_SRC}; "
        "deploy the web API from the repository root."
    )
if str(_CANONICAL_SRC) not in sys.path:
    sys.path.insert(0, str(_CANONICAL_SRC))
if str(_HERE) not in sys.path:
    sys.path.append(str(_HERE))

import numpy as np
from pydantic import ValidationError

from sism.application.runner import run_simulation
from sism.domain.enums import (
    DownstreamKind,
    FlowRegime,
    InfiltrationKind,
    SectionKind,
    UpstreamKind,
)
from sism.domain.metrics.performance import compute_performance
from sism.domain.solvers.runner import DivergenceError
from sism.infrastructure.config import SimulationConfig

# Safety caps for serverless execution (Vercel hobby timeout is tight).
MAX_CELLS = 500
MAX_T_END_S = 10800.0
MAX_SNAPSHOTS = 200
MAX_COMPARE_REGIMES = 4


def json_response(handler: Any, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, default=_default).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.end_headers()
    handler.wfile.write(body)


def _default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if np.isnan(v) or np.isinf(v):
            return None
        return v
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def read_json_body(handler: Any) -> dict[str, Any]:
    length = int(handler.headers.get("Content-Length", 0) or 0)
    raw = handler.rfile.read(length) if length > 0 else b"{}"
    try:
        data = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON body: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    return data


def parse_config(data: dict[str, Any]) -> SimulationConfig:
    cfg = SimulationConfig.model_validate(data)
    # Web/API safety: block file-referencing inputs (no filesystem access on serverless).
    if cfg.inflow.hydrograph_path:
        raise ValueError(
            "Hydrograph file inputs are not supported in the web runner. Use constant_q or cutback."
        )
    if cfg.infiltration.spatial_field:
        raise ValueError("Spatial infiltration field files are not supported in the web runner.")

    # Serverless safety limits.
    n_cells = round(cfg.geometry.length / cfg.numerics.dx)
    if n_cells > MAX_CELLS:
        raise ValueError(
            f"Grid too large for the web runner ({n_cells} cells). "
            f"Use dx >= {cfg.geometry.length / MAX_CELLS:.4g} m (max {MAX_CELLS} cells)."
        )
    if cfg.numerics.t_end > MAX_T_END_S:
        raise ValueError(f"t_end too large for the web runner (max {MAX_T_END_S:.0f} s).")
    n_snaps = int(cfg.numerics.t_end / cfg.numerics.output_interval) + 1
    if n_snaps > MAX_SNAPSHOTS:
        raise ValueError(
            f"Too many output snapshots ({n_snaps}). "
            f"Increase output_interval (max {MAX_SNAPSHOTS} snapshots)."
        )
    return cfg


def _series(values: np.ndarray) -> list[float | None]:
    out: list[float | None] = []
    for v in values:
        fv = float(v)
        if np.isnan(fv) or np.isinf(fv):
            out.append(None)
        else:
            out.append(round(fv, 8))
    return out


def _downsample_profile(
    x: np.ndarray, y: np.ndarray, max_points: int = 300
) -> dict[str, list[Any]]:
    n = len(x)
    if n <= max_points:
        idx = np.arange(n)
    else:
        idx = np.linspace(0, n - 1, max_points, dtype=int)
        idx = np.unique(idx)
    return {"x": _series(x[idx]), "y": _series(y[idx])}


def result_to_json(result: Any, cfg: SimulationConfig) -> dict[str, Any]:
    setup = result.setup
    x = np.asarray(setup.x)
    depths = np.asarray(result.depths)
    discharges = np.asarray(result.discharges)
    times = [float(t) for t in result.times]

    # Downsample profile points for payload size.
    profile_limit = 250
    depth_profiles = []
    discharge_profiles = []
    for k in range(len(times)):
        depth_profiles.append(
            {"t": round(times[k], 4), **_downsample_profile(x, depths[k], profile_limit)}
        )
        discharge_profiles.append(
            {"t": round(times[k], 4), **_downsample_profile(x, discharges[k], profile_limit)}
        )

    # Advance/recession curves.
    advance = []
    for i in range(setup.n_cells):
        advance.append(
            {
                "cell": i,
                "x_m": round(float(x[i]), 6),
                "advance_time_s": (
                    None
                    if not np.isfinite(result.advance_time[i])
                    else round(float(result.advance_time[i]), 6)
                ),
                "recession_time_s": (
                    None
                    if not np.isfinite(result.recession_time[i])
                    else round(float(result.recession_time[i]), 6)
                ),
                "wetted": bool(np.isfinite(result.advance_time[i])),
            }
        )

    # Final surface storage from the last snapshot (volume = sum(area(y)) * dx).
    from sism.domain.geometry.registry import build_section

    section = build_section(cfg.geometry.section, cfg.geometry.params, cfg.geometry.width)
    final_depth = depths[-1] if len(depths) else np.zeros(setup.n_cells)
    final_area = np.asarray(section.area(final_depth), dtype=np.float64)
    storage_now = float(np.sum(final_area) * setup.dx)
    ledger = result.ledger.summary(storage_now)

    # Performance indicators (thesis Sec. 2.10).
    perf = compute_performance(
        infiltrated=result.infiltration_depth(),
        wetted=np.isfinite(result.advance_time),
        opportunity_time=result.opportunity_time,
        applied=float(result.ledger.inflow),
        tailwater=float(result.ledger.runoff),
        root_zone_depth=0.5,
        cell_area=result.cell_area,
    )
    performance = perf.as_row()

    # Diagnostics (downsample if long).
    diag = result.diagnostics
    if len(diag) > 500:
        step = max(1, len(diag) // 500)
        diag = diag[::step]
    diagnostics = [
        {
            "t_s": r.t,
            "dt_s": r.dt,
            "courant": r.courant,
            "max_velocity_m_s": r.max_velocity,
            "n_wet_cells": r.n_wet,
            "mass_error": r.mass_error,
            "n_floored": r.n_floored,
            "n_velocity_limited": r.n_velocity_limited,
            "n_friction_limited": r.n_friction_limited,
            "n_deficit_limited": r.n_deficit_limited,
            "n_iterations": int(r.n_iterations),
        }
        for r in diag
    ]

    infiltration_depth = _series(result.infiltration_depth())
    opportunity_time = _series(np.asarray(result.opportunity_time))

    return {
        "ok": True,
        "config": {
            "name": cfg.name,
            "regime": cfg.regime.value,
            "section": cfg.geometry.section.value,
            "length_m": cfg.geometry.length,
            "width_m": cfg.geometry.width,
            "slope": cfg.geometry.slope,
            "manning_n": cfg.geometry.manning_n,
            "dx_m": cfg.numerics.dx,
            "n_cells": setup.n_cells,
            "t_end_s": cfg.numerics.t_end,
            "cutoff_time_s": cfg.boundary.cutoff_time,
            "output_interval_s": cfg.numerics.output_interval,
            "dt_max_s": cfg.numerics.dt_max,
            "max_velocity_m_s": cfg.numerics.max_velocity,
        },
        "times_s": [round(t, 6) for t in times],
        "x_m": _series(x),
        "depth_profiles": depth_profiles,
        "discharge_profiles": discharge_profiles,
        "advance_recession": advance,
        "infiltration_depth_m": infiltration_depth,
        "opportunity_time_s": opportunity_time,
        "ledger": {
            k: (round(float(v), 10) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in ledger.items()
        },
        "performance": performance,
        "diagnostics": diagnostics,
        "summary": {
            "n_steps": len(result.diagnostics),
            "n_snapshots": len(times),
            "advance_max_m": max(
                (float(x[i]) for i in range(setup.n_cells) if np.isfinite(result.advance_time[i])),
                default=0.0,
            ),
            "max_depth_m": float(np.max(depths)) if depths.size else 0.0,
            "mass_error": float(ledger.get("relative_error", 0.0)),
            "final_storage_m3": storage_now,
        },
    }


def run_config(data: dict[str, Any]) -> dict[str, Any]:
    cfg = parse_config(data)
    try:
        result = run_simulation(cfg)
    except DivergenceError as exc:
        return {
            "ok": False,
            "error": "divergence",
            "message": str(exc),
            "config_name": cfg.name,
            "regime": cfg.regime.value,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": "runtime_error",
            "message": str(exc),
            "config_name": cfg.name,
            "regime": cfg.regime.value,
        }
    return result_to_json(result, cfg)


def validate_config(data: dict[str, Any]) -> dict[str, Any]:
    try:
        cfg = parse_config(data)
    except ValidationError as exc:
        return {"ok": False, "valid": False, "errors": exc.errors()}
    except ValueError as exc:
        return {"ok": False, "valid": False, "errors": [{"msg": str(exc)}]}
    return {
        "ok": True,
        "valid": True,
        "config": cfg.model_dump(mode="json"),
        "n_cells": round(cfg.geometry.length / cfg.numerics.dx),
    }


def capabilities() -> dict[str, Any]:
    return {
        "ok": True,
        "regimes": [
            {
                "value": r.value,
                "label": {
                    "full_hd": "Full hydrodynamic (Saint-Venant)",
                    "zero_inertia": "Zero-inertia",
                    "kinematic_wave": "Kinematic wave",
                    "volume_balance": "Volume balance",
                }.get(r.value, r.value),
            }
            for r in FlowRegime
        ],
        "sections": [s.value for s in SectionKind],
        "infiltration_models": [m.value for m in InfiltrationKind],
        "upstream_boundaries": [u.value for u in UpstreamKind],
        "downstream_boundaries": [d.value for d in DownstreamKind],
        "limits": {
            "max_cells": MAX_CELLS,
            "max_t_end_s": MAX_T_END_S,
            "max_snapshots": MAX_SNAPSHOTS,
        },
        "defaults": {
            "geometry": {
                "length": 100.0,
                "width": 1.0,
                "slope": 0.002,
                "section": "rectangular",
                "params": {},
                "manning_n": 0.04,
            },
            "infiltration": {
                "kind": "kostiakov_lewis",
                "params": {"k": 2.5e-5, "a": 0.45, "i_s": 4.0e-7},
            },
            "inflow": {"kind": "constant_q", "q_in": 0.002},
            "boundary": {
                "upstream": "constant_q",
                "downstream": "free_outflow",
                "cutoff_time": 1800.0,
            },
            "numerics": {"dx": 2.0, "cfl": 0.4, "t_end": 3600.0, "output_interval": 300.0},
        },
        "notes": [
            "Zero-inertia is not yet reliable on a draining furrow and may stall on a level basin (known S4.1 limitation).",
            "Web runner enforces size/time caps for serverless execution.",
        ],
    }
