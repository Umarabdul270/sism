"""Application-level run orchestration with provenance.

Wraps the domain event driver, producing a run directory containing the
manifest and (in sprint S5) the six output files.
"""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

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
