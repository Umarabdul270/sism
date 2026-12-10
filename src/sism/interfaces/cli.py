"""Command-line interface for SISM.

Commands
--------
``sism version``
    Report the package version and the versions of the numerical libraries.
``sism info``
    Show the modelling capability space (sections, infiltration models,
    flow regimes, boundary conditions).
``sism validate CONFIG``
    Parse and validate a TOML scenario file without running it. This is the
    fast fail path used in CI and before long sweeps.
``sism run CONFIG``
    Execute one simulation event (wired up in sprint S5).

The CLI is a thin adapter: it parses arguments, calls the application layer,
and formats results. No physics lives here (ADR-01).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated
from uuid import uuid4

import numpy as np
import typer

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

from sism.domain.enums import (
    DownstreamKind,
    FlowRegime,
    InfiltrationKind,
    SectionKind,
    UpstreamKind,
)
from sism.infrastructure.config import SimulationConfig
from sism.infrastructure.logging_conf import configure_logging, get_logger
from sism.version import __version__

if TYPE_CHECKING:  # pragma: no cover
    from sism.application.observed import ObservedSeries
    from sism.domain.metrics.performance import FitMetrics, IrrigationPerformance
    from sism.domain.solvers.base import SimulationResult

app = typer.Typer(
    name="sism",
    help="SISM - field-scale surface irrigation simulation model.",
    no_args_is_help=True,
    add_completion=False,
)

log = get_logger(__name__)


@app.command()
def version() -> None:
    """Report the SISM version and the numerical library versions."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    typer.echo(f"sism {__version__}")
    typer.echo(f"python {sys.version.split()[0]}")
    for lib in ("numpy", "scipy", "pandas", "matplotlib", "numba"):
        try:
            typer.echo(f"{lib} {pkg_version(lib)}")
        except PackageNotFoundError:  # pragma: no cover
            typer.echo(f"{lib} not installed")


@app.command()
def info() -> None:
    """Show the modelling capability space."""
    groups = {
        "sections": SectionKind,
        "infiltration": InfiltrationKind,
        "flow_regimes": FlowRegime,
        "upstream": UpstreamKind,
        "downstream": DownstreamKind,
    }
    for label, enum_cls in groups.items():
        members = ", ".join(m.value for m in enum_cls)
        typer.echo(f"{label:14s} {members}")


@app.command()
def validate(
    config: Annotated[Path, typer.Argument(help="Path to a scenario TOML file")],
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress the summary")] = False,
) -> None:
    """Validate a scenario file and report the resolved configuration."""
    configure_logging("WARNING")
    if not config.exists():
        typer.echo(f"error: no such file: {config}", err=True)
        raise typer.Exit(code=2)

    try:
        payload = tomllib.loads(config.read_text(encoding="utf-8"))
        cfg = SimulationConfig.model_validate(payload)
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        typer.echo(f"error: invalid configuration: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if quiet:
        return
    typer.echo(f"valid: {cfg.name}")
    typer.echo(f"  regime     {cfg.regime.value}")
    typer.echo(f"  section    {cfg.geometry.section.value}")
    typer.echo(f"  cells      {cfg.n_cells} (dx = {cfg.numerics.dx} m)")
    typer.echo(f"  infiltration {cfg.infiltration.kind.value}")
    typer.echo(f"  downstream {cfg.boundary.downstream.value}")
    typer.echo(json.dumps({"config_digest": _digest(cfg)}, indent=2))


def _digest(cfg: SimulationConfig) -> str:
    """Return the reproducibility digest of a validated configuration."""
    from sism.infrastructure.manifest import config_digest

    return config_digest(cfg.model_dump(mode="json"))


@app.command()
def run(
    config: Annotated[Path, typer.Argument(help="Scenario TOML file or field-data folder")],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output directory (default: runs/<name>-<id>)"),
    ] = None,
    observed: Annotated[
        Path | None,
        typer.Option("--observed", help="CSV of observed advance/recession for error metrics"),
    ] = None,
    root_zone: Annotated[
        float,
        typer.Option("--root-zone", help="Effective root-zone depth [m] for AE/DP"),
    ] = 0.5,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress the summary")] = False,
) -> None:
    """Run one irrigation event and write the output contract.

    ``CONFIG`` may be a scenario ``.toml`` file or a directory holding the five
    field-data CSVs (``geometry.csv``, ``infiltration.csv``, ``inflow.csv``,
    ``boundary.csv``, ``control.csv``).

    The exit code distinguishes the three failure modes the caller cares about:
    ``0`` converged and the balance closed, ``1`` the run completed but the mass
    balance is outside tolerance (a numerical defect, not a user error), ``2``
    the input was rejected or a path does not exist, ``3`` the formulation
    diverged. The last code exists because a diverged run must not be mistaken
    for a slow one or for a successful one: it produces no output files at all.
    """
    configure_logging("ERROR" if quiet else "INFO")

    cfg = _load_config(config)
    if cfg is None:
        raise typer.Exit(code=2)

    from sism.application.observed import read_observations

    observed_series = None
    if observed is not None:
        try:
            observed_series = read_observations(observed)
        except (OSError, ValueError) as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(code=2) from exc

    from sism.application.outputs import compute_event_performance, write_all
    from sism.application.runner import run_simulation
    from sism.domain.solvers.runner import DivergenceError
    from sism.infrastructure.manifest import build_manifest, write_manifest

    try:
        result = run_simulation(cfg)
    except DivergenceError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=3) from exc
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    directory = out if out is not None else Path("runs") / f"{cfg.name}-{uuid4().hex[:8]}"
    final_depth = result.depths[-1] if result.n_times else None
    storage_now = (
        float(np.sum(result.setup.section.area(final_depth)) * result.setup.dx)
        if final_depth is not None
        else 0.0
    )

    error_metrics = None
    if observed_series is not None:
        error_metrics = observed_error_metrics(result, observed_series)

    written = write_all(
        result,
        directory,
        cfg=cfg,
        root_zone_depth=root_zone,
        error_metrics=error_metrics,
        storage_now=storage_now,
    )
    manifest = build_manifest(cfg.model_dump(mode="json"), run_id=directory.name)
    write_manifest(manifest, directory)

    summary = result.ledger.summary(storage_now)
    closed = result.ledger.is_closed(storage_now, cfg.numerics.mass_balance_tol)

    if not quiet:
        performance = compute_event_performance(result, root_zone)
        _report(result, summary, performance, written, directory, cfg)

    raise typer.Exit(code=0 if closed else 1)


def _load_config(path: Path) -> SimulationConfig | None:
    """Return the configuration named by ``path`` (TOML file or CSV folder).

    Parameters
    ----------
    path
        Scenario file or field-data directory.

    Returns
    -------
    SimulationConfig or None
        The configuration, or ``None`` after reporting a user error.
    """
    from sism.infrastructure.inputs import InputError, build_config_from_directory

    if path.is_dir():
        try:
            return build_config_from_directory(path)
        except InputError as exc:
            typer.echo(f"error: {exc}", err=True)
            return None

    if not path.exists():
        typer.echo(f"error: no such file: {path}", err=True)
        return None

    try:
        cfg = SimulationConfig.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (tomllib.TOMLDecodeError, ValueError) as exc:
        typer.echo(f"error: invalid configuration: {exc}", err=True)
        return None

    # A hydrograph path in the TOML is relative to that file, not to the shell's
    # working directory - otherwise a scenario runs differently depending on
    # where the user happens to stand.
    hydro = cfg.inflow.hydrograph_path
    if hydro is not None and not Path(hydro).is_absolute():
        resolved = (path.parent / hydro).resolve()
        if resolved.exists():
            cfg = cfg.model_copy(
                update={"inflow": cfg.inflow.model_copy(update={"hydrograph_path": str(resolved)})}
            )
    return cfg


def observed_error_metrics(
    result: SimulationResult, observed: ObservedSeries
) -> dict[str, FitMetrics]:
    """Pair simulated advance/recession with observations and fit statistics.

    Parameters
    ----------
    result
        Completed simulation.
    observed
        Observed distances and times.

    Returns
    -------
    dict of str to FitMetrics
        One entry per series present in the observations.
    """
    from sism.application.observed import compare

    return compare(result, observed)


def _report(
    result: SimulationResult,
    summary: dict[str, float],
    performance: IrrigationPerformance,
    written: dict[str, Path],
    directory: Path,
    cfg: SimulationConfig,
) -> None:
    """Print the run summary to stdout."""
    n_wet = int(np.sum(np.isfinite(result.advance_time)))
    adv = result.advance_time[np.isfinite(result.advance_time)]
    typer.echo(f"event      {cfg.name} ({cfg.regime.value})")
    typer.echo(f"steps      {len(result.diagnostics)}")
    typer.echo(f"snapshots  {result.n_times}")
    typer.echo(
        f"wetted     {n_wet}/{result.setup.n_cells} cells"
        + (f", advance {adv.max():.0f} s" if adv.size else "")
    )
    typer.echo(f"inflow     {summary['inflow_m3']:.6f} m3")
    typer.echo(f"infiltrated {summary['infiltrated_m3']:.6f} m3")
    typer.echo(f"runoff     {summary['runoff_m3']:.6f} m3")
    typer.echo(
        f"balance    residual {summary['residual_m3']:+.3e} m3 "
        f"(relative {summary['relative_error']:.3e}, tol {cfg.numerics.mass_balance_tol:g})"
    )
    typer.echo(f"AE         {performance.application_efficiency:.3f}")
    typer.echo(f"DU         {performance.distribution_uniformity:.3f}")
    typer.echo(f"DP         {performance.deep_percolation_fraction:.3f}")
    typer.echo(f"TL         {performance.tailwater_fraction:.3f}")
    typer.echo(f"output     {directory}")
    typer.echo(f"files      {', '.join(sorted(p.name for p in written.values()))}")


if __name__ == "__main__":  # pragma: no cover
    app()
