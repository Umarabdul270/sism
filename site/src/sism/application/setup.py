"""Translate a validated configuration into domain objects.

This is the only place where the configuration layer (pydantic, enums, file
paths) meets the domain layer (geometry, infiltration, boundaries). Keeping the
translation here preserves ADR-01: the physics never imports the config.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from sism.domain.boundary.base import (
    BasinBoundary,
    BoundaryHandler,
    DownstreamBlocked,
    DownstreamZeroGradient,
    UpstreamSource,
)
from sism.domain.enums import DownstreamKind, FlowRegime, UpstreamKind
from sism.domain.geometry.registry import build_section
from sism.domain.infiltration.registry import build_infiltration
from sism.domain.solvers.base import ModelSetup, Solver
from sism.domain.solvers.full_hd import FullHydrodynamicSolver
from sism.domain.solvers.kinematic import KinematicWaveSolver
from sism.domain.solvers.volume_balance import VolumeBalanceSolver
from sism.domain.solvers.zero_inertia import ZeroInertiaSolver
from sism.infrastructure.config import SimulationConfig


def build_inflow_function(cfg: SimulationConfig) -> Callable[[float], float]:
    """Return the prescribed inflow discharge as a function of time.

    The returned callable already applies cutoff and cutback, so the solver
    never needs to know about event logic.

    Parameters
    ----------
    cfg
        Validated simulation configuration.

    Returns
    -------
    callable
        ``f(t) -> Q_in`` in m^3/s.
    """
    inflow = cfg.inflow
    cutoff = cfg.boundary.cutoff_time
    q_in = inflow.q_in

    if inflow.kind is UpstreamKind.CONSTANT_Q:

        def constant(t: float) -> float:
            return q_in if t < cutoff else 0.0

        return constant

    if inflow.kind is UpstreamKind.CUTBACK:
        cutback_time = inflow.cutback_time
        factor = inflow.cutback_factor
        assert cutback_time is not None and factor is not None  # validated

        def cutback(t: float) -> float:
            if t >= cutoff:
                return 0.0
            if t < cutback_time:
                return q_in
            return q_in * factor

        return cutback

    # Hydrograph: the measured series is resampled linearly (the loader is part
    # of sprint S5; until then a hydrograph must be supplied via the CDS path).
    path = inflow.hydrograph_path
    if path is None:  # pragma: no cover - validated
        raise ValueError("HYDROGRAPH inflow requires a path")
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    t_series = np.ascontiguousarray(data[:, 0], dtype=np.float64)
    q_series = np.ascontiguousarray(data[:, 1], dtype=np.float64)

    def hydrograph(t: float) -> float:
        if t >= cutoff:
            return 0.0
        return float(np.interp(t, t_series, q_series, left=q_series[0], right=0.0))

    return hydrograph


def build_boundaries(cfg: SimulationConfig) -> tuple[BoundaryHandler, BoundaryHandler]:
    """Return the upstream and downstream handlers for a configuration.

    Parameters
    ----------
    cfg
        Validated simulation configuration.
    """
    inflow_fn = build_inflow_function(cfg)
    upstream = UpstreamSource(
        inflow_fn,
        min_area=cfg.numerics.min_area,
        section=build_section(cfg.geometry.section, cfg.geometry.params, cfg.geometry.width),
        width=cfg.geometry.width,
        slope=cfg.geometry.slope,
        manning_n=cfg.geometry.manning_n,
    )

    downstream_kind = cfg.boundary.downstream
    if downstream_kind is DownstreamKind.BLOCKED:
        downstream: BoundaryHandler = DownstreamBlocked()
    elif downstream_kind is DownstreamKind.FREE_OUTFLOW:
        downstream = DownstreamZeroGradient()
    elif downstream_kind is DownstreamKind.BASIN:
        downstream = BasinBoundary()
    else:  # pragma: no cover - enum is closed
        raise ValueError(f"Unsupported downstream condition: {downstream_kind!r}")
    return upstream, downstream


def build_setup(cfg: SimulationConfig) -> ModelSetup:
    """Return the domain-level setup for a validated configuration.

    Parameters
    ----------
    cfg
        Validated simulation configuration.

    Returns
    -------
    ModelSetup
        Everything the solver needs, in domain terms.
    """
    section = build_section(cfg.geometry.section, cfg.geometry.params, cfg.geometry.width)
    infiltration = build_infiltration(cfg.infiltration.kind, cfg.infiltration.params)
    upstream, downstream = build_boundaries(cfg)

    return ModelSetup(
        section=section,
        infiltration=infiltration,
        upstream=upstream,
        downstream=downstream,
        inflow=build_inflow_function(cfg),
        n_cells=cfg.n_cells,
        dx=cfg.numerics.dx,
        width=cfg.geometry.width,
        slope=cfg.geometry.slope,
        manning_n=cfg.geometry.manning_n,
        cfl=cfg.numerics.cfl,
        t_end=cfg.numerics.t_end,
        output_interval=cfg.numerics.output_interval,
        min_area=cfg.numerics.min_area,
        max_velocity=cfg.numerics.max_velocity,
        mass_balance_tol=cfg.numerics.mass_balance_tol,
        scheme=cfg.numerics.scheme,
    )


def build_solver(regime: FlowRegime) -> Solver:
    """Return the solver for a flow regime.

    Parameters
    ----------
    regime
        Requested formulation.

    Returns
    -------
    Solver
        The formulation selected. All four regimes of the comparison study are
        available.

    Raises
    ------
    ValueError
        For a regime outside the documented set.
    """
    if regime is FlowRegime.FULL_HD:
        return FullHydrodynamicSolver()
    if regime is FlowRegime.ZERO_INERTIA:
        return ZeroInertiaSolver()
    if regime is FlowRegime.KINEMATIC_WAVE:
        return KinematicWaveSolver()
    if regime is FlowRegime.VOLUME_BALANCE:
        return VolumeBalanceSolver()
    raise ValueError(f"Unsupported flow regime: {regime!r}")
