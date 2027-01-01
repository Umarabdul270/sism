r"""Solver contracts: setup, results and the ``Solver`` protocol.

This module defines the *domain-level* description of a simulation, so that the
physics layer never imports the configuration layer. The application layer
converts a validated :class:`~sism.infrastructure.config.SimulationConfig` into a
:class:`ModelSetup` (see ``sism.application.setup``), preserving the dependency
rule of ADR-01.

Design intent
-------------
Four hydraulic formulations are compared in this study under *identical*
boundary conditions. That is only meaningful if they share one interface, so
:class:`Solver` is deliberately narrow:

``initialise``
    Build the initial state (dry bed by default, Eq. 3.88).
``step``
    Advance one time step and report what happened.
``required_boundary_data``
    Declare which boundary capabilities the formulation can honour, so the
    configuration validator can reject combinations a solver would silently
    ignore.

The last point is the scientific guard rail: a volume-balance solver has no
momentum equation and therefore cannot represent a free-draining downstream
boundary. Rather than let it produce a plausible number, it must declare that
limitation and be rejected.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from sism.domain.enums import FlowRegime
from sism.domain.geometry.base import CrossSection
from sism.domain.infiltration.base import InfiltrationModel
from sism.domain.state import StateVector

if TYPE_CHECKING:  # pragma: no cover
    from sism.domain.boundary.base import BoundaryHandler

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ModelSetup:
    """Everything needed to run one event, in domain terms.

    Attributes
    ----------
    section
        Cross-section of the flow domain.
    infiltration
        Selected infiltration model.
    upstream, downstream
        Boundary handlers (ghost-cell fillers).
    inflow
        Callable returning the *prescribed* inflow discharge [m^3/s] at time
        ``t``. It already incorporates cutoff and cutback, so the solver does
        not need to know about event logic.
    n_cells
        Number of physical cells.
    dx
        Cell length [m].
    width
        Plan width of the strip represented by one cell [m]: the furrow spacing
        for a furrow, the bed width for a border or basin. It is what turns a
        per-cell volume into a depth over the field surface, which is the depth
        the performance indicators (Sec. 2.10) are defined on.
    slope
        Bed slope [m/m].
    manning_n
        Manning roughness [s/m^(1/3)].
    cfl
        Target Courant number.
    t_end
        End of simulation [s].
    output_interval
        Snapshot interval [s].
    dt_max
        Optional maximum accepted time step [s].
    min_area, max_velocity, mass_balance_tol
        Numerical controls (Sec. 3.9).
    scheme
        Time integrator: ``"euler"`` or ``"ssp_rk2"``.
    """

    section: CrossSection
    infiltration: InfiltrationModel
    upstream: BoundaryHandler
    downstream: BoundaryHandler
    inflow: Callable[[float], float]
    n_cells: int
    dx: float
    slope: float
    manning_n: float
    cfl: float
    t_end: float
    output_interval: float
    width: float = 1.0
    dt_max: float | None = None
    min_area: float = 1e-6
    max_velocity: float = 5.0
    mass_balance_tol: float = 1e-3
    scheme: str = "ssp_rk2"

    @property
    def length(self) -> float:
        """Length of the simulated run [m]."""
        return self.n_cells * self.dx

    @property
    def x(self) -> FloatArray:
        """Cell-centre coordinates [m]."""
        return np.asarray((np.arange(self.n_cells) + 0.5) * self.dx, dtype=np.float64)


@dataclass(slots=True)
class StepResult:
    """Outcome of one time step.

    Attributes
    ----------
    state
        Updated state vector.
    dt
        Step actually taken [s].
    courant
        Courant number realised [-].
    mass_balance_error
        Relative mass balance error accumulated so far [-].
    dt_floor_active
        True if the step was clipped by the ``min_dt`` floor.
    rejected
        True if the step could not be solved and the state was returned
        unchanged. The runner halves ``dt`` and retries; a solver that accepts an
        unsolved iterate instead would report a converged run that is not one.
    """

    state: StateVector
    dt: float
    courant: float
    mass_balance_error: float
    dt_floor_active: bool = False
    rejected: bool = False


@dataclass(slots=True)
class DiagnosisRow:
    """One row of the per-step diagnostic record (``diagnostic.csv``).

    Attributes
    ----------
    t
        Simulation time at the end of the step [s].
    dt
        Step taken [s].
    courant
        Courant number [-].
    max_velocity
        Largest velocity in the domain [m/s].
    n_wet
        Number of wet cells.
    mass_error
        Relative mass balance error to date [-].
    n_floored
        Cells floored to ``A_min`` during the step.
    n_velocity_limited
        Cells whose discharge was rescaled by the velocity ceiling.
    n_friction_limited
        Cells where the friction limiter was active.
    n_deficit_limited
        Cells that dried mid-step, so infiltration was deficit-limited.
    n_iterations
        Inner iterations used by an implicit solver (zero for explicit solvers).
    """

    t: float
    dt: float
    courant: float
    max_velocity: float
    n_wet: int
    mass_error: float
    n_floored: int = 0
    n_velocity_limited: int = 0
    n_friction_limited: int = 0
    n_deficit_limited: int = 0
    n_iterations: int = 0


@dataclass(slots=True)
class SimulationResult:
    """Complete output of one simulated irrigation event.

    Attributes
    ----------
    setup
        The setup that produced this result.
    times
        Times at which snapshots were stored [s].
    depths
        Array ``(n_times, n_cells)`` of flow depth [m].
    discharges
        Array ``(n_times, n_cells)`` of discharge [m^3/s].
    cumulative_infiltration
        Final cumulative infiltrated **volume** per cell [m^3]. A volume, not a
        depth: intake acts on the wetted perimeter, so a depth would not sum to
        the ledger term. Divide by ``dx * width`` for the depth over the field
        surface (see :meth:`SimulationResult.infiltration_depth`).
    opportunity_time
        Final opportunity time per cell [s].
    advance_time
        Time at which each cell first became wet; ``nan`` if never [s].
    recession_time
        Time at which each cell last became dry after being wet; ``nan`` if
        still wet at the end [s].
    ledger
        Mass balance summary.
    diagnostics
        Per-step diagnostic rows.
    """

    setup: ModelSetup
    times: list[float] = field(default_factory=list)
    depths: FloatArray = field(default_factory=lambda: np.empty((0, 0)))
    discharges: FloatArray = field(default_factory=lambda: np.empty((0, 0)))
    cumulative_infiltration: FloatArray = field(default_factory=lambda: np.empty(0))
    opportunity_time: FloatArray = field(default_factory=lambda: np.empty(0))
    advance_time: FloatArray = field(default_factory=lambda: np.empty(0))
    recession_time: FloatArray = field(default_factory=lambda: np.empty(0))
    ledger: Any = None
    diagnostics: list[DiagnosisRow] = field(default_factory=list)

    @property
    def n_times(self) -> int:
        """Number of stored snapshots."""
        return len(self.times)

    @property
    def cell_area(self) -> float:
        """Plan area represented by one cell [m^2]."""
        return self.setup.dx * self.setup.width

    def infiltration_depth(self) -> FloatArray:
        r"""Return cumulative infiltration as a depth over the field surface [m].

        This is the quantity the performance indicators of Sec. 2.10 are defined
        on, and the one that must be compared with the ledger term:

        .. math::  \sum_i z_i \, \Delta x \, w = V_{inf}
        """
        return np.asarray(self.cumulative_infiltration) / self.cell_area


@runtime_checkable
class Solver(Protocol):
    """Protocol implemented by every hydraulic formulation.

    A solver owns the mapping from a :class:`ModelSetup` to a time-advancing
    operator. It knows nothing about files, plots or the CLI.
    """

    regime: FlowRegime

    def initialise(self, setup: ModelSetup) -> StateVector:
        """Return the initial state (dry bed by default, Eq. 3.88)."""
        ...

    def step(self, state: StateVector, setup: ModelSetup, t: float, dt: float) -> StepResult:
        """Advance one time step."""
        ...

    def required_boundary_data(self) -> set[str]:
        """Return the boundary capabilities this formulation can honour."""
        ...

    def next_dt(
        self,
        state: StateVector,
        setup: ModelSetup,
        t: float,
        dt_previous: float | None,
        next_event_time: float,
    ) -> Any:
        """Return the time step this formulation can take.

        The stability speed differs per formulation - gravity waves for full HD,
        ``dQ/dA`` for the kinematic wave, the surface celerity for zero-inertia,
        nothing for volume balance - so the solver owns it. The controller that
        applies growth damping, event landing and the floor is shared.
        """
        ...
