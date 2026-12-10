r"""Kinematic wave solver (thesis Sec. 3.7.3, Eqs. 3.63-3.71).

The kinematic wave approximation drops the pressure gradient as well as the
inertia terms, leaving a single-valued discharge-area relation

.. math::

    Q = K(A) = \frac{1}{n} A R^{2/3} \sqrt{S_0}  \qquad \text{(Eq. 3.64)}

with the bed slope as the only energy slope. Substituting into continuity gives
a scalar hyperbolic conservation law

.. math::

    \frac{\partial A}{\partial t}
    + \frac{\partial K(A)}{\partial x} = -i(\tau) P  \qquad \text{(Eq. 3.65)}

whose flux is convex, so the Godunov flux reduces to the upwind (donor) flux of
Eqs. 3.68-3.69. The scheme is explicit forward Euler under the wave-speed
Courant limit of Eq. 3.71.

The kinematic exponent
----------------------
The wave speed is :math:`dK/dA = m K / A` with

.. math::

    m = \frac{d \ln K}{d \ln A}
      = 1 + \frac{2}{3}\left(1 - \frac{A}{P}\frac{dP}{dA}\right),

and :math:`dP/dA = (dP/dy) / T`. Both derivatives are taken from the *section*
by central differences rather than assuming a table value. That matters because
this study runs four section families: the classical values ``5/3`` (wide
rectangular) and ``4/3`` (triangular) fall out of the same expression, and
power-law furrows get the exponent their own geometry implies instead of one
borrowed from a neighbouring shape.

What this solver cannot do
--------------------------
A kinematic wave travels downstream only. There is no mechanism to propagate a
backwater or a reflection upstream, so a blocked end is not representable. The
solver therefore declares ``free_outflow`` and not ``blocked_end``, and the
configuration validator rejects the pairing. Producing a plausible number for a
blocked-end furrow would be a scientific error, not a missing feature.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sism.domain._compat import njit
from sism.domain.boundary.base import N_GHOST
from sism.domain.enums import FlowRegime
from sism.domain.geometry.base import CrossSection
from sism.domain.solvers.base import ModelSetup, StepResult
from sism.domain.solvers.common import (
    StepBookkeeping,
    cell_discharges_from_faces,
    finalise_step,
)
from sism.domain.state import StateVector
from sism.domain.time_integration.cfl import TimeStepControl, cfl_timestep, courant_number

FloatArray = NDArray[np.float64]


def kinematic_exponents(section: CrossSection, area: ArrayLike, min_area: float) -> FloatArray:
    """Return the per-cell exponent ``m = d lnK / d lnA``.

    Parameters
    ----------
    section
        Flow cross-section.
    area
        Flow area per cell [m^2].
    min_area
        Dry-cell floor [m^2].

    Returns
    -------
    FloatArray
        Exponents, ``5/3`` in the wide-section limit and ``4/3`` for a
        triangular section.

    Notes
    -----
    ``dP/dA`` is evaluated by a central difference in depth and converted with
    ``dA/dy = T``, so the result is consistent with the geometry layer for every
    section family without a per-family special case.
    """
    a = np.asarray(area, dtype=np.float64)
    y = np.asarray(section.depth(a), dtype=np.float64)
    top = np.asarray(section.top_width(y), dtype=np.float64)
    per = np.asarray(section.wetted_perimeter(y), dtype=np.float64)

    # Central difference of P with respect to y; the step is proportional to the
    # local depth so it stays meaningful from a 1 mm film to a 0.5 m pond.
    h = np.maximum(1e-6 * np.maximum(y, min_area), 1e-9)
    per_plus = np.asarray(section.wetted_perimeter(y + h), dtype=np.float64)
    per_minus = np.asarray(section.wetted_perimeter(np.maximum(y - h, 0.0)), dtype=np.float64)
    dpdy = (per_plus - per_minus) / np.where(y > h, 2.0 * h, np.maximum(h, 1e-12))

    with np.errstate(divide="ignore", invalid="ignore"):
        dpda = np.where(top > 0.0, dpdy / top, 0.0)
        m = 1.0 + (2.0 / 3.0) * (1.0 - a * dpda / np.where(per > 0.0, per, 1.0))

    m = np.where((a > min_area) & (per > 0.0) & (top > 0.0), m, 5.0 / 3.0)
    # The admissible band for Manning conveyance over any section in this study.
    return np.asarray(np.clip(m, 1.0, 2.0), dtype=np.float64)


@njit(cache=True, fastmath=False)
def _conveyance_kernel(
    area: FloatArray,
    perimeter: FloatArray,
    exponent: FloatArray,
    slope: float,
    manning_n: float,
    min_area: float,
) -> tuple[FloatArray, FloatArray]:
    """Return ``(K(A), dK/dA)`` per cell (JIT kernel)."""
    n = area.shape[0]
    k = np.zeros(n)
    speed = np.zeros(n)
    root_s = np.sqrt(slope)
    for i in range(n):
        a = area[i]
        p = perimeter[i]
        if a <= min_area or p <= 0.0:
            continue
        r = a / p
        conveyance = (1.0 / manning_n) * a * r ** (2.0 / 3.0) * root_s
        k[i] = conveyance
        speed[i] = exponent[i] * conveyance / a
    return k, speed


@njit(cache=True, fastmath=False)
def _godunov_upwind(k: FloatArray, speed: FloatArray) -> FloatArray:
    """Return the interface flux for a convex scalar law (Eqs. 3.68-3.69).

    Parameters
    ----------
    k
        Conveyance per cell, length ``n``.
    speed
        Wave speed ``dK/dA`` per cell, length ``n``.

    Returns
    -------
    FloatArray
        Interface fluxes of length ``n + 1``.
    """
    n = k.shape[0]
    faces = np.zeros(n + 1)
    for i in range(n):
        faces[i] = k[i]
    for j in range(1, n):
        # Godunov flux for a convex, increasing flux with K(0) = 0.
        #
        # The Shock speed between states A_L and A_R is
        # ``s = [K(A_L) - K(A_R)] / [A_L - A_R]``, and because K is increasing
        # this is positive *for every pair of states*. The Godunov flux is
        # therefore always ``K(A_L)``: the left cell is the donor, including when
        # the right cell is dry. That is the upwind flux of Eqs. 3.68-3.69.
        #
        # Both plausible-looking alternatives are wrong and both were caught by
        # the mass ledger:
        #   * taking the *faster* side (the usual "upwind" reading) sends water
        #     from a wet cell into a drier one *upstream*, filling the dry cells
        #     behind the front and manufacturing 3.5 m^3 through the dry floor;
        #   * taking ``K(min(A_L, A_R))`` stops the front dead, because K = 0 on
        #     the dry side, so no water ever enters a dry cell.
        faces[j] = k[j - 1]
    # The downstream face is a pure outflow: the last cell is the donor, so its
    # conveyance leaves unchanged (Eq. 3.87). Leaving this face at zero would
    # make the outlet a wall and the tail would accumulate the whole inflow.
    if n > 0:
        faces[n] = k[n - 1]
    return faces


class KinematicWaveSolver:
    """Explicit Godunov/upwind kinematic wave solver.

    Attributes
    ----------
    regime
        Always :attr:`FlowRegime.KINEMATIC_WAVE`.
    """

    regime = FlowRegime.KINEMATIC_WAVE

    def __init__(self) -> None:
        self.last_inflow_volume = 0.0
        self.last_runoff_volume = 0.0
        self.last_infiltrated_volume = 0.0
        self.last_floor_volume = 0.0
        self.last_removed_volume: FloatArray = np.zeros(0, dtype=np.float64)
        self.last_n_floored = 0
        self.last_n_velocity_limited = 0
        self.last_n_deficit_limited = 0
        self.last_n_friction_limited = 0

    def required_boundary_data(self) -> set[str]:
        """Declare that only a free-draining outlet can be represented."""
        return {"free_outflow", "inflow_hydrograph"}

    def initialise(self, setup: ModelSetup) -> StateVector:
        """Return a dry bed (Eq. 3.88).

        Parameters
        ----------
        setup
            Model setup.
        """
        return StateVector.dry_bed(setup.n_cells, setup.min_area)

    def storage_speed(
        self, state: StateVector, setup: ModelSetup, faces: FloatArray, dt: float = 0.0
    ) -> float:
        """Return the fastest cell-emptying/filling rate in the domain [1/s].

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        faces
            Interface discharges for the current state, length ``n + 1``.
        dt
            Candidate step [s], used to credit the cell with the water that will
            arrive during it.

        Returns
        -------
        float
            ``max_i max(|q_{i-1/2}|, |q_{i+1/2}|) / A_i`` over wet cells.

        Notes
        -----
        The wave-speed Courant number is not sufficient for a scalar law on a dry
        bed. A cell at the dry floor can receive - or lose - more water in one
        step than it holds, because the upwind flux is evaluated from the state at
        the *start* of the step. When the inlet closes, the head cell drains at
        ``K(A_0)`` while holding only ``A_0 dx``; if ``dt K(A_0) > A_0 dx`` the
        cell overshoots to a negative area and the floor manufactures water.

        Two details matter and both were found by watching that happen:

        * the bound must use the **interface fluxes**, not the cell-average
          discharge. At cutoff the inlet face is zero while the outlet face still
          carries ``K(A_0)``, so the cell-average ``Q_0`` is half the true drain
          rate and a bound built on it is twice too generous;
        * the bound is taken over the *largest* of a cell's two faces, because
          either one can empty it when the other is shut.

        With ``dt <= CFL * A_i dx / max(|q_in|, |q_out|)`` the update cannot take
        more out of a cell than it holds, so the scheme stays positivity
        preserving without the floor being called on.

        For an **inflow** cell the water it can lose is what it holds plus what
        arrives during the step, so the effective stock is ``A_i dx + dt q_in``.
        Without that term the head cell of a closed-inlet fetch is a genuinely
        infeasible ODE - it must discharge ``K(A_0)`` while receiving nothing -
        and the bound degrades to zero as ``A_0 -> 0``, which is a time-step
        collapse rather than a solution.
        """
        area = np.asarray(state.area, dtype=np.float64)
        n = area.shape[0]
        if n == 0:
            return 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            outflow = np.abs(faces[1 : n + 1])
            inflow = np.abs(faces[:n])
            stock = area * setup.dx
            surplus = inflow * dt
            # Water that can leave the cell this step, and water available to it.
            drain = outflow / np.where(stock + surplus > 0.0, stock + surplus, 1.0)
            fill = inflow / np.where(stock + surplus > 0.0, stock + surplus, 1.0)
        rate = np.maximum(np.where(area > setup.min_area, drain, 0.0), fill)
        return float(np.max(rate)) if rate.size else 0.0

    def wave_speeds(self, area: ArrayLike, setup: ModelSetup) -> FloatArray:
        """Return the per-cell kinematic wave speed ``dK/dA`` [m/s].

        Parameters
        ----------
        area
            Flow area per cell [m^2].
        setup
            Model setup.
        """
        a = np.ascontiguousarray(area, dtype=np.float64)
        y = setup.section.depth(a)
        per = np.ascontiguousarray(setup.section.wetted_perimeter(y), dtype=np.float64)
        m = kinematic_exponents(setup.section, a, setup.min_area)
        _, speed = _conveyance_kernel(
            a, per, m, float(setup.slope), float(setup.manning_n), float(setup.min_area)
        )
        return np.asarray(speed, dtype=np.float64)

    def next_dt(
        self,
        state: StateVector,
        setup: ModelSetup,
        t: float,
        dt_previous: float | None,
        next_event_time: float,
    ) -> TimeStepControl:
        """Return the wave-speed Courant step (Eq. 3.71).

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        t
            Current time [s].
        dt_previous
            Previous step [s], for growth damping.
        next_event_time
            Next event boundary [s].
        """
        speed = self.wave_speeds(state.area, setup)
        lam = float(np.max(speed)) if speed.size else 0.0
        control = cfl_timestep(
            np.zeros(1),
            np.zeros(1),
            dx=setup.dx,
            cfl=setup.cfl,
            dt_previous=dt_previous,
            next_event_time=next_event_time,
            now=t,
            max_speed=lam,
        )
        # Storage condition: a dry cell can only give up or accept so much water
        # per step. Evaluated on the interface fluxes, which are what actually
        # move the water.
        area = np.asarray(state.area, dtype=np.float64)
        y = np.asarray(setup.section.depth(area), dtype=np.float64)
        per = np.ascontiguousarray(setup.section.wetted_perimeter(y), dtype=np.float64)
        m = kinematic_exponents(setup.section, area, setup.min_area)
        k, sp = _conveyance_kernel(
            area, per, m, float(setup.slope), float(setup.manning_n), float(setup.min_area)
        )
        faces = _godunov_upwind(k, sp)
        fill = self.storage_speed(state, setup, faces, control.dt)
        if fill > 0.0:
            storage_dt = setup.cfl / fill
            if storage_dt < control.dt:
                return TimeStepControl(
                    dt=storage_dt,
                    dt_cfl=control.dt_cfl,
                    courant=control.courant,
                    max_wave_speed=control.max_wave_speed,
                    limited_by_event=control.limited_by_event,
                    dt_floor_active=control.dt_floor_active,
                )
        return control

    def step(self, state: StateVector, setup: ModelSetup, t: float, dt: float) -> StepResult:
        """Advance one explicit step.

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        t
            Time at the **start** of the step [s], as the solver protocol
            specifies (``sism.domain.solvers.base.StepResult``).
        dt
            Step to take [s].
        """
        n = setup.n_cells
        area = np.asarray(state.area, dtype=np.float64).copy()
        tau_before = np.asarray(state.opportunity_time, dtype=np.float64).copy()

        y = setup.section.depth(area)
        per = np.ascontiguousarray(setup.section.wetted_perimeter(y), dtype=np.float64)
        m = kinematic_exponents(setup.section, area, setup.min_area)
        k, speed = _conveyance_kernel(
            area, per, m, float(setup.slope), float(setup.manning_n), float(setup.min_area)
        )
        interior = _godunov_upwind(k, speed)

        # Padded face array so the inlet and outlet occupy the same indices as in
        # the full-HD solver (N_GHOST and N_GHOST + n).
        faces = np.zeros(n + 2 * N_GHOST + 1)
        faces[N_GHOST : N_GHOST + n + 1] = interior

        # Inlet: the prescribed hydrograph evaluated at the start of the step,
        # applied unconditionally (Eq. 3.85).
        #
        # After cutoff the inlet face is zero and nothing else is imposed: the
        # profile drains downstream as the kinematic wave allows. A kinematic
        # wave cannot represent a closed inlet draining *backwards* (``K(A)``
        # has no mechanism for holding water upstream), which is why
        # ``blocked_end`` is not declared in ``required_boundary_data``. What it
        # does instead is physically sensible: the wedge drains downstream, the
        # tail recedes first, and the advance/recession curves reflect that.
        faces[N_GHOST] = float(setup.inflow(t))

        # Outlet: pure outflow, so the last interior flux leaves unchanged
        # (Eq. 3.87). Nothing is reflected because nothing can travel upstream.
        faces[N_GHOST + n] = interior[-1]

        lo, hi = N_GHOST, N_GHOST + n
        new_area = area - dt * (faces[lo + 1 : hi + 1] - faces[lo:hi]) / setup.dx

        discharge = cell_discharges_from_faces(faces[lo : hi + 1], n)
        book = finalise_step(setup, new_area, discharge, tau_before, dt)
        book.inflow_volume = dt * float(faces[lo])
        book.runoff_volume = dt * float(faces[hi])
        self._publish(book, setup.dx)

        lam = float(np.max(speed)) if speed.size else 0.0
        return StepResult(
            state=book.state,
            dt=dt,
            courant=courant_number(lam, dt, setup.dx),
            mass_balance_error=0.0,
        )

    def _publish(self, book: StepBookkeeping, dx: float) -> None:
        """Publish step diagnostics for the event runner and ledger."""
        self.last_inflow_volume = book.inflow_volume
        self.last_runoff_volume = book.runoff_volume
        self.last_infiltrated_volume = book.infiltrated_volume
        self.last_floor_volume = book.positivity.area_injected * dx
        self.last_removed_volume = book.removed_volume
        self.last_n_floored = book.positivity.n_floored
        self.last_n_velocity_limited = book.positivity.n_velocity_limited
        self.last_n_deficit_limited = book.n_deficit_limited
