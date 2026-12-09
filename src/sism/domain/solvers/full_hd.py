r"""Full hydrodynamic solver: finite-volume Rusanov with SSP-RK2 (Eq. 2.1-2.2).

This is the reference formulation of the thesis. The conservative system

.. math::

    \frac{\partial}{\partial t}
    \begin{bmatrix} A \\ Q \end{bmatrix}
    + \frac{\partial}{\partial x}
    \begin{bmatrix} Q \\ \frac{Q^2}{A} + g I_1 \end{bmatrix}
    = \begin{bmatrix} -i(\tau) P \\ g A (S_0 - S_f) \end{bmatrix}

is advanced with:

* **Space:** cell-centred finite volume, Rusanov interface flux over a
  ghost-cell padded domain so boundary conditions never appear in the loop.
* **Time:** SSP-RK2 by default (``ssp_rk2``), with explicit Euler available to
  reproduce the algorithm exactly as written in thesis Sec. 3.10.4.
* **Split sources:** friction in the advective stages (limited, see
  :mod:`sism.domain.hydraulics.sources`), infiltration as an exact cumulative
  split after the stage (see :mod:`sism.domain.solvers.infiltration_operator`).
* **Positivity:** area floor and velocity ceiling after the stage, and the wet
  fraction from the infiltration split governs opportunity time.

Two implementation details worth stating explicitly
---------------------------------------------------
**Stage bookkeeping.** SSP-RK2 needs two evaluations of the right-hand side per
step. The infiltration split is applied once, *after* the final stage.
Stage-based caching is avoided: the flux calculation is cheap relative to
correctness, and a stale cache is a silent wrong answer.

**Opportunity time.** ``tau`` is advanced by ``dt`` scaled by the wet fraction
that the infiltration operator reports, not by ``dt`` unconditionally. A cell
that dries mid-step must not be credited with a full step of wetting, or the
next step's infiltration demand is over-estimated.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from sism.domain.boundary.base import N_GHOST, pad
from sism.domain.enums import FlowRegime
from sism.domain.hydraulics.flux import rusanov_flux
from sism.domain.hydraulics.positivity import enforce_positivity, wetted_mask
from sism.domain.hydraulics.sources import source_terms
from sism.domain.hydraulics.wave_speeds import GRAVITY
from sism.domain.solvers.base import FloatArray, ModelSetup, StepResult
from sism.domain.solvers.infiltration_operator import split_infiltration
from sism.domain.state import StateVector
from sism.domain.time_integration.cfl import TimeStepControl, cfl_timestep


class FullHydrodynamicSolver:
    """Full Saint-Venant finite-volume solver.

    Attributes
    ----------
    regime
        Always :attr:`FlowRegime.FULL_HD`.
    last_n_friction_limited
        Number of cells where the friction limiter was active in the last step,
        surfaced for diagnostics.
    last_n_deficit_limited
        Number of cells that dried mid-step during infiltration.
    last_dt_control
        The :class:`~sism.domain.time_integration.cfl.TimeStepControl` used in
        the last step.
    """

    regime = FlowRegime.FULL_HD

    def __init__(self) -> None:
        self.last_n_friction_limited = 0
        self.last_n_deficit_limited = 0
        self.last_n_floored = 0
        self.last_n_velocity_limited = 0
        self.last_infiltrated_volume = 0.0
        self.last_dt_control: TimeStepControl | None = None
        self._tau: FloatArray = np.zeros(0, dtype=np.float64)
        self._dt_estimate = 1.0
        self._stage_inflow: list[float] = []
        self._stage_outflow: list[float] = []
        self.last_inflow_volume = 0.0
        self.last_runoff_volume = 0.0
        self.last_floor_volume = 0.0
        self.last_clip_volume = 0.0
        self.last_removed_volume: FloatArray = np.zeros(0, dtype=np.float64)

    # -- protocol -----------------------------------------------------------
    def required_boundary_data(self) -> set[str]:
        """Full HD honours every boundary capability in this study."""
        return {"blocked_end", "free_outflow", "basin", "inflow_hydrograph"}

    def initialise(self, setup: ModelSetup) -> StateVector:
        """Return a dry bed (Eq. 3.88).

        Parameters
        ----------
        setup
            Model setup.
        """
        return StateVector.dry_bed(setup.n_cells, setup.min_area)

    # -- right-hand side ---------------------------------------------------
    def _rhs(
        self, area: FloatArray, discharge: FloatArray, setup: ModelSetup, t: float
    ) -> tuple[FloatArray, FloatArray]:
        """Return ``dA/dt`` and ``dQ/dt`` for the physical cells."""
        n = setup.n_cells
        sec = setup.section

        ap = pad(area, n)
        qp = pad(discharge, n)
        setup.upstream.fill_ghosts(ap, qp, t, n)
        setup.downstream.fill_ghosts(ap, qp, t, n)

        yp = sec.depth(ap)
        f1, f2 = rusanov_flux(
            ap,
            qp,
            sec.first_moment(yp),
            sec.top_width(yp),
            g=GRAVITY,
            min_area=setup.min_area,
        )

        # Let each boundary prescribe its physical face flux. This is what makes
        # the inflow exactly Q_in (no Rusanov diffusion term added to it) and the
        # blocked end exactly zero.
        setup.upstream.prescribe_face_flux(ap, qp, sec.first_moment(yp), f1, f2, t, n, GRAVITY)
        setup.downstream.prescribe_face_flux(ap, qp, sec.first_moment(yp), f1, f2, t, n, GRAVITY)

        lo, hi = N_GHOST, N_GHOST + n
        da = -(f1[lo + 1 : hi + 1] - f1[lo:hi]) / setup.dx
        dq = -(f2[lo + 1 : hi + 1] - f2[lo:hi]) / setup.dx

        self._stage_inflow.append(float(f1[lo]))
        self._stage_outflow.append(float(f1[hi]))

        # Source terms on physical cells only.
        y = sec.depth(area)
        radius = sec.hydraulic_radius(y)
        perimeter = sec.wetted_perimeter(y)
        rate = np.asarray(setup.infiltration.rate(self._tau), dtype=np.float64)
        # A one-step estimate of dt for the friction limiter; the limiter is
        # conservative (it can only reduce friction), so using the CFL step
        # here is safe even when SSP-RK2 uses two half-stages.
        dt_guess = self._dt_estimate
        s1, s2, n_fric = source_terms(
            area,
            discharge,
            radius,
            perimeter,
            rate,
            setup.slope,
            setup.manning_n,
            dt_guess,
            g=GRAVITY,
            min_area=setup.min_area,
        )
        self.last_n_friction_limited = n_fric
        return da + s1, dq + s2

    def next_dt(
        self,
        state: StateVector,
        setup: ModelSetup,
        t: float,
        dt_previous: float | None,
        next_event_time: float,
    ) -> TimeStepControl:
        """Return the gravity-wave Courant step.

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
        return cfl_timestep(
            state.velocity(),
            setup.section.hydraulic_depth(np.maximum(state.area, setup.min_area)),
            dx=setup.dx,
            cfl=setup.cfl,
            dt_previous=dt_previous,
            next_event_time=next_event_time,
            now=t,
            min_dt=1e-6,
        )

    # -- one step ----------------------------------------------------------
    def step(self, state: StateVector, setup: ModelSetup, t: float, dt: float) -> StepResult:
        """Advance one time step.

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        t
            Current time [s].
        dt
            Step to take [s].

        Returns
        -------
        StepResult
            Updated state and step diagnostics.
        """
        self._tau = np.asarray(state.opportunity_time, dtype=np.float64).copy()
        area = np.asarray(state.area, dtype=np.float64).copy()
        discharge = np.asarray(state.discharge, dtype=np.float64).copy()

        self._stage_inflow.clear()
        self._stage_outflow.clear()
        weights: tuple[float, ...]

        if setup.scheme == "euler":
            k1a, k1q = self._rhs(area, discharge, setup, t)
            area = area + dt * k1a
            discharge = discharge + dt * k1q
            weights = (1.0,)
        elif setup.scheme == "ssp_rk2":
            k1a, k1q = self._rhs(area, discharge, setup, t)
            k2a, k2q = self._rhs(area + dt * k1a, discharge + dt * k1q, setup, t + dt)
            area = area + 0.5 * dt * (k1a + k2a)
            discharge = discharge + 0.5 * dt * (k1q + k2q)
            weights = (0.5, 0.5)
        else:  # pragma: no cover - guarded by config validation
            raise ValueError(f"Unknown time scheme: {setup.scheme!r}")

        report = enforce_positivity(
            area, discharge, min_area=setup.min_area, max_velocity=setup.max_velocity
        )
        self.last_n_floored = report.n_floored
        self.last_n_velocity_limited = report.n_velocity_limited
        self.last_floor_volume = report.area_injected * setup.dx

        # Infiltration split, exact in the cumulative curve and positivity-safe.
        y = setup.section.depth(area)
        perimeter = setup.section.wetted_perimeter(y)
        split = split_infiltration(
            area,
            self._tau,
            perimeter,
            setup.infiltration,
            dt,
            setup.dx,
            setup.min_area,
        )
        area = np.maximum(split.area, setup.min_area)
        discharge = np.where(area > setup.min_area, discharge, 0.0)
        self.last_n_deficit_limited = split.n_deficit_limited
        self.last_removed_volume = split.removed_volume
        self.last_clip_volume = self.last_floor_volume
        self.last_infiltrated_volume = split.infiltrated_volume

        # Opportunity time advances only by the wet fraction of the step.
        tau = self._tau + dt * split.effective_wet_fraction

        new_state = StateVector(
            area=area,
            discharge=discharge,
            opportunity_time=tau,
            min_area=setup.min_area,
        )

        # Boundary volumes consistent with the RK weights used above.
        self.last_inflow_volume = dt * sum(
            w * f for w, f in zip(weights, self._stage_inflow, strict=False)
        )
        self.last_runoff_volume = dt * sum(
            w * f for w, f in zip(weights, self._stage_outflow, strict=False)
        )

        control = cfl_timestep(
            new_state.velocity(),
            setup.section.hydraulic_depth(np.maximum(area, setup.min_area)),
            dx=setup.dx,
            cfl=setup.cfl,
            min_dt=1e-6,
        )
        self.last_dt_control = control
        self._dt_estimate = control.dt

        return StepResult(
            state=new_state,
            dt=dt,
            courant=control.courant,
            mass_balance_error=0.0,
            dt_floor_active=control.dt_floor_active,
        )

    # -- helpers -----------------------------------------------------------
    def storage_volume(self, state: StateVector, setup: ModelSetup) -> float:
        """Return the surface storage volume of the domain [m^3].

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        """
        return float(np.sum(state.area) * setup.dx)

    def infiltrated_depth(self, state: StateVector, setup: ModelSetup) -> FloatArray:
        """Return cumulative infiltration depth per cell [m].

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        """
        cumulative: FloatArray = np.asarray(
            setup.infiltration.cumulative(state.opportunity_time), dtype=np.float64
        )
        return cumulative

    def wetted(self, state: StateVector, setup: ModelSetup) -> NDArray[np.bool_]:
        """Return the wet-cell mask.

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        """
        return wetted_mask(state.area, setup.min_area)
