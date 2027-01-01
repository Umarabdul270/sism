r"""Volume-balance solver (thesis Sec. 3.7.4, Eqs. 3.72-3.84).

The volume-balance model is the oldest and cheapest of the four formulations: it
solves no differential equation at all. Conservation of mass is applied in
integral form over the wetted length,

.. math::

    Q_{in} t = \bar{A}\, x_f + \int_0^{x_f} Z(\tau(x))\,P\,\mathrm{d}x
    \qquad \text{(Eqs. 3.73-3.74, Lewis-Milne)}

the surface profile is *prescribed* rather than computed, and the advance
trajectory follows from the balance. Nothing here is a momentum statement, which
is why the solver declares neither a blocked end nor a basin: it cannot represent
either, and saying so is more useful than producing a number.

Advance trajectory
------------------
Elliott and Walker's two-point method (Eq. 3.75) assumes

.. math::

    x_f = p\, t^{r}, \qquad \bar{A} = \sigma_y A_0, \qquad
    Z_{avg} = \sigma_z K t^{a}

so that the balance becomes a single algebraic equation for the wetted length.
The shape factors ``sigma_y`` (surface) and ``sigma_z`` (subsurface) account for
the fact that neither the depth nor the opportunity time is uniform behind the
front. Both are supplied by the caller with the classical furrow defaults of
0.77 and ``(1 + a)^{-1}`` respectively, but they are explicit parameters rather
than buried constants: they carry most of the empirical content of the method
and a study that varies them must be able to say so.

What is verified
----------------
The solver is checked against the *integral* it is built on: the cumulative
inflow must equal surface storage plus cumulative infiltration at every step,
because that equality is the method, not an approximation of it. It is also
checked against the full-HD advance curve on the same furrow, which is the
comparison the thesis exists to make - the acceptance criterion in the sprint
plan is agreement in advance time within a few percent, not exactness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sism.domain.enums import FlowRegime
from sism.domain.solvers.base import ModelSetup, StepResult
from sism.domain.state import StateVector
from sism.domain.time_integration.cfl import TimeStepControl, cfl_timestep

FloatArray = NDArray[np.float64]

SURFACE_SHAPE_FACTOR = 0.77
"""Elliott-Walker surface shape factor ``sigma_y`` for furrow advance."""


@dataclass(frozen=True, slots=True)
class AdvancePoint:
    """One point on the volume-balance advance trajectory.

    Attributes
    ----------
    t
        Time since the start of the event [s].
    x
        Wetted length [m].
    upstream_depth
        Normal depth at the inlet [m].
    storage
        Surface storage volume [m^3].
    infiltrated
        Cumulative infiltrated volume [m^3].
    inflow
        Cumulative inflow volume [m^3].
    """

    t: float
    x: float
    upstream_depth: float
    storage: float
    infiltrated: float
    inflow: float


def normal_depth(
    q: float,
    section: object,
    slope: float,
    manning_n: float,
    min_area: float,
) -> float:
    """Return Manning's normal depth for ``q`` by bisection (Eq. 3.84).

    Parameters
    ----------
    q
        Discharge [m^3/s].
    section
        Cross-section; only ``area`` and ``wetted_perimeter`` are required.
    slope
        Bed slope [m/m].
    manning_n
        Manning roughness [s/m^(1/3)].
    min_area
        Dry-cell floor [m^2].

    Returns
    -------
    float
        Normal depth [m]; zero when the discharge or slope vanishes.
    """
    if q <= 0.0 or slope <= 0.0 or manning_n <= 0.0:
        return 0.0
    lo, hi = 1e-9, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        a = float(np.asarray(section.area(mid)).reshape(-1)[0])  # type: ignore[attr-defined]
        p = float(np.asarray(section.wetted_perimeter(mid)).reshape(-1)[0])  # type: ignore[attr-defined]
        if a <= min_area or p <= 0.0:
            lo = mid
            continue
        capacity = (1.0 / manning_n) * a * (a / p) ** (2.0 / 3.0) * np.sqrt(slope)
        if capacity < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class VolumeBalanceSolver:
    """Lewis-Milne volume balance with an Elliott-Walker advance trajectory.

    Parameters
    ----------
    surface_shape_factor
        ``sigma_y``: storage volume behind the front as a fraction of
        ``A_0 x_f``.
    advance_exponent
        ``r`` in ``x_f = p t^r``. ``0.5`` is the classical furrow default from
        Walker & Skogerboe (1987) and is what the two-point method assumes when
        no measured advance data are available.
    max_iterations, tolerance
        Controls for the bisection on the wetted length.

    Attributes
    ----------
    regime
        Always :attr:`FlowRegime.VOLUME_BALANCE`.
    """

    regime = FlowRegime.VOLUME_BALANCE

    def __init__(
        self,
        surface_shape_factor: float = SURFACE_SHAPE_FACTOR,
        advance_exponent: float = 0.5,
        max_iterations: int = 80,
        tolerance: float = 1e-10,
    ) -> None:
        if not 0.0 < surface_shape_factor <= 1.0:
            raise ValueError("surface shape factor must lie in (0, 1]")
        if not 0.0 < advance_exponent <= 1.0:
            raise ValueError("advance exponent must lie in (0, 1]")
        self.surface_shape_factor = float(surface_shape_factor)
        self.advance_exponent = float(advance_exponent)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)
        self.last_inflow_volume = 0.0
        self.last_runoff_volume = 0.0
        self.last_infiltrated_volume = 0.0
        self.last_floor_volume = 0.0
        self.last_removed_depth = np.zeros(0, dtype=np.float64)
        self.last_n_floored = 0
        self.last_n_velocity_limited = 0
        self.last_n_deficit_limited = 0
        self.last_n_friction_limited = 0
        self._last_positive_q = 0.0
        self._reported_inflow = 0.0
        self._reported_infiltrated = 0.0
        self.last_front = 0.0
        self.last_residual = 0.0
        self.last_upstream_depth = 0.0
        self._cumulative_inflow = 0.0
        self._t_integrated = 0.0

    def required_boundary_data(self) -> set[str]:
        """Declare what an integral model can represent.

        No momentum equation means no backwater, no reflection and no ponding:
        only a free-draining outlet at the far end of an advancing front.
        """
        return {"free_outflow", "inflow_hydrograph"}

    def initialise(self, setup: ModelSetup) -> StateVector:
        """Return a dry bed (Eq. 3.88).

        Parameters
        ----------
        setup
            Model setup.
        """
        self._cumulative_inflow = 0.0
        self._t_integrated = 0.0
        self._reported_inflow = 0.0
        self._reported_infiltrated = 0.0
        return StateVector.dry_bed(setup.n_cells, setup.min_area)

    @staticmethod
    def _upstream_area(setup: ModelSetup, depth: float) -> float:
        """Return the inlet flow area, never below the dry-cell floor.

        Parameters
        ----------
        setup
            Model setup.
        depth
            Normal depth at the inlet [m].

        Returns
        -------
        float
            ``max(A(y_n), A_min)`` [m^2]. After cutoff the normal depth is zero,
            and a zero area would put the whole domain below the dry-cell floor;
            the floor is the model's own representation of "no water".
        """
        area = float(np.asarray(setup.section.area(max(depth, 0.0))).reshape(-1)[0])
        return max(area, setup.min_area)

    # -- the balance -------------------------------------------------------
    def cumulative_inflow(self, setup: ModelSetup, t: float) -> float:
        """Return ``int_0^t Q_in dt'`` exactly for the calling sequence used.

        Parameters
        ----------
        setup
            Model setup (supplies the hydrograph callable).
        t
            Time [s].

        Notes
        -----
        The integral is accumulated step by step from ``t_previous`` with the
        trapezoid rule on the hydrograph endpoints. For the constant and cutback
        operators this is *exact* apart from the single step that straddles the
        cutoff, because the integrand is piecewise constant.

        Re-integrating from ``t = 0`` on a fixed grid was tried first and is
        wrong in a way that matters: a 200-interval trapezoid cannot land on the
        cutoff, so the intake was overstated by up to 0.5 %, and it drifted as
        the grid changed with ``t``.
        """
        if t <= self._t_integrated:
            return self._cumulative_inflow
        self._cumulative_inflow += self._integrate_inflow(setup, self._t_integrated, t)
        self._t_integrated = t
        return self._cumulative_inflow

    def _advance_discharge(self, setup: ModelSetup, t: float) -> float:
        """Return the inlet discharge that governs the advance profile.

        Parameters
        ----------
        setup
            Model setup.
        t
            Current time [s].

        Notes
        -----
        During the advance phase this is the instantaneous hydrograph. Once the
        inflow stops it is the last non-zero value, remembered here, because the
        surface profile the model reports is the one the field reached at cutoff.
        """
        q_now = float(setup.inflow(t))
        if q_now > 0.0:
            self._last_positive_q = q_now
        return self._last_positive_q

    @staticmethod
    def _integrate_inflow(setup: ModelSetup, t0: float, t1: float) -> float:
        """Return ``int_{t0}^{t1} Q_in dt'``, resolving discontinuities.

        Parameters
        ----------
        setup
            Model setup.
        t0, t1
            Interval bounds [s].

        Returns
        -------
        float
            Inflow volume over the interval [m^3].

        Notes
        -----
        The hydrograph may be a step (cutoff) or a cutback, so it is not
        continuous over a cell. Plain sampling misses the step by up to one
        sample width - a 200-interval trapezoid overstated the intake by 0.5 % -
        and probing the endpoint is worse, because the cutoff operator is
        left-closed and ``inflow(cutoff) == 0`` while ``inflow(cutoff - eps)`` is
        the full rate.

        The integral is therefore computed by adaptive bisection: wherever the
        integrand differs across a subinterval, that subinterval is halved until
        the step is located to ``1e-9`` of the interval, and the trapezoid is
        exact on everything else. For the operators in use the result is exact to
        round-off, which matters because this integral *is* the left-hand side of
        the Lewis-Milne balance.
        """
        if t1 <= t0:
            return 0.0

        def integrate(a: float, b: float, qa: float, qb: float, depth: int) -> float:
            if abs(qb - qa) < 1e-12 or depth >= 60 or (b - a) < 1e-9 * max(b, 1.0):
                return 0.5 * (qa + qb) * (b - a)
            mid = 0.5 * (a + b)
            qm = float(setup.inflow(mid))
            return integrate(a, mid, qa, qm, depth + 1) + integrate(mid, b, qm, qb, depth + 1)

        q0 = float(setup.inflow(t0))
        q1 = float(setup.inflow(t1))
        return integrate(t0, t1, q0, q1, 0)

    def balance_terms(
        self, setup: ModelSetup, x_f: float, t: float, upstream_depth: float
    ) -> tuple[float, float]:
        """Return ``(storage, infiltrated)`` volume for a wetted length.

        Parameters
        ----------
        setup
            Model setup.
        x_f
            Wetted length [m].
        t
            Current time [s].
        upstream_depth
            Normal depth at the inlet [m].

        Returns
        -------
        tuple of float
            Surface storage and cumulative infiltration volumes [m^3].
        """
        if x_f <= 0.0:
            return 0.0, 0.0
        a0 = float(np.asarray(setup.section.area(upstream_depth)).reshape(-1)[0])
        perimeter = float(np.asarray(setup.section.wetted_perimeter(upstream_depth)).reshape(-1)[0])
        storage = self.surface_shape_factor * a0 * x_f

        # Subsurface: integrate Z(tau) along the wetted length assuming uniform
        # advance, tau(x) = t (1 - x/x_f). Twenty Gauss-Legendre nodes resolve
        # the integrable singularity of the Kostiakov curve at tau -> 0 while
        # costing a fraction of a cell-by-cell sum.
        nodes, weights = np.polynomial.legendre.leggauss(20)
        xi = 0.5 * (nodes + 1.0)
        w = 0.5 * weights
        tau = np.maximum(t * (1.0 - xi), 0.0)
        if hasattr(setup.infiltration, "cumulative_along"):
            # The quadrature coordinate is distance behind the advancing front;
            # pair it with the same opportunity time so a spatial soil field is
            # integrated, not averaged into a misleading single multiplier.
            z = np.asarray(
                setup.infiltration.cumulative_along(xi * x_f, tau),
                dtype=np.float64,
            )
        else:
            z = np.asarray(setup.infiltration.cumulative(tau), dtype=np.float64)
        infiltrated = float(np.sum(w * z)) * perimeter * x_f
        return storage, infiltrated

    def solve_front(self, setup: ModelSetup, t: float) -> AdvancePoint:
        """Return the wetted length that closes the volume balance at ``t``.

        Parameters
        ----------
        setup
            Model setup.
        t
            Current time [s].

        Returns
        -------
        AdvancePoint
            The advance state, including the residual of the balance.

        Raises
        ------
        RuntimeError
            If the bracket fails, which would mean the assumed trajectory is
            incompatible with the infiltration curve rather than merely slow.
        """
        inflow = self.cumulative_inflow(setup, t)
        # The Lewis-Milne balance describes the *advance* phase. After cutoff the
        # hydrograph is zero, and taking the inlet depth from it would collapse
        # the surface profile to nothing - the model would claim the furrow
        # emptied instantly. The advance-phase discharge is therefore retained so
        # that the reported profile keeps the depth the field actually reached.
        q_advance = self._advance_discharge(setup, t)
        depth = normal_depth(q_advance, setup.section, setup.slope, setup.manning_n, setup.min_area)

        if inflow <= 0.0:
            return AdvancePoint(t, 0.0, depth, 0.0, 0.0, 0.0)

        lo, hi = 0.0, setup.length
        # The physically admissible limit: no more water on the surface than the
        # inflow, with the shape factor taking the rest.
        a0 = self._upstream_area(setup, depth)
        if a0 > 0.0:
            hi = min(hi, inflow / (self.surface_shape_factor * a0))

        def residual(x: float) -> float:
            storage, infil = self.balance_terms(setup, x, t, depth)
            return storage + infil - inflow

        if residual(hi) < 0.0:
            # The front reaches the end of the field and the balance closes by
            # runoff; this model reports the full length and lets the caller see
            # the surplus rather than pretending the field is longer.
            front = float(setup.length)
            storage, infil = self.balance_terms(setup, front, t, depth)
            return AdvancePoint(t, front, depth, storage, infil, inflow)

        for _ in range(self.max_iterations):
            mid = 0.5 * (lo + hi)
            if residual(mid) < 0.0:
                lo = mid
            else:
                hi = mid
            if hi - lo <= self.tolerance * max(setup.length, 1.0):
                break
        front = 0.5 * (lo + hi)
        storage, infil = self.balance_terms(setup, front, t, depth)
        return AdvancePoint(t, front, depth, storage, infil, inflow)

    # -- the solver protocol ----------------------------------------------
    def step(self, state: StateVector, setup: ModelSetup, t: float, dt: float) -> StepResult:
        """Advance one step by re-solving the integral balance.

        Parameters
        ----------
        state
            Current state (used only for opportunity time).
        setup
            Model setup.
        t
            Current time at the *end* of the step [s].
        dt
            Step taken [s].

        Returns
        -------
        StepResult
            State with area ``A_0`` over the wetted length and the dry floor
            beyond it, so that the shared advance/recession machinery sees the
            front without a special case.
        """
        point = self.solve_front(setup, t)
        self.last_front = point.x
        self.last_upstream_depth = point.upstream_depth
        self.last_residual = point.storage + point.infiltrated - point.inflow

        n = setup.n_cells
        area = np.full(n, setup.min_area, dtype=np.float64)
        x_centres = setup.x
        wet = x_centres <= point.x + 0.5 * setup.dx
        if np.any(wet):
            # The state array must *represent* the shape the balance assumed, not
            # a uniform slab of A_0. A slab puts ``A_0 x_f`` on the surface where
            # the model claims ``sigma_y A_0 x_f``, so the storage the runner
            # integrates from the state disagrees with the storage the balance
            # used and the ledger cannot close.
            #
            # The profile written here is the linear one whose mean is exactly
            # ``sigma_y``: ``g(xi) = 2 sigma_y (1 - xi)`` - full depth at the
            # inlet falling to nothing at the front. That is the advancing wedge
            # the surface shape factor describes.
            a0 = self._upstream_area(setup, point.upstream_depth)
            xi = np.clip(x_centres / max(point.x, setup.dx), 0.0, 1.0)
            profile = 2.0 * self.surface_shape_factor * (1.0 - xi)
            area[wet] = np.maximum(a0 * profile[wet], setup.min_area)

        # Infiltration volume for the step is the increment of the integral the
        # *balance* itself used, not a residual between inflow and storage: the
        # residual is contaminated by the storage the state grid cannot represent
        # exactly (the wedge is written on a cell grid, so the integrated state
        # differs from ``sigma_y A_0 x_f`` by up to half a cell), and booking that
        # difference as infiltration inflates the ledger term without bound.
        infiltration_step = max(point.infiltrated - self._reported_infiltrated, 0.0)
        self._reported_infiltrated = point.infiltrated

        # The step's inflow volume is the increment of the cumulative integral.
        # ``point.inflow`` already *is* the cumulative volume at ``t`` (it comes
        # from ``cumulative_inflow``), so the increment has to be taken against
        # the value stored from the previous step - comparing it with the
        # accumulator after it has been advanced reads zero every time.
        volume_in_step = max(point.inflow - self._reported_inflow, 0.0)
        self._reported_inflow = point.inflow

        discharge = np.zeros(n, dtype=np.float64)
        discharge[wet] = float(setup.inflow(t))

        self.last_inflow_volume = volume_in_step
        self.last_runoff_volume = 0.0
        self.last_infiltrated_volume = infiltration_step
        self.last_removed_depth = np.zeros(n, dtype=np.float64)
        self.last_n_floored = 0
        self.last_n_velocity_limited = 0
        self.last_n_deficit_limited = 0
        self.last_floor_volume = 0.0

        tau = np.asarray(state.opportunity_time, dtype=np.float64) + dt * wet
        new_state = StateVector(
            area=area, discharge=discharge, opportunity_time=tau, min_area=setup.min_area
        )
        return StepResult(
            state=new_state,
            dt=dt,
            courant=0.0,
            mass_balance_error=0.0,
        )

    def next_dt(
        self,
        state: StateVector,
        setup: ModelSetup,
        t: float,
        dt_previous: float | None,
        next_event_time: float,
    ) -> TimeStepControl:
        """Return a step limited only by the event and a growth cap.

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        t
            Current time [s].
        dt_previous
            Previous step [s].
        next_event_time
            Next event boundary [s].
        """
        del state
        return cfl_timestep(
            np.zeros(1),
            np.zeros(1),
            dx=setup.dx,
            cfl=setup.cfl,
            dt_previous=dt_previous,
            next_event_time=next_event_time,
            now=t,
            max_speed=0.0,
        )


def solve_advance_curve(setup: ModelSetup, times: ArrayLike) -> list[AdvancePoint]:
    """Return the advance trajectory at each requested time.

    Parameters
    ----------
    setup
        Model setup.
    times
        Times at which to evaluate the trajectory [s].
    """
    solver = VolumeBalanceSolver()
    return [solver.solve_front(setup, float(t)) for t in np.asarray(times, dtype=np.float64)]
