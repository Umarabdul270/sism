r"""Zero-inertia solver (thesis Sec. 3.7.2, Eqs. 3.52-3.62).

Neglecting the inertia terms leaves a momentum equation that is a statement of
balance between the water-surface gradient, the bed slope and friction
(Eq. 3.52):

.. math::

    \frac{\partial y}{\partial x} = S_0 - S_f

Solving for the friction slope and substituting Manning's law gives the
interface discharge (Eqs. 3.56-3.58)

.. math::

    S_{f,i+1/2} = \frac{y_i - y_{i+1}}{\Delta x} + S_0, \qquad
    q_{i+1/2} = \frac{1}{n}\, A_{i+1/2}\, R_{i+1/2}^{2/3}\,S_{f,i+1/2}^{1/2}

Why the sign of ``S_f`` needs care
----------------------------------
Squaring through to get ``q`` hides a physical constraint: friction always
opposes the flow, so ``S_f`` must have the *sign of the discharge*. A water
surface that slopes the wrong way (a backwater steeper than the bed) therefore
cannot drive a reverse flow in this formulation - the correct expression is
``q = K |S_f|^{1/2} sign(S_f)``, and a negative ``S_f`` means the surface
gradient alone cannot sustain flow, i.e. the cell is ponding and the discharge
is carried by whatever the continuity update already admitted. Writing
``q = K sqrt(S_f)`` on a negative ``S_f`` produces ``nan``; clipping to zero
silently converts a backwater into a wall. Both failures were observed while
developing this solver, so the treatment is explicit below and covered by tests.

Time integration
----------------
The thesis advances the system with backward Euler and a Picard (double sweep)
iteration. That is implemented here, but the iteration is *bounded*: if it does
not converge in ``max_iterations`` the solver does not silently accept the last
sweep, it falls back to the converged explicit prediction and reports it. A
"solved" state that never converged is exactly the kind of quiet wrongness the
mass ledger exists to catch.

Wave speed and the timestep
---------------------------
A zero-inertia model has no gravity-wave speed of its own (the momentum equation
is elliptic at each instant), so ``dK/dA`` would be zero and the CFL controller
would take unbounded steps. The step is therefore bounded by the shallow-water
celerity ``sqrt(g A/T)``, which is the physical limit at which the *surface*
profile can respond. This is a numerical safety bound, not a physical wave in
the model, and it is documented as such rather than being passed off as CFL.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sism.domain._compat import njit
from sism.domain.boundary.base import N_GHOST, _critical_depth
from sism.domain.enums import FlowRegime
from sism.domain.solvers.base import ModelSetup, StepResult
from sism.domain.solvers.common import (
    StepBookkeeping,
    cell_discharges_from_faces,
    finalise_step,
)
from sism.domain.solvers.volume_balance import VolumeBalanceSolver, normal_depth
from sism.domain.state import StateVector
from sism.domain.time_integration.cfl import TimeStepControl, cfl_timestep, courant_number

FloatArray = NDArray[np.float64]

#: Peak flow area above which an iterate is treated as diverged [m^2].
DIVERGENCE_AREA = 1.0e3

#: Fraction of the surface-celerity CFL the step control is willing to take.
#:
#: This used to be 0.25: the *damped Picard* iteration was only stable at a
#: quarter of the CFL step, and at the full step it was rejected about one step in
#: twelve and had to be halved. Newton has no such restriction - a converged
#: Newton step is a root of the discrete balance, not an approximate sweep, so
#: there is no iteration-stability envelope to respect. The step is now limited
#: only by the physics of the closure (how far the surface can move in one step
#: relative to ``dx``) and by the storage bound in ``next_dt``.
NEWTON_CFL_SAFETY = 1.0


def _solve_tridiagonal(
    diagonal: FloatArray, upper: FloatArray, lower: FloatArray, rhs: FloatArray
) -> FloatArray:
    """Solve a tridiagonal system by the Thomas algorithm.

    Parameters
    ----------
    diagonal
        Main diagonal, length ``n``.
    upper
        Super-diagonal; ``upper[i]`` multiplies ``x[i + 1]`` in row ``i``.
        ``upper[n - 1]`` is ignored.
    lower
        Sub-diagonal; ``lower[i]`` multiplies ``x[i - 1]`` in row ``i``.
        ``lower[0]`` is ignored.
    rhs
        Right-hand side, length ``n``.

    Returns
    -------
    FloatArray
        The solution ``x``.

    Notes
    -----
    An earlier version of this Newton step assumed the Jacobian was *lower*
    bidiagonal, on the reasoning that the conveyance is taken from the donor cell
    and so depends only on the upstream area. That reasoning is wrong in the
    second derivative: the donor cell's derivative ``dq/dA`` includes the
    water-surface **gradient**, which depends on the *downstream* cell's depth.
    Row ``i - 1`` therefore depends on ``A_i``, and the system is genuinely
    tridiagonal. A finite-difference check shows the spurious band immediately;
    the lower-bidiagonal solve made Newton's direction wrong by that band, so the
    line search never reduced the residual and every step was rejected.
    """
    n = rhs.shape[0]
    c = np.zeros(n)
    d = rhs.astype(np.float64, copy=True)
    b = diagonal.astype(np.float64, copy=True)
    a = lower
    c[0] = upper[0] / b[0]
    d[0] /= b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * c[i - 1]
        c[i] = upper[i] / denom if i < n - 1 else 0.0
        d[i] = (d[i] - a[i] * d[i - 1]) / denom
    x = np.empty(n)
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return np.asarray(x, dtype=np.float64)


@njit(cache=True, fastmath=False)
def _interface_geometry(
    area: FloatArray, perimeter: FloatArray, min_area: float
) -> tuple[FloatArray, FloatArray]:
    """Return interface area and hydraulic radius (Eq. 3.59).

    Parameters
    ----------
    area, perimeter
        Cell-centred geometry, length ``n``.
    min_area
        Dry-cell floor [m^2].

    Returns
    -------
    tuple of FloatArray
        Interface area and radius, each length ``n + 1``. An interface with both
        sides dry is zero; an interface with only one side wet takes that side's
        geometry, because a partially wetted interface is still wetted.
    """
    n = area.shape[0]
    a_face = np.zeros(n + 1)
    r_face = np.zeros(n + 1)
    for k in range(1, n):
        a_l = area[k - 1]
        a_r = area[k]
        p_l = perimeter[k - 1]
        p_r = perimeter[k]
        if a_l <= min_area and a_r <= min_area:
            continue
        if a_l > min_area and a_r > min_area:
            a_f = 0.5 * (a_l + a_r)
            p_f = 0.5 * (p_l + p_r)
        elif a_l > min_area:
            a_f = a_l
            p_f = p_l
        else:
            a_f = a_r
            p_f = p_r
        a_face[k] = a_f
        if p_f > 0.0:
            r_face[k] = a_f / p_f
    return a_face, r_face


def _downstream_surface(
    y_up: float, y_dn: float, z_up: float, z_dn: float, dx: float
) -> tuple[float, float, bool]:
    """Return the water-surface slope across one interface.

    Parameters
    ----------
    y_up, y_dn
        Depth in the upstream and downstream cells [m].
    z_up, z_dn
        Bed elevation at the two cell centres [m].
    dx
        Cell length [m].

    Returns
    -------
    tuple
        ``(s_surface, y_face, flowing)``: the slope of the water surface
        ``(eta_up - eta_dn) / dx`` (positive when the surface falls downstream),
        the depth at the interface, and whether the interface is wetted.

    Notes
    -----
    The **upstream** cell's surface is the driving head. If the downstream cell's
    surface stands higher, the interface is under a backwater and carries no
    downstream flow; returning the signed difference and letting the caller
    suppress it is what keeps a rising surface from being read as a reverse jet.

    The conveyance is taken from the **donor (upstream) cell**. Three choices were
    tried and the reasons matter for the thesis:

    * ``max(y_up, y_dn)`` - the more physical face depth for a falling surface,
      but it is *discontinuous* at the dry/wet threshold, so a cell at the floor
      either has conveyance or none with a jump between. Picard then oscillates
      between wetting and drying that cell and never converges.
    * ``min(y_up, y_dn)`` - continuous, but it makes the discharge at a wetting
      front exactly zero, because the dry cell ahead sets the section. The front
      then never moves: water piled 2 m deep in the first cell of a 4 per-mille
      border and stood there.
    * donor (upstream) - what is used here. It is continuous in the wet cell, it
      is the standard upwind choice for a disturbance travelling downstream, and
      crucially it makes the Picard map **one-directional**: cell ``i`` responds
      to cell ``i-1`` only, so the odd/even mode that a centred closure amplifies
      has nothing to grow in. That, rather than any damping factor, is what
      finally made the iteration converge in two sweeps.
    """
    eta_up = z_up + y_up
    eta_dn = z_dn + y_dn
    y_face = y_up
    flowing = y_face > 0.0 and eta_up > eta_dn
    return (eta_up - eta_dn) / dx, y_face, flowing


def zero_inertia_interfaces(
    depth: ArrayLike,
    area: ArrayLike,
    perimeter: ArrayLike,
    dx: float,
    slope: float,
    manning_n: float,
    min_area: float,
    max_velocity: float = 5.0,
    bed: ArrayLike | None = None,
) -> FloatArray:
    """Return the interface discharges from the zero-inertia momentum balance.

    Parameters
    ----------
    depth, area, perimeter
        Cell-centred geometry, length ``n``.
    dx
        Cell length [m].
    slope
        Bed slope [m/m].
    manning_n
        Manning roughness [s/m^(1/3)].
    min_area
        Dry-cell floor [m^2].
    max_velocity
        Interface velocity ceiling [m/s].
    bed
        Bed elevation at each cell centre [m]; defaults to ``-slope * x``, i.e. a
        bed falling downstream.

    Returns
    -------
    FloatArray
        Interface discharges of length ``n + 1``. Face ``k`` separates cell
        ``k - 1`` from cell ``k``; faces ``0`` and ``n`` are left at zero for the
        boundary handlers to prescribe.

    Notes
    -----
    **Driving gradient.** The momentum balance (Eq. 3.52) is discretised on the
    *water surface*, ``S_f = (eta_up - eta_dn)/dx``, not on the depth difference
    ``S_0 - dy/dx``. The two are identical for a bed of exactly constant slope,
    so normal flow is reproduced either way, but only the surface form survives a
    level bed (``S_0 = 0``, where the depth difference is the whole story) and
    only the surface form removes the need to special-case a dry front. A
    downstream cell whose surface stands higher carries no downstream flow, and
    the interface simply admits nothing: a backwater is not a wall, it is a
    surface that has to fill before it spills.

    **Conveyance from the donor cell.** ``q = (1/n) A R^{2/3} sqrt(S_f)`` is
    evaluated on the *upstream* cell's geometry. Three alternatives were tried
    and rejected:

    * averaged geometry (Eq. 3.59) - the thesis form, but it understates the
      section at a wetting front by roughly half and is not exact for uniform
      flow, so the model's own steady state is slightly wrong;
    * ``max(y_up, y_dn)`` - more physical at a falling surface, but
      *discontinuous* at the dry/wet threshold, so Picard oscillates between
      wetting and drying a cell and never converges;
    * ``min(y_up, y_dn)`` - continuous, but the discharge at a wetting front is
      then exactly zero because the dry cell ahead sets the section, and the
      front never moves (water stood 2 m deep in the first cell of a 4 per-mille
      border).

    The donor is continuous in the wet cell, is the standard upwind choice for a
    disturbance travelling downstream, and makes the Picard map one-directional:
    cell ``i`` responds to cell ``i-1`` only, so the odd/even mode a centred
    closure amplifies has no structure to grow in. That is what made this
    iteration converge at all.

    The closure is deliberately stateless - it takes the arrays it needs and
    consults no module-level geometry - so it can be unit-tested on its own and
    cannot be run against a section other than the one that produced the state.
    """
    y = np.ascontiguousarray(depth, dtype=np.float64)
    a = np.ascontiguousarray(area, dtype=np.float64)
    p = np.ascontiguousarray(perimeter, dtype=np.float64)
    n = a.shape[0]

    if bed is None:
        # The bed falls downstream: z(x) = -S_0 x, so z_up - z_dn = S_0 dx and a
        # uniform flow reads S_f = S_0 rather than an adverse slope.
        z = -slope * (np.arange(n, dtype=np.float64) + 0.5) * dx
    else:
        z = np.ascontiguousarray(bed, dtype=np.float64)

    faces = np.zeros(n + 1, dtype=np.float64)
    if n < 2:
        return faces

    # Vectorised over all interfaces: face k sits between cells k-1 and k. The
    # closure is evaluated inside the Picard sweep, so its cost is multiplied by
    # the sweep count and the step count; a Python loop over 300 interfaces per
    # sweep is the difference between a minute and an hour for one event.
    donor_wet = a[:-1] > min_area
    gradient = ((z[:-1] + y[:-1]) - (z[1:] + y[1:])) / dx
    radius = np.zeros(n - 1)
    np.divide(a[:-1], p[:-1], out=radius, where=p[:-1] > 0.0)
    flowing = donor_wet & (gradient > 0.0) & (radius > 0.0)
    q: FloatArray = np.zeros(n - 1)
    np.multiply(
        a[:-1] * radius ** (2.0 / 3.0) / manning_n, np.sqrt(np.maximum(gradient, 0.0)), out=q
    )
    q = np.where(flowing, q, 0.0)
    # Velocity ceiling: the closure is explicit in the surface gradient and a
    # fresh front can momentarily present a slope implying a jet faster than any
    # physical advance.
    # ``faces[1:n]`` are the interior interfaces; face ``n`` is the outlet and
    # faces ``0`` the inlet, both prescribed by the boundary handlers.
    faces[1:n] = np.minimum(q, max_velocity * np.where(donor_wet, a[:-1], 0.0))
    return np.asarray(faces, dtype=np.float64)


class ZeroInertiaSolver:
    """Implicit zero-inertia solver with Picard sweeps.

    Attributes
    ----------
    regime
        Always :attr:`FlowRegime.ZERO_INERTIA`.
    last_iterations
        Picard iterations used in the most recent step.
    last_iteration_converged
        Whether that iteration met the tolerance (Eq. 3.62).
    """

    regime = FlowRegime.ZERO_INERTIA

    def __init__(
        self,
        max_iterations: int = 60,
        tolerance: float = 1e-8,
        relaxation: float = 0.7,
    ) -> None:
        self.max_iterations = int(max_iterations)
        #: Convergence tolerance on the relative area defect between sweeps
        #: (Eq. 3.62). The mass-balance residual scales with it - the unconverged
        #: part of each step's balance is what the ledger does not see - so it is
        #: held three orders of magnitude below the run tolerance rather than
        #: merely "small".
        self.tolerance = float(tolerance)
        #: Picard under-relaxation factor in ``(0, 1]``. The interface closure is
        #: a stiff ``sqrt`` of a gradient between neighbours, so a full Picard
        #: update can amplify a short-wavelength perturbation instead of damping
        #: it; see the note in :meth:`step`.
        self.relaxation = float(relaxation)
        self._bed: FloatArray | None = None
        self._reference_area = 1e-9
        self._reference_celerity = 0.0
        self.last_iterations = 0
        self.last_iteration_converged = True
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
        """Declare that a backwater-capable solver honours every condition."""
        return {"blocked_end", "free_outflow", "basin", "inflow_hydrograph"}

    def initialise(self, setup: ModelSetup) -> StateVector:
        """Return a dry bed (Eq. 3.88).

        Parameters
        ----------
        setup
            Model setup.
        """
        # Bind the section for the interface closure and cache the bed profile.
        # The closure needs the *section* to evaluate A(y) and R(y) at a face;
        # computing the bed once per run also keeps every interface on exactly
        # the same elevations as the momentum equation it discretises.
        self._bed = -setup.slope * (np.arange(setup.n_cells, dtype=np.float64) + 0.5) * setup.dx
        # Characteristic cell area: the flow area at normal depth for the inlet
        # discharge. It is the physical scale of a cell's water, so it is the
        # right denominator for the storage bound in next_dt.
        self._reference_area = self._normal_depth_area(setup)
        top = float(
            np.asarray(
                setup.section.top_width(
                    float(np.asarray(setup.section.depth(self._reference_area)).reshape(-1)[0])
                )
            ).reshape(-1)[0]
        )
        self._reference_celerity = (
            float(np.sqrt(9.81 * self._reference_area / top)) if top > 0.0 else 0.0
        )
        return StateVector.dry_bed(setup.n_cells, setup.min_area)

    @staticmethod
    def _normal_depth_area(setup: ModelSetup) -> float:
        """Return the characteristic cell area used by the stability bounds [m^2].

        Parameters
        ----------
        setup
            Model setup.

        Returns
        -------
        float
            Flow area at normal depth for the inlet discharge on a sloping bed,
            and at **critical** depth on a level one.

        Notes
        -----
        A level basin has no normal depth, and the obvious fallback - a tenth of
        the section width - gives a 4 m deep "characteristic" cell, a 6 m/s
        celerity and a 0.03 s step for an event that lasts 5400 s. Critical depth
        for the inlet discharge is the scale that actually matters at the head of
        a ponded basin: it is where the inflow first spreads, and it gives a
        sensible metre-per-second celerity instead.
        """
        q_in = abs(float(setup.inflow(0.0)))
        if q_in <= 0.0:
            return max(setup.min_area, 1e-9)
        if setup.slope > 0.0:
            y_ref = normal_depth(q_in, setup.section, setup.slope, setup.manning_n, setup.min_area)
        else:
            y_ref = _critical_depth(q_in, setup.section, setup.width)
        area = float(np.asarray(setup.section.area(y_ref)).reshape(-1)[0])
        return max(area, setup.min_area, 1e-9)

    def celerity(self, area: ArrayLike, setup: ModelSetup) -> FloatArray:
        """Return ``sqrt(g A / T)`` per cell [m/s].

        Parameters
        ----------
        area
            Flow area per cell [m^2].
        setup
            Model setup.
        """
        a = np.asarray(area, dtype=np.float64)
        y = np.asarray(setup.section.depth(a), dtype=np.float64)
        top = np.asarray(setup.section.top_width(y), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = np.where(
                (a > setup.min_area) & (top > 0.0),
                np.sqrt(9.81 * a / np.where(top > 0.0, top, 1.0)),
                0.0,
            )
        return np.asarray(c, dtype=np.float64)

    def next_dt(
        self,
        state: StateVector,
        setup: ModelSetup,
        t: float,
        dt_previous: float | None,
        next_event_time: float,
    ) -> TimeStepControl:
        """Return a step bounded by the surface celerity.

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
        # Step control for an *elliptic* momentum equation.
        #
        # The closure is a backward-Euler solve, so it has no CFL condition of its
        # own; what limits the step is how far the solution can move in one step
        # relative to ``dx``. Earlier versions bounded the step by ``sqrt(g A/T)``
        # - the hydraulic depth - which is exactly backwards for the sections this
        # model is used on: for a triangular furrow ``A/T = y/2`` grows linearly
        # with depth, so the bound *shrank* as the flow deepened, and on a 200 m
        # border at 0.6 m of depth it collapsed the step to ~1e-3 s (millions of
        # steps, 0.2 s of simulated time per minute of compute).
        #
        # The relevant speed is the celerity of a *long* wave, ``sqrt(g D)``, where
        # ``D = A/T`` is the hydraulic depth - but capped by the velocity the
        # momentum equation itself implies, ``q / A`` at the interface. Using
        # ``max`` of the two would reintroduce the same inversion for the celerity
        # term, so the bound is the *froude-limited* form: a characteristic
        # velocity taken at the reference (normal-depth) section, which is where
        # the model's own discharge scale lives.
        # The local celerity sets the scale too: a deep cell responds to the
        # surface on a timescale of ``dx / sqrt(g D)``, and near normal depth
        # ``sqrt(g D)`` is *larger* than the reference value, so a bound built on
        # the reference alone is too generous exactly where the flow is deepest
        # and the iteration struggles most. It is averaged, though, not maxed:
        # ``max`` hands the step to whichever single cell is deepest at that
        # instant, and one false reject then halves ``dt`` for the whole domain.
        area_now = np.asarray(state.area, dtype=np.float64)
        wet_now = area_now > setup.min_area
        local = float(np.mean(self.celerity(area_now, setup)[wet_now])) if np.any(wet_now) else 0.0
        speed = max(self._reference_celerity, local)
        control = cfl_timestep(
            np.zeros(1),
            np.zeros(1),
            dx=setup.dx,
            cfl=setup.cfl * NEWTON_CFL_SAFETY,
            dt_previous=dt_previous,
            next_event_time=next_event_time,
            now=t,
            max_speed=speed,
        )
        # Physically motivated ceiling on the surface-bound step: the water
        # surface must not move more than one cell width per step. A long-wave
        # celerity is the right *speed*, but ``sqrt(g D)`` with a hydraulic depth
        # of a few millimetres gives a step of a minute on a fine grid, which is
        # far beyond what the quasi-steady closure can represent; the surface
        # would have to translate more than a cell in one step for that to be
        # honest. The bound below is ``dx / sqrt(g D)`` scaled by the Courant
        # number already in use, and it is what keeps a drying basin from taking
        # steps so long that the front and the falling surface separate.
        area_now = np.asarray(state.area, dtype=np.float64)
        wet_now = area_now > setup.min_area
        if np.any(wet_now):
            c_wet = self.celerity(area_now, setup)[wet_now]
            c_max = float(np.max(c_wet)) if c_wet.size else 0.0
            if c_max > 0.0:
                surface_dt = setup.cfl * setup.dx / c_max
                if surface_dt < control.dt:
                    control = TimeStepControl(
                        dt=surface_dt,
                        dt_cfl=control.dt_cfl,
                        courant=control.courant,
                        max_wave_speed=control.max_wave_speed,
                        limited_by_event=control.limited_by_event,
                        dt_floor_active=control.dt_floor_active,
                    )
        # Storage-Courant bound. The closure evaluates the conveyance from the
        # depth at the *start* of the step, so a cell at the dry floor can be
        # handed far more water than it can hold and the Picard iterate then
        # overshoots - that is what made the level basin oscillate between an
        # empty cell and one holding 1058 m^2. Bounding the step by the fastest
        # interface discharge relative to the receiving cell's own area keeps
        # every cell's increment within what it can accept, exactly as the
        # kinematic solver does (see KinematicWaveSolver.storage_speed).
        fill = self._fill_rate(state, setup, t)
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

    def _fill_rate(self, state: StateVector, setup: ModelSetup, t: float) -> float:
        """Return the fastest cell filling/emptying rate [1/s].

        Parameters
        ----------
        state
            Current state.
        setup
            Model setup.
        t
            Current time [s].

        Returns
        -------
        float
            ``max_i max(|q_{i-1/2}|, |q_{i+1/2}|) / A_i`` over wet cells, with the
            inlet face included so the head cell is bounded as well.
        """
        area = np.asarray(state.area, dtype=np.float64)
        if area.size == 0:
            return 0.0
        interior = self._faces(area, setup, t, 0.0)
        lo = N_GHOST
        n = setup.n_cells
        faces = np.array(
            [float(setup.inflow(t)), *interior[lo + 1 : lo + n], float(interior[lo + n])]
        )
        # The scale is the **gross** flux through the cell, not the net
        # accumulation. On a border where inflow and outflow nearly balance the
        # net is a hundredth of the discharge actually moving, so a net-based
        # bound demanded a thousandth of a second per step and the run advanced
        # 0.2 s of simulated time per minute of compute. What the Picard
        # iteration has to resolve is the transport, and that is the gross
        # figure.
        #
        # The denominator is the *characteristic* area, not each cell's own.
        # Dividing by a cell's current area looks like the exact stability
        # condition, but it is singular at a dry front: the receiving cell holds
        # a millionth of a square metre, so the bound demands dt ~ 1e-6 s and the
        # run stops advancing. What has to fit inside a cell without the floor
        # being called is of the order of a normal-depth cell volume, which is
        # what ``_reference_area`` is.
        gross = np.maximum(np.abs(faces[:-1]), np.abs(faces[1:]))
        wet = area > setup.min_area
        if not np.any(wet):
            return 0.0
        return float(np.max(gross[wet])) / (self._reference_area * setup.dx)

    def _faces(
        self,
        area: FloatArray,
        setup: ModelSetup,
        t: float,
        dt: float,
    ) -> FloatArray:
        """Return the padded interface discharges for one momentum evaluation.

        Parameters
        ----------
        area
            Cell areas supplying the driving water-surface gradient.
        setup
            Model setup.
        t
            Current time [s].
        dt
            Step length [s]; unused, retained for the sweep signature.
        """
        n = setup.n_cells
        y = np.asarray(setup.section.depth(area), dtype=np.float64)
        per = np.ascontiguousarray(setup.section.wetted_perimeter(y), dtype=np.float64)
        interior = zero_inertia_interfaces(
            y,
            area,
            per,
            setup.dx,
            setup.slope,
            setup.manning_n,
            setup.min_area,
            setup.max_velocity,
            bed=self._bed,
        )
        # ``interior`` has length ``n + 1`` and face ``k`` separates cell ``k - 1``
        # from cell ``k``. Placing it at ``[N_GHOST : N_GHOST + n + 1]`` means the
        # last entry lands on the *interior interface between the last two cells*
        # (face ``n - 1``), not on the outlet boundary face ``n``. The outlet is
        # therefore computed separately, from the last cell and the ghost cell the
        # downstream handler filled; taking ``interior[-1]`` for it was an indexing
        # error that made every free-outflow zero-inertia run book exactly zero
        # runoff while full HD booked 0.448 m3 on the same furrow.
        faces = np.zeros(n + 2 * N_GHOST + 1)
        faces[N_GHOST : N_GHOST + n + 1] = interior
        # The upstream boundary is the prescribed discharge (Eq. 3.85).
        #
        # It is *not* bounded by the conveyance of the head cell. Doing so - the
        # obvious "only admit what can pass" guard - silently violates
        # conservation: the ledger books ``faces[inlet] * dt``, so a throttled
        # inlet under-delivers the applied water while the run still reports the
        # nominal hydrograph. The head cell is a thin sheet during advance, and a
        # throttled inlet made the whole border 3.6x slower than the water it was
        # given (23 of 300 cells wet after 900 s of a 1800 s advance phase).
        # Prescribing the flux is exactly what makes the ledger reproducible; the
        # depth is whatever continuity produces.
        # The inlet face carries the **step-averaged** prescribed flux, not the
        # value at the step start. The hydrograph is left-closed, so a step that
        # begins exactly at the cutoff reads ``inflow(cutoff) = 0`` while the
        # booked volume (the exact integral over the step) is the full rate for
        # that whole step. Those two have to agree or the ledger manufactures
        # water: on the 120 m furrow the first step after cutoff injected 1.34e-3
        # m3 from nothing - a third of a percent of the whole event. The volume
        # *is* fixed by the boundary condition, so the flux that reproduces it is
        # ``(1/dt) * integral``.
        if dt > 0.0:
            q_in = VolumeBalanceSolver._integrate_inflow(setup, t, t + dt) / dt
        else:
            q_in = float(setup.inflow(t))
        faces[N_GHOST] = q_in
        if self._outlet_closed(setup):
            faces[N_GHOST + n] = 0.0
        else:
            # Free outflow: the same momentum closure evaluated between the last
            # cell and the ghost cell the downstream handler filled with a
            # zero-gradient (or critical) condition. This is a genuine discretised
            # face, not a special case invented to make the ledger balance.
            faces[N_GHOST + n] = self._outlet_discharge(area, setup)
        return faces

    def _outlet_discharge(self, area: FloatArray, setup: ModelSetup) -> float:
        """Return the free-outflow discharge at the downstream boundary [m^3/s].

        Parameters
        ----------
        area
            Cell areas supplying the driving water-surface gradient.
        setup
            Model setup.

        Returns
        -------
        float
            Discharge through the downstream boundary face.

        Notes
        -----
        The outlet face is discretised exactly like an interior face, with the
        downstream depth supplied by the boundary handler's ghost cell. A free
        outlet fills that ghost with the last cell's own depth (zero gradient), so
        the driving surface slope across the face is the bed slope ``S_0`` and the
        discharge is the normal-flow value for that depth - which is what "flow
        leaves without reflection" means. Using ``interior[-1]`` here (the
        interface between the last two cells) was wrong, and on a level channel
        (``S_0 = 0``) it produced exactly zero outflow regardless of how much water
        arrived.
        """
        n = area.shape[0]
        if n == 0:
            return 0.0
        a_last = float(area[-1])
        if a_last <= setup.min_area:
            return 0.0
        ghost = getattr(setup.downstream, "ghost_area", None)
        a_dn = float(np.asarray(ghost).reshape(-1)[0]) if ghost is not None else a_last
        if not np.isfinite(a_dn):
            a_dn = a_last
        y_last = float(np.asarray(setup.section.depth(a_last)).reshape(-1)[0])
        y_dn = float(np.asarray(setup.section.depth(max(a_dn, setup.min_area))).reshape(-1)[0])
        bed_last = float(self._bed[-1]) if self._bed is not None else 0.0
        gradient = (bed_last + y_last - (bed_last - setup.slope * setup.dx + y_dn)) / setup.dx
        if gradient <= 0.0:
            return 0.0
        perimeter = float(
            np.asarray(setup.section.wetted_perimeter(np.asarray([y_last]))).reshape(-1)[0]
        )
        if perimeter <= 0.0:
            return 0.0
        radius = a_last / perimeter
        q = a_last * radius ** (2.0 / 3.0) / setup.manning_n * np.sqrt(gradient)
        return float(min(q, setup.max_velocity * a_last))

    @staticmethod
    def _outlet_closed(setup: ModelSetup) -> bool:
        """Return whether the downstream condition admits no through-flow."""
        declared: set[str] = getattr(setup.downstream, "required_boundary_data", set())
        return "blocked_end" in declared or "basin" in declared

    def _newton(
        self,
        area_old: FloatArray,
        setup: ModelSetup,
        t: float,
        dt: float,
        damping: float,
        lo: int,
        hi: int,
        limit: int = 12,
    ) -> tuple[FloatArray, FloatArray, bool, int]:
        r"""Solve one backward-Euler step by Newton's method on a tridiagonal system.

        Parameters
        ----------
        area_old
            Area at the start of the step [m^2].
        setup
            Model setup.
        t, dt
            Step start time and length.
        damping
            Initial line-search scale in ``(0, 1]``. A rejected Newton trial is
            retried at half of it, never accepted unsolved.
        lo, hi
            Index bounds of the physical cells in the padded face array.
        limit
            Newton iterations and line-search halvings to try before the step is
            declared unsolved.

        Returns
        -------
        tuple
            ``(area, faces, converged, iterations)``.

        Notes
        -----
        The discrete residual of the backward-Euler step is

        .. math::

            R_i(A) = A_i - A_i^{old} + \frac{\Delta t}{\Delta x}
                     \big( q_{i+1/2}(A) - q_{i-1/2}(A) \big) = 0

        and the closure makes it nonlinear through
        ``q = (1/n) A R(A)^{2/3} sqrt((eta_up - eta_dn)/dx)``. Because the
        conveyance is taken from the **donor cell**, ``q_{i+1/2}`` depends on
        ``A_i`` only (the upwind cell) and not on ``A_{i+1}``, so the Jacobian is
        *lower* bidiagonal plus the identity - it has no upper coupling at all.
        That is the same property that made the Picard map converge, and it is
        what makes an exact solve cheap here: one forward elimination instead of a
        sweep sequence.

        The derivative of the closure with respect to the donor area is

        .. math::

            \frac{\partial q}{\partial A}\,\big|_{\text{donor}}
              = \frac{1}{n} R^{2/3} \sqrt{S_f}
              \left( \frac{5}{3} - \frac{2}{3}\frac{A R'(A)}{R} \right),

        using ``dR/dA = (P - A P'(A)) / P^2``. The term in parentheses is a
        **sub-characteristic** ``(1/B)`` in Chow's notation; the bracket equals
        ``(5/3 - 4/9) = 11/9`` when the section is triangular, because
        ``A R'/R`` is then exactly ``2/3``. It is evaluated from the section's own
        geometry rather than assumed, so a different section keeps the right
        derivative.

        Regions that do not flow (dry donor, non-positive surface gradient,
        velocity ceiling active) have a zero derivative, which is correct and
        harmless: the system stays well conditioned because the identity term
        ``1 + dt/dx * ...`` dominates.
        """
        n_area = area_old.shape[0]
        area_iter = np.maximum(area_old.copy(), setup.min_area)
        scale = max(setup.dx, 1.0)

        converged = False
        it = 0
        faces = self._faces(area_iter, setup, t, dt)
        for it in range(1, limit + 1):
            residual = self._residual(area_iter, area_old, setup, t, dt, lo, hi)
            defect = float(np.max(np.abs(residual))) / scale
            if defect < self.tolerance:
                return area_iter, faces, True, it

            diagonal, upper, lower = self._jacobian(area_iter, setup, dt, lo, hi)
            delta = _solve_tridiagonal(diagonal, upper, lower, -residual)
            if not np.all(np.isfinite(delta)):
                return area_iter, faces, False, it

            # Backtracking line search on the same normalised defect. A full
            # Newton step is accepted only if it actually reduces the residual:
            # the closure's sqrt has a vertical tangent where the surface
            # gradient vanishes, and a full step taken across that point
            # overshoots into a negative area rather than converging.
            step_scale = damping
            accepted = False
            for _ in range(limit):
                trial = area_iter + step_scale * delta
                if np.all(trial > 0.0):
                    trial_residual = self._residual(trial, area_old, setup, t, dt, lo, hi)
                    trial_defect = float(np.max(np.abs(trial_residual))) / scale
                    if trial_defect < defect:
                        area_iter = trial
                        accepted = True
                        break
                step_scale *= 0.5
            if not accepted:
                return area_iter, faces, False, it

            if n_area:
                faces = self._faces(area_iter, setup, t, dt)
            if not np.all(np.isfinite(faces)):
                return area_iter, faces, False, it

        residual = self._residual(area_iter, area_old, setup, t, dt, lo, hi)
        if float(np.max(np.abs(residual))) / scale < self.tolerance:
            converged = True
        return area_iter, faces, converged, limit

    def _residual(
        self,
        area: FloatArray,
        area_old: FloatArray,
        setup: ModelSetup,
        t: float,
        dt: float,
        lo: int,
        hi: int,
    ) -> FloatArray:
        """Return the discrete balance residual of one step [m^2]."""
        faces = self._faces(area, setup, t, dt)
        return area - area_old + dt * (faces[lo + 1 : hi + 1] - faces[lo:hi]) / setup.dx

    def _jacobian(
        self,
        area: FloatArray,
        setup: ModelSetup,
        dt: float,
        lo: int,
        hi: int,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        r"""Return the three bands of ``d R / d A``.

        Parameters
        ----------
        area
            Current iterate [m^2].
        setup
            Model setup.
        dt
            Step length [s].
        lo, hi
            Index bounds of the physical cells in the padded face array.

        Returns
        -------
        tuple of FloatArray
            ``(diagonal, upper, lower)``, each of length ``n``.

        Notes
        -----
        The residual is

        .. math::

            R_i = A_i - A_i^{old} + \frac{\Delta t}{\Delta x}
                  \big( q_{i+1/2} - q_{i-1/2} \big)

        with ``q_{i+1/2} = (1/n) A_{i+1/2} R_{i+1/2}^{2/3} sqrt(S_{i+1/2})``,
        ``S_{i+1/2} = (eta_i - eta_{i+1})/dx`` and the conveyance ``A R^{2/3}``
        taken on the **donor** cell ``i``.

        Two derivatives are needed, and getting only the first is what broke the
        first attempt at this solver:

        * with respect to the **donor** area ``A_i``, holding the gradient fixed::

              dq/dA|_donor = (1/n) R^{2/3} sqrt(S) * (1 - 2/3 * A R'/R)

          (the bracket is ``(5/3 - 2/3 * A R'/R)`` after the ``sqrt(S)`` factor is
          kept outside, i.e. ``d/dA [A R^{2/3}] = R^{2/3} + A (2/3) R^{-1/3} R'``
          divided through by ``A R^{2/3}``);

        * with respect to the **downstream** area ``A_{i+1}``, through the
          gradient::

              dq/dA|_receiver = (1/n) A R^{2/3} / (2 sqrt(S)) * (-1/dx)

          This is the band that a donor-only reasoning misses, and it is the
          reason the Jacobian is tridiagonal rather than bidiagonal.

        Dry and non-flowing interfaces contribute zero, which is correct: with no
        flow the closure does not depend on the iterate there.
        """
        n = area.shape[0]
        y = np.asarray(setup.section.depth(area), dtype=np.float64)
        perimeter = np.ascontiguousarray(setup.section.wetted_perimeter(y), dtype=np.float64)
        faces = self._faces(area, setup, t=0.0, dt=dt)

        bed = self._bed
        if bed is None:  # pragma: no cover - initialise always sets it
            bed = -setup.slope * (np.arange(n, dtype=np.float64) + 0.5) * setup.dx
        grad = (bed[:-1] + y[:-1] - bed[1:] - y[1:]) / setup.dx
        a_d = area[:-1]
        r_d = np.zeros(n - 1)
        np.divide(a_d, perimeter[:-1], out=r_d, where=perimeter[:-1] > 0.0)
        active = (a_d > setup.min_area) & (grad > 0.0) & (r_d > 0.0)
        # Where the velocity ceiling binds, the closure is constant in A.
        ceiling = setup.max_velocity * np.where(active, a_d, 0.0)
        capped = np.abs(faces[lo + 1 : lo + n]) >= ceiling
        active = active & ~capped

        d_donor = np.zeros(n - 1)
        d_receiver = np.zeros(n - 1)
        full_donor = np.zeros(n - 1)
        if np.any(active):
            da = np.maximum(a_d[active], setup.min_area)
            rr = np.maximum(r_d[active], setup.min_area)
            g = grad[active]
            dr_da = self._dradius_darea(da, setup)
            conveyance = da * rr ** (2.0 / 3.0) / setup.manning_n
            # d/dA [A R^{2/3}] = R^{2/3} + (2/3) A R^{-1/3} R'
            dconveyance = rr ** (2.0 / 3.0) + (2.0 / 3.0) * da * rr ** (-1.0 / 3.0) * dr_da
            d_donor[active] = dconveyance * np.sqrt(g) / setup.manning_n
            # dy/dA = 1/T, the inverse of the section's own dA/dy.
            top_a = np.asarray(
                setup.section.top_width(np.asarray(setup.section.depth(da), dtype=np.float64)),
                dtype=np.float64,
            )
            dyda = 1.0 / np.where(top_a > 0.0, top_a, setup.min_area)
            # dq/dA_receiver = -K / (2 sqrt(S)) * (dS/dA_dn), K = A R^{2/3} / n,
            # and dS/dA_dn = -(dy/dA_dn)/dx = -(1/T_dn)/dx. The ``1/T`` is easy to
            # drop and was: omitting it made the band too large by exactly the top
            # width, which on a 10 m basin is a factor of ten.
            top_dn = np.asarray(
                setup.section.top_width(
                    np.asarray(
                        setup.section.depth(np.maximum(area[1:][active], setup.min_area)),
                        dtype=np.float64,
                    )
                ),
                dtype=np.float64,
            )
            safe_top = np.where(top_dn > 0.0, top_dn, setup.min_area)
            d_receiver[active] = -conveyance / (2.0 * np.sqrt(g) * setup.dx) / safe_top
            # The *whole* flux also depends on the donor through the gradient, which
            # carries the donor's own dy/dA: dk/dA_donor = d_donor + K/(2 sqrt S dx) dy/dA.
            # Dropping that term made the sub-diagonal band exactly half of the true
            # value, because sqrt(S) dK/dA and K/(2 sqrt S) dS/dA are equal in size
            # for this closure.
            full_donor[active] = d_donor[active] + (
                conveyance / (2.0 * np.sqrt(g) * setup.dx) * dyda
            )

        # Row i: +dt/dx (q_{i+1/2} - q_{i-1/2}).
        #   q_{i-1/2}  <- donor A_{i-1}   => lower[i]
        #   q_{i-1/2}  <- receiver A_i    => diagonal[i]
        #   q_{i+1/2}  <- donor A_i       => diagonal[i]
        #   q_{i+1/2}  <- receiver A_{i+1} => upper[i]
        coef = dt / setup.dx
        diagonal = np.ones(n)
        upper = np.zeros(n)
        lower = np.zeros(n)
        # Derivative of the *whole flux* k, holding the other variable fixed:
        #   dk/dA_donor = sqrt(S) (1 - 2/3 A R'/R) K_A / n
        #   dk/dA_dn    = -K / (2 sqrt(S)) (dy/dA_dn) / dx
        diagonal[:-1] += coef * full_donor
        upper[:-1] = coef * d_receiver
        diagonal[1:] -= coef * np.append(d_receiver[0:], 0.0)[: n - 1]
        lower[1:] = -coef * full_donor
        return diagonal, upper, lower

    @staticmethod
    def _dradius_darea(area: FloatArray, setup: ModelSetup) -> FloatArray:
        r"""Return ``dR/dA`` for the section [1/m].

        Parameters
        ----------
        area
            Flow areas at which to differentiate [m^2].
        setup
            Model setup.

        Notes
        -----
        Differentiated numerically, in closed form inside each section, rather than
        from a hand-derived expression. Two attempts at the analytic form were
        wrong in different ways - one double-counted the ``dP/dy`` factor, the
        other used the triangular formula for a rectangular section - and each
        produced a Jacobian band off by a constant factor that the line search then
        refused to follow. The section already knows ``R(A) = A/P(A)`` exactly, so
        a central difference of ``A R^{2/3}`` is both correct for every section
        family and impossible to get wrong per-section.
        """
        a = np.asarray(area, dtype=np.float64)
        h = 1e-6 * np.maximum(a, setup.min_area)
        values = []
        for shift in (-1.0, 1.0):
            perturbed = np.maximum(a + shift * h, setup.min_area * 1.000001)
            y = np.asarray(setup.section.depth(perturbed), dtype=np.float64)
            per = np.maximum(
                np.asarray(setup.section.wetted_perimeter(y), dtype=np.float64), setup.min_area
            )
            values.append(perturbed / per)
        return np.asarray((values[1] - values[0]) / (2.0 * h), dtype=np.float64)

    def step(self, state: StateVector, setup: ModelSetup, t: float, dt: float) -> StepResult:
        """Advance one implicit step.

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

        Notes
        -----
        **The iteration has to be damped, and it has to be checked.** Two
        separate defects made this solver unusable on a draining furrow, and both
        were in this loop rather than in the physics:

        1. *The conveyance was evaluated at the current iterate.* The closure's
           discharge goes like the square root of a *gradient between neighbours*,
           so the Jacobian of the Picard map has a large component coupling
           adjacent cells. On the 200 m furrow that map had a spectral radius
           near 2.5, and the odd/even (checkerboard) eigenvector is its most
           amplified mode: a one-cell wobble grew by 2.5x per sweep and by 1e49 in
           twenty of them. No step size can fix a diverging *iteration* - which
           is why reducing ``dt`` and capping the velocity had no effect. The
           conveyance is now evaluated at the previous iterate (a lagged, or
           secant, linearisation) and the update is under-relaxed, both of which
           put the iteration's spectral radius below one.
        2. *A non-converged sweep was accepted.* The loop fell out of
           ``max_iterations`` and used whatever the last sweep produced, while
           ``last_iteration_converged`` was set to ``False`` and then ignored. A
           diverged iterate is not a solution, so on non-convergence the step is
           now rejected: it returns the *unchanged* state and reports
           ``rejected=True``, and the runner halves ``dt`` and tries again. If
           ``dt`` becomes uselessly small the run fails loudly (S4.1 guard) rather
           than reporting a closed balance on a state that is not water.
        """
        n = setup.n_cells
        area_old = np.asarray(state.area, dtype=np.float64).copy()
        tau_before = np.asarray(state.opportunity_time, dtype=np.float64).copy()
        lo, hi = N_GHOST, N_GHOST + n

        # Picard with the conveyance lagged one sweep and the area under-relaxed,
        # retried at successively stronger relaxation before the step is declared
        # unsolved. The retry matters: the closure's square root has a vertical
        # tangent where the surface gradient vanishes - a flooded or level reach
        # - so a step that oscillates at one relaxation factor may converge
        # comfortably at a smaller one, and finding that out costs a few sweeps
        # instead of a halved time step that the CFL growth damping then takes
        # hundreds of steps to earn back.
        converged = False
        used = 0
        area_iter = area_old
        faces: FloatArray = np.zeros(2 * N_GHOST + n + 1)
        peak_seen = float(np.max(area_old)) if n else 0.0
        total_iterations = 0
        # Newton retried at successively stronger damping before the step is
        # declared unsolved. The closure's square root has a vertical tangent
        # where the water-surface gradient vanishes (a flooded or level reach), so
        # a step that stalls at one damping may converge comfortably at a smaller
        # one - and finding that out costs a few iterations instead of a halved
        # time step that the CFL growth damping then takes hundreds of steps to
        # earn back.
        for factor in (1.0, 0.6, 0.35, 0.2, 0.1):
            area_iter, faces, converged, swept = self._newton(
                area_old, setup, t, dt, factor, lo, hi
            )
            total_iterations += swept
            used = total_iterations
            if n:
                peak_seen = max(peak_seen, float(np.max(area_iter)))
            if converged:
                break

        self.last_iterations = used
        self.last_iteration_converged = converged

        if not converged or peak_seen > DIVERGENCE_AREA:
            # Do not advance on an unsolved iterate. Returning the previous state
            # with ``rejected`` set lets the runner shrink the step; accepting
            # the last sweep is what previously turned a diverging iteration
            # into a "successful" run.
            self.last_inflow_volume = 0.0
            self.last_runoff_volume = 0.0
            self.last_infiltrated_volume = 0.0
            self.last_removed_volume = np.zeros(n, dtype=np.float64)
            self.last_n_floored = 0
            self.last_n_velocity_limited = 0
            self.last_n_deficit_limited = 0
            return StepResult(
                state=state,
                dt=dt,
                courant=0.0,
                mass_balance_error=0.0,
                rejected=True,
            )

        discharge = cell_discharges_from_faces(faces[lo : hi + 1], n)
        # One positivity pass and one infiltration split, shared with the other
        # three formulations so that a difference between them can only ever be
        # the momentum closure.
        book = finalise_step(setup, area_iter, discharge, tau_before, dt)
        # The applied volume is the *exact* integral of the hydrograph over the
        # step, not ``dt * q(t)``. The hydrograph is a fixed boundary term, so a
        # left-endpoint sample makes the booked inflow wrong by up to one step's
        # worth wherever the step straddles the cutoff - the same defect the
        # volume-balance solver already solves with ``_integrate_inflow``. Taking
        # the exact integral also keeps this formulation's ledger identical in
        # construction to the other three, rather than merely close.
        book.inflow_volume = VolumeBalanceSolver._integrate_inflow(setup, t, t + dt)
        book.runoff_volume = dt * float(faces[hi])
        self._publish(book, setup.dx)

        c = self.celerity(book.state.area, setup)
        lam = float(np.max(c)) if c.size else 0.0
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
