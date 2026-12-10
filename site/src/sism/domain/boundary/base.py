r"""Boundary condition protocol using ghost cells.

Boundary conditions are implemented as **ghost cells** rather than as branches
inside the flux loop. Two ghost cells are appended on each side of the domain
(``n + 4`` cells total), the boundary condition fills them, and the same
Rusanov kernel is applied everywhere. Consequences:

* The interior flux loop contains no ``if`` on boundary type, so all four flow
  regimes and all three downstream conditions share one kernel.
* A boundary can never silently change the stencil and thereby the order of
  accuracy in the interior.
* Adding a new condition means writing one small class, not editing the solver.

Ghost-cell layout for a domain of ``n`` cells with two ghosts each side:

======  =====================  ==================
Index   Role                   Filled by
======  =====================  ==================
0, 1    left ghosts            upstream condition
2..n+1  interior (physical)    the solver
n+2,n+3 right ghosts           downstream condition
======  =====================  ==================

The cost is two extra cells of work per boundary; the benefit is that the
solver stays a pure finite-volume loop.

Note on the blocked-end condition
---------------------------------
The thesis (Eq. 3.86) specifies ``Q(L, t) = 0`` at the downstream end. It is
implemented here as a **reflective** ghost cell: ``Q_ghost = -Q_last`` and
``A_ghost = A_last``. That gives a zero interface discharge at the boundary
face while allowing the water surface to rise and propagate a backwater
upstream, which is the physical behaviour of a blocked furrow. Setting
``Q_ghost = 0`` instead would impose a zero-gradient discharge and would *not*
produce a reflecting wall.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


class _Section(Protocol):
    """The slice of a cross-section that a boundary handler needs."""

    def area(self, depth: ArrayLike) -> FloatArray:
        """Return flow area for a depth [m]."""
        ...

    def wetted_perimeter(self, depth: ArrayLike) -> FloatArray:
        """Return wetted perimeter for a depth [m]."""
        ...

    def top_width(self, depth: ArrayLike) -> FloatArray:
        """Return top width for a depth [m]."""
        ...


N_GHOST = 1
"""Number of ghost cells on each side of the domain.

One ghost layer is used deliberately. With one ghost the physical interface at
``x = 0`` (face index ``N_GHOST``) *is* the wall face, so a mirrored ghost puts
the reflective boundary exactly on the domain edge and nothing can accumulate
outside the physical cells. With two ghost layers the wall necessarily falls
either on the wrong face or one cell outside the domain, and in the latter case
mass collects in a ghost that the ledger does not measure.
"""


class BoundaryHandler(ABC):
    """Abstract boundary handler that fills ghost cells.

    Subclasses implement :meth:`fill_ghosts`, which writes the ghost entries of
    the provided arrays in place.
    """

    @abstractmethod
    def fill_ghosts(
        self,
        area: FloatArray,
        discharge: FloatArray,
        t: float,
        n_physical: int,
    ) -> None:
        """Fill ghost cells of ``area`` and ``discharge`` in place.

        Parameters
        ----------
        area
            Area array of length ``n_physical + 2 * N_GHOST``; ghosts are
            written in place.
        discharge
            Discharge array of the same length; ghosts written in place.
        t
            Current simulation time [s].
        n_physical
            Number of physical (interior) cells.
        """

    @abstractmethod
    def prescribe_face_flux(
        self,
        area: FloatArray,
        discharge: FloatArray,
        first_moment: FloatArray,
        f1: FloatArray,
        f2: FloatArray,
        t: float,
        n_physical: int,
        g: float = 9.81,
    ) -> None:
        """Override this boundary's physical face flux in place.

        This is the **primary** boundary mechanism. Ghost cells only supply the
        interior-side state; the physical boundary face is then given an
        explicit flux, because a ghost state alone cannot express every
        condition consistently.

        Why this is the right design
        ----------------------------
        In subcritical flow only *one* quantity may be prescribed at an inflow
        boundary - the other follows from the outgoing characteristic. Trying to
        prescribe both the discharge (through the ghost) and the depth (through
        the ghost area) over-specifies the problem, and the Rusanov flux then
        adds a diffusive term ``-1/2 alpha (A_0 - A_ghost)`` proportional to
        whatever depth mismatch the modeller happened to choose. That diffusive
        term is not physical: it admits a discharge different from the
        prescribed one, and the mass ledger, correctly, refuses to close.

        Prescribing the face flux directly removes the ambiguity. The mass
        entering the domain over a step is then exactly ``Q_in dt`` by
        construction, so the ledger closes to round-off and any residual it
        reports is a genuine internal error.

        Prescribing the flux is only half the job on a **dry** bed, though: the
        Rusanov flux is evaluated on the ghost state, and a mirrored dry ghost
        carries no water, so the interface at ``x = dx/2`` would stay shut and
        the inflow would have nowhere to go. :meth:`fill_ghosts` therefore still
        supplies a depth, and it does so in a way that is *consistent* with the
        prescribed discharge rather than guessed.
        """

    @property
    def required_boundary_data(self) -> set[str]:
        """Return the capability declaration of this handler.

        Used by the configuration validator to reject combinations a solver
        cannot honour. Declare honestly: a handler that silently ignores a
        cutback hydrograph is a scientific error, not a missing feature.
        """
        return set()


def _critical_depth(q: float, section: _Section, width: float) -> float:
    """Return the critical depth for a prescribed discharge [m] by bisection.

    Solves ``Fr = 1``, i.e. ``Q^2 T(y) / (g A(y)^3) = 1``. This is used to floor
    the momentum flux at an inflow boundary: an inflow jet cannot be shallower
    than critical depth.

    Parameters
    ----------
    q
        Discharge [m^3/s].
    section
        Cross-section object.
    width
        Unit width [m] (unused for closed sections; kept for clarity).
    """
    del width
    g = 9.81
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        a = float(np.asarray(section.area(mid)).reshape(-1)[0])
        t = float(np.asarray(section.top_width(mid)).reshape(-1)[0])
        if a <= 0.0 or t <= 0.0:
            lo = mid
            continue
        if q * q * t / (g * a**3) > 1.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def total_cells(n_physical: int) -> int:
    """Return the padded array length for ``n_physical`` cells."""
    return n_physical + 2 * N_GHOST


def physical_slice(n_physical: int) -> slice:
    """Return the slice selecting the physical cells from a padded array."""
    return slice(N_GHOST, N_GHOST + n_physical)


def pad(array: ArrayLike, n_physical: int, fill: float = 0.0) -> FloatArray:
    """Return a padded copy of ``array`` with ghosts set to ``fill``.

    Parameters
    ----------
    array
        Physical values, length ``n_physical``.
    n_physical
        Number of physical cells.
    fill
        Initial ghost value.
    """
    out = np.full(total_cells(n_physical), float(fill), dtype=np.float64)
    out[N_GHOST : N_GHOST + n_physical] = np.asarray(array, dtype=np.float64)
    return out


class UpstreamSource(BoundaryHandler):
    r"""Upstream inflow prescribed as a face flux.

    Parameters
    ----------
    discharge_fn
        Callable returning the inflow discharge [m^3/s] at time ``t``.
    min_area
        Dry-cell area floor [m^2].
    section
        Cross-section used to floor the momentum flux at critical area. When
        omitted the kinetic term is computed from the edge area alone, which is
        acceptable for a wet inflow but not for a dry start.
    width
        Unit width [m]; retained for callers that build handlers from a config.
    slope
        Bed slope [m/m], used only to bootstrap a normal depth on a dry bed.
    manning_n
        Manning roughness [s/m^(1/3)], likewise bootstrap-only.

    Notes
    -----
    **Why the flux is prescribed and not implied by a ghost state.** In
    subcritical flow only one quantity may be prescribed at an inflow boundary;
    the other follows from the outgoing characteristic. A ghost state that
    guesses the missing depth cannot do that: the Rusanov flux then adds a
    diffusive term ``-1/2 alpha (A_0 - A_ghost)`` proportional to the guessed
    depth mismatch, so the discharge actually admitted differs from the
    prescribed one and the mass ledger, correctly, refuses to close. Earlier
    versions of this class tried two ghost strategies (normal depth, then
    zero-gradient extrapolation) and both lost mass for exactly this reason.

    Prescribing the face flux removes the ambiguity. The mass entering over a
    step is exactly ``Q_in dt``, so ``last_inflow_volume`` is analytic and the
    ledger closes to round-off. The momentum flux uses the interior edge state
    with the area floored at the *critical area* for the prescribed discharge,
    because an inflow jet cannot be shallower than critical and ``Q^2/A``
    diverges as the head cell dries.

    The ghost is a plain mirror, used only to build the *interior* face at
    ``x = dx/2``; the physical face at ``x = 0`` is the one this method sets.
    """

    def __init__(
        self,
        discharge_fn: object,
        min_area: float = 1e-6,
        section: _Section | None = None,
        width: float | None = None,
        slope: float = 0.0,
        manning_n: float = 0.0,
    ) -> None:
        self._fn = discharge_fn
        self._min_area = float(min_area)
        self._section = section
        self._width = width
        self._slope = float(slope)
        self._manning_n = float(manning_n)

    @property
    def required_boundary_data(self) -> set[str]:
        """Declare that this handler honours a time-varying inflow."""
        return {"inflow_hydrograph"}

    def discharge_at(self, t: float) -> float:
        """Return the prescribed inflow at time ``t`` [m^3/s]."""
        return float(self._fn(t))  # type: ignore[operator]

    def fill_ghosts(
        self, area: FloatArray, discharge: FloatArray, t: float, n_physical: int
    ) -> None:
        r"""Mirror the first interior cell into the ghost.

        Mirroring is correct once the head cell is wet: the ghost then carries
        the same depth and the same (negated) velocity as the cell it mirrors,
        which is a zero-gradient condition and adds no spurious diffusion.

        On a *dry* bed the mirror carries no water and the interface would stay
        shut, so the ghost area is raised to the half-area at normal depth for
        the prescribed discharge:

        .. math::

            A_{ghost} = \\tfrac{1}{2} A_n(Q_{in}), \\qquad
            Q_{ghost} = Q_{in}

        so that the *average* of the two stencil states is the inlet condition
        the modeller intends. This is a bootstrap only - it is used for the
        first few steps, until the head cell is wet enough for the zero-gradient
        branch to dominate - and because the physical face flux is prescribed
        separately the overall inflow never depends on the guess.
        """
        first = N_GHOST
        area[first - 1] = area[first]
        discharge[first - 1] = -discharge[first]

        if self._section is not None and self._manning_n > 0.0:
            q_in = self.discharge_at(t)
            if q_in > 0.0 and float(area[first]) <= self._min_area:
                normal = self._normal_depth(q_in, self._slope, self._manning_n)
                area[first - 1] = 0.5 * float(np.asarray(self._section.area(normal)).reshape(-1)[0])
                discharge[first - 1] = q_in

    def prescribe_face_flux(
        self,
        area: FloatArray,
        discharge: FloatArray,
        first_moment: FloatArray,
        f1: FloatArray,
        f2: FloatArray,
        t: float,
        n_physical: int,
        g: float = 9.81,
    ) -> None:
        """Set the upstream face flux to the prescribed inflow.

        Mass flux is exactly ``Q_in(t)``. The momentum flux uses the interior
        edge state, with the area floored at the area of *critical depth for
        that discharge*: an inflow jet cannot be shallower than critical, and
        without the floor ``Q^2 / A`` diverges while the head cell is drying,
        which is precisely when a naive flux boundary blows up.
        """
        del discharge, n_physical
        edge = N_GHOST
        a_edge = float(area[edge])
        q_in = self.discharge_at(t)

        a_eff = max(a_edge, self._critical_area(q_in))
        kinetic = q_in * q_in / a_eff if a_eff > 0.0 else 0.0

        f1[N_GHOST] = q_in
        f2[N_GHOST] = kinetic + g * float(first_moment[edge])

    def _normal_depth(self, q_in: float, slope: float, manning_n: float) -> float:
        """Return Manning's normal depth for ``q_in`` [m].

        Used only to give the ghost a sensible depth when the head cell is
        still dry. Bisection on the section's own geometry, so triangular,
        parabolic and border sections are all handled without a closed form.

        Parameters
        ----------
        q_in
            Discharge [m^3/s].
        slope
            Bed slope [m/m].
        manning_n
            Manning roughness [s/m^(1/3)].
        """
        if q_in <= 0.0 or slope <= 0.0 or manning_n <= 0.0 or self._section is None:
            return 0.0
        lo, hi = 1e-8, 2.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            a = float(np.asarray(self._section.area(mid)).reshape(-1)[0])
            p = float(np.asarray(self._section.wetted_perimeter(mid)).reshape(-1)[0])
            if a <= 0.0 or p <= 0.0:
                lo = mid
                continue
            r = a / p
            capacity = (1.0 / manning_n) * a * r ** (2.0 / 3.0) * np.sqrt(slope)
            if capacity < q_in:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _critical_area(self, q_in: float) -> float:
        """Return the flow area at critical depth for ``q_in`` [m^2].

        Parameters
        ----------
        q_in
            Inflow discharge [m^3/s].
        """
        if q_in <= 0.0 or self._section is None or self._width is None:
            return self._min_area
        y_crit = _critical_depth(q_in, self._section, self._width)
        return max(float(np.asarray(self._section.area(y_crit)).reshape(-1)[0]), self._min_area)


# Backwards-compatible alias for code written against the earlier name.
UpstreamFlux = UpstreamSource


class DownstreamZeroGradient(BoundaryHandler):
    """Free outflow: extrapolate the last interior state into the ghosts.

    This is the natural condition for the kinematic-wave formulation, where
    flow is purely downstream (thesis Eq. 3.87).
    """

    @property
    def required_boundary_data(self) -> set[str]:
        """Declare that outflow needs no additional data."""
        return {"free_outflow"}

    def prescribe_face_flux(
        self,
        area: FloatArray,
        discharge: FloatArray,
        first_moment: FloatArray,
        f1: FloatArray,
        f2: FloatArray,
        t: float,
        n_physical: int,
        g: float = 9.81,
    ) -> None:
        """Leave the Rusanov flux at the outlet face: water leaves freely."""
        del area, discharge, first_moment, f1, f2, t, n_physical, g

    def fill_ghosts(
        self, area: FloatArray, discharge: FloatArray, t: float, n_physical: int
    ) -> None:
        """Copy the last interior cell outward (zero gradient)."""
        last = N_GHOST + n_physical - 1
        for k in range(N_GHOST):
            area[N_GHOST + n_physical + k] = area[last]
            discharge[N_GHOST + n_physical + k] = discharge[last]


class DownstreamBlocked(BoundaryHandler):
    """Blocked end: reflective wall with zero discharge at the boundary face.

    Implements thesis Eq. 3.86 as ``Q_ghost = -Q_last`` with ``A_ghost =
    A_last``, which yields zero interface flux and a reflecting backwater.
    """

    @property
    def required_boundary_data(self) -> set[str]:
        """Declare that a blocked end needs no additional data."""
        return {"blocked_end"}

    def prescribe_face_flux(
        self,
        area: FloatArray,
        discharge: FloatArray,
        first_moment: FloatArray,
        f1: FloatArray,
        f2: FloatArray,
        t: float,
        n_physical: int,
        g: float = 9.81,
    ) -> None:
        """Force zero mass flux at the wall; keep the hydrostatic momentum flux.

        Zero mass flux is the physical statement of a closed end. Retaining the
        pressure term is what makes the wall reflective: dropping it as well
        would let the water surface flatten against the wall instead of rising.
        """
        del discharge, t
        face = N_GHOST + n_physical
        f1[face] = 0.0
        f2[face] = g * float(first_moment[N_GHOST + n_physical - 1])

    def fill_ghosts(
        self, area: FloatArray, discharge: FloatArray, t: float, n_physical: int
    ) -> None:
        """Mirror the last interior cell to form a single wall at the boundary.

        The single ghost mirrors the last physical cell with negated discharge,
        so the interface between them - which is the physical face at
        ``x = L`` - carries exactly zero mass flux while the water surface can
        still rise and send a backwater upstream.
        """
        last = N_GHOST + n_physical
        if N_GHOST != 1:  # pragma: no cover - guarded by the module constant
            raise NotImplementedError("blocked end requires a single ghost layer")
        area[last] = area[last - 1]
        discharge[last] = -discharge[last - 1]


class BasinBoundary(BoundaryHandler):
    """Level, fully enclosed basin: a reflective levee at the downstream end.

    Used with a zero-slope, rectangular section (thesis Sec. 3.8.4).

    This handler is installed as the *downstream* condition, so it owns the right
    face and nothing else. The inflow still enters as a flux through the upstream
    face, where :class:`UpstreamSource` installs it; the basin differs from a
    plain blocked end only in that the whole field is level and the far levee
    reflects. An earlier version of this class also overwrote the upstream face
    flux from here, reading a discharge callable it never held, so any run that
    paired ``basin`` with the full-HD solver died with ``AttributeError`` the
    moment it reached the boundary - and had it not died, it would have written
    the inflow onto the downstream levee as well.
    """

    @property
    def required_boundary_data(self) -> set[str]:
        """Declare the basin capability."""
        return {"basin"}

    def prescribe_face_flux(
        self,
        area: FloatArray,
        discharge: FloatArray,
        first_moment: FloatArray,
        f1: FloatArray,
        f2: FloatArray,
        t: float,
        n_physical: int,
        g: float = 9.81,
    ) -> None:
        """Close the downstream levee: zero mass flux, hydrostatic pressure kept.

        Only the right face is this handler's business. The upstream face belongs
        to whichever handler is installed there, and the inflow is what that
        handler prescribes.
        """
        del area, discharge, t
        right = N_GHOST + n_physical
        f1[right] = 0.0
        # Retain the hydrostatic thrust of the last wet cell: a levee reflects
        # pressure even though it admits no discharge. Zeroing this as well would
        # make the wall absorb momentum and let the depth climb without bound.
        f2[right] = g * float(first_moment[N_GHOST + n_physical - 1])

    def fill_ghosts(
        self, area: FloatArray, discharge: FloatArray, t: float, n_physical: int
    ) -> None:
        """Reflect both ends with a single mirrored ghost layer."""
        first = N_GHOST
        last = N_GHOST + n_physical - 1
        area[first - 1] = area[first]
        discharge[first - 1] = -discharge[first]
        area[last + 1] = area[last]
        discharge[last + 1] = -discharge[last]
