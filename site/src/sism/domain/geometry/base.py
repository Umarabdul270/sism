r"""Cross-section geometry protocol and shared numerical helpers.

A cross-section is the complete description of the water-carrying shape as a
function of flow depth ``y``. Everything the hydraulic solver needs is derived
from three primitive functions:

``area(y)``
    Flow area ``A`` [m^2].
``top_width(y)``
    Free-surface width ``T`` [m].
``wetted_perimeter(y)``
    Wetted perimeter ``P`` [m].

From these, the derived quantities used by the Saint-Venant equations follow:

``R = A / P``
    Hydraulic radius, used by the Manning friction slope.
``D = A / T``
    Hydraulic depth, used for the gravity-wave celerity ``c = sqrt(g D)``
    and the Froude number (Eq. 2.19).
``I1 = integral_0^y A(eta) d eta``
    First moment of area, which produces the hydrostatic pressure flux
    ``(g I1)`` in the momentum equation (Eq. 2.2).

Notes
-----
``I1`` is the term most hand-written finite-volume codes for non-rectangular
channels get wrong, because the pressure force is *not* ``g A y / 2`` except
for a rectangular section. Every subclass therefore states ``I1`` in closed
form and is checked against numerical quadrature in the test suite.

All functions are vectorised over ``y`` and return ``float64`` arrays. A depth
of zero yields zero area, zero wetted perimeter, and zero first moment; the
derived ratios return zero rather than ``nan`` so that dry cells propagate
cleanly through the solver.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _as_array(a: ArrayLike) -> FloatArray:
    """Return ``a`` as a float64 array (``float32`` upcast, no validation)."""
    return np.asarray(a, dtype=np.float64)


def _safe_ratio(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    """Divide elementwise, returning zero wherever the denominator is zero."""
    out = np.zeros_like(numerator, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0.0)
    return out


class CrossSection(ABC):
    """Abstract base for cross-section geometry families.

    Subclasses must implement :meth:`area`, :meth:`top_width`,
    :meth:`wetted_perimeter`, :meth:`first_moment` and :meth:`depth`. The
    remaining methods are derived and should not need overriding.

    Attributes
    ----------
    kind
        The :class:`~sism.domain.enums.SectionKind` this class implements.
    """

    kind: SectionKindLike

    # -- primitives ---------------------------------------------------------
    @abstractmethod
    def area(self, y: ArrayLike) -> FloatArray:
        """Return flow area :math:`A(y)` [m^2]."""

    @abstractmethod
    def top_width(self, y: ArrayLike) -> FloatArray:
        """Return free-surface width :math:`T(y)` [m]."""

    @abstractmethod
    def wetted_perimeter(self, y: ArrayLike) -> FloatArray:
        """Return wetted perimeter :math:`P(y)` [m]."""

    @abstractmethod
    def first_moment(self, y: ArrayLike) -> FloatArray:
        r"""Return :math:`I_1(y) = \\int_0^y A(\\eta)\\,d\\eta` [m^3].

        This is the quantity whose ``x``-gradient, scaled by ``g``, forms the
        hydrostatic pressure term of Eq. 2.2.
        """

    @abstractmethod
    def depth(self, area: ArrayLike) -> FloatArray:
        """Return the inverted depth :math:`y(A)` [m].

        Parameters
        ----------
        area
            Flow area [m^2]; values at or below zero map to zero depth.
        """

    # -- derived quantities -------------------------------------------------
    def hydraulic_radius(self, y: ArrayLike) -> FloatArray:
        """Return the hydraulic radius ``R = A / P`` [m]."""
        return _safe_ratio(self.area(y), self.wetted_perimeter(y))

    def hydraulic_depth(self, y: ArrayLike) -> FloatArray:
        """Return the hydraulic depth ``D = A / T`` [m]."""
        return _safe_ratio(self.area(y), self.top_width(y))

    def volume_per_cell(self, y: ArrayLike, dx: float) -> FloatArray:
        """Return surface storage per cell [m^3] for the mass ledger.

        Parameters
        ----------
        y
            Flow depth [m].
        dx
            Cell length [m].
        """
        return self.area(y) * dx

    def velocity(self, discharge: ArrayLike, y: ArrayLike) -> FloatArray:
        """Return flow velocity ``V = Q / A`` [m/s], zero where dry."""
        return _safe_ratio(_as_array(discharge), self.area(y))

    def froude_from_discharge(self, discharge: ArrayLike, y: ArrayLike) -> FloatArray:
        """Return the Froude number ``Fr = V / sqrt(g D)`` from discharge (Eq. 2.19).

        Parameters
        ----------
        discharge
            Discharge per cell [m^3/s]. Note that
            :func:`sism.domain.hydraulics.wave_speeds.froude` takes *velocity*
            instead; this method exists so callers holding a discharge do not
            have to divide by area themselves.
        y
            Flow depth [m].
        """
        g = 9.81
        d = self.hydraulic_depth(y)
        celerity = np.sqrt(g * d)
        v = self.velocity(discharge, y)
        return _safe_ratio(v, celerity)

    # -- representation -----------------------------------------------------
    @property
    def parameters(self) -> dict[str, float]:
        """Return the geometric parameters that define this section."""
        return {}

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        """Return a compact representation with the defining parameters."""
        params = ", ".join(f"{k}={v:g}" for k, v in self.parameters.items())
        inner = f"({params})" if params else "()"
        return f"{type(self).__name__}{inner}"


# Imported last to avoid a circular import at module definition time.
from sism.domain.enums import SectionKind as SectionKindLike  # noqa: E402
