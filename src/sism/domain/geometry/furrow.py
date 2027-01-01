r"""Furrow cross-sections: triangular and power-law (parabolic).

A furrow is a small channel cut between crop rows. Two families are used in
practice and both are implemented here:

Triangular section (thesis Eq. 3.1-3.6)
    Defined by the side slope ``z`` (horizontal : vertical). With depth ``y``,

    .. math::

        A = z y^2, \\quad T = 2 z y, \\quad P = 2 y \\sqrt{1 + z^2}

    and the first moment of area, required for the hydrostatic pressure flux
    in Eq. 2.2, is

    .. math::

        I_1(y) = \\int_0^y A(\\eta)\\,d\\eta = \\frac{z y^3}{3}

Power-law section (thesis Eq. 3.7-3.9)
    Described by Walker & Skogerboe (1987) using top width and area as power
    functions of depth,

    .. math::

        T = \\rho_1 y^{\\rho_2 - 1}, \\qquad A = \\frac{\\rho_1}{\\rho_2} y^{\\rho_2}

    from which the wetted perimeter follows by integrating the surface
    element along the wetted boundary:

    .. math::

        P = 2 \\int_0^y \\sqrt{1 + \\left(\\frac{dT}{2\\,d\\eta}\\right)^{2}} d\\eta

    The integral has no elementary closed form for general :math:`\\rho_2`, so
    it is evaluated with fixed-order Gauss-Legendre quadrature on a mapped
    interval. The integrand is smooth away from ``eta = 0`` when
    :math:`\\rho_2 > 1`, which is the physically admissible range, and the
    quadrature is exact to machine precision for the parabolic case
    :math:`\\rho_2 = 2` where the boundary is a parabola.

    The first moment is available in closed form:

    .. math::

        I_1(y) = \\frac{\\rho_1}{\\rho_2 (\\rho_2 + 1)} y^{\\rho_2 + 1}

Notes
-----
The parabolic furrow is the power-law section with :math:`\\rho_2 = 2`; it is
provided as a named convenience class because it is the most commonly fitted
shape in field practice.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from sism.domain.enums import SectionKind
from sism.domain.geometry.base import CrossSection, FloatArray, _as_array


def _as_positive_scalar(value: float, name: str) -> float:
    """Validate that ``value`` is a finite positive scalar."""
    v = float(value)
    if not np.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value!r}")
    return v


class TriangularSection(CrossSection):
    """V-shaped furrow with side slope ``z`` (horizontal : vertical).

    Parameters
    ----------
    z
        Side slope, horizontal distance per unit vertical rise. Must be
        positive. A value of ``0.5`` describes a furrow 1 m wide at 1 m depth.

    Examples
    --------
    >>> sec = TriangularSection(z=0.5)
    >>> float(sec.area(0.1))          # z * y^2
    0.005
    >>> float(sec.top_width(0.1))     # 2 * z * y
    0.1
    """

    kind = SectionKind.TRIANGULAR

    def __init__(self, z: float) -> None:
        self._z = _as_positive_scalar(z, "Side slope z")

    @property
    def z(self) -> float:
        """Side slope (H:V)."""
        return self._z

    @property
    def parameters(self) -> dict[str, float]:
        """Return the defining parameters."""
        return {"z": self._z}

    def area(self, y: ArrayLike) -> FloatArray:
        """Return ``A = z y^2`` [m^2]."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.asarray(self._z * yy * yy, dtype=np.float64)

    def top_width(self, y: ArrayLike) -> FloatArray:
        """Return ``T = 2 z y`` [m]."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.asarray(2.0 * self._z * yy, dtype=np.float64)

    def wetted_perimeter(self, y: ArrayLike) -> FloatArray:
        """Return ``P = 2 y sqrt(1 + z^2)`` [m]."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.asarray(2.0 * yy * float(np.sqrt(1.0 + self._z**2)), dtype=np.float64)

    def first_moment(self, y: ArrayLike) -> FloatArray:
        """Return ``I1 = z y^3 / 3`` [m^3]."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.asarray(self._z * yy**3 / 3.0, dtype=np.float64)

    def depth(self, area: ArrayLike) -> FloatArray:
        """Return ``y = sqrt(A / z)`` [m] (closed form)."""
        aa = np.maximum(_as_array(area), 0.0)
        return np.asarray(np.sqrt(aa / self._z), dtype=np.float64)


class PowerLawSection(CrossSection):
    """Power-law furrow defined by shape parameters ``rho1`` and ``rho2``.

    Parameters
    ----------
    rho1
        Top-width coefficient [m^(2-rho2)]; positive.
    rho2
        Top-width exponent [dimensionless]; must exceed 1 so that the
        section closes at the bed and the wetted perimeter integrand is
        integrable.
    perimeter_quadrature_order
        Number of Gauss-Legendre nodes used for the wetted-perimeter
        integral. Default 64, which is exact for the parabolic case.

    Notes
    -----
    ``rho2 = 2`` corresponds to a parabolic furrow; see
    :class:`ParabolicSection`.
    """

    kind = SectionKind.POWER_LAW
    _perimeter_order = 64

    def __init__(self, rho1: float, rho2: float, perimeter_quadrature_order: int = 64) -> None:
        self._rho1 = _as_positive_scalar(rho1, "Power-law coefficient rho1")
        self._rho2 = _as_positive_scalar(rho2, "Power-law exponent rho2")
        if self._rho2 <= 1.0:
            raise ValueError(
                "Power-law exponent rho2 must exceed 1 for a closed section; " f"got {rho2!r}"
            )
        if perimeter_quadrature_order < 8:
            raise ValueError("perimeter_quadrature_order must be at least 8")
        self._perimeter_order = int(perimeter_quadrature_order)

        # Fixed Gauss-Legendre nodes and weights on [-1, 1], mapped to [0, 1]
        # by eta = (xi + 1) / 2 with weight factor 1/2. Computed once.
        nodes, weights = np.polynomial.legendre.leggauss(self._perimeter_order)
        self._etha = 0.5 * (nodes + 1.0)
        self._eweights = 0.5 * weights

    @property
    def rho1(self) -> float:
        """Top-width coefficient."""
        return self._rho1

    @property
    def rho2(self) -> float:
        """Top-width exponent."""
        return self._rho2

    @property
    def parameters(self) -> dict[str, float]:
        """Return the defining parameters."""
        return {"rho1": self._rho1, "rho2": self._rho2}

    def top_width(self, y: ArrayLike) -> FloatArray:
        """Return ``T = rho1 y^(rho2 - 1)`` [m]."""
        yy = np.maximum(_as_array(y), 0.0)
        with np.errstate(invalid="ignore"):
            t = self._rho1 * yy ** (self._rho2 - 1.0)
        return np.where(yy > 0.0, t, 0.0)

    def area(self, y: ArrayLike) -> FloatArray:
        """Return ``A = rho1 y^rho2 / rho2`` [m^2]."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.asarray(self._rho1 * yy**self._rho2 / self._rho2, dtype=np.float64)

    def first_moment(self, y: ArrayLike) -> FloatArray:
        """Return ``I1 = rho1 y^(rho2 + 1) / (rho2 (rho2 + 1))`` [m^3]."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.asarray(
            self._rho1 * yy ** (self._rho2 + 1.0) / (self._rho2 * (self._rho2 + 1.0)),
            dtype=np.float64,
        )

    def wetted_perimeter(self, y: ArrayLike) -> FloatArray:
        """Return the wetted perimeter [m] by Gauss-Legendre quadrature.

        The boundary half-width at depth ``eta`` is ``T(eta) / 2``; its
        derivative with respect to depth is
        ``0.5 * rho1 * (rho2 - 1) * eta^(rho2 - 2)``.
        """
        raw = np.maximum(_as_array(y), 0.0)
        yy = np.atleast_1d(raw)
        eta = yy[:, None] * self._etha[None, :]  # (n_cells, n_nodes)
        with np.errstate(divide="ignore", invalid="ignore"):
            dt_half = 0.5 * self._rho1 * (self._rho2 - 1.0) * eta ** (self._rho2 - 2.0)
        integrand = np.sqrt(1.0 + dt_half**2)
        # Zero-depth rows integrate to zero without special-casing.
        integrand = np.where(eta > 0.0, integrand, 1.0)
        half = integrand @ self._eweights  # integral over [0, y]
        perimeter = np.where(yy > 0.0, 2.0 * yy * half, 0.0)
        # Preserve the input shape so that scalar calls return 0-d arrays.
        return perimeter.reshape(raw.shape)

    def depth(self, area: ArrayLike) -> FloatArray:
        """Return ``y = (rho2 A / rho1)^(1/rho2)`` [m] (closed form)."""
        aa = np.maximum(_as_array(area), 0.0)
        return np.asarray((self._rho2 * aa / self._rho1) ** (1.0 / self._rho2), dtype=np.float64)


class ParabolicSection(PowerLawSection):
    """Parabolic furrow cross-section.

    Parameters
    ----------
    rho1
        Top-width coefficient [m^1/2]; the surface width is
        ``T = rho1 * sqrt(y)``.

    Notes
    -----
    A parabolic section with the vertex at the bed has ``T ∝ y^(1/2)``, so in
    the Walker & Skogerboe power-law parameterisation this is
    ``rho2 = 3/2`` (not 2, which would give a *linear* top width, i.e. a
    triangular section). The shape coefficient and the parabola coefficient
    ``k`` in ``x^2 = k y`` are related by ``rho1 = 2 / sqrt(k)``.

    Because ``rho2 = 3/2`` is fractional, the wetted-perimeter integral has no
    elementary closed form and is evaluated by the inherited Gauss-Legendre
    quadrature. The quadrature is validated in the test suite against the
    triangular closed form obtained at ``rho2 = 2``, where both are exact.
    """

    kind = SectionKind.PARABOLIC

    def __init__(self, rho1: float) -> None:
        super().__init__(rho1=rho1, rho2=1.5)

    @property
    def parameters(self) -> dict[str, float]:
        """Return the defining parameters."""
        return {"rho1": self._rho1}

    @classmethod
    def from_parabola_coefficient(cls, k: float) -> ParabolicSection:
        """Build a parabolic section from ``k`` in ``x^2 = k y``.

        Parameters
        ----------
        k
            Parabola coefficient [m]; positive.
        """
        kk = _as_positive_scalar(k, "Parabola coefficient k")
        return cls(rho1=2.0 / float(np.sqrt(kk)))
