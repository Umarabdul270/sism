r"""Rectangular cross-sections for border and basin surfaces.

A border is a strip of land between levees; a basin is a level enclosed plot.
Both are represented as wide rectangular sections of width ``B`` (thesis
Eq. 3.10-3.21):

.. math::

    A = B y, \\quad T = B, \\quad P = B + 2y, \\quad I_1 = \\frac{B y^2}{2}

The wetted perimeter includes the two side levees, which matters for the
Manning friction slope in narrow borders. A basin is level and fully enclosed,
so its downstream boundary carries zero discharge (thesis Sec. 3.8.4); the
geometry itself is identical to a border, and the difference is expressed in
:class:`~sism.domain.enums.DownstreamKind`, not here.

For very wide sheets (``B >> y``) the levee contribution is negligible and
``P -> B``, reproducing the classical "unit-width" approximation; this is
asserted in the test suite as a limiting case.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from sism.domain.enums import SectionKind
from sism.domain.geometry.base import CrossSection, FloatArray, _as_array


class RectangularSection(CrossSection):
    """Rectangular section of width ``B``.

    Parameters
    ----------
    width
        Surface width [m]; must be positive.

    Examples
    --------
    >>> sec = RectangularSection(width=6.0)
    >>> float(sec.area(0.05))
    0.3
    """

    kind = SectionKind.RECTANGULAR

    def __init__(self, width: float) -> None:
        w = float(width)
        if not np.isfinite(w) or w <= 0.0:
            raise ValueError(f"Section width must be finite and positive; got {width!r}")
        self._width = w

    @property
    def width(self) -> float:
        """Section width ``B`` [m]."""
        return self._width

    @property
    def parameters(self) -> dict[str, float]:
        """Return the defining parameters."""
        return {"width": self._width}

    def area(self, y: ArrayLike) -> FloatArray:
        """Return ``A = B y`` [m^2]."""
        return np.asarray(self._width * np.maximum(_as_array(y), 0.0), dtype=np.float64)

    def top_width(self, y: ArrayLike) -> FloatArray:
        """Return ``T = B`` [m], independent of depth."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.where(yy > 0.0, self._width, 0.0)

    def wetted_perimeter(self, y: ArrayLike) -> FloatArray:
        """Return ``P = B + 2y`` [m], including both levees."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.where(yy > 0.0, self._width + 2.0 * yy, 0.0)

    def first_moment(self, y: ArrayLike) -> FloatArray:
        """Return ``I1 = B y^2 / 2`` [m^3]."""
        yy = np.maximum(_as_array(y), 0.0)
        return np.asarray(0.5 * self._width * yy * yy, dtype=np.float64)

    def depth(self, area: ArrayLike) -> FloatArray:
        """Return ``y = A / B`` [m] (closed form)."""
        return np.asarray(np.maximum(_as_array(area), 0.0) / self._width, dtype=np.float64)
