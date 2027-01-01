r"""Swartzendruber infiltration model.

The Swartzendruber model (thesis Eq. 2.16 and the cumulative companion) is the
third infiltration option. It interpolates between empirical and physically
based descriptions by combining a transient sorptivity-driven term with a
steady conductivity term in a form that reproduces the observed "anomalous"
early-time behaviour of some soils, where cumulative infiltration rises faster
than a simple power law predicts.

The form implemented here is the commonly used two-term representation

.. math::

    i(t) = K_s + \\frac{S_s}{2\\sqrt{t}}, \\qquad
    Z(t) = K_s t + S_s \\sqrt{t}

where

``Ks``
    Saturated hydraulic conductivity (steady rate) [m/s].
``Ss``
    Soil sorptivity [m/s^(1/2)]; see Jacka et al. (2016) as cited in the
    thesis. Measured in mm/min^(1/2) in field practice and converted to SI in
    the input layer.

This is algebraically equivalent to the Philip two-term equation, which is
why the inverse is available in closed form: with ``u = sqrt(t)`` the
cumulative relation becomes a quadratic ``Ks u^2 + Ss u - Z = 0``.

Notes
-----
Equation 2.16 in the thesis is written with an additional ``As`` coefficient
on the transient term. It is retained in :attr:`parameters` for traceability
with the source document and defaults to unity, so that the implemented
two-term form is obtained exactly; setting ``As`` rescales the sorptivity.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from sism.domain.enums import InfiltrationKind
from sism.domain.infiltration.base import FloatArray, InfiltrationModel, _non_negative


class SwartzendruberModel(InfiltrationModel):
    """Swartzendruber (two-term sorptivity) infiltration model.

    Parameters
    ----------
    ks
        Saturated hydraulic conductivity [m/s]; positive.
    ss
        Sorptivity [m/s^(1/2)]; positive.
    as
        Transient-term coefficient [-]; positive, default 1.0. Retained for
        traceability with thesis Eq. 2.16.

    Raises
    ------
    ValueError
        If any parameter is not finite and positive.
    """

    name = InfiltrationKind.SWARTZENDRUBER.value

    def __init__(self, ks: float, ss: float, as_: float = 1.0) -> None:
        ks_, ss_, as__ = float(ks), float(ss), float(as_)
        for label, value in (("ks", ks_), ("ss", ss_), ("as", as__)):
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"Swartzendruber parameter {label} must be positive; got {value!r}"
                )
        self._ks, self._ss, self._as = ks_, ss_, as__

    @property
    def parameters(self) -> dict[str, float]:
        """Return ``{"ks", "ss", "as"}`` in SI units."""
        return {"ks": self._ks, "ss": self._ss, "as": self._as}

    def rate(self, t: ArrayLike) -> FloatArray:
        """Return ``i(t) = K_s + As S_s / (2 sqrt(t))`` [m/s].

        At ``t = 0`` the transient term is singular; the finite steady rate is
        returned instead so that the continuity source term stays bounded.
        """
        tt = _non_negative(t)
        with np.errstate(divide="ignore", invalid="ignore"):
            transient = 0.5 * self._as * self._ss / np.sqrt(tt)
        i = self._ks + transient
        # At t = 0, the limit is the steady rate.
        return np.where(tt > 0.0, i, self._ks)

    def cumulative(self, t: ArrayLike) -> FloatArray:
        """Return ``Z(t) = K_s t + As S_s sqrt(t)`` [m]."""
        tt = _non_negative(t)
        return np.asarray(self._ks * tt + self._as * self._ss * np.sqrt(tt), dtype=np.float64)

    def inverse_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return the time for cumulative infiltration ``z`` [s].

        Solves ``K_s u^2 + As S_s u - Z = 0`` for ``u = sqrt(t)`` and returns
        ``t = u^2``. The positive root is unique.
        """
        zz = _non_negative(z)
        a = self._ks
        b = self._as * self._ss
        disc = b * b + 4.0 * a * zz
        u = (-b + np.sqrt(disc)) / (2.0 * a)
        return np.where(zz > 0.0, u * u, 0.0)

    def rate_from_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return the rate at a given cumulative depth [m/s]."""
        t = self.inverse_cumulative(z)
        return self.rate(t)
