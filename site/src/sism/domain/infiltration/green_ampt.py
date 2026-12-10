r"""Green-Ampt infiltration model.

The Green-Ampt model (thesis Eq. 2.10) is the physically based option in SISM.
It assumes a sharp wetting front separating a saturated wetted zone from soil
at initial water content, and follows from Darcy's law plus mass conservation:

.. math::

    i(t) = K_s \\left(1 + \\frac{\\psi \\, \\Delta\\theta}{F(t)}\\right)

with the implicit cumulative relation

.. math::

    F(t) = K_s t + \\psi \\, \\Delta\\theta \\ln\\!\\left(1 + \\frac{F(t)}
           {\\psi \\, \\Delta\\theta}\\right)

where

``K_s``
    Saturated hydraulic conductivity [m/s].
``psi``
    Wetting-front suction (capillary head) [m].
``dtheta``
    Change in volumetric water content across the front [-].

Because ``F`` appears on both sides, the time-depth relation is implicit. The
solution used here is the standard substitution

.. math::

    F^{*} = \\frac{F}{\\psi \\Delta\\theta}, \\qquad
    t^{*} = \\frac{K_s t}{\\psi \\Delta\\theta}, \\qquad
    F^{*} - \\ln(1 + F^{*}) = t^{*}

which needs no iteration for the inverse direction (time -> depth is a
one-dimensional root find in a monotone function) and inverts to

.. math::

    t = \\frac{\\psi \\Delta\\theta}{K_s}\\left[F^{*} - \\ln(1 + F^{*})\\right]

in closed form for depth -> time. That closed form is what is implemented for
:meth:`inverse_cumulative`, so the volume-balance solver gets an exact advance
relation with no inner iteration.

Why this model matters for the thesis
-------------------------------------
Fuentes et al. (2022) showed that empirical Kostiakov models represent a
single irrigation event, whereas Green-Ampt can represent subsequent events
because its parameters are physical. SISM therefore implements both and lets
the comparison be made under identical hydraulics.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from sism.domain.enums import InfiltrationKind
from sism.domain.infiltration.base import FloatArray, InfiltrationModel, _non_negative


class GreenAmptModel(InfiltrationModel):
    """Green-Ampt infiltration with a sharp wetting front.

    Parameters
    ----------
    ks
        Saturated hydraulic conductivity [m/s]; positive.
    psi
        Wetting-front suction head [m]; positive.
    dtheta
        Change in volumetric water content across the wetting front [-];
        strictly between 0 and 1.

    Raises
    ------
    ValueError
        If any parameter is outside its physically admissible range.
    """

    name = InfiltrationKind.GREEN_AMPT.value

    def __init__(self, ks: float, psi: float, dtheta: float) -> None:
        ks_, psi_, dth_ = float(ks), float(psi), float(dtheta)
        if not np.isfinite(ks_) or ks_ <= 0.0:
            raise ValueError(f"Saturated conductivity ks must be positive; got {ks!r}")
        if not np.isfinite(psi_) or psi_ <= 0.0:
            raise ValueError(f"Wetting-front suction psi must be positive; got {psi!r}")
        if not 0.0 < dth_ <= 1.0:
            raise ValueError(f"Moisture deficit dtheta must lie in (0, 1]; got {dtheta!r}")
        self._ks, self._psi, self._dtheta = ks_, psi_, dth_

    @property
    def parameters(self) -> dict[str, float]:
        """Return ``{"ks", "psi", "dtheta"}`` in SI units."""
        return {"ks": self._ks, "psi": self._psi, "dtheta": self._dtheta}

    @property
    def _capillary_depth(self) -> float:
        """Return ``psi * dtheta`` [m], the characteristic capillary depth."""
        return self._psi * self._dtheta

    # -- implicit cumulative relation ---------------------------------------
    def _delta(self, f_star: ArrayLike) -> FloatArray:
        """Return ``F* - ln(1 + F*)``, the dimensionless time."""
        fs = np.maximum(np.asarray(f_star, dtype=np.float64), 0.0)
        return np.asarray(fs - np.log1p(fs), dtype=np.float64)

    def _solve_f_star(self, t_star: ArrayLike) -> FloatArray:
        """Invert ``F* - ln(1 + F*) = t*`` for ``F*`` by safeguarded Newton.

        The function is strictly increasing and convex on ``F* > 0``, with
        ``delta ~ F*^2 / 2`` near the origin (which Newton handles poorly), so
        the iteration starts from the large-``F*`` asymptote and is bracketed
        by bisection.
        """
        ts = _non_negative(t_star)
        lo = np.zeros_like(ts)
        hi = ts + 1.0
        for _ in range(200):
            bad = self._delta(hi) < ts
            if not np.any(bad):
                break
            hi = np.where(bad, hi * 2.0 + 1.0, hi)
        else:  # pragma: no cover - defensive
            raise RuntimeError("Failed to bracket the Green-Ampt inverse")

        fs = np.maximum(hi, 1e-12)
        for _ in range(100):
            resid = self._delta(fs) - ts
            deriv = fs / (1.0 + fs)
            active = np.abs(resid) > 1e-15 * (1.0 + ts)
            if not np.any(active):
                break
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(deriv > 0.0, resid / deriv, 0.0)
            candidate = fs - step
            outside = (candidate <= lo) | (candidate >= hi) | ~np.isfinite(candidate)
            candidate = np.where(outside, 0.5 * (lo + hi), candidate)
            resid_new = self._delta(candidate) - ts
            lo = np.where(resid_new < 0.0, candidate, lo)
            hi = np.where(resid_new > 0.0, candidate, hi)
            fs = np.where(active, candidate, fs)
        return np.where(ts > 0.0, fs, 0.0)

    # -- public API ---------------------------------------------------------
    def cumulative(self, t: ArrayLike) -> FloatArray:
        """Return cumulative infiltration ``F(t)`` [m].

        Solves the implicit relation ``F* - ln(1 + F*) = K_s t / (psi dtheta)``.
        """
        scale = self._capillary_depth
        t_star = self._ks * _non_negative(t) / scale
        return self._solve_f_star(t_star) * scale

    def rate(self, t: ArrayLike) -> FloatArray:
        """Return ``i(t) = K_s (1 + psi dtheta / F)`` [m/s].

        At ``t = 0`` the cumulative depth vanishes and the bracketed factor
        diverges; the physically meaningful limit is the saturated
        conductivity plus the capillary contribution, which is unbounded in the
        sharp-front idealisation. To keep source terms finite for a freshly
        wetted cell, ``t = 0`` returns ``K_s``.
        """
        f = self.cumulative(t)
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = 1.0 + self._capillary_depth / np.maximum(f, 1e-300)
        i = self._ks * factor
        return np.where(np.asarray(t, dtype=np.float64) > 0.0, i, self._ks)

    def inverse_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return the time at which cumulative infiltration equals ``z`` [s].

        Closed form: ``t = (psi dtheta / K_s) [F* - ln(1 + F*)]`` with
        ``F* = z / (psi dtheta)``.
        """
        scale = self._capillary_depth
        f_star = _non_negative(z) / scale
        return scale / self._ks * self._delta(f_star)

    def rate_from_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return the rate at a given cumulative depth [m/s] (explicit form)."""
        zz = _non_negative(z)
        with np.errstate(divide="ignore", invalid="ignore"):
            factor = 1.0 + self._capillary_depth / np.maximum(zz, 1e-300)
        i = self._ks * factor
        return np.where(zz > 0.0, i, self._ks)
