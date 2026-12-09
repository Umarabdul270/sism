r"""Kostiakov and Kostiakov-Lewis empirical infiltration models.

Kostiakov (thesis Eq. 2.6-2.7, and Eq. 3.22-3.23 in SI form)
    A two-parameter power law describing cumulative infiltration:

    .. math::

        Z(t) = K t^{a}, \\qquad i(t) = \\frac{dZ}{dt} = K a\\, t^{a-1}

    with ``0 < a < 1`` for the physically observed decay. The model has no
    steady-state term, so the rate tends to zero as ``t -> infinity``, which
    under-predicts long events.

Kostiakov-Lewis (thesis Eq. 2.8-2.9)
    Adds a steady-state rate equal to the basic infiltration rate:

    .. math::

        Z(t) = K t^{a} + i_s t, \\qquad i(t) = K a\\, t^{a-1} + i_s

    This is the form recommended for single surface irrigation events and is
    the default in SIRMOD/WinSRFR practice (Walker & Skogerboe, 1987; Walker,
    2003), so it is the default here.

Units
-----
``K`` has units of ``m / s^a``, so ``K`` is not directly comparable between
different exponents ``a``. Both models expose :attr:`parameters` in SI, and
the input layer converts from the mm/min convention used in field data.

Notes
-----
Both models are undefined at ``t = 0`` (the rate diverges for ``a < 1``). The
solver only evaluates the rate over a finite time step where ``tau > 0``, and
this module returns zero at ``t = 0`` rather than infinity so that a dry cell
cannot generate a non-finite source term.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from sism.domain.enums import InfiltrationKind
from sism.domain.infiltration.base import FloatArray, InfiltrationModel, _non_negative


class KostiakovModel(InfiltrationModel):
    """Two-parameter Kostiakov power law.

    Parameters
    ----------
    k
        Empirical coefficient [m/s^a]; must be positive.
    a
        Empirical exponent [-]; strictly between 0 and 1 for a decaying rate.
    """

    name = InfiltrationKind.KOSTIAKOV.value

    def __init__(self, k: float, a: float) -> None:
        kk, aa = float(k), float(a)
        if not np.isfinite(kk) or kk <= 0.0:
            raise ValueError(f"Kostiakov coefficient k must be positive; got {k!r}")
        if not 0.0 < aa < 1.0:
            raise ValueError(
                "Kostiakov exponent a must lie strictly between 0 and 1 "
                f"for a physically decaying rate; got {a!r}"
            )
        self._k, self._a = kk, aa

    @property
    def parameters(self) -> dict[str, float]:
        """Return ``{"k", "a"}`` in SI units."""
        return {"k": self._k, "a": self._a}

    def rate(self, t: ArrayLike) -> FloatArray:
        """Return ``i(t) = K a t^(a-1)`` [m/s], zero at ``t = 0``."""
        tt = _non_negative(t)
        with np.errstate(divide="ignore", invalid="ignore"):
            i = self._k * self._a * tt ** (self._a - 1.0)
        return np.where(tt > 0.0, i, 0.0)

    def cumulative(self, t: ArrayLike) -> FloatArray:
        """Return ``Z(t) = K t^a`` [m]."""
        return self._k * _non_negative(t) ** self._a

    def inverse_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return ``t = (Z / K)^(1/a)`` [s] (closed form)."""
        zz = _non_negative(z)
        return (zz / self._k) ** (1.0 / self._a)


class KostiakovLewisModel(InfiltrationModel):
    """Kostiakov-Lewis infiltration: power law plus steady-state rate.

    Parameters
    ----------
    k
        Empirical coefficient [m/s^a]; must be positive.
    a
        Empirical exponent [-]; strictly between 0 and 1.
    i_s
        Basic (steady) infiltration rate [m/s]; non-negative. A value of zero
        reduces the model exactly to :class:`KostiakovModel`.

    Notes
    -----
    The cumulative form is linear in ``i_s`` and power-law in ``t``, so the
    inverse exists but has no elementary closed form for general ``a``. It is
    obtained here by safeguarded Newton iteration on

    .. math::

        f(t) = K t^{a} + i_s t - Z

    which is strictly increasing for ``t > 0`` (hence the root is unique),
    with a bisection fallback that guarantees convergence.
    """

    name = InfiltrationKind.KOSTIAKOV_LEWIS.value

    def __init__(self, k: float, a: float, i_s: float) -> None:
        kk, aa, iss = float(k), float(a), float(i_s)
        if not np.isfinite(kk) or kk <= 0.0:
            raise ValueError(f"Kostiakov-Lewis coefficient k must be positive; got {k!r}")
        if not 0.0 < aa < 1.0:
            raise ValueError(
                "Kostiakov-Lewis exponent a must lie strictly between 0 and 1; " f"got {a!r}"
            )
        if not np.isfinite(iss) or iss < 0.0:
            raise ValueError(f"Steady rate i_s must be non-negative; got {i_s!r}")
        self._k, self._a, self._i_s = kk, aa, iss

    @property
    def parameters(self) -> dict[str, float]:
        """Return ``{"k", "a", "i_s"}`` in SI units."""
        return {"k": self._k, "a": self._a, "i_s": self._i_s}

    def rate(self, t: ArrayLike) -> FloatArray:
        """Return ``i(t) = K a t^(a-1) + i_s`` [m/s]."""
        tt = _non_negative(t)
        with np.errstate(divide="ignore", invalid="ignore"):
            transient = self._k * self._a * tt ** (self._a - 1.0)
        transient = np.where(tt > 0.0, transient, 0.0)
        # At t = 0 the transient term is singular; return the finite steady
        # rate so the source term stays bounded for a freshly wetted cell.
        return np.where(tt > 0.0, transient + self._i_s, self._i_s)

    def cumulative(self, t: ArrayLike) -> FloatArray:
        """Return ``Z(t) = K t^a + i_s t`` [m]."""
        tt = _non_negative(t)
        return self._k * tt**self._a + self._i_s * tt

    def inverse_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return the time for cumulative infiltration ``z`` [s].

        Uses safeguarded Newton iteration with a bisection fallback; the
        function is strictly increasing on ``t > 0`` so the root is unique.
        """
        zz = np.asarray(z, dtype=np.float64)
        shape = zz.shape
        flat = _non_negative(zz).ravel()
        n = flat.size

        # Bracketing. Z(t) = K t^a + i_s t is strictly increasing on t > 0 and
        # Z(0) = 0, so t = 0 is a valid lower bound. If i_s > 0 then
        # Z(t) >= i_s t, hence t <= Z / i_s is an exact upper bound; otherwise
        # grow an upper bound until it brackets the root.
        lo: FloatArray = np.zeros(n, dtype=np.float64)
        hi: FloatArray = (
            flat / self._i_s if self._i_s > 0.0 else np.ones(n, dtype=np.float64) + flat
        )

        for _ in range(200):
            f_hi = self._cum(hi) - flat
            bad = f_hi < 0.0
            if not np.any(bad):
                break
            hi = np.where(bad, hi * 2.0 + 1.0, hi)
        else:  # pragma: no cover - defensive
            raise RuntimeError("Failed to bracket the Kostiakov-Lewis inverse")

        # Safeguarded Newton with bisection fallback, vectorised over cells.
        t = 0.5 * (lo + hi)
        for _ in range(120):
            f = self._cum(t) - flat
            df = self._rate(t)
            active = np.abs(f) > 1e-14 * (1.0 + flat)
            if not np.any(active):
                break
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(df > 0.0, f / df, 0.0)
            t_new = t - step
            # Any Newton step leaving the bracket is replaced by bisection.
            outside = (t_new <= lo) | (t_new >= hi) | ~np.isfinite(t_new)
            t_new = np.where(outside, 0.5 * (lo + hi), t_new)
            # Refresh the bracket, then accept the candidate.
            f_new = self._cum(t_new) - flat
            lo = np.where(f_new < 0.0, t_new, lo)
            hi = np.where(f_new > 0.0, t_new, hi)
            t = np.where(active, t_new, t)

        out = np.where(flat > 0.0, t, 0.0)
        return out.reshape(shape)

    # -- scalar helpers used by the vectorised inverse ----------------------
    def _cum(self, t: ArrayLike) -> FloatArray:
        """Cumulative infiltration for strictly positive ``t``."""
        tt = np.asarray(t, dtype=np.float64)
        return np.asarray(self._k * tt**self._a + self._i_s * tt, dtype=np.float64)

    def _rate(self, t: ArrayLike) -> FloatArray:
        """Rate for strictly positive ``t``."""
        tt = np.maximum(np.asarray(t, dtype=np.float64), 1e-300)
        with np.errstate(divide="ignore", invalid="ignore"):
            transient = self._k * self._a * tt ** (self._a - 1.0)
        return np.asarray(transient + self._i_s, dtype=np.float64)

    def rate_from_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return ``i`` at cumulative depth ``z`` via the inverse time."""
        return self.rate(self.inverse_cumulative(z))
