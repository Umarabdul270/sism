"""Infiltration model protocol.

An infiltration model answers three questions, and a surface irrigation
solver needs all three at different points in the algorithm:

``rate(t)``
    Instantaneous infiltration rate :math:`i(t)` [m/s]. Used as the sink term
    in the continuity equation (Eq. 2.1) during the hydraulic solve.
``cumulative(t)``
    Cumulative infiltration depth :math:`Z(t)` [m]. Used by the mass ledger
    and by the volume-balance solver (Eq. 2.5).
``inverse_cumulative(Z)``
    Time at which cumulative infiltration reaches ``Z``. Used by the
    volume-balance and kinematic-wave advance routines, where the advance
    trajectory is obtained by inverting the infiltration relation rather than
    by integrating momentum.

Units
-----
All rates are volumetric depth per unit surface area per second [m/s];
all cumulative depths are [m]. Time is [s]. Field data in mm/min must be
converted in the input layer, never here.

Design note
-----------
``inverse_cumulative`` raises :class:`NotImplementedError` for models where no
closed or robust inverse exists. That is deliberate: the configuration
validator uses it to reject a volume-balance run with a model that cannot
supply an advance trajectory, rather than letting the solver silently produce
a wrong answer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


class InfiltrationModel(ABC):
    """Abstract base for infiltration models.

    Attributes
    ----------
    name
        Short identifier, matching :class:`~sism.domain.enums.InfiltrationKind`.
    """

    name: str

    @abstractmethod
    def rate(self, t: ArrayLike) -> FloatArray:
        """Return the instantaneous infiltration rate :math:`i(t)` [m/s]."""

    @abstractmethod
    def cumulative(self, t: ArrayLike) -> FloatArray:
        """Return the cumulative infiltration depth :math:`Z(t)` [m]."""

    @abstractmethod
    def inverse_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return the time at which cumulative infiltration equals ``z`` [s]."""

    def rate_from_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return the infiltration rate at a given cumulative depth [m/s].

        The default implementation differentiates :meth:`cumulative`
        numerically; subclasses with an explicit relationship should override.

        Parameters
        ----------
        z
            Cumulative infiltration [m].
        """
        raise NotImplementedError

    @property
    def parameters(self) -> dict[str, float]:
        """Return the model parameters in SI units."""
        return {}

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        """Return a compact representation with the model parameters."""
        params = ", ".join(f"{k}={v:g}" for k, v in self.parameters.items())
        return f"{type(self).__name__}({params})"


class SpatiallyVaryingInfiltration(InfiltrationModel):
    """Apply cell-specific infiltration response to an existing soil model.

    Parameters
    ----------
    model
        The homogeneous infiltration model to wrap.
    factors
        One positive relative infiltration factor per computational cell. A
        factor of one reproduces ``model`` exactly; a factor of two doubles its
        rate and cumulative depth at a given opportunity time.
    positions
        Cell-centre coordinates [m], used by the volume-balance quadrature.
        If omitted, cell indices are used as positions.

    Notes
    -----
    This is deliberately a *response multiplier*, not a claim that every
    physical parameter has been independently calibrated. It provides the
    cell-specific variability allowed by thesis Sec. 1.5.2 while retaining one
    auditable infiltration curve per cell. Use :func:`estimate_parameters` in
    the application layer when parameter-level calibration is required.
    """

    def __init__(
        self,
        model: InfiltrationModel,
        factors: ArrayLike,
        positions: ArrayLike | None = None,
    ) -> None:
        self.model = model
        self.name = model.name
        f = np.asarray(factors, dtype=np.float64)
        if f.ndim != 1 or f.size == 0:
            raise ValueError(
                "spatial infiltration factors must be a non-empty one-dimensional array"
            )
        if not np.all(np.isfinite(f)) or np.any(f <= 0.0):
            raise ValueError("spatial infiltration factors must be finite and positive")
        self.factors: FloatArray = f.copy()
        self.positions: FloatArray
        if positions is None:
            self.positions = np.arange(f.size, dtype=np.float64)
        else:
            p = np.asarray(positions, dtype=np.float64)
            if p.shape != f.shape or not np.all(np.isfinite(p)):
                raise ValueError("spatial infiltration positions must align with factors")
            if p.size > 1 and np.any(np.diff(p) <= 0.0):
                raise ValueError("spatial infiltration positions must increase strictly")
            self.positions = p.copy()

    @property
    def parameters(self) -> dict[str, float]:
        """Return the wrapped model's SI parameters."""
        return dict(self.model.parameters)

    def _factors_for_time(self, t: ArrayLike) -> FloatArray:
        """Broadcast cell factors over a scalar, cell, or trailing-cell time array."""
        tt = np.asarray(t, dtype=np.float64)
        n = self.factors.size
        if tt.ndim == 0:
            return self.factors
        if tt.shape == self.factors.shape:
            return self.factors
        if tt.ndim >= 1 and tt.shape[-1] == n:
            return self.factors.reshape((1,) * (tt.ndim - 1) + (n,))
        raise ValueError(
            f"time array shape {tt.shape} cannot be paired with {n} spatial infiltration cells"
        )

    def rate(self, t: ArrayLike) -> FloatArray:
        """Return the cell-specific infiltration rate [m/s]."""
        values = np.asarray(self.model.rate(t), dtype=np.float64)
        return np.asarray(values * self._factors_for_time(t), dtype=np.float64)

    def cumulative(self, t: ArrayLike) -> FloatArray:
        """Return the cell-specific cumulative infiltration depth [m]."""
        values = np.asarray(self.model.cumulative(t), dtype=np.float64)
        return np.asarray(values * self._factors_for_time(t), dtype=np.float64)

    def inverse_cumulative(self, z: ArrayLike) -> FloatArray:
        """Invert each cell's scaled cumulative curve."""
        zz = np.asarray(z, dtype=np.float64)
        factors = self._factors_for_time(zz)
        return np.asarray(self.model.inverse_cumulative(zz / factors), dtype=np.float64)

    def cumulative_along(self, x: ArrayLike, t: ArrayLike) -> FloatArray:
        """Return cumulative infiltration at positions and opportunity times.

        This method is used by the volume-balance quadrature, where time and
        space vary together along the wetted length. Factors are interpolated
        linearly between measured cell centres and held constant at the ends.
        """
        xx, tt = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64), np.asarray(t, dtype=np.float64)
        )
        local_factors = np.interp(xx, self.positions, self.factors)
        return np.asarray(self.model.cumulative(tt) * local_factors, dtype=np.float64)

    def rate_from_cumulative(self, z: ArrayLike) -> FloatArray:
        """Return rate at cumulative depth using the spatial inverse."""
        return self.rate(self.inverse_cumulative(z))


def _non_negative(a: ArrayLike) -> FloatArray:
    """Return ``a`` clipped at zero as a float64 array."""
    return np.maximum(np.asarray(a, dtype=np.float64), 0.0)
