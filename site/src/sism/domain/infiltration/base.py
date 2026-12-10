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


def _non_negative(a: ArrayLike) -> FloatArray:
    """Return ``a`` clipped at zero as a float64 array."""
    return np.maximum(np.asarray(a, dtype=np.float64), 0.0)
