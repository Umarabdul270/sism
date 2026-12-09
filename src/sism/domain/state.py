"""State vector and its physical invariants.

The state of the simulation is three co-located cell-centred arrays:

``A``
    Flow cross-sectional area [m^2].
``Q``
    Discharge [m^3/s].
``tau``
    Infiltration opportunity time [s] - the duration water has been in
    contact with the soil, cumulated only while the cell is wet
    (thesis Sec. 3.9).

Keeping ``tau`` in the state (rather than deriving it from output times)
is what allows the infiltration sink term to be evaluated correctly for
every cell at every step, including cells that wet and dry more than once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(slots=True)
class StateVector:
    """Cell-centred state of a one-dimensional surface flow domain.

    Parameters
    ----------
    area
        Flow area per cell [m^2]. Must be strictly positive; dry cells are
        represented by ``min_area`` rather than zero (see Sec. 3.9).
    discharge
        Discharge per cell [m^3/s].
    opportunity_time
        Cumulative opportunity time per cell [s].
    min_area
        Numerical floor for dry cells [m^2]; default ``1e-6`` per Sec. 3.9.

    Raises
    ------
    ValueError
        If the three arrays differ in length, or if any area is below the
        dry-cell floor (a negative or vanishing area means the numerical
        scheme has failed and must not be silently repaired here).
    """

    area: FloatArray
    discharge: FloatArray
    opportunity_time: FloatArray
    min_area: float = 1e-6

    def __post_init__(self) -> None:
        """Validate array lengths and the dry-cell floor."""
        n = self.area.size
        if self.discharge.size != n or self.opportunity_time.size != n:
            raise ValueError(
                "StateVector arrays must share a common length; got "
                f"{self.area.size}, {self.discharge.size}, {self.opportunity_time.size}"
            )
        if np.any(self.area < self.min_area):
            offending = int(np.argmax(self.area < self.min_area))
            raise ValueError(
                "Non-physical state: area below the dry-cell floor at cell "
                f"{offending} (A={self.area[offending]:.3e} < {self.min_area:.1e})"
            )

    @classmethod
    def dry_bed(cls, n_cells: int, min_area: float = 1e-6) -> StateVector:
        """Return the dry initial condition of Eq. 3.88.

        Parameters
        ----------
        n_cells
            Number of computational cells.
        min_area
            Numerical floor representing a dry cell [m^2].

        Returns
        -------
        StateVector
            Zero discharge and opportunity time, area set to ``min_area``.
        """
        return cls(
            area=np.full(n_cells, min_area, dtype=np.float64),
            discharge=np.zeros(n_cells, dtype=np.float64),
            opportunity_time=np.zeros(n_cells, dtype=np.float64),
            min_area=min_area,
        )

    @property
    def n_cells(self) -> int:
        """Number of computational cells."""
        return int(self.area.size)

    def is_wet(self) -> NDArray[np.bool_]:
        """Boolean mask of cells above the dry-cell floor."""
        return self.area > self.min_area

    def velocity(self) -> FloatArray:
        """Flow velocity ``V = Q / A`` [m/s], zero where the cell is dry."""
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(self.is_wet(), self.discharge / self.area, 0.0)
        return np.asarray(v, dtype=np.float64)
