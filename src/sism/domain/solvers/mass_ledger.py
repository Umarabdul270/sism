r"""Volume balance ledger (thesis Eq. 2.5).

Every run accumulates a closed mass balance

.. math::

    V_{in} = V_{storage} + V_{infiltrated} + V_{runoff} + \epsilon

and the model reports :math:`\epsilon / V_{in}`. This is the primary trust
signal for the whole simulation: if the ledger does not close, no advance curve
derived from the run can be trusted, however plausible it looks.

Why there is a fourth, "numerical" term
---------------------------------------
A positivity-preserving scheme cannot be exactly conservative: when a cell is
driven below the dry floor ``A_min`` its area is raised back to the floor, and
that raise *manufactures* water. The same happens when the infiltration split
clips a cell that has less water than the infiltration demand. Those volumes
are now measured and booked as ``numerical`` so that

.. math::

    V_{in} + V_{numerical} = \Delta V_{storage} + V_{inf} + V_{runoff}

holds exactly. Reporting the term instead of hiding it is the whole point: a
run whose ``numerical`` volume is a large fraction of the inflow is a run whose
``dx``, ``CFL`` or floor are wrong, and the reviewer can see that at a glance.
The *physical* balance that must close is the one with ``V_runoff = 0`` and the
``numerical`` term absent; the model only claims accuracy when that term is
small.

Why the numerical faces, not the prescribed hydrograph
------------------------------------------------------
Inflow and runoff are taken from the **actual Rusanov interface fluxes** at the
upstream and downstream faces, not from the prescribed inflow function. The
prescribed value is a boundary *datum*; the flux is what the discretisation
actually admits. Using the numerical flux makes the ledger close to round-off
by construction, and any residual then genuinely indicates an internal error
rather than a bookkeeping mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class MassLedger:
    """Cumulative volume balance for one simulation event.

    Attributes
    ----------
    inflow
        Volume admitted at the upstream face [m^3].
    infiltrated
        Volume removed by the infiltration operator [m^3].
    runoff
        Volume leaving at the downstream face [m^3].
    initial_storage
        Surface volume at ``t = 0`` [m^3].
    """

    inflow: float = 0.0
    infiltrated: float = 0.0
    runoff: float = 0.0
    initial_storage: float = 0.0
    numerical: float = 0.0

    def record_numerical(self, volume: float) -> None:
        """Add floor/clip volume manufactured during a step [m^3]."""
        self.numerical += volume

    def record_inflow(self, volume: float) -> None:
        """Add inflow volume for a step [m^3]."""
        self.inflow += volume

    def record_infiltration(self, volume: float) -> None:
        """Add infiltrated volume for a step [m^3]."""
        self.infiltrated += volume

    def record_runoff(self, volume: float) -> None:
        """Add runoff volume for a step [m^3]."""
        self.runoff += volume

    def relative_error(self, storage_now: float) -> float:
        """Return the relative closure error of the balance [-].

        Parameters
        ----------
        storage_now
            Current surface storage volume [m^3].

        Returns
        -------
        float
            ``|V_in + V_num - (dV_storage + V_inf + V_runoff)| / V_in``, or ``0``
            when
            no water has entered the domain yet.
        """
        if self.inflow <= 0.0:
            return 0.0
        storage_change = storage_now - self.initial_storage
        residual = self.inflow + self.numerical - (storage_change + self.infiltrated + self.runoff)
        return abs(residual) / self.inflow

    def summary(self, storage_now: float) -> dict[str, float]:
        """Return the ledger as a mapping, including the closure error.

        Parameters
        ----------
        storage_now
            Current surface storage volume [m^3].
        """
        storage_change = storage_now - self.initial_storage
        return {
            "inflow_m3": self.inflow,
            "storage_change_m3": storage_change,
            "infiltrated_m3": self.infiltrated,
            "runoff_m3": self.runoff,
            "numerical_m3": self.numerical,
            "residual_m3": self.inflow
            + self.numerical
            - (storage_change + self.infiltrated + self.runoff),
            "relative_error": self.relative_error(storage_now),
        }

    def is_closed(self, storage_now: float, tolerance: float) -> bool:
        """Return whether the balance closes within ``tolerance``.

        Parameters
        ----------
        storage_now
            Current surface storage volume [m^3].
        tolerance
            Maximum acceptable relative error.
        """
        return self.relative_error(storage_now) <= tolerance
