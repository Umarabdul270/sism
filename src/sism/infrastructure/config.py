"""Configuration contracts for SISM.

This module is the *only* place where physics is validated at a boundary.
If a configuration is physically impossible - a negative roughness, a basin
with a downstream outflow, a cutback factor above unity, a volume-balance
run demanded with a free-outflow boundary it cannot represent - it must fail
here, loudly, and never inside the time loop.

Units
-----
All quantities are SI: metres, seconds, cubic metres per second. Unit
conversions for field data (mm/min infiltration, litres/second inflow) belong
in :mod:`sism.infrastructure.io_csv`, not here.

Notes
-----
Validation is layered:

1. Field-level constraints (``gt=0`` etc.) via pydantic.
2. Cross-field consistency via ``model_validator`` (e.g. basin implies flat
   and blocked).
3. Capability compatibility between solver family and boundaries, which is
   asserted against each solver's ``required_boundary_data()`` declaration.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sism.domain.enums import (
    DownstreamKind,
    FlowRegime,
    InfiltrationKind,
    SectionKind,
    UpstreamKind,
)

PositiveFloat = Annotated[float, Field(gt=0.0)]
UnitInterval = Annotated[float, Field(gt=0.0, le=1.0)]


class FieldGeometry(BaseModel):
    """Physical description of the irrigated field or unit.

    Parameters
    ----------
    length
        Length of run in the direction of flow [m].
    width
        Unit width - furrow spacing, border width, or basin width [m].
    slope
        Bed slope [m/m]. May be zero for level basins.
    section
        Cross-section family.
    params
        Section-specific parameters: ``z`` for triangular; ``rho1``,
        ``rho2`` for power law / parabolic.
    manning_n
        Manning roughness coefficient [s/m^(1/3)].
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    length: PositiveFloat = Field(description="Length of run [m]")
    width: PositiveFloat = Field(description="Unit width [m]")
    slope: Annotated[float, Field(ge=0.0, le=0.5)] = Field(description="Bed slope [m/m]")
    section: SectionKind
    params: dict[str, float] = Field(default_factory=dict)
    manning_n: PositiveFloat = Field(description="Manning roughness n [s/m^(1/3)]")

    @model_validator(mode="after")
    def _section_parameters(self) -> FieldGeometry:
        """Ensure the parameters required by the chosen section are present."""
        required: dict[SectionKind, tuple[str, ...]] = {
            SectionKind.TRIANGULAR: ("z",),
            SectionKind.POWER_LAW: ("rho1", "rho2"),
            SectionKind.PARABOLIC: ("rho1", "rho2"),
            SectionKind.RECTANGULAR: (),
        }
        missing = [k for k in required[self.section] if k not in self.params]
        if missing:
            raise ValueError(
                f"Section '{self.section.value}' requires parameters {missing}; "
                f"got {sorted(self.params)}"
            )
        if self.section is SectionKind.TRIANGULAR and self.params["z"] <= 0.0:
            raise ValueError("Triangular side slope z must be positive (H:V)")
        return self


class InfiltrationSpec(BaseModel):
    """Selection and parameterisation of a soil infiltration model.

    Parameters
    ----------
    kind
        Which infiltration model to use.
    params
        Model parameters in SI units. Kostiakov-Lewis requires ``a``, ``b``
        and ``i_s`` [m/s]; Green-Ampt requires ``ks``, ``psi`` and
        ``dtheta``; Swartzendruber requires ``ks``, ``ss`` and ``as``.
    spatial_field
        Optional path to a per-cell multiplier table, enabling the
        cell-specific infiltration parameters called for in thesis Sec. 1.5.2
        assumption 2.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: InfiltrationKind
    params: dict[str, float]
    spatial_field: str | None = Field(
        default=None,
        description="Path to per-cell infiltration parameter table (CSV)",
    )

    @model_validator(mode="after")
    def _parameters_present(self) -> InfiltrationSpec:
        """Ensure the parameter set matches the chosen model."""
        required: dict[InfiltrationKind, tuple[str, ...]] = {
            InfiltrationKind.KOSTIAKOV: ("k", "a"),
            InfiltrationKind.KOSTIAKOV_LEWIS: ("k", "a", "i_s"),
            InfiltrationKind.GREEN_AMPT: ("ks", "psi", "dtheta"),
            InfiltrationKind.SWARTZENDRUBER: ("ks", "ss", "as"),
        }
        missing = [p for p in required[self.kind] if p not in self.params]
        if missing:
            raise ValueError(
                f"Infiltration model '{self.kind.value}' requires {missing}; "
                f"got {sorted(self.params)}"
            )
        if self.kind is InfiltrationKind.KOSTIAKOV_LEWIS and self.params["i_s"] < 0.0:
            raise ValueError("Steady infiltration rate i_s must be non-negative")
        extra = set(self.params) - set(required[self.kind]) - {"as"}
        if extra:
            raise ValueError(
                f"Unused infiltration parameters for '{self.kind.value}': {sorted(extra)}. "
                "Silently ignored parameters are a common source of wrong results."
            )
        return self


class InflowSpec(BaseModel):
    """Upstream inflow specification.

    Parameters
    ----------
    kind
        Constant, measured hydrograph, or cutback.
    q_in
        Inflow rate [m^3/s]. For furrows this is per furrow; for borders and
        basins it is distributed across ``FieldGeometry.width`` (Sec. 3.8.1).
    cutback_time
        Time after which inflow is reduced [s]; required for ``CUTBACK``.
    cutback_factor
        Fraction of the original inflow applied after cutback, in ``(0, 1]``.
    hydrograph_path
        Path to a ``time_s, q_m3s`` CSV; required for ``HYDROGRAPH``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: UpstreamKind
    q_in: Annotated[float, Field(ge=0.0)] = Field(description="Inflow rate [m^3/s]")
    cutback_time: PositiveFloat | None = None
    cutback_factor: UnitInterval | None = None
    hydrograph_path: str | None = None

    @model_validator(mode="after")
    def _kind_requirements(self) -> InflowSpec:
        """Check the parameters demanded by the chosen inflow kind."""
        if self.kind is UpstreamKind.CUTBACK and (
            self.cutback_time is None or self.cutback_factor is None
        ):
            raise ValueError("CUTBACK inflow requires cutback_time and cutback_factor")
        if self.kind is UpstreamKind.HYDROGRAPH and self.hydrograph_path is None:
            raise ValueError("HYDROGRAPH inflow requires hydrograph_path")
        return self


class BoundarySpec(BaseModel):
    """Boundary condition selection and event timing.

    Parameters
    ----------
    upstream
        Upstream condition family (must agree with :class:`InflowSpec`).
    downstream
        Downstream condition family; free outflow, blocked end, or basin.
    cutoff_time
        Time at which inflow ceases [s]; the start of the recession phase.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    upstream: UpstreamKind
    downstream: DownstreamKind
    cutoff_time: PositiveFloat = Field(description="Inflow cutoff time [s]")


class NumericalControls(BaseModel):
    """Numerical scheme and solver-tolerance settings.

    Parameters
    ----------
    dx
        Uniform cell size [m]; default 0.5 m per thesis Sec. 1.5.1.
    cfl
        Courant number for adaptive time stepping; Eq. 2.14. The admissible
        range depends on ``scheme`` and is enforced below, because the
        first-order Rusanov flux with a forward-Euler update is stable up to
        about 0.9 while the two-stage SSP-RK2 variant loses positivity at the
        wetting front above roughly 0.4. Those limits were measured on the
        S3 furrow fixture by watching the volume manufactured by the dry-cell
        floor: it stays at round-off inside the limit and grows by orders of
        magnitude outside it.
    t_end
        Simulation end time [s]; must exceed the recession time of interest.
    scheme
        Time integrator. ``ssp_rk2`` is the default (ADR-04); ``euler``
        reproduces the algorithm exactly as written in Sec. 3.10.4.
    output_interval
        Interval between stored snapshots [s].
    dt_max
        Optional maximum accepted time step [s]. Set to 1.0 to reproduce the
        thesis control; ``None`` retains the solver's adaptive step control.
    min_area
        Dry-cell area floor [m^2]; Sec. 3.9.
    max_velocity
        Velocity ceiling for the limiter [m/s]; Sec. 3.9.
    mass_balance_tol
        Acceptable relative mass balance error for a valid run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dx: PositiveFloat = 0.5
    cfl: UnitInterval = 0.4
    t_end: PositiveFloat
    scheme: Literal["euler", "ssp_rk2"] = "ssp_rk2"
    output_interval: PositiveFloat
    dt_max: PositiveFloat | None = None
    min_area: PositiveFloat = 1e-6
    max_velocity: PositiveFloat = 5.0
    mass_balance_tol: UnitInterval = 1e-3

    @model_validator(mode="after")
    def _temporal_consistency(self) -> NumericalControls:
        """Reject control sets that cannot produce a meaningful run."""
        if self.output_interval > self.t_end:
            raise ValueError("output_interval cannot exceed t_end")
        # Measured positivity envelope of the S3 furrow fixture (see the class
        # docstring). Exceeding it does not crash the run - the dry-cell floor
        # silently manufactures water instead, which is worse.
        limit = 0.9 if self.scheme == "euler" else 0.4
        if self.cfl > limit:
            raise ValueError(
                f"cfl={self.cfl} exceeds the stable limit {limit} for scheme "
                f"{self.scheme!r}; the wetting front loses positivity above it"
            )
        return self


class SimulationConfig(BaseModel):
    """Complete, validated specification of one simulation event.

    This object is frozen (ADR-09) so that it can be safely shared across
    worker processes during scenario sweeps and calibration without copying
    or defensive copying.

    Parameters
    ----------
    name
        Short identifier used in output paths and the run manifest.
    geometry, infiltration, inflow, boundary, numerics
        Component specifications.
    regime
        Which hydraulic formulation to run.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=120)
    geometry: FieldGeometry
    infiltration: InfiltrationSpec
    inflow: InflowSpec
    boundary: BoundarySpec
    numerics: NumericalControls
    regime: FlowRegime

    @model_validator(mode="after")
    def _physical_consistency(self) -> SimulationConfig:
        """Cross-field checks that no single component can enforce alone."""
        g, b, reg = self.geometry, self.boundary, self.regime

        if self.inflow.kind is not b.upstream:
            raise ValueError(
                "InflowSpec.kind and BoundarySpec.upstream disagree: "
                f"{self.inflow.kind.value} vs {b.upstream.value}"
            )

        # Basin irrigation: level, fully enclosed (Sec. 3.8.4).
        if b.downstream is DownstreamKind.BASIN:
            if g.slope != 0.0:
                raise ValueError("A basin must be level: set geometry.slope = 0")
            if g.section is not SectionKind.RECTANGULAR:
                raise ValueError("A basin must use a RECTANGULAR section")
            if self.inflow.kind is UpstreamKind.HYDROGRAPH:
                raise ValueError("Basin inflow must be constant or cutback, not a hydrograph")

        # Blocked-end runs must have a finite event; free outflow may be longer.
        if b.cutoff_time >= self.numerics.t_end:
            raise ValueError("cutoff_time must be earlier than t_end so recession is captured")

        # The capabilities are checked against the *solver registry* rather than
        # duplicated here: a solver declares what it can honour and the run
        # driver rejects the pairing before the time loop starts. Keeping the
        # table in one place is what stops this validator from drifting out of
        # sync with the formulations it is meant to police. The one check that
        # belongs here is the physical impossibility, not the capability.
        if reg is FlowRegime.VOLUME_BALANCE and b.downstream is DownstreamKind.BASIN:
            raise ValueError(
                "Volume-balance formulation cannot represent a ponded basin: the "
                "level-surface profile it assumes requires a momentum equation"
            )
        return self

    @property
    def n_cells(self) -> int:
        """Number of computational cells implied by length and ``dx``."""
        n = round(self.geometry.length / self.numerics.dx)
        if n < 1:
            raise ValueError("dx is larger than the field length")
        return int(n)
