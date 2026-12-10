"""Enumerations that define the model's capability space.

Every selectable modelling choice in SISM is a member of one of these
enumerations. This keeps the strategy registries (geometry, infiltration,
solvers) closed over a known, documented set, and lets the configuration
validator reject unsupported combinations before the time loop starts.
"""

from __future__ import annotations

from enum import Enum, unique


@unique
class SectionKind(Enum):
    """Cross-section families for the irrigation channel.

    Attributes
    ----------
    TRIANGULAR
        V-shaped furrow with side slope ``z`` (H:V); thesis Eq. 3.1-3.6.
    POWER_LAW
        Power-law / parabolic furrow defined by ``rho1`` and ``rho2``;
        thesis Eq. 3.7 onwards.
    PARABOLIC
        Parabolic furrow, a special case of the power law.
    RECTANGULAR
        Wide sheet flow used for border and basin surfaces.
    """

    TRIANGULAR = "triangular"
    POWER_LAW = "power_law"
    PARABOLIC = "parabolic"
    RECTANGULAR = "rectangular"


@unique
class InfiltrationKind(Enum):
    """Infiltration model families.

    Attributes
    ----------
    KOSTIAKOV
        Two-parameter empirical power law; Eq. 2.6-2.7.
    KOSTIAKOV_LEWIS
        Kostiakov plus steady-state term; Eq. 2.8-2.9.
    GREEN_AMPT
        Physically based sharp wetting-front model; Eq. 2.10.
    SWARTZENDRUBER
        Analytical model bridging empirical and physical approaches;
        Eq. 2.16.
    """

    KOSTIAKOV = "kostiakov"
    KOSTIAKOV_LEWIS = "kostiakov_lewis"
    GREEN_AMPT = "green_ampt"
    SWARTZENDRUBER = "swartzendruber"


@unique
class FlowRegime(Enum):
    """Degree of simplification applied to the Saint-Venant equations.

    Ordered from most complete to most simplified; the ordering is used by
    the comparative-study driver, which runs all four under identical
    boundary conditions and input data.

    Attributes
    ----------
    FULL_HD
        Full hydrodynamic solve of Eq. 2.1-2.2.
    ZERO_INERTIA
        Inertia terms dropped; Eq. 2.3.
    KINEMATIC_WAVE
        Pressure gradient also dropped; Eq. 2.4.
    VOLUME_BALANCE
        Momentum equation omitted entirely; Eq. 2.5-2.8.
    """

    FULL_HD = "full_hd"
    ZERO_INERTIA = "zero_inertia"
    KINEMATIC_WAVE = "kinematic_wave"
    VOLUME_BALANCE = "volume_balance"


@unique
class UpstreamKind(Enum):
    """Upstream boundary condition families.

    Attributes
    ----------
    CONSTANT_Q
        Steady inflow for the whole event.
    HYDROGRAPH
        Inflow read from a measured time-discharge series.
    CUTBACK
        Full inflow until ``cutback_time_s``, then reduced by
        ``cutback_factor`` (thesis Sec. 1.5.1, 3.8.1).
    """

    CONSTANT_Q = "constant_q"
    HYDROGRAPH = "hydrograph"
    CUTBACK = "cutback"


@unique
class DownstreamKind(Enum):
    """Downstream boundary condition families.

    Attributes
    ----------
    BLOCKED
        Zero discharge at the field end; Eq. 3.86.
    FREE_OUTFLOW
        Flow leaves without reflection; Eq. 3.87.
    BASIN
        All boundaries are levees; ponded, level surface (Sec. 3.8.4).
    """

    BLOCKED = "blocked"
    FREE_OUTFLOW = "free_outflow"
    BASIN = "basin"
