"""Hydraulic kernels for the Saint-Venant system.

Public surface: wave speeds and regime classification, the Rusanov numerical
flux, the friction/gravity/infiltration source terms, and the wetting/drying
treatment of Sec. 3.9.
"""

from __future__ import annotations

from sism.domain.hydraulics.flux import (
    flux_divergence,
    physical_flux,
    rusanov_flux,
    rusanov_flux_jit,
)
from sism.domain.hydraulics.positivity import (
    PositivityReport,
    advance_opportunity_time,
    enforce_positivity,
    wetted_mask,
)
from sism.domain.hydraulics.sources import (
    friction_slope,
    friction_slope_limited,
    gravity_source,
    infiltration_sink,
    momentum_source,
    source_terms,
)
from sism.domain.hydraulics.wave_speeds import (
    GRAVITY,
    celerity,
    critical_depth,
    froude,
    is_critical,
    is_supercritical,
    wave_speed,
)

__all__ = [
    "GRAVITY",
    "PositivityReport",
    "advance_opportunity_time",
    "celerity",
    "critical_depth",
    "enforce_positivity",
    "flux_divergence",
    "friction_slope",
    "friction_slope_limited",
    "froude",
    "gravity_source",
    "infiltration_sink",
    "is_critical",
    "is_supercritical",
    "momentum_source",
    "physical_flux",
    "rusanov_flux",
    "rusanov_flux_jit",
    "source_terms",
    "wave_speed",
    "wetted_mask",
]
