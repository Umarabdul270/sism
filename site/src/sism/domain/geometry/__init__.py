"""Cross-section geometry for SISM.

Public surface: the :class:`CrossSection` protocol, the four concrete
families, and the registry used by the configuration layer.
"""

from __future__ import annotations

from sism.domain.geometry.base import CrossSection
from sism.domain.geometry.border import RectangularSection
from sism.domain.geometry.furrow import ParabolicSection, PowerLawSection, TriangularSection
from sism.domain.geometry.registry import build_section, supported_sections

__all__ = [
    "CrossSection",
    "ParabolicSection",
    "PowerLawSection",
    "RectangularSection",
    "TriangularSection",
    "build_section",
    "supported_sections",
]
