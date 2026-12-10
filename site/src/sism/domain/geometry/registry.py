"""Build a :class:`CrossSection` from a validated configuration.

The configuration layer stores geometry as an enum plus a parameter mapping
(``SectionKind`` + ``params``) because that is what a scenario file can
express. This module is the single place where that data becomes a concrete
section object, so that the solver never has to branch on section type.
"""

from __future__ import annotations

from sism.domain.enums import SectionKind
from sism.domain.geometry.base import CrossSection
from sism.domain.geometry.border import RectangularSection
from sism.domain.geometry.furrow import ParabolicSection, PowerLawSection, TriangularSection

_REGISTRY: dict[SectionKind, type[CrossSection]] = {
    SectionKind.TRIANGULAR: TriangularSection,
    SectionKind.POWER_LAW: PowerLawSection,
    SectionKind.PARABOLIC: ParabolicSection,
    SectionKind.RECTANGULAR: RectangularSection,
}


def build_section(
    kind: SectionKind, params: dict[str, float], width: float | None = None
) -> CrossSection:
    """Instantiate the cross-section described by ``kind`` and ``params``.

    Parameters
    ----------
    kind
        Section family.
    params
        Section parameters as stored in the scenario file.
    width
        Unit width [m], used by :class:`RectangularSection`, where the width
        comes from the field layout rather than from a shape parameter.

    Returns
    -------
    CrossSection
        A concrete section object.

    Raises
    ------
    ValueError
        If the kind is unknown or a required parameter is absent.
    """
    if kind is SectionKind.RECTANGULAR:
        if width is None:
            raise ValueError("Rectangular sections require the field width")
        return RectangularSection(width=params.get("width", width))
    if kind is SectionKind.TRIANGULAR:
        return TriangularSection(z=params["z"])
    if kind is SectionKind.POWER_LAW:
        return PowerLawSection(rho1=params["rho1"], rho2=params["rho2"])
    if kind is SectionKind.PARABOLIC:
        return ParabolicSection(rho1=params["rho1"])
    raise ValueError(f"Unsupported section kind: {kind!r}")


def supported_sections() -> tuple[SectionKind, ...]:
    """Return the section kinds that have an implementation."""
    return tuple(_REGISTRY)
