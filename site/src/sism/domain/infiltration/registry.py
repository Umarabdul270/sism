"""Build an :class:`InfiltrationModel` from a validated configuration."""

from __future__ import annotations

from sism.domain.enums import InfiltrationKind
from sism.domain.infiltration.base import InfiltrationModel
from sism.domain.infiltration.green_ampt import GreenAmptModel
from sism.domain.infiltration.kostiakov import KostiakovLewisModel, KostiakovModel
from sism.domain.infiltration.swartzendruber import SwartzendruberModel


def build_infiltration(kind: InfiltrationKind, params: dict[str, float]) -> InfiltrationModel:
    """Instantiate the infiltration model described by ``kind`` and ``params``.

    Parameters
    ----------
    kind
        Infiltration model family.
    params
        Model parameters in SI units, as stored in the scenario file.

    Returns
    -------
    InfiltrationModel
        A concrete infiltration model.

    Raises
    ------
    ValueError
        If the kind is unknown or a required parameter is absent.
    """
    if kind is InfiltrationKind.KOSTIAKOV:
        return KostiakovModel(k=params["k"], a=params["a"])
    if kind is InfiltrationKind.KOSTIAKOV_LEWIS:
        return KostiakovLewisModel(k=params["k"], a=params["a"], i_s=params["i_s"])
    if kind is InfiltrationKind.GREEN_AMPT:
        return GreenAmptModel(ks=params["ks"], psi=params["psi"], dtheta=params["dtheta"])
    if kind is InfiltrationKind.SWARTZENDRUBER:
        return SwartzendruberModel(ks=params["ks"], ss=params["ss"], as_=params.get("as", 1.0))
    raise ValueError(f"Unsupported infiltration kind: {kind!r}")


def supported_models() -> tuple[InfiltrationKind, ...]:
    """Return the infiltration kinds that have an implementation."""
    return (
        InfiltrationKind.KOSTIAKOV,
        InfiltrationKind.KOSTIAKOV_LEWIS,
        InfiltrationKind.GREEN_AMPT,
        InfiltrationKind.SWARTZENDRUBER,
    )
