"""Infiltration models for SISM.

Public surface: the :class:`InfiltrationModel` protocol, the four concrete
models (Kostiakov, Kostiakov-Lewis, Green-Ampt, Swartzendruber) and the
registry used by the configuration layer.
"""

from __future__ import annotations

from sism.domain.infiltration.base import InfiltrationModel, SpatiallyVaryingInfiltration
from sism.domain.infiltration.green_ampt import GreenAmptModel
from sism.domain.infiltration.kostiakov import KostiakovLewisModel, KostiakovModel
from sism.domain.infiltration.registry import build_infiltration, supported_models
from sism.domain.infiltration.swartzendruber import SwartzendruberModel

__all__ = [
    "GreenAmptModel",
    "InfiltrationModel",
    "KostiakovLewisModel",
    "KostiakovModel",
    "SpatiallyVaryingInfiltration",
    "SwartzendruberModel",
    "build_infiltration",
    "supported_models",
]
