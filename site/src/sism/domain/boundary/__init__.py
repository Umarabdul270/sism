"""Boundary conditions implemented as ghost cells.

Public surface: the :class:`BoundaryHandler` protocol, the four concrete
handlers, and the padding helpers that define the ghost-cell layout.
"""

from __future__ import annotations

from sism.domain.boundary.base import (
    N_GHOST,
    BasinBoundary,
    BoundaryHandler,
    DownstreamBlocked,
    DownstreamZeroGradient,
    UpstreamFlux,
    pad,
    physical_slice,
    total_cells,
)

__all__ = [
    "N_GHOST",
    "BasinBoundary",
    "BoundaryHandler",
    "DownstreamBlocked",
    "DownstreamZeroGradient",
    "UpstreamFlux",
    "pad",
    "physical_slice",
    "total_cells",
]
