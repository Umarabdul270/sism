"""SISM - Surface Irrigation Simulation Model.

A field-scale, physics-based simulator for the hydraulic design and
evaluation of surface (furrow, border and basin) irrigation systems.

The public surface is intentionally small: configuration objects and a
single orchestration entry point. Everything else is reachable through
sub-packages for research use.

Notes
-----
Architecture (see ``docs/developer_guide.md`` and ADR-01):

    interfaces -> application -> domain <- infrastructure

The :mod:`sism.domain` sub-package is pure physics: it performs no I/O and
imports nothing from the other layers, which is what makes the four flow
regimes (full HD, zero-inertia, kinematic wave, volume balance) swappable
under identical boundary conditions.
"""

from __future__ import annotations

from sism.version import __version__

__all__ = ["__version__"]
