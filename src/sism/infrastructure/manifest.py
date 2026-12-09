"""Run provenance and reproducibility manifest.

A run that cannot be reproduced is not evidence. Every simulation writes a
``run_manifest.json`` containing the resolved configuration, the code
version, the versions of the numerical dependencies, and an order-independent
SHA-256 digest of the configuration. The digest is the identity of a run:
two manifests with the same digest must produce identical output.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TRACKED_LIBRARIES = ("numpy", "scipy", "pandas", "matplotlib", "numba", "pydantic")


def _library_versions() -> dict[str, str]:
    """Return versions of the libraries that can change numerical output."""
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {}
    for lib in _TRACKED_LIBRARIES:
        try:
            out[lib] = version(lib)
        except PackageNotFoundError:  # pragma: no cover - optional extras
            out[lib] = "not-installed"
    return out


def _git_commit() -> str:
    """Return the current git commit hash, or ``"unknown"`` outside a repo."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):  # pragma: no cover - env dependent
        return "unknown"


def config_digest(payload: dict[str, Any]) -> str:
    """Return a stable SHA-256 digest of a configuration mapping.

    Parameters
    ----------
    payload
        JSON-serialisable configuration content (typically ``model_dump()``).

    Returns
    -------
    str
        Hex digest, independent of key ordering and insignificant whitespace.
    """
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(config_payload: dict[str, Any], run_id: str) -> dict[str, Any]:
    """Assemble the provenance record for one run.

    Parameters
    ----------
    config_payload
        ``SimulationConfig.model_dump(mode="json")`` of the run.
    run_id
        Identifier of the run, also used as the output directory name.

    Returns
    -------
    dict
        Manifest ready to be serialised as JSON.
    """
    from sism.version import __version__

    return {
        "run_id": run_id,
        "sism_version": __version__,
        "config_digest": config_digest(config_payload),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": _library_versions(),
        "config": config_payload,
    }


def write_manifest(manifest: dict[str, Any], directory: Path) -> Path:
    """Write a manifest into ``directory`` and return the file path.

    Parameters
    ----------
    manifest
        Mapping produced by :func:`build_manifest`.
    directory
        Output directory; created if absent.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path
