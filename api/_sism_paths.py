"""Locate the canonical SISM package in repository and Vercel bundles."""

from __future__ import annotations

from pathlib import Path


def _is_legacy_site_src(candidate: Path) -> bool:
    """Return whether a candidate points at the stale ``site/src`` package."""
    return candidate.name == "src" and candidate.parent.name == "site"


def find_canonical_src(here: Path, cwd: Path) -> Path:
    """Return the source directory containing the canonical ``sism`` package.

    Both repository development and Vercel use a root ``api`` directory. The
    package is normally at ``../src`` relative to that directory; Vercel may
    place the same ``src`` tree at the function root. The legacy ``site/src``
    package is deliberately never a fallback.
    """
    here = here.resolve()
    cwd = cwd.resolve()
    candidates = [
        here.parent / "src",
        here.parent.parent / "src",
        cwd / "src",
        here / "src",
        here / "_src",
        here.parent,
        cwd,
    ]

    for candidate in candidates:
        candidate = candidate.resolve()
        if _is_legacy_site_src(candidate):
            continue
        if (candidate / "sism").is_dir():
            return candidate

    raise RuntimeError(
        "Canonical SISM package not found. Expected a src/sism directory in "
        "the repository or the deployed function bundle."
    )
