"""Locate the canonical SISM package in local and Vercel function layouts."""

from __future__ import annotations

from pathlib import Path


def find_canonical_src(here: Path, cwd: Path) -> Path:
    """Return the source directory containing the canonical ``sism`` package.

    Repository development uses ``site/api`` with the package in ``src``. Vercel
    can instead bundle the handler as ``api`` with included files at the function
    root. The legacy ``site/src`` package is deliberately not a fallback.
    """
    here = here.resolve()
    cwd = cwd.resolve()
    root = here.parent
    repository_src = here.parent.parent / "src"
    function_src = root / "src"
    if root.name == "site":
        # Repository-root layout: site/api -> repository/src.
        candidates = [repository_src, function_src]
    else:
        # Vercel function-root layout: api -> function-root/src.
        candidates = [function_src, repository_src]
    candidates.extend([here / "src", here / "_src", root, cwd / "src", cwd])

    for candidate in candidates:
        candidate = candidate.resolve()
        # In the repository layout, site/src is a stale copy, not the canonical
        # package. Do not silently select it if the canonical path is absent.
        if candidate == (root / "src").resolve() and root.name == "site":
            continue
        if (candidate / "sism").is_dir():
            return candidate

    raise RuntimeError(
        "Canonical SISM package not found. Expected a src/sism directory in "
        "the repository or the deployed function bundle."
    )
