"""Prepare the public static files for the Vercel deployment."""

from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SITE = REPO / "site"
OUTPUT = SITE / "dist"


def prepare_static_site(source: Path, destination: Path) -> None:
    """Copy only the UI and its data into a clean static-output directory."""
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    shutil.copy2(source / "index.html", destination / "index.html")
    shutil.copytree(source / "data", destination / "data")


def main() -> None:
    prepare_static_site(SITE, OUTPUT)


if __name__ == "__main__":
    main()
