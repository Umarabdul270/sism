from __future__ import annotations

import runpy
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "web" / "prepare_vercel_site.py"
prepare_static_site = runpy.run_path(str(_SCRIPT))["prepare_static_site"]


def test_static_output_contains_only_public_assets(tmp_path: Path) -> None:
    source = tmp_path / "site"
    (source / "data").mkdir(parents=True)
    (source / "api").mkdir()
    (source / "src").mkdir()
    (source / "index.html").write_text("public ui")
    (source / "data" / "runs.json").write_text("{}")
    (source / "api" / "private.py").write_text("private")
    (source / "src" / "private.py").write_text("private")
    destination = source / "dist"

    prepare_static_site(source, destination)

    assert (destination / "index.html").read_text() == "public ui"
    assert (destination / "data" / "runs.json").read_text() == "{}"
    assert not (destination / "api").exists()
    assert not (destination / "src").exists()

    (destination / "stale.txt").write_text("stale")
    prepare_static_site(source, destination)
    assert not (destination / "stale.txt").exists()
