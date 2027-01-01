from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_API_DIR = Path(__file__).resolve().parents[2] / "api"
_SPEC = importlib.util.spec_from_file_location("_sism_paths_for_tests", _API_DIR / "_sism_paths.py")
assert _SPEC is not None and _SPEC.loader is not None
_PATHS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_PATHS)
find_canonical_src = _PATHS.find_canonical_src


def _make_package(source: Path) -> None:
    package = source / "sism"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")


def test_repository_layout_prefers_canonical_package(tmp_path: Path) -> None:
    canonical = tmp_path / "src"
    legacy = tmp_path / "site" / "src"
    _make_package(canonical)
    _make_package(legacy)

    result = find_canonical_src(tmp_path / "api", tmp_path)

    assert result == canonical.resolve()


def test_vercel_function_root_layout(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    canonical = bundle / "src"
    _make_package(canonical)

    result = find_canonical_src(bundle / "api", bundle / "api")

    assert result == canonical.resolve()


def test_legacy_package_is_not_a_fallback(tmp_path: Path) -> None:
    _make_package(tmp_path / "site" / "src")

    with pytest.raises(RuntimeError, match="Canonical SISM package not found"):
        find_canonical_src(tmp_path / "api", tmp_path)
