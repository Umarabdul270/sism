"""Tests for run provenance."""

from __future__ import annotations

from typing import Any

from sism.infrastructure.config import SimulationConfig
from sism.infrastructure.manifest import build_manifest, config_digest, write_manifest


def test_digest_is_key_order_independent() -> None:
    """The digest identifies a configuration, not its serialisation order."""
    a = {"x": 1, "y": {"p": 2, "q": 3}}
    b = {"y": {"q": 3, "p": 2}, "x": 1}
    assert config_digest(a) == config_digest(b)


def test_digest_changes_with_content() -> None:
    """Different physics must produce a different run identity."""
    assert config_digest({"cfl": 0.8}) != config_digest({"cfl": 0.9})


def test_manifest_records_provenance(furrow_config_payload: dict[str, Any], tmp_path: Any) -> None:
    """A manifest carries version, digest, config and library versions."""
    cfg = SimulationConfig.model_validate(furrow_config_payload)
    manifest = build_manifest(cfg.model_dump(mode="json"), run_id="test-run")

    assert manifest["run_id"] == "test-run"
    assert manifest["config_digest"] == config_digest(cfg.model_dump(mode="json"))
    assert manifest["libraries"]["numpy"] != "not-installed"
    assert manifest["config"]["name"] == "furrow_blocked_baseline"

    path = write_manifest(manifest, tmp_path)
    assert path.exists()
    assert '"run_id": "test-run"' in path.read_text(encoding="utf-8")
