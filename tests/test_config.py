"""Unit tests for ConfigManager persistence and validation."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from config.manager import ConfigManager
from core.exceptions import ConfigurationError


def test_config_manager_creates_and_persists_defaults(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    mgr = ConfigManager(config_path=cfg_file)
    assert cfg_file.exists()
    assert mgr.config.app_name == "MY CODER"
    assert mgr.config.ollama_base_url == "http://127.0.0.1:11434"

    updated = mgr.update(selected_model="qwen2.5-coder:7b", max_retries=4)
    assert updated.selected_model == "qwen2.5-coder:7b"
    assert updated.max_retries == 4

    reloaded = ConfigManager(config_path=cfg_file)
    assert reloaded.config.selected_model == "qwen2.5-coder:7b"
    assert reloaded.config.max_retries == 4


def test_config_manager_rejects_invalid_url_and_system_paths(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    mgr = ConfigManager(config_path=cfg_file)

    with pytest.raises(ConfigurationError):
        mgr.update(ollama_base_url="ftp://invalid-host")

    with pytest.raises(ConfigurationError):
        mgr.update(default_workspace=r"C:\Windows\System32")


def test_config_manager_strips_forbidden_secrets_on_load(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(
        json.dumps({"ollama_base_url": "http://127.0.0.1:11434", "api_key": "should_strip"}),
        encoding="utf-8",
    )
    mgr = ConfigManager(config_path=cfg_file)
    mgr.save()
    saved = json.loads(cfg_file.read_text(encoding="utf-8"))
    assert "api_key" not in saved
