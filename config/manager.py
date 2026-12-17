"""Thread-safe configuration manager with atomic JSON persistence and path validation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Any

from pydantic import ValidationError

from config.settings import AppConfig, default_project_root
from core.exceptions import ConfigurationError, SecurityViolationError
from core.logging_config import get_logger
from security.guardrails import PathValidator, SafetyPolicy


logger = get_logger("config")


class ConfigManager:
    """Loads, validates, updates, and safely persists AppConfig."""

    def __init__(self, config_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._config_path = config_path or (default_project_root() / "config" / "config.json")
        self._config: AppConfig = AppConfig()
        self._path_validator = PathValidator(self._config.allowed_workspace_roots)
        self.load()

    @property
    def config_path(self) -> Path:
        return self._config_path

    @property
    def config(self) -> AppConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    @property
    def path_validator(self) -> PathValidator:
        with self._lock:
            return self._path_validator

    def load(self) -> AppConfig:
        """Load configuration from disk, creating defaults if missing."""
        with self._lock:
            if not self._config_path.exists():
                self._config = AppConfig()
                self._refresh_validator()
                self.save()
                return self.config

            try:
                raw_text = self._config_path.read_text(encoding="utf-8")
                raw_data = json.loads(raw_text)
                if not isinstance(raw_data, dict):
                    raise ConfigurationError("Config root must be a JSON object.")
                sanitized = SafetyPolicy.sanitize_config_dict(raw_data)
                loaded = AppConfig.model_validate(sanitized)
                self._validate_paths(loaded)
                self._config = loaded
                self._refresh_validator()
                return self.config
            except (OSError, json.JSONDecodeError, ValidationError, SecurityViolationError) as exc:
                raise ConfigurationError(f"Failed to load config '{self._config_path}': {exc}") from exc

    def save(self) -> None:
        """Atomically persist configuration to disk."""
        with self._lock:
            self._config_path.parent.mkdir(parents=True, exist_ok=True)
            data = SafetyPolicy.sanitize_config_dict(self._config.model_dump())
            tmp_path = self._config_path.with_suffix(".tmp")
            try:
                tmp_path.write_text(
                    json.dumps(data, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                os.replace(tmp_path, self._config_path)
            except OSError as exc:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise ConfigurationError(f"Failed to save config '{self._config_path}': {exc}") from exc

    def update(self, **changes: Any) -> AppConfig:
        """Validate and apply partial updates, then save atomically."""
        with self._lock:
            merged = self._config.model_dump()
            merged.update(SafetyPolicy.sanitize_config_dict(changes))
            try:
                candidate = AppConfig.model_validate(merged)
                self._validate_paths(candidate)
            except (ValidationError, SecurityViolationError) as exc:
                raise ConfigurationError(f"Invalid configuration update: {exc}") from exc

            self._config = candidate
            self._refresh_validator()
            self.save()
            logger.info("Configuration updated", extra={"details": {"keys": list(changes.keys())}})
            return self.config

    def reset_defaults(self) -> AppConfig:
        """Restore default configuration and persist it."""
        with self._lock:
            self._config = AppConfig()
            self._refresh_validator()
            self.save()
            return self.config

    def _refresh_validator(self) -> None:
        self._path_validator = PathValidator(self._config.allowed_workspace_roots)

    @staticmethod
    def _validate_paths(cfg: AppConfig) -> None:
        validator = PathValidator(cfg.allowed_workspace_roots)
        validator.validate_path(cfg.default_workspace, must_exist=False)
        validator.validate_path(cfg.db_path, must_exist=False)
        validator.validate_path(cfg.log_dir, must_exist=False)
        for root in cfg.allowed_workspace_roots:
            validator.validate_path(root, must_exist=False)
        if cfg.chrome_executable_path.strip():
            validator.validate_path(cfg.chrome_executable_path, must_exist=False)
        if cfg.antigravity_executable_path.strip():
            validator.validate_path(cfg.antigravity_executable_path, must_exist=False)
