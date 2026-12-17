"""Pydantic configuration schema for MY CODER."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Literal

from pydantic import BaseModel, Field, field_validator


ANTIGRAVITY_MIN_EXECUTION_TIMEOUT_SECONDS = 900
ANTIGRAVITY_MAX_EXECUTION_TIMEOUT_SECONDS = 1200
ANTIGRAVITY_EXECUTION_TIMEOUT_SECONDS = 1200
ANTIGRAVITY_POLL_INTERVAL_SECONDS = 5.0
ANTIGRAVITY_UI_POLL_TIMEOUT_SECONDS = 15.0
ANTIGRAVITY_RESPONSE_EXTRACTION_TIMEOUT_SECONDS = 45.0


def default_project_root() -> Path:
    """Return the root directory of MY CODER (handles both source and frozen PyInstaller runs)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


class AppConfig(BaseModel):
    """Validated application configuration."""

    app_name: str = "MY CODER"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_connect_timeout_seconds: float = Field(default=3.0, ge=0.5, le=30.0)
    ollama_timeout_seconds: float = Field(default=90.0, ge=5.0, le=600.0)
    selected_model: str = ""
    max_retries: int = Field(default=2, ge=0, le=10)
    task_timeout_seconds: int = Field(default=1800, ge=30, le=7200)
    default_workspace: str = Field(default_factory=lambda: str(default_project_root()))
    allowed_workspace_roots: list[str] = Field(
        default_factory=lambda: [
            str(default_project_root()),
            str(Path.home() / "Documents"),
            str(Path.home() / "Desktop"),
        ]
    )
    chrome_executable_path: str = ""
    antigravity_executable_path: str = ""
    auto_start_ollama: bool = True
    ollama_startup_timeout_seconds: float = Field(default=30.0, ge=3.0, le=90.0)
    chrome_debug_port: int = Field(default=9222, ge=1024, le=65535)
    browser_profile_dir: str = Field(default_factory=lambda: str(default_project_root() / "browser" / ".chrome_profile"))
    browser_timeout_seconds: float = Field(default=120.0, ge=10.0, le=600.0)
    ide_timeout_seconds: float = Field(default=30.0, ge=5.0, le=300.0)
    antigravity_execution_timeout_seconds: int = Field(
        default=ANTIGRAVITY_EXECUTION_TIMEOUT_SECONDS,
        ge=ANTIGRAVITY_MIN_EXECUTION_TIMEOUT_SECONDS,
        le=ANTIGRAVITY_MAX_EXECUTION_TIMEOUT_SECONDS,
    )
    antigravity_poll_interval_seconds: float = Field(
        default=ANTIGRAVITY_POLL_INTERVAL_SECONDS,
        ge=3.0,
        le=15.0,
    )
    antigravity_ui_poll_timeout_seconds: float = Field(
        default=ANTIGRAVITY_UI_POLL_TIMEOUT_SECONDS,
        ge=3.0,
        le=60.0,
    )
    antigravity_response_extraction_timeout_seconds: float = Field(
        default=ANTIGRAVITY_RESPONSE_EXTRACTION_TIMEOUT_SECONDS,
        ge=10.0,
        le=180.0,
    )
    antigravity_progress_extension_seconds: int = Field(default=300, ge=0, le=900)
    max_autonomous_iterations: int = Field(default=2, ge=1, le=5)
    max_project_phases: int = Field(default=8, ge=1, le=20)
    max_phase_retries: int = Field(default=2, ge=0, le=5)
    max_repeated_identical_failures: int = Field(default=2, ge=1, le=5)
    project_max_execution_seconds: int = Field(default=5400, ge=60, le=14400)
    notifications_enabled: bool = True
    dry_run_mode: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    db_path: str = Field(default_factory=lambda: str(default_project_root() / "database" / "mycoder.db"))
    log_dir: str = Field(default_factory=lambda: str(default_project_root() / "logs"))
    ui_refresh_interval_ms: int = Field(default=5000, ge=1000, le=60000)

    @field_validator("ollama_base_url")
    @classmethod
    def validate_ollama_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            raise ValueError("ollama_base_url must start with http:// or https://")
        return cleaned
