"""Antigravity IDE and Windows UI Automation readiness detection (Prompt 2 desktop foundation)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import psutil

from core.models import ComponentHealth, HealthState


_COMMON_ANTIGRAVITY_PATHS = (
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Antigravity IDE" / "Antigravity IDE.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Antigravity" / "Antigravity.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Antigravity" / "Antigravity.exe",
    Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Antigravity IDE" / "Antigravity IDE.exe",
    Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Antigravity" / "Antigravity.exe",
)


class AntigravityDetector:
    """Detects Antigravity IDE process, executable path, and Windows UIA readiness."""

    def __init__(self, configured_path: str = "") -> None:
        self._configured_path = configured_path.strip()

    def find_executable(self) -> Path | None:
        if self._configured_path:
            p = Path(self._configured_path)
            if p.exists() and p.is_file():
                return p
        which_ag = shutil.which("antigravity") or shutil.which("Antigravity.exe")
        if which_ag:
            return Path(which_ag)
        for candidate in _COMMON_ANTIGRAVITY_PATHS:
            if candidate and candidate.exists() and candidate.is_file():
                return candidate
        return None

    def is_running(self) -> tuple[bool, int]:
        """Return (is_running, process_count) for Antigravity processes."""
        count = 0
        try:
            for proc in psutil.process_iter(["name", "exe"]):
                name = (proc.info.get("name") or "").lower()
                exe = (proc.info.get("exe") or "").lower()
                if "antigravity" in name or "antigravity.exe" in exe:
                    count += 1
        except Exception:
            pass
        return count > 0, count

    def is_uia_available(self) -> bool:
        try:
            import pywinauto  # noqa: F401
            return True
        except ImportError:
            return False

    def inspect_status(self) -> ComponentHealth:
        exe = self.find_executable()
        running, count = self.is_running()
        uia_ok = self.is_uia_available()

        if running:
            detail = f"Running ({count} process{'es' if count != 1 else ''}); UIA {'ready' if uia_ok else 'missing'}"
            return ComponentHealth(
                name="Antigravity IDE",
                state=HealthState.RUNNING,
                detail=detail,
                executable_path=str(exe) if exe else None,
            )
        if exe:
            detail = f"Installed (not running); UIA {'ready' if uia_ok else 'missing'}"
            return ComponentHealth(
                name="Antigravity IDE",
                state=HealthState.READY,
                detail=detail,
                executable_path=str(exe),
            )
        return ComponentHealth(
            name="Antigravity IDE",
            state=HealthState.UNAVAILABLE,
            detail=f"Not detected on default paths; UIA {'ready' if uia_ok else 'missing'}",
            executable_path=None,
        )


__all__ = ["AntigravityDetector"]

