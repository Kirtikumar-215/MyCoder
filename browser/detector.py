"""Google Chrome and Playwright readiness detection (Prompt 2 browser foundation)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import psutil

from core.models import ComponentHealth, HealthState


_COMMON_CHROME_PATHS = (
    Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
)


class ChromeDetector:
    """Detects Chrome installation, running processes, and Playwright availability."""

    def __init__(self, configured_path: str = "") -> None:
        self._configured_path = configured_path.strip()

    def find_chrome_executable(self) -> Path | None:
        if self._configured_path:
            p = Path(self._configured_path)
            if p.exists() and p.is_file():
                return p
        which_chrome = shutil.which("chrome") or shutil.which("chrome.exe")
        if which_chrome:
            return Path(which_chrome)
        for candidate in _COMMON_CHROME_PATHS:
            if candidate and candidate.exists() and candidate.is_file():
                return candidate
        return None

    def is_chrome_running(self) -> tuple[bool, int]:
        """Return (is_running, process_count) for chrome.exe."""
        count = 0
        try:
            for proc in psutil.process_iter(["name"]):
                name = (proc.info.get("name") or "").lower()
                if name == "chrome.exe":
                    count += 1
        except Exception:
            pass
        return count > 0, count

    def is_playwright_available(self) -> bool:
        try:
            import playwright  # noqa: F401
            return True
        except ImportError:
            return False

    def inspect_status(self) -> ComponentHealth:
        exe = self.find_chrome_executable()
        running, count = self.is_chrome_running()
        pw_ok = self.is_playwright_available()

        if running:
            detail = f"Running ({count} process{'es' if count != 1 else ''}); Playwright {'ready' if pw_ok else 'missing'}"
            return ComponentHealth(
                name="Google Chrome",
                state=HealthState.RUNNING,
                detail=detail,
                executable_path=str(exe) if exe else None,
            )
        if exe:
            detail = f"Installed (not running); Playwright {'ready' if pw_ok else 'missing'}"
            return ComponentHealth(
                name="Google Chrome",
                state=HealthState.READY,
                detail=detail,
                executable_path=str(exe),
            )
        return ComponentHealth(
            name="Google Chrome",
            state=HealthState.UNAVAILABLE,
            detail="Chrome executable not detected on standard paths.",
            executable_path=None,
        )


__all__ = ["ChromeDetector"]

