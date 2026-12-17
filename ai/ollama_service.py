"""Safe local Ollama process management, disk/hardware checks, and bounded startup."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable

import psutil

from ai.model_discovery import ModelDiscoveryService
from ai.models import OllamaStatusSnapshot
from ai.ollama_client import OllamaClient
from core.logging_config import get_logger


logger = get_logger("ai.ollama_service")

_COMMON_OLLAMA_PATHS = (
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
    Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")) / "Ollama" / "ollama.exe",
)


@dataclass(slots=True)
class SystemResourceSnapshot:
    """Local RAM and disk capacity snapshot used before model operations."""

    total_ram_gb: float
    available_ram_gb: float
    free_disk_gb: float
    ollama_models_dir: str


@dataclass(slots=True)
class OllamaStartupResult:
    """Outcome of checking or starting the local Ollama daemon."""

    is_running: bool
    started_by_mycoder: bool
    version: str = ""
    executable_path: str = ""
    elapsed_seconds: float = 0.0
    error_message: str = ""


class OllamaServiceManager:
    """Safely inspects and starts the local Ollama server with bounded timeouts."""

    def __init__(
        self,
        client: OllamaClient,
        discovery: ModelDiscoveryService,
        log_dir: Path | None = None,
    ) -> None:
        self._client = client
        self._discovery = discovery
        self._log_dir = log_dir
        self._spawned_pid: int | None = None
        self._spawned_exe_name: str = ""

    def find_ollama_executable(self) -> Path | None:
        """Locate the local ollama CLI/daemon executable."""
        which_path = shutil.which("ollama") or shutil.which("ollama.exe")
        if which_path:
            return Path(which_path)
        for candidate in _COMMON_OLLAMA_PATHS:
            if candidate and candidate.exists() and candidate.is_file():
                return candidate
        return None

    def inspect_system_resources(self) -> SystemResourceSnapshot:
        """Inspect available RAM and disk space on the Ollama models drive."""
        vm = psutil.virtual_memory()
        models_dir = Path(os.environ.get("OLLAMA_MODELS", str(Path.home() / ".ollama" / "models")))
        target_for_disk = models_dir if models_dir.exists() else Path.home()
        usage = shutil.disk_usage(target_for_disk)
        return SystemResourceSnapshot(
            total_ram_gb=round(vm.total / (1024 ** 3), 2),
            available_ram_gb=round(vm.available / (1024 ** 3), 2),
            free_disk_gb=round(usage.free / (1024 ** 3), 2),
            ollama_models_dir=str(models_dir),
        )

    def can_safely_pull_model(self, required_disk_gb: float = 5.5, min_free_headroom_gb: float = 5.0) -> tuple[bool, str]:
        """Check disk space and memory before ever allowing a manual model download."""
        res = self.inspect_system_resources()
        needed = required_disk_gb + min_free_headroom_gb
        if res.free_disk_gb < needed:
            return (
                False,
                f"Insufficient disk space ({res.free_disk_gb:.1f} GB free, need {needed:.1f} GB).",
            )
        if res.total_ram_gb < 12.0:
            return (
                False,
                f"System RAM ({res.total_ram_gb:.1f} GB) is below recommended 16 GB for 7B/8B models.",
            )
        return True, f"Disk OK ({res.free_disk_gb:.1f} GB free), RAM OK ({res.total_ram_gb:.1f} GB total)."

    def stop_spawned(self) -> None:
        """Terminate only the Ollama process spawned and owned by this manager instance."""
        if self._spawned_pid is None:
            return
        try:
            proc = psutil.Process(self._spawned_pid)
            if proc.is_running():
                pname = ""
                try:
                    pname = proc.name().lower()
                except Exception:
                    pname = ""
                # Confirm PID identity belongs to ollama before terminating
                if "ollama" in pname or (self._spawned_exe_name and self._spawned_exe_name in pname):
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except psutil.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                else:
                    logger.warning(
                        f"Skipping termination of PID {self._spawned_pid} ('{pname}'): does not match spawned Ollama identity."
                    )
        except Exception:
            pass
        finally:
            self._spawned_pid = None
            self._spawned_exe_name = ""

    def ensure_running(
        self,
        *,
        startup_timeout_seconds: float = 30.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> OllamaStartupResult:
        """Return running status; if stopped, safely start `ollama serve` with a bounded timeout."""
        running, version, err = self._client.is_running()
        if running:
            return OllamaStartupResult(
                is_running=True,
                started_by_mycoder=False,
                version=version,
            )

        exe = self.find_ollama_executable()
        if exe is None:
            return OllamaStartupResult(
                is_running=False,
                started_by_mycoder=False,
                error_message="Ollama executable was not found on this machine.",
            )

        logger.info(f"Ollama is stopped ({err}); attempting bounded local startup via {exe}")
        started_at = time.monotonic()

        try:
            creation_flags = 0
            if os.name == "nt":
                creation_flags = (
                    getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    | getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                )

            log_target = subprocess.DEVNULL
            log_handle = None
            log_path: Path | None = None
            if self._log_dir is not None:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                log_path = self._log_dir / "ollama_server.log"
                log_handle = open(log_path, "a", encoding="utf-8")
                log_target = log_handle

            try:
                proc = subprocess.Popen(
                    [str(exe), "serve"],
                    stdout=log_target,
                    stderr=log_target,
                    stdin=subprocess.DEVNULL,
                    creationflags=creation_flags,
                    close_fds=True,
                )
                self._spawned_pid = proc.pid
                self._spawned_exe_name = exe.name.lower()
            finally:
                if log_handle is not None:
                    log_handle.close()
        except OSError as exc:
            self._spawned_pid = None
            self._spawned_exe_name = ""
            return OllamaStartupResult(
                is_running=False,
                started_by_mycoder=False,
                executable_path=str(exe),
                error_message=f"Failed to launch Ollama server: {exc}",
            )

        log_hint = f" (log: {log_path})" if log_path is not None else ""
        deadline = started_at + max(2.0, startup_timeout_seconds)
        while time.monotonic() < deadline:
            if should_cancel and should_cancel():
                self.stop_spawned()
                return OllamaStartupResult(
                    is_running=False,
                    started_by_mycoder=False,
                    executable_path=str(exe),
                    elapsed_seconds=round(time.monotonic() - started_at, 2),
                    error_message=f"Ollama startup wait cancelled; cleaned up spawned child process.{log_hint}",
                )

            exit_rc = proc.poll() if hasattr(proc, "poll") else None
            if exit_rc is not None:
                self.stop_spawned()
                return OllamaStartupResult(
                    is_running=False,
                    started_by_mycoder=False,
                    executable_path=str(exe),
                    elapsed_seconds=round(time.monotonic() - started_at, 2),
                    error_message=f"Spawned Ollama child exited prematurely with exit code {exit_rc}{log_hint}.",
                )

            ok, ver, _ = self._client.is_running()
            if ok:
                elapsed = round(time.monotonic() - started_at, 2)
                logger.info(f"Local Ollama daemon started in {elapsed}s (version {ver})")
                return OllamaStartupResult(
                    is_running=True,
                    started_by_mycoder=True,
                    version=ver,
                    executable_path=str(exe),
                    elapsed_seconds=elapsed,
                )
            time.sleep(0.5)

        elapsed = round(time.monotonic() - started_at, 2)
        self.stop_spawned()
        return OllamaStartupResult(
            is_running=False,
            started_by_mycoder=False,
            executable_path=str(exe),
            elapsed_seconds=elapsed,
            error_message=f"Ollama did not become ready within {startup_timeout_seconds:.0f}s (cleaned up spawned process){log_hint}.",
        )

    def inspect_with_optional_autostart(
        self,
        *,
        auto_start: bool = False,
        preferred_model: str = "",
        startup_timeout_seconds: float = 15.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[OllamaStatusSnapshot, OllamaStartupResult | None]:
        """Inspect Ollama and optionally trigger bounded local startup if stopped."""
        startup_result: OllamaStartupResult | None = None
        if auto_start:
            startup_result = self.ensure_running(
                startup_timeout_seconds=startup_timeout_seconds,
                should_cancel=should_cancel,
            )
        snapshot = self._discovery.inspect_environment(preferred_model=preferred_model)
        return snapshot, startup_result
