"""Security guardrails: path validation, non-admin check, and safety policies."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
from typing import Iterable

from core.exceptions import SecurityViolationError


_BLOCKED_SYSTEM_PREFIXES = (
    r"c:\windows",
    r"c:\program files",
    r"c:\program files (x86)",
    r"c:\programdata",
    r"c:\recovery",
    r"c:\$recycle.bin",
)

_DESTRUCTIVE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "rm -rf",
        re.compile(
            r"(?i)(?:^|[;&|`\s(])rm\s+(?:-[a-z]*(?:r[a-z]*f|f[a-z]*r)[a-z]*|--recursive\s+--force|--force\s+--recursive|-r\s+-f|-f\s+-r)(?=\s|$|[;&|)])"
        ),
    ),
    (
        "rmdir /s",
        re.compile(r"(?i)(?:^|[;&|`\s(])(?:rmdir|rd)(?:\.exe)?\s+(?:[^\r\n;&|]*\s)?/s(?=\s|$|[;&|\"'])"),
    ),
    (
        "del /s",
        re.compile(r"(?i)(?:^|[;&|`\s(])(?:del|erase)(?:\.exe)?\s+(?:[^\r\n;&|]*\s)?/s(?=\s|$|[;&|\"'])"),
    ),
    (
        "remove-item -recurse",
        re.compile(r"(?i)\bremove-item\b[^\r\n;&|]*\s-recurse(?=\s|$|[;&|)])"),
    ),
    (
        "disk format",
        re.compile(
            r"(?:^|[;&|`\s(\"'])(?:[a-z]:\\windows\\system32\\)?format(?:\.exe|\.com)?(?:\s+(?:/(?:fs:\S+|q|x|c|v(?::\S*)?|p:\d+|a:\S+)|[a-z]:\\?(?=\s|$|[,.;&|\"'])))+"
            r"|\bformat\s+fs\s*=\s*(?:ntfs|fat32|exfat|refs|fat)\b"
            r"|^\s*format\s+quick\s*$"
            r"|\bformat\s+(?:(?:the|a|an|this|that|my|your|our|all|local|external|internal|system|boot|primary|secondary|entire|whole|quick|full|complete|low-level)\s+){0,3}(?:hard\s+drive|usb(?:\s+drive)?|flash\s+drive|sd\s*card|ssd|hdd|nvme|partition|volume|disk|filesystem|file\s+system|drive\s+[a-z]:?|[a-z]:?\s+drive)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    ("diskpart", re.compile(r"(?i)\bdiskpart(?:\.exe)?\b")),
    ("bcdedit", re.compile(r"(?i)\bbcdedit(?:\.exe)?\b")),
    ("reg delete", re.compile(r"(?i)\breg(?:\.exe)?\s+delete\b")),
    ("cipher /w", re.compile(r"(?i)\bcipher(?:\.exe)?\s+(?:[^\r\n;&|]*\s)?/w(?::|\s|$)")),
    (
        "powershell disk cmdlet",
        re.compile(r"(?i)\b(?:format-volume|clear-disk|initialize-disk|remove-partition)\b"),
    ),
    (
        "filesystem/partition tool",
        re.compile(
            r"(?i)(?:^|[;&|`\s(])(?:mkfs(?:\.[a-z0-9_]+)?|mke2fs|wipefs|fdisk|sfdisk|sgdisk|newfs(?:_[a-z0-9_]+)?)\b"
        ),
    ),
    (
        "parted",
        re.compile(r"(?i)(?:^|[;&|`\s(])parted\s+(?:/dev/|-s\b|-a\b|--script\b|mklabel\b|mkpart\b|rm\b)"),
    ),
    (
        "dd raw device write",
        re.compile(r"(?i)(?:^|[;&|`\s(])dd\s+[^\r\n;&|]*\bof\s*=\s*/dev/"),
    ),
)

_CREDENTIAL_PATTERNS = (
    re.compile(r"(?i)extract\s+.*(password|credential|cookie|keychain)"),
    re.compile(r"(?i)dump\s+.*(lsass|sam|credential|chrome\s+password)"),
    re.compile(r"(?i)steal\s+.*(token|cookie|password)"),
)


def is_running_as_admin() -> bool:
    """Return True if the process currently holds Windows Administrator privileges."""
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


class PathValidator:
    """Validates filesystem paths against system-protection and workspace policies."""

    def __init__(self, allowed_roots: Iterable[str | Path] | None = None) -> None:
        self._allowed_roots: list[Path] = []
        if allowed_roots:
            for root in allowed_roots:
                resolved = Path(root).expanduser().resolve(strict=False)
                self._allowed_roots.append(resolved)

    @property
    def allowed_roots(self) -> list[Path]:
        return list(self._allowed_roots)

    def validate_path(
        self,
        raw_path: str | Path,
        *,
        must_exist: bool = False,
        require_within_allowed_roots: bool = False,
    ) -> Path:
        """Validate a filesystem path and return its resolved Path object."""
        if not raw_path or not str(raw_path).strip():
            raise SecurityViolationError("Path cannot be empty.")

        text = str(raw_path).strip()
        if "\x00" in text:
            raise SecurityViolationError("Path contains null bytes.")

        # Block UNC / network paths by default to prevent remote execution or leaks.
        if text.startswith("\\\\") or text.startswith("//"):
            raise SecurityViolationError(f"UNC/network paths are not allowed: {text}")

        candidate = Path(text).expanduser()
        try:
            resolved = candidate.resolve(strict=must_exist)
        except FileNotFoundError as exc:
            raise SecurityViolationError(f"Path does not exist: {text}") from exc
        except OSError as exc:
            raise SecurityViolationError(f"Invalid path '{text}': {exc}") from exc

        normalized = str(resolved).lower().rstrip("\\/")
        for blocked in _BLOCKED_SYSTEM_PREFIXES:
            if normalized == blocked or normalized.startswith(blocked + "\\"):
                raise SecurityViolationError(
                    f"Access to protected system directory is blocked: {resolved}"
                )

        if require_within_allowed_roots and self._allowed_roots:
            in_allowed = any(
                resolved == root or root in resolved.parents
                for root in self._allowed_roots
            )
            if not in_allowed:
                raise SecurityViolationError(
                    f"Path '{resolved}' is outside allowed workspace roots."
                )

        return resolved

    def is_safe_workspace(self, raw_path: str | Path) -> tuple[bool, str]:
        """Non-throwing helper returning (is_valid, reason)."""
        try:
            resolved = self.validate_path(raw_path, must_exist=False)
            if resolved == Path(resolved.anchor):
                return False, "Drive root cannot be used directly as a workspace."
            return True, str(resolved)
        except SecurityViolationError as exc:
            return False, str(exc)


class SafetyPolicy:
    """Prevents destructive actions and credential extraction attempts."""

    @staticmethod
    def detect_destructive_operation(command_or_action: str) -> str | None:
        """Return matched destructive operation category, or None if text is safe."""
        if not command_or_action:
            return None
        for label, pattern in _DESTRUCTIVE_RULES:
            if pattern.search(command_or_action):
                return label
        return None

    @staticmethod
    def assert_not_destructive(command_or_action: str, user_approved: bool = False) -> None:
        """Block destructive filesystem/system operations unless explicitly approved."""
        if user_approved:
            return
        matched = SafetyPolicy.detect_destructive_operation(command_or_action)
        if matched is not None:
            raise SecurityViolationError(
                f"Destructive operation blocked without explicit user approval: '{matched}'"
            )

    @staticmethod
    def assert_no_credential_extraction(text: str) -> None:
        """Reject prompts or instructions requesting automatic credential extraction."""
        for pattern in _CREDENTIAL_PATTERNS:
            if pattern.search(text):
                raise SecurityViolationError(
                    "Automatic credential or password extraction is prohibited by MY CODER security policy."
                )

    @staticmethod
    def sanitize_config_dict(data: dict) -> dict:
        """Strip any forbidden secret fields from config dictionaries."""
        forbidden = {"api_key", "openai_api_key", "password", "secret", "token"}
        return {k: v for k, v in data.items() if k.lower() not in forbidden}
