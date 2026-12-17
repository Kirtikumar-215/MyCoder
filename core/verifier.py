"""Deterministic local workspace verification for Python and JS projects."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import os
from pathlib import Path, PureWindowsPath
import py_compile
import re
import shutil
import subprocess
import sys
import time

from core.logging_config import sanitize_log_text
from core.models import utc_now_iso


class VerificationStatus(str, Enum):
    """Explicit outcome of local deterministic workspace verification."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    NOT_VERIFIED = "NOT_VERIFIED"


@dataclass(slots=True)
class VerificationCheckResult:
    """Structured, secret-sanitized record of a single local verification check."""

    name: str
    status: str  # PASSED | FAILED | NOT_VERIFIED | SKIPPED
    command: list[str] = field(default_factory=list)
    cwd: str = ""
    started_at: str = ""
    ended_at: str = ""
    duration_seconds: float = 0.0
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    error_message: str = ""


@dataclass(slots=True)
class VerificationReport:
    """Complete deterministic verification report for a task or project workspace."""

    passed: bool
    status: VerificationStatus
    workspace_path: str
    ecosystem: str = "unknown"
    files_checked: int = 0
    python_files: int = 0
    test_files_found: list[str] = field(default_factory=list)
    invalid_changed_paths: list[str] = field(default_factory=list)
    syntax_errors: list[str] = field(default_factory=list)
    checks: list[VerificationCheckResult] = field(default_factory=list)
    summary: str = ""


_IGNORED_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", "dist", "build"})
_DRIVE_OR_URI_RE = re.compile(r"^(?:[A-Za-z]:|[A-Za-z][A-Za-z0-9+.-]*://)")


class WorkspaceVerifier:
    """Runs safe, deterministic local builds, compilation, path containment, and test suites."""

    @staticmethod
    def validate_changed_paths(
        workspace_path: str | Path,
        changed_files: list[str] | None,
        *,
        require_existence: bool = True,
    ) -> tuple[list[Path], list[str]]:
        """Validate workspace-relative changed paths against escapes, symlinks, and missing files."""
        ws_root = Path(workspace_path).resolve(strict=False)
        valid_paths: list[Path] = []
        errors: list[str] = []

        if not changed_files:
            return valid_paths, errors

        for raw in changed_files:
            rel_str = str(raw or "").strip()
            if not rel_str or "\x00" in rel_str:
                errors.append(f"Invalid empty or null-byte path: {raw!r}")
                continue
            if rel_str.startswith(("\\\\", "//", "\\", "/")) or os.path.isabs(rel_str) or _DRIVE_OR_URI_RE.match(rel_str):
                errors.append(f"Absolute or drive/network path not allowed: '{rel_str}'")
                continue

            parts = [p for p in PureWindowsPath(rel_str.replace("/", "\\")).parts if p not in ("", ".")]
            if any(p == ".." for p in parts):
                errors.append(f"Parent traversal ('..') not allowed: '{rel_str}'")
                continue

            # Walk intermediate components before resolve() to catch symlink/junction escapes
            cur = ws_root
            escaped = False
            for part in parts:
                cur = cur / part
                try:
                    if cur.is_symlink():
                        target = cur.resolve(strict=False)
                        if target != ws_root and ws_root not in target.parents:
                            errors.append(f"Symlink/junction escape outside workspace: '{rel_str}'")
                            escaped = True
                            break
                except OSError as exc:
                    errors.append(f"Path inspection failed for '{rel_str}': {exc}")
                    escaped = True
                    break
            if escaped:
                continue

            try:
                resolved = (ws_root / Path(*parts)).resolve(strict=False)
            except OSError as exc:
                errors.append(f"Could not resolve '{rel_str}': {exc}")
                continue

            if resolved != ws_root and ws_root not in resolved.parents:
                errors.append(f"Resolved path escapes workspace: '{rel_str}'")
                continue

            if require_existence and (not resolved.exists() or not resolved.is_file()):
                errors.append(f"Claimed changed file is missing on disk: '{rel_str}'")
                continue

            valid_paths.append(resolved)

        return valid_paths, errors

    @classmethod
    def verify_workspace(
        cls,
        workspace_path: str | Path,
        *,
        changed_files: list[str] | None = None,
        require_tests: bool = True,
        allow_smoke_fallback: bool = False,
        run_compileall: bool = True,
        check_changed_existence: bool = True,
        timeout_seconds: int = 90,
    ) -> VerificationReport:
        """Deterministically verify workspace files, path containment, syntax/compile, and tests."""
        ws = Path(workspace_path)
        if not ws.exists() or not ws.is_dir():
            return VerificationReport(
                passed=False,
                status=VerificationStatus.FAILED,
                workspace_path=str(workspace_path),
                summary=f"Workspace directory does not exist: {workspace_path}",
            )

        ws_root = ws.resolve(strict=False)
        _, invalid_paths = cls.validate_changed_paths(
            ws_root,
            changed_files,
            require_existence=check_changed_existence,
        )
        if invalid_paths:
            return VerificationReport(
                passed=False,
                status=VerificationStatus.FAILED,
                workspace_path=str(ws_root),
                invalid_changed_paths=invalid_paths,
                summary=f"Path containment/existence check failed: {'; '.join(invalid_paths)}",
            )

        files: list[Path] = []
        symlink_escapes: list[str] = []
        for p in ws_root.rglob("*"):
            if any(part in _IGNORED_DIRS for part in p.parts):
                continue
            try:
                if p.is_symlink():
                    target = p.resolve(strict=False)
                    if target != ws_root and ws_root not in target.parents:
                        symlink_escapes.append(str(p.relative_to(ws_root)))
                        continue
            except OSError:
                continue
            if p.is_file():
                files.append(p)

        if symlink_escapes:
            return VerificationReport(
                passed=False,
                status=VerificationStatus.FAILED,
                workspace_path=str(ws_root),
                invalid_changed_paths=symlink_escapes,
                summary=f"Workspace contains external symlink/junction targets: {', '.join(symlink_escapes)}",
            )

        if not files:
            return VerificationReport(
                passed=False,
                status=VerificationStatus.FAILED,
                workspace_path=str(ws_root),
                summary="No project files exist in workspace.",
            )

        py_files = [p for p in files if p.suffix.lower() == ".py"]
        js_pkg = ws_root / "package.json"
        has_js = js_pkg.exists() or any(p.suffix.lower() in (".js", ".mjs", ".cjs") for p in files)
        ecosystem = "python+js" if (py_files and has_js) else ("python" if py_files else ("javascript" if has_js else "generic"))

        checks: list[VerificationCheckResult] = []
        syntax_errors: list[str] = []

        # 1. Python compilation & test execution
        py_tests: list[Path] = [
            p for p in py_files
            if p.name.startswith("test_") or p.name.endswith("_test.py") or "tests" in [pt.lower() for pt in p.relative_to(ws_root).parts[:-1]]
        ]
        # Ignore __init__.py/conftest.py inside tests/ when counting executable test modules
        py_tests = [p for p in py_tests if p.name not in ("__init__.py", "conftest.py")]

        if py_files:
            for py in py_files:
                try:
                    py_compile.compile(str(py), doraise=True)
                except py_compile.PyCompileError as exc:
                    syntax_errors.append(f"{py.relative_to(ws_root)}: {exc.msg}")
            if syntax_errors:
                return VerificationReport(
                    passed=False,
                    status=VerificationStatus.FAILED,
                    workspace_path=str(ws_root),
                    ecosystem=ecosystem,
                    files_checked=len(files),
                    python_files=len(py_files),
                    test_files_found=[str(p.relative_to(ws_root)) for p in py_tests],
                    syntax_errors=syntax_errors,
                    summary=f"Python syntax errors: {'; '.join(syntax_errors)}",
                )

            py_exec = cls._find_python_for_workspace(ws_root)
            if run_compileall and py_exec is not None:
                comp_res = cls._run_subprocess(
                    name="python_compileall",
                    command=[py_exec, "-m", "compileall", "-q", "."],
                    cwd=ws_root,
                    timeout_seconds=min(45, timeout_seconds),
                )
                checks.append(comp_res)
                if comp_res.status != "PASSED":
                    return VerificationReport(
                        passed=False,
                        status=VerificationStatus.FAILED,
                        workspace_path=str(ws_root),
                        ecosystem=ecosystem,
                        files_checked=len(files),
                        python_files=len(py_files),
                        test_files_found=[str(p.relative_to(ws_root)) for p in py_tests],
                        checks=checks,
                        summary=f"compileall failed: {comp_res.error_message or comp_res.stderr or comp_res.stdout}",
                    )

            if py_tests:
                if py_exec is None:
                    return VerificationReport(
                        passed=False,
                        status=VerificationStatus.NOT_VERIFIED,
                        workspace_path=str(ws_root),
                        ecosystem=ecosystem,
                        files_checked=len(files),
                        python_files=len(py_files),
                        test_files_found=[str(p.relative_to(ws_root)) for p in py_tests],
                        checks=checks,
                        summary="Python test files exist but no Python interpreter was available to execute pytest.",
                    )

                pytest_res = cls._run_subprocess(
                    name="pytest",
                    command=[py_exec, "-m", "pytest", "-q"],
                    cwd=ws_root,
                    timeout_seconds=timeout_seconds,
                )
                combined_lower = (pytest_res.stdout + "\n" + pytest_res.stderr).lower()
                no_tests_collected = (
                    pytest_res.exit_code == 5
                    or "no tests ran" in combined_lower
                    or "collected 0 items" in combined_lower
                )
                if no_tests_collected:
                    pytest_res.status = VerificationStatus.NOT_VERIFIED.value
                    pytest_res.error_message = "Zero pytest test items collected; cannot treat 0 tests as PASSED."
                    checks.append(pytest_res)
                    return VerificationReport(
                        passed=False,
                        status=VerificationStatus.NOT_VERIFIED,
                        workspace_path=str(ws_root),
                        ecosystem=ecosystem,
                        files_checked=len(files),
                        python_files=len(py_files),
                        test_files_found=[str(p.relative_to(ws_root)) for p in py_tests],
                        checks=checks,
                        summary=pytest_res.error_message,
                    )
                checks.append(pytest_res)
                if pytest_res.status != "PASSED":
                    return VerificationReport(
                        passed=False,
                        status=VerificationStatus.FAILED,
                        workspace_path=str(ws_root),
                        ecosystem=ecosystem,
                        files_checked=len(files),
                        python_files=len(py_files),
                        test_files_found=[str(p.relative_to(ws_root)) for p in py_tests],
                        checks=checks,
                        summary=f"pytest failed (exit {pytest_res.exit_code}): {(pytest_res.stdout + ' ' + pytest_res.stderr).strip()[:400]}",
                    )

                return VerificationReport(
                    passed=True,
                    status=VerificationStatus.PASSED,
                    workspace_path=str(ws_root),
                    ecosystem=ecosystem,
                    files_checked=len(files),
                    python_files=len(py_files),
                    test_files_found=[str(p.relative_to(ws_root)) for p in py_tests],
                    checks=checks,
                    summary=(
                        f"Verified {len(files)} file(s), {len(py_files)} Python module(s), "
                        f"pytest passed: {pytest_res.stdout.strip()}"
                    ),
                )

        # 2. Safe JS verification (package.json predefined scripts / lockfiles; no arbitrary shell)
        if js_pkg.exists():
            try:
                pkg_data = json.loads(js_pkg.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return VerificationReport(
                    passed=False,
                    status=VerificationStatus.FAILED,
                    workspace_path=str(ws_root),
                    ecosystem=ecosystem,
                    files_checked=len(files),
                    checks=checks,
                    summary=f"Invalid package.json: {exc}",
                )

            scripts = pkg_data.get("scripts") if isinstance(pkg_data, dict) else None
            test_script = scripts.get("test", "") if isinstance(scripts, dict) else ""
            has_real_test = bool(test_script and "no test specified" not in test_script.lower())
            npm_exec = shutil.which("npm.cmd") or shutil.which("npm")
            if has_real_test and npm_exec:
                npm_res = cls._run_subprocess(
                    name="npm_test",
                    command=[npm_exec, "test"],
                    cwd=ws_root,
                    timeout_seconds=timeout_seconds,
                )
                checks.append(npm_res)
                if npm_res.status != "PASSED":
                    return VerificationReport(
                        passed=False,
                        status=VerificationStatus.FAILED,
                        workspace_path=str(ws_root),
                        ecosystem=ecosystem,
                        files_checked=len(files),
                        checks=checks,
                        summary=f"npm test failed (exit {npm_res.exit_code}): {npm_res.stderr or npm_res.stdout}",
                    )
                return VerificationReport(
                    passed=True,
                    status=VerificationStatus.PASSED,
                    workspace_path=str(ws_root),
                    ecosystem=ecosystem,
                    files_checked=len(files),
                    checks=checks,
                    summary=f"Verified JS project via package.json test script ({npm_res.duration_seconds}s).",
                )

        # 3. Node syntax check for standalone JS files if node exists
        js_files = [p for p in files if p.suffix.lower() in (".js", ".mjs", ".cjs")]
        node_exec = shutil.which("node.exe") or shutil.which("node")
        if js_files and node_exec:
            for jf in js_files[:20]:
                chk = cls._run_subprocess(
                    name=f"node_check:{jf.name}",
                    command=[node_exec, "--check", str(jf)],
                    cwd=ws_root,
                    timeout_seconds=15,
                )
                checks.append(chk)
                if chk.status != "PASSED":
                    return VerificationReport(
                        passed=False,
                        status=VerificationStatus.FAILED,
                        workspace_path=str(ws_root),
                        ecosystem=ecosystem,
                        files_checked=len(files),
                        checks=checks,
                        summary=f"JS syntax check failed on {jf.name}: {chk.stderr or chk.error_message}",
                    )

        # 4. Explicit policy when no test suite exists — never silently mark PASSED!
        if require_tests and not allow_smoke_fallback:
            return VerificationReport(
                passed=False,
                status=VerificationStatus.NOT_VERIFIED,
                workspace_path=str(ws_root),
                ecosystem=ecosystem,
                files_checked=len(files),
                python_files=len(py_files),
                checks=checks,
                summary=(
                    f"NOT_VERIFIED: Verified {len(files)} file(s) and {len(py_files)} compiled Python module(s), "
                    "but no executable test suite exists to prove completion."
                ),
            )

        return VerificationReport(
            passed=bool(checks) or bool(py_files),
            status=VerificationStatus.PASSED if (checks or py_files) else VerificationStatus.NOT_VERIFIED,
            workspace_path=str(ws_root),
            ecosystem=ecosystem,
            files_checked=len(files),
            python_files=len(py_files),
            checks=checks,
            summary=(
                f"Smoke/build check verified {len(files)} file(s) and {len(py_files)} compiled module(s)."
                if (checks or py_files)
                else "NOT_VERIFIED: No runnable build or test verification checks found."
            ),
        )

    @staticmethod
    def _find_python_for_workspace(ws: Path) -> str | None:
        win_py = ws / ".venv" / "Scripts" / "python.exe"
        if win_py.exists():
            return str(win_py)
        posix_py = ws / ".venv" / "bin" / "python"
        if posix_py.exists():
            return str(posix_py)
        if not getattr(sys, "frozen", False):
            return sys.executable
        return shutil.which("python") or shutil.which("python.exe") or shutil.which("python3")

    @staticmethod
    def _run_subprocess(
        *,
        name: str,
        command: list[str],
        cwd: Path,
        timeout_seconds: int,
    ) -> VerificationCheckResult:
        started_at = utc_now_iso()
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                command,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=max(5, timeout_seconds),
            )
            dur = round(time.monotonic() - t0, 3)
            out = sanitize_log_text((proc.stdout or "")[-2000:].strip())
            err = sanitize_log_text((proc.stderr or "")[-2000:].strip())
            return VerificationCheckResult(
                name=name,
                status="PASSED" if proc.returncode == 0 else "FAILED",
                command=[str(c) for c in command],
                cwd=str(cwd),
                started_at=started_at,
                ended_at=utc_now_iso(),
                duration_seconds=dur,
                exit_code=proc.returncode,
                stdout=out,
                stderr=err,
                error_message="" if proc.returncode == 0 else f"Command exited with code {proc.returncode}",
            )
        except subprocess.TimeoutExpired as exc:
            dur = round(time.monotonic() - t0, 3)
            return VerificationCheckResult(
                name=name,
                status="FAILED",
                command=[str(c) for c in command],
                cwd=str(cwd),
                started_at=started_at,
                ended_at=utc_now_iso(),
                duration_seconds=dur,
                exit_code=None,
                stdout=sanitize_log_text(str(exc.stdout or "")[-1000:]),
                stderr=sanitize_log_text(str(exc.stderr or "")[-1000:]),
                error_message=f"Verification command timed out after {timeout_seconds}s.",
            )
        except OSError as exc:
            dur = round(time.monotonic() - t0, 3)
            return VerificationCheckResult(
                name=name,
                status="FAILED",
                command=[str(c) for c in command],
                cwd=str(cwd),
                started_at=started_at,
                ended_at=utc_now_iso(),
                duration_seconds=dur,
                exit_code=None,
                error_message=f"Verification command failed to launch: {sanitize_log_text(str(exc))}",
            )
