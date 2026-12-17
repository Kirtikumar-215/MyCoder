"""Typed failure classification, sanitized diagnostics, and bounded Ollama self-repair."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys
from typing import Any, Callable

from ai.ollama_client import OllamaClient, strip_think_tags
from core.exceptions import OllamaError
from core.logging_config import get_logger, sanitize_log_text
from core.models import utc_now_iso
from core.verifier import VerificationReport, WorkspaceVerifier
from security.guardrails import PathValidator, SafetyPolicy


logger = get_logger("ai.diagnostics")

_EXTRA_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(bearer)\s+([A-Za-z0-9._\-~+/]+=*)"),
    re.compile(r"(?i)(cookie|set-cookie|x-api-key|openai_api_key|secret_key)\s*[:=]\s*([^\r\n;]+)"),
    re.compile(r"(?i)([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|COOKIE)[A-Z0-9_]*)\s*=\s*([^\r\n\s]+)"),
)


def sanitize_diagnostic_text(text: str) -> str:
    """Redact credentials, bearer tokens, cookies, and .env secrets before persistence or AI calls."""
    cleaned = sanitize_log_text(text or "")
    for idx, pat in enumerate(_EXTRA_SECRET_PATTERNS):
        repl = r"\1 [REDACTED]" if idx == 0 else r"\1=[REDACTED]"
        cleaned = pat.sub(repl, cleaned)
    return cleaned


class FailureCategory(str, Enum):
    """Explicit failure taxonomy required by MY CODER diagnostics."""

    SYNTAX_IMPORT_DEPENDENCY = "syntax_import_dependency"
    ASSERTION_TEST = "assertion_test"
    BUILD = "build"
    PROCESS_EXIT_CRASH = "process_exit_crash"
    TIMEOUT = "timeout"
    UIA_COM = "uia_com"
    BROWSER_GATE_RATE_LIMIT = "browser_gate_rate_limit"
    OLLAMA_UNAVAILABLE_OR_OOM = "ollama_unavailable_or_oom"
    FILESYSTEM_SECURITY = "filesystem_security"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class CommandDiagnosticRecord:
    """Sanitized command execution record for a failed step."""

    command: list[str]
    cwd: str
    started_at: str
    ended_at: str
    duration_seconds: float
    exit_code: int | None
    stdout: str
    stderr: str
    traceback_text: str = ""
    local_traceback_file: str = ""


@dataclass(slots=True)
class FailureDiagnosisReport:
    """Typed diagnostic bundle plus optional Ollama root-cause hypothesis."""

    category: FailureCategory
    signature: str
    summary: str
    command_record: CommandDiagnosticRecord | None = None
    python_version: str = ""
    platform_name: str = ""
    dependency_versions: dict[str, str] = field(default_factory=dict)
    diagnosis_available: bool = False
    root_cause: str = ""
    supporting_evidence: str = ""
    minimal_patch: dict[str, str] = field(default_factory=dict)  # {path, target, replacement}
    regression_test: str = ""
    validation_commands: list[str] = field(default_factory=list)
    diagnosis_error: str = ""


@dataclass(slots=True)
class BoundedRepairOutcome:
    """Outcome of a bounded diagnose -> patch -> deterministic rerun cycle."""

    repaired: bool
    attempts: int
    last_signature: str
    diagnosis: FailureDiagnosisReport | None = None
    verification: VerificationReport | None = None
    note: str = ""


class FailureClassifier:
    """Deterministically classify MY CODER runtime, verification, and UI failures."""

    @staticmethod
    def normalize_signature(error_text: str, category: FailureCategory | None = None) -> str:
        clean = sanitize_diagnostic_text(error_text or "")
        compact = re.sub(r"\s+", " ", clean.strip().lower())
        # Normalize volatile timings/line-numbers/UUIDs so identical failures match cleanly
        compact = re.sub(r"\b\d+(?:\.\d+)?s\b", "<N>s", compact)
        prefix = f"{category.value}:" if category else ""
        return hashlib.sha256(f"{prefix}{compact[:240]}".encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def classify(error_text: str, *, exit_code: int | None = None) -> FailureCategory:
        txt = (error_text or "").lower()
        if any(tok in txt for tok in ("securityviolation", "outside allowed", "symlink", "traversal", "destructive operation blocked")):
            return FailureCategory.FILESYSTEM_SECURITY
        if any(tok in txt for tok in ("syntaxerror", "indentationerror", "importerror", "modulenotfounderror", "pycompileerror", "no module named")):
            return FailureCategory.SYNTAX_IMPORT_DEPENDENCY
        if any(tok in txt for tok in ("assertionerror", "pytest failed", "failed (", "0 passed", "tests failed", "not_verified")):
            return FailureCategory.ASSERTION_TEST
        if any(tok in txt for tok in ("pyinstaller", "compileall failed", "build failed", "npm run build", "invalid package.json")):
            return FailureCategory.BUILD
        if any(tok in txt for tok in ("timed out", "timeoutexpired", "timeout error")):
            return FailureCategory.TIMEOUT
        if any(tok in txt for tok in ("uia", "comerror", "elementnotfound", "window was not found", "message input")):
            return FailureCategory.UIA_COM
        if any(tok in txt for tok in ("login_required", "challenge_gate", "captcha", "rate_limited", "cloudflare", "playwright", "chatgpt")):
            return FailureCategory.BROWSER_GATE_RATE_LIMIT
        if any(tok in txt for tok in ("ollama", "out of memory", "cuda error", "model_not_found")):
            return FailureCategory.OLLAMA_UNAVAILABLE_OR_OOM
        if (exit_code is not None and exit_code != 0) or any(tok in txt for tok in ("exited prematurely", "process exited", "segfault", "crash")):
            return FailureCategory.PROCESS_EXIT_CRASH
        return FailureCategory.UNKNOWN


class OllamaDiagnosticService:
    """Collects sanitized diagnostics and performs bounded local-Ollama root-cause repair."""

    def __init__(self, client: OllamaClient, *, diagnostic_dir: Path | None = None) -> None:
        self._client = client
        self._diagnostic_dir = diagnostic_dir

    @staticmethod
    def environment_versions() -> tuple[str, str, dict[str, str]]:
        deps: dict[str, str] = {}
        for pkg in ("PySide6", "httpx", "pydantic", "psutil", "playwright", "pytest"):
            try:
                deps[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                pass
        return platform.python_version(), platform.platform(), deps

    def build_failure_report(
        self,
        *,
        error_text: str,
        command: list[str] | None = None,
        cwd: str = "",
        started_at: str = "",
        ended_at: str = "",
        duration_seconds: float = 0.0,
        exit_code: int | None = None,
        stdout: str = "",
        stderr: str = "",
        raw_traceback: str = "",
    ) -> FailureDiagnosisReport:
        category = FailureClassifier.classify(f"{error_text}\n{stderr}\n{stdout}", exit_code=exit_code)
        combined = f"{error_text}\n{stderr[-600:] if stderr else stdout[-600:]}"
        signature = FailureClassifier.normalize_signature(combined, category)

        local_tb_path = ""
        if raw_traceback and self._diagnostic_dir is not None:
            try:
                self._diagnostic_dir.mkdir(parents=True, exist_ok=True)
                tb_file = self._diagnostic_dir / f"diag_{signature}.log"
                tb_file.write_text(
                    f"timestamp={utc_now_iso()}\ncategory={category.value}\ncwd={cwd}\n\n{raw_traceback}\n",
                    encoding="utf-8",
                )
                local_tb_path = str(tb_file)
            except OSError:
                local_tb_path = ""

        cmd_rec = CommandDiagnosticRecord(
            command=[str(c) for c in (command or [])],
            cwd=cwd,
            started_at=started_at or utc_now_iso(),
            ended_at=ended_at or utc_now_iso(),
            duration_seconds=round(duration_seconds, 3),
            exit_code=exit_code,
            stdout=sanitize_diagnostic_text(stdout[-2500:]),
            stderr=sanitize_diagnostic_text(stderr[-2500:]),
            traceback_text=sanitize_diagnostic_text(raw_traceback[-2500:]),
            local_traceback_file=local_tb_path,
        )
        py_ver, plat_name, deps = self.environment_versions()
        return FailureDiagnosisReport(
            category=category,
            signature=signature,
            summary=sanitize_diagnostic_text(error_text[:500]),
            command_record=cmd_rec,
            python_version=py_ver,
            platform_name=plat_name,
            dependency_versions=deps,
        )

    def diagnose_with_ollama(
        self,
        *,
        model: str,
        report: FailureDiagnosisReport,
        source_excerpt: str = "",
        timeout_seconds: float = 35.0,
    ) -> FailureDiagnosisReport:
        """Ask local Ollama for a structured hypothesis using strictly sanitized inputs."""
        if not model:
            report.diagnosis_available = False
            report.diagnosis_error = "No local Ollama model configured/selected for failure diagnosis."
            return report

        cmd_info = report.command_record
        prompt_payload = {
            "category": report.category.value,
            "summary": report.summary,
            "python_version": report.python_version,
            "platform": report.platform_name,
            "dependencies": report.dependency_versions,
            "command": cmd_info.command if cmd_info else [],
            "cwd": cmd_info.cwd if cmd_info else "",
            "exit_code": cmd_info.exit_code if cmd_info else None,
            "stdout": cmd_info.stdout if cmd_info else "",
            "stderr": cmd_info.stderr if cmd_info else "",
            "traceback": cmd_info.traceback_text if cmd_info else "",
            "source_excerpt": sanitize_diagnostic_text(source_excerpt[:2000]),
        }
        prompt = (
            "You are MY CODER's local debugging assistant. Analyze the sanitized failure JSON and reply ONLY as JSON "
            "with keys: root_cause, supporting_evidence, minimal_patch (object with relative path, target, replacement), "
            "regression_test, validation_commands (array of strings).\n\n"
            f"FAILURE_BUNDLE:\n{json.dumps(prompt_payload, ensure_ascii=False)}"
        )
        try:
            raw = strip_think_tags(
                self._client.generate(
                    model=model,
                    prompt=prompt,
                    options={"temperature": 0.0, "num_predict": 450},
                    think=False,
                    timeout=timeout_seconds,
                )
            )
            parsed = self._parse_diagnosis_json(raw)
            if not parsed:
                report.diagnosis_available = False
                report.diagnosis_error = f"Malformed Ollama diagnosis output: {raw[:180]}"
                return report

            report.diagnosis_available = True
            report.root_cause = str(parsed.get("root_cause", ""))[:600]
            report.supporting_evidence = str(parsed.get("supporting_evidence", ""))[:600]
            patch_obj = parsed.get("minimal_patch")
            if isinstance(patch_obj, dict):
                report.minimal_patch = {
                    "path": str(patch_obj.get("path", "")).strip(),
                    "target": str(patch_obj.get("target", "")),
                    "replacement": str(patch_obj.get("replacement", "")),
                }
            report.regression_test = str(parsed.get("regression_test", ""))[:1000]
            val_cmds = parsed.get("validation_commands")
            if isinstance(val_cmds, list):
                report.validation_commands = [str(c) for c in val_cmds[:5]]
            return report
        except OllamaError as exc:
            report.diagnosis_available = False
            report.diagnosis_error = str(exc)
            return report

    def attempt_bounded_workspace_repair(
        self,
        *,
        workspace_path: str,
        model: str,
        initial_error: str,
        max_attempts_per_signature: int = 2,
        on_event: Callable[[str], None] | None = None,
    ) -> BoundedRepairOutcome:
        """Run bounded diagnose -> validated minimal workspace patch -> deterministic re-verify loop."""
        ws_root = Path(workspace_path).resolve(strict=False)
        sig_attempts: dict[str, int] = {}
        total_attempts = 0
        last_diag: FailureDiagnosisReport | None = None
        last_ver: VerificationReport | None = None
        current_err = initial_error

        while True:
            report = self.build_failure_report(error_text=current_err, cwd=str(ws_root))
            sig = report.signature
            sig_attempts[sig] = sig_attempts.get(sig, 0) + 1
            if sig_attempts[sig] > max_attempts_per_signature:
                note = (
                    f"Stopped bounded repair: repeated identical signature {sig} "
                    f"exceeded max {max_attempts_per_signature} attempts."
                )
                if on_event:
                    on_event(note)
                return BoundedRepairOutcome(
                    repaired=False,
                    attempts=total_attempts,
                    last_signature=sig,
                    diagnosis=last_diag or report,
                    verification=last_ver,
                    note=note,
                )

            total_attempts += 1
            source_excerpt = self._read_workspace_excerpt(ws_root)
            diag = self.diagnose_with_ollama(model=model, report=report, source_excerpt=source_excerpt)
            last_diag = diag
            if not diag.diagnosis_available:
                note = f"Local diagnosis unavailable ({diag.diagnosis_error}); stopping cleanly."
                if on_event:
                    on_event(note)
                return BoundedRepairOutcome(
                    repaired=False,
                    attempts=total_attempts,
                    last_signature=sig,
                    diagnosis=diag,
                    verification=last_ver,
                    note=note,
                )

            applied, apply_msg = self._apply_safe_minimal_patch(ws_root, diag.minimal_patch)
            if on_event:
                on_event(f"Bounded repair attempt {total_attempts} ({sig}): {apply_msg}")
            if not applied:
                return BoundedRepairOutcome(
                    repaired=False,
                    attempts=total_attempts,
                    last_signature=sig,
                    diagnosis=diag,
                    verification=last_ver,
                    note=apply_msg,
                )

            ver = WorkspaceVerifier.verify_workspace(ws_root, require_tests=True)
            last_ver = ver
            if ver.passed and ver.status.value == "PASSED":
                return BoundedRepairOutcome(
                    repaired=True,
                    attempts=total_attempts,
                    last_signature=sig,
                    diagnosis=diag,
                    verification=ver,
                    note=ver.summary,
                )
            current_err = ver.summary

    @staticmethod
    def _parse_diagnosis_json(raw: str) -> dict[str, Any] | None:
        txt = (raw or "").strip()
        if not txt:
            return None
        try:
            obj = json.loads(txt)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            pass
        m = re.search(r"\{[\s\S]*\}", txt)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _apply_safe_minimal_patch(ws_root: Path, patch: dict[str, str]) -> tuple[bool, str]:
        rel = (patch.get("path") or "").strip()
        replacement = patch.get("replacement", "")
        target = patch.get("target", "")
        if not rel or Path(rel).name.startswith(".env"):
            return False, "Proposed patch had missing or protected target path."

        valid, errs = WorkspaceVerifier.validate_changed_paths(ws_root, [rel], require_existence=False)
        if errs or not valid:
            return False, f"Rejected out-of-workspace patch path: {'; '.join(errs)}"

        target_file = valid[0]
        SafetyPolicy.assert_not_destructive(replacement, user_approved=False)
        SafetyPolicy.assert_no_credential_extraction(replacement)

        if target and target_file.exists():
            content = target_file.read_text(encoding="utf-8")
            if target not in content:
                return False, f"Patch target snippet not found in '{rel}'."
            updated = content.replace(target, replacement, 1)
            target_file.write_text(updated, encoding="utf-8")
            return True, f"Applied targeted patch to '{rel}'."
        if replacement.strip():
            target_file.parent.mkdir(parents=True, exist_ok=True)
            target_file.write_text(replacement, encoding="utf-8")
            return True, f"Wrote patched '{rel}'."
        return False, "Proposed patch contained no actionable change."

    @staticmethod
    def _read_workspace_excerpt(ws_root: Path) -> str:
        snippets: list[str] = []
        for p in sorted(ws_root.glob("*.py"))[:3]:
            try:
                snippets.append(f"# {p.name}\n{p.read_text(encoding='utf-8')[:700]}")
            except OSError:
                pass
        return "\n\n".join(snippets)
