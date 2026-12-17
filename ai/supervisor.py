"""Local Ollama supervisor for protocol validation, loop protection, and evidence checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys

from ai.diagnostics import OllamaDiagnosticService
from ai.ollama_client import OllamaClient, strip_think_tags
from ai.project_protocol import ParsedProjectDirective
from core.exceptions import OllamaError
from core.verifier import VerificationReport, VerificationStatus, WorkspaceVerifier


_CRITICAL_FAILURE_PATTERNS = (
    "traceback (most recent call last)",
    "syntaxerror:",
    "importerror:",
    "modulenotfounderror:",
    "permissionerror:",
    "0 passed",
)


@dataclass(slots=True)
class PhaseEvidenceReport:
    """Independent local verification evidence collected after Antigravity executes a phase."""

    passed: bool
    status: VerificationStatus = VerificationStatus.NOT_VERIFIED
    changed_files: list[str] = field(default_factory=list)
    invalid_paths: list[str] = field(default_factory=list)
    syntax_errors: list[str] = field(default_factory=list)
    test_evidence_found: bool = False
    unresolved_errors: list[str] = field(default_factory=list)
    verification_report: VerificationReport | None = None
    summary_note: str = ""


class OllamaSupervisor:
    """Supervises multi-phase project state using local Ollama without rewriting ChatGPT prompts."""

    def __init__(self, client: OllamaClient, diagnostic_dir: Path | None = None) -> None:
        self._client = client
        self.diagnostics = OllamaDiagnosticService(client, diagnostic_dir=diagnostic_dir)

    @staticmethod
    def prompt_fingerprint(prompt: str) -> str:
        normalized = re.sub(r"\s+", " ", (prompt or "").strip().lower())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def detect_duplicate_prompt(self, new_prompt: str, seen_fingerprints: set[str]) -> bool:
        """Return True if an identical prompt was already executed in the same phase/loop."""
        if not new_prompt.strip():
            return False
        fp = self.prompt_fingerprint(new_prompt)
        return fp in seen_fingerprints

    @staticmethod
    def update_repeated_failure(
        *,
        error_message: str,
        last_signature: str,
        current_count: int,
        max_repeated: int,
    ) -> tuple[str, int, bool]:
        """Normalize error text and detect repeated identical failures."""
        sig = re.sub(r"\s+", " ", (error_message or "").strip().lower())[:120]
        if not sig:
            return "", 0, False
        if sig == last_signature:
            next_count = current_count + 1
        else:
            next_count = 1
        return sig, next_count, next_count >= max_repeated

    @staticmethod
    def validate_directive(directive: ParsedProjectDirective) -> tuple[bool, str]:
        """Validate that ChatGPT's response obeys the multi-phase protocol."""
        if directive.project_status == "COMPLETE":
            missing = []
            if directive.final_review != "PASSED":
                missing.append("FINAL_REVIEW: PASSED")
            if directive.all_required_phases != "PASSED":
                missing.append("ALL_REQUIRED_PHASES: PASSED")
            if missing:
                return False, f"Incomplete completion declaration; missing {', '.join(missing)}"
            return True, "Valid explicit project completion declaration."

        if directive.next_action == "WAIT_USER_APPROVAL" or directive.project_status == "NEEDS_APPROVAL":
            return True, "Manual approval requested by ChatGPT."

        if not directive.antigravity_prompt.strip():
            return False, "Missing ANTIGRAVITY_PROMPT in ChatGPT response."
        if directive.total_phases <= 0 or directive.current_phase <= 0:
            return False, "Missing valid TOTAL_PHASES or CURRENT_PHASE."
        return True, "Valid phase execution directive."

    def verify_phase_evidence(
        self,
        *,
        workspace_path: str,
        changed_files: list[str],
        antigravity_response: str,
    ) -> PhaseEvidenceReport:
        """Independently inspect path containment, disk changes, compilation, and test evidence."""
        _, invalid_paths = WorkspaceVerifier.validate_changed_paths(
            workspace_path,
            changed_files,
            require_existence=True,
        )
        ver = WorkspaceVerifier.verify_workspace(
            workspace_path,
            changed_files=changed_files if not invalid_paths else None,
            require_tests=False,
            allow_smoke_fallback=True,
            check_changed_existence=True,
        )

        lower_resp = (antigravity_response or "").lower()
        text_test_ok = bool(
            re.search(r"\b[1-9]\d*\s+passed\b", lower_resp)
            or "exit code: 0" in lower_resp
            or "exit code 0" in lower_resp
        )
        pytest_check = next((c for c in ver.checks if c.name == "pytest"), None)
        if pytest_check is not None:
            deterministic_test_ok = pytest_check.status == "PASSED"
        else:
            deterministic_test_ok = False
        test_evidence = deterministic_test_ok or (text_test_ok and len(ver.test_files_found) > 0 and ver.passed)

        unresolved: list[str] = []
        for marker in _CRITICAL_FAILURE_PATTERNS:
            if marker in lower_resp:
                unresolved.append(marker)
        if pytest_check is not None and pytest_check.status != "PASSED":
            unresolved.append(f"pytest:{pytest_check.status}")
        if invalid_paths:
            unresolved.extend(invalid_paths)

        passed = (
            len(invalid_paths) == 0
            and len(ver.syntax_errors) == 0
            and len(unresolved) == 0
            and ver.passed
            and (len(changed_files) > 0 or deterministic_test_ok)
        )
        ver_status = (
            VerificationStatus.PASSED
            if (passed and deterministic_test_ok)
            else (VerificationStatus.FAILED if (invalid_paths or ver.syntax_errors or unresolved or not ver.passed) else VerificationStatus.NOT_VERIFIED)
        )
        notes = (
            f"status={ver_status.value}, changed_files={len(changed_files)}, invalid_paths={len(invalid_paths)}, "
            f"syntax_errors={len(ver.syntax_errors)}, test_evidence={test_evidence}, unresolved={unresolved}"
        )
        return PhaseEvidenceReport(
            passed=passed,
            status=ver_status,
            changed_files=list(changed_files),
            invalid_paths=invalid_paths,
            syntax_errors=list(ver.syntax_errors),
            test_evidence_found=test_evidence,
            unresolved_errors=unresolved,
            verification_report=ver,
            summary_note=notes,
        )

    def verify_final_project(
        self,
        workspace_path: str,
        *,
        require_tests: bool = True,
        allow_smoke_fallback: bool = False,
    ) -> tuple[bool, str]:
        """Independently verify final project files, Python/JS build checks, and executable test suite."""
        report = WorkspaceVerifier.verify_workspace(
            workspace_path,
            require_tests=require_tests,
            allow_smoke_fallback=allow_smoke_fallback,
        )
        return (report.passed and report.status == VerificationStatus.PASSED), report.summary

    def summarize_phase(
        self,
        *,
        model: str,
        phase_number: int,
        phase_title: str,
        changed_files: list[str],
        antigravity_response: str,
        chatgpt_review: str,
    ) -> str:
        """Produce a concise 2-sentence phase summary via local Ollama (safe fallback if unavailable)."""
        if not model:
            return f"Phase {phase_number} ({phase_title}): changed {len(changed_files)} file(s)."
        prompt = (
            f"Summarize Phase {phase_number} ({phase_title}) in 2 concise sentences.\n"
            f"Changed files: {', '.join(changed_files) if changed_files else 'none'}\n"
            f"Antigravity output: {antigravity_response[:800]}\n"
            f"ChatGPT review: {chatgpt_review[:500]}"
        )
        try:
            reply = strip_think_tags(
                self._client.generate(
                    model=model,
                    prompt=prompt,
                    options={"temperature": 0.1, "num_predict": 140},
                    think=False,
                    timeout=20.0,
                )
            )
            if reply:
                return reply
        except OllamaError:
            pass
        return f"Phase {phase_number} ({phase_title}): changed {len(changed_files)} file(s)."

    @staticmethod
    def _find_python_for_workspace(ws: Path) -> str | None:
        venv_py = ws / ".venv" / "Scripts" / "python.exe"
        if venv_py.exists():
            return str(venv_py)
        if not getattr(sys, "frozen", False):
            return sys.executable
        return shutil.which("python") or shutil.which("python.exe")
