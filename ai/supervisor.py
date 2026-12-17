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

from ai.ollama_client import OllamaClient, strip_think_tags
from ai.project_protocol import ParsedProjectDirective
from core.exceptions import OllamaError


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
    changed_files: list[str] = field(default_factory=list)
    syntax_errors: list[str] = field(default_factory=list)
    test_evidence_found: bool = False
    unresolved_errors: list[str] = field(default_factory=list)
    summary_note: str = ""


class OllamaSupervisor:
    """Supervises multi-phase project state using local Ollama without rewriting ChatGPT prompts."""

    def __init__(self, client: OllamaClient) -> None:
        self._client = client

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
        """Independently inspect disk changes, Python syntax, and test evidence."""
        ws = Path(workspace_path)
        syntax_errors: list[str] = []
        for rel in changed_files:
            fpath = ws / rel
            if fpath.exists() and fpath.is_file() and fpath.suffix.lower() == ".py":
                try:
                    py_compile.compile(str(fpath), doraise=True)
                except py_compile.PyCompileError as exc:
                    syntax_errors.append(f"{rel}: {exc.msg}")

        lower_resp = (antigravity_response or "").lower()
        test_evidence = bool(
            re.search(r"\b\d+\s+passed\b", lower_resp)
            or "exit code: 0" in lower_resp
            or "exit code 0" in lower_resp
        )
        unresolved: list[str] = []
        for marker in _CRITICAL_FAILURE_PATTERNS:
            if marker in lower_resp:
                unresolved.append(marker)

        passed = len(syntax_errors) == 0 and len(unresolved) == 0 and (
            len(changed_files) > 0 or test_evidence
        )
        notes = (
            f"changed_files={len(changed_files)}, syntax_errors={len(syntax_errors)}, "
            f"test_evidence={test_evidence}, unresolved={unresolved}"
        )
        return PhaseEvidenceReport(
            passed=passed,
            changed_files=list(changed_files),
            syntax_errors=syntax_errors,
            test_evidence_found=test_evidence,
            unresolved_errors=unresolved,
            summary_note=notes,
        )

    def verify_final_project(self, workspace_path: str) -> tuple[bool, str]:
        """Independently verify final project files, Python compilation, and pytest suite."""
        ws = Path(workspace_path)
        if not ws.exists():
            return False, f"Workspace directory does not exist: {workspace_path}"

        ignore = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
        files: list[Path] = []
        for p in ws.rglob("*"):
            if any(part in ignore for part in p.parts):
                continue
            if p.is_file():
                files.append(p)

        if not files:
            return False, "No project files exist in workspace."

        py_files = [p for p in files if p.suffix.lower() == ".py"]
        syntax_errors: list[str] = []
        for py in py_files:
            try:
                py_compile.compile(str(py), doraise=True)
            except py_compile.PyCompileError as exc:
                syntax_errors.append(f"{py.name}: {exc.msg}")
        if syntax_errors:
            return False, f"Python syntax errors: {'; '.join(syntax_errors)}"

        test_files = [
            p for p in py_files
            if p.name.startswith("test_") or p.name.endswith("_test.py")
        ]
        if test_files:
            py_exec = self._find_python_for_workspace(ws)
            if py_exec is not None:
                try:
                    proc = subprocess.run(
                        [py_exec, "-m", "pytest", "-q"],
                        cwd=str(ws),
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if proc.returncode != 0:
                        out = (proc.stdout + "\n" + proc.stderr).strip()[-500:]
                        return False, f"Final pytest verification failed (exit {proc.returncode}): {out}"
                    return True, f"Verified {len(files)} file(s), {len(py_files)} Python module(s), pytest passed: {proc.stdout.strip()}"
                except Exception as exc:
                    return False, f"Final pytest execution error: {exc}"

        return True, f"Verified {len(files)} file(s) and {len(py_files)} compiled Python module(s)."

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
