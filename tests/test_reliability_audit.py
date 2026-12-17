"""Reliability audit tests: deterministic verification, Ollama diagnosis, lifecycle cleanup, and crash recovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ai.diagnostics import (
    FailureCategory,
    FailureClassifier,
    OllamaDiagnosticService,
    sanitize_diagnostic_text,
)
from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from ai.ollama_service import OllamaServiceManager
from ai.supervisor import OllamaSupervisor
from browser.chatgpt_adapter import BrowserSessionInfo, ChatGPTBrowserAdapter, ChatGPTPageState, ChatGPTResponse
from browser.detector import ChromeDetector
from computer.antigravity_adapter import AntigravityAgentResponse, AntigravityDesktopAdapter
from computer.detector import AntigravityDetector
from config.manager import ConfigManager
from core.exceptions import TaskExecutionError
from core.models import TaskStatus
from core.state_machine import TaskStateMachine
from core.task_manager import TaskManager
from core.verifier import VerificationStatus, WorkspaceVerifier
from database.db import DatabaseManager
from database.repositories import TaskLogRepository, TaskRepository
from notifications.service import NotificationService
from orchestrator.workflow import WorkflowOrchestrator


@pytest.mark.unit
def test_workspace_verifier_blocks_zero_tests_no_tests_syntax_errors_and_path_escapes(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()

    # 1. Invalid / escaping changed paths must be rejected cleanly
    for bad in ("../escape.py", r"..\escape.py", r"C:\Windows\system32\bad.py", "\\\\server\\share\\a.py", "missing.py", ""):
        _, errs = WorkspaceVerifier.validate_changed_paths(ws, [bad], require_existence=True)
        assert errs, f"Expected error for path {bad!r}"

    # 2. Code without any test suite must return NOT_VERIFIED (passed=False), never PASSED
    (ws / "app.py").write_text("def hi():\n    return 1\n", encoding="utf-8")
    no_tests = WorkspaceVerifier.verify_workspace(ws, require_tests=True)
    assert no_tests.passed is False
    assert no_tests.status == VerificationStatus.NOT_VERIFIED

    # 3. SyntaxError must return FAILED
    (ws / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    syn = WorkspaceVerifier.verify_workspace(ws, require_tests=True)
    assert syn.passed is False
    assert syn.status == VerificationStatus.FAILED
    assert syn.syntax_errors
    (ws / "bad.py").unlink()

    # 4. Empty test file (0 collected items -> pytest exit code 5) must NEVER be converted to PASSED
    (ws / "test_empty.py").write_text("# no test functions here\n", encoding="utf-8")
    zero_tests = WorkspaceVerifier.verify_workspace(ws, require_tests=True)
    assert zero_tests.passed is False
    assert zero_tests.status == VerificationStatus.NOT_VERIFIED

    # 5. Failing test must return FAILED
    (ws / "test_empty.py").write_text("def test_fail():\n    assert 1 == 2\n", encoding="utf-8")
    fail_rep = WorkspaceVerifier.verify_workspace(ws, require_tests=True)
    assert fail_rep.passed is False
    assert fail_rep.status == VerificationStatus.FAILED

    # 6. Passing test must return PASSED
    (ws / "test_empty.py").write_text("from app import hi\n\ndef test_ok():\n    assert hi() == 1\n", encoding="utf-8")
    ok_rep = WorkspaceVerifier.verify_workspace(ws, require_tests=True)
    assert ok_rep.passed is True
    assert ok_rep.status == VerificationStatus.PASSED

    # 7. JS package.json safe inspection without arbitrary script execution
    js_ws = tmp_path / "js_proj"
    js_ws.mkdir()
    (js_ws / "package.json").write_text(
        json.dumps({"name": "demo", "scripts": {"test": "echo \"Error: no test specified\" && exit 1"}}),
        encoding="utf-8",
    )
    js_rep = WorkspaceVerifier.verify_workspace(js_ws, require_tests=True)
    assert js_rep.passed is False
    assert js_rep.status == VerificationStatus.NOT_VERIFIED


@pytest.mark.unit
def test_supervisor_verify_final_project_never_marks_untested_or_invalid_paths_complete(tmp_path: Path) -> None:
    ws = tmp_path / "sup_ws"
    ws.mkdir()
    (ws / "main.py").write_text("x = 1\n", encoding="utf-8")
    sup = OllamaSupervisor(OllamaClient())

    # No test files -> must fail closed as NOT_VERIFIED
    ok, note = sup.verify_final_project(str(ws))
    assert ok is False
    assert "NOT_VERIFIED" in note

    # Escaping changed_files -> verify_phase_evidence fails closed
    ev = sup.verify_phase_evidence(
        workspace_path=str(ws),
        changed_files=["../outside.py"],
        antigravity_response="All done",
    )
    assert ev.passed is False
    assert ev.status == VerificationStatus.FAILED
    assert ev.invalid_paths


@pytest.mark.simulated
def test_single_task_cannot_complete_on_advisory_status_complete_without_passing_tests(tmp_path: Path) -> None:
    """Prove STATUS: COMPLETE cannot mark task COMPLETED when workspace has failing/missing tests."""
    ws = tmp_path / "ws_gate"
    ws.mkdir()
    cfg_mgr = ConfigManager(config_path=tmp_path / "cfg.json")
    cfg_mgr.update(
        default_workspace=str(ws),
        allowed_workspace_roots=[str(ws)],
        db_path=str(tmp_path / "gate.db"),
        log_dir=str(tmp_path / "logs"),
        auto_start_ollama=False,
        dry_run_mode=False,
        notifications_enabled=False,
        max_autonomous_iterations=1,
    )
    db = DatabaseManager(tmp_path / "gate.db")
    try:
        task_mgr = TaskManager(
            task_repo=TaskRepository(db),
            log_repo=TaskLogRepository(db),
            state_machine=TaskStateMachine(),
            path_validator=cfg_mgr.path_validator,
        )

        def mock_ollama(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": "0.40.21"})
            if request.url.path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen3-vl:4b", "size": 3_000_000_000, "details": {}}]})
            if request.url.path == "/api/chat":
                return httpx.Response(200, content=(json.dumps({"message": {"content": "Plan"}, "done": True}) + "\n").encode("utf-8"))
            if request.url.path == "/api/generate":
                return httpx.Response(200, json={"response": "INVALID_DIAGNOSIS"})
            return httpx.Response(404)

        class _AlwaysCompleteBrowser(ChatGPTBrowserAdapter):
            def __init__(self) -> None:
                super().__init__(ChromeDetector())
                self.close_called = 0

            def start_session(self, **_kwargs) -> BrowserSessionInfo:
                return BrowserSessionInfo(connected=True, mode="sim", page_url="https://chatgpt.com/", page_state=ChatGPTPageState.READY)

            def submit_prompt(self, prompt: str, **_kwargs) -> ChatGPTResponse:
                return ChatGPTResponse(success=True, prompt_sent=prompt, response_text="STATUS: COMPLETE", prompt_submitted=True)

            def close_session(self) -> None:
                self.close_called += 1
                raise RuntimeError("Benign close failure")

        class _FailingTestIDE(AntigravityDesktopAdapter):
            def submit_agent_prompt(self, *, workspace_path: str, prompt: str, **_kwargs) -> AntigravityAgentResponse:
                (Path(workspace_path) / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
                (Path(workspace_path) / "test_mod.py").write_text("from mod import f\n\ndef test_f():\n    assert f() == 999\n", encoding="utf-8")
                return AntigravityAgentResponse(
                    success=True,
                    prompt_sent=prompt,
                    execution_id="exec-gate-1",
                    prompt_submitted=True,
                    completion_detected=True,
                    response_text="Done",
                )

        ollama = OllamaClient(transport=httpx.MockTransport(mock_ollama))
        browser = _AlwaysCompleteBrowser()
        orch = WorkflowOrchestrator(
            config_manager=cfg_mgr,
            task_manager=task_mgr,
            ollama_client=ollama,
            model_discovery=ModelDiscoveryService(ollama),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            browser_adapter=browser,
            ide_adapter=_FailingTestIDE(AntigravityDetector(), cfg_mgr.path_validator),
            notification_service=NotificationService(enabled=False),
        )
        task = task_mgr.create_task(title="Strict Gate", prompt="Build mod.py", workspace_path=str(ws))
        res = orch.execute_task(task)

        # Despite ChatGPT claiming STATUS: COMPLETE, failing pytest must prevent COMPLETED and close_session error must NOT mask failure!
        assert res.status == TaskStatus.FAILED
        assert "deterministic verification" in res.error_message.lower()
        assert browser.close_called == 1
        assert res.metadata["deterministic_verification"]["status"] == "FAILED"
        assert res.metadata["execution_checkpoints"]  # Durable pre/post checkpoints recorded!
    finally:
        db.close()


@pytest.mark.unit
def test_failure_classifier_sanitization_and_bounded_ollama_self_repair(tmp_path: Path) -> None:
    # 1. Secret sanitization before persistence or AI calls
    raw_err = "Bearer sk-live-secret99 OPENAI_API_KEY=abc123 Cookie: session=xyz789"
    cleaned = sanitize_diagnostic_text(raw_err)
    assert "sk-live-secret99" not in cleaned
    assert "abc123" not in cleaned
    assert "xyz789" not in cleaned
    assert "[REDACTED]" in cleaned

    # 2. Failure category coverage
    assert FailureClassifier.classify("SyntaxError: invalid syntax") == FailureCategory.SYNTAX_IMPORT_DEPENDENCY
    assert FailureClassifier.classify("ModuleNotFoundError: No module named 'foo'") == FailureCategory.SYNTAX_IMPORT_DEPENDENCY
    assert FailureClassifier.classify("AssertionError: assert 1 == 2") == FailureCategory.ASSERTION_TEST
    assert FailureClassifier.classify("PyInstaller build failed") == FailureCategory.BUILD
    assert FailureClassifier.classify("Process exited prematurely", exit_code=1) == FailureCategory.PROCESS_EXIT_CRASH
    assert FailureClassifier.classify("Timed out after 90s") == FailureCategory.TIMEOUT

    # 3. Ollama bounded diagnose -> safe minimal patch -> pytest passes!
    ws = tmp_path / "repair_ws"
    ws.mkdir()
    (ws / "buggy.py").write_text("def mul(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (ws / "test_buggy.py").write_text("from buggy import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n", encoding="utf-8")

    diag_calls = [0]

    def mock_repair_ollama(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/generate":
            diag_calls[0] += 1
            patch_resp = {
                "root_cause": "Used + instead of * in mul().",
                "supporting_evidence": "test_mul expected 12, got 7",
                "minimal_patch": {
                    "path": "buggy.py",
                    "target": "return a + b",
                    "replacement": "return a * b",
                },
                "regression_test": "assert mul(3, 4) == 12",
                "validation_commands": ["python -m pytest -q"],
            }
            return httpx.Response(200, json={"response": json.dumps(patch_resp)})
        return httpx.Response(404)

    diag_svc = OllamaDiagnosticService(OllamaClient(transport=httpx.MockTransport(mock_repair_ollama)), diagnostic_dir=tmp_path / "diag")
    outcome = diag_svc.attempt_bounded_workspace_repair(
        workspace_path=str(ws),
        model="qwen3-vl:4b",
        initial_error="AssertionError: assert 7 == 12",
        max_attempts_per_signature=2,
    )
    assert outcome.repaired is True
    assert outcome.attempts == 1
    assert diag_calls[0] == 1
    assert outcome.verification is not None and outcome.verification.passed is True

    # 4. Out-of-workspace / protected .env patch strictly rejected
    bad_patch_ok, bad_msg = diag_svc._apply_safe_minimal_patch(ws, {"path": "../evil.py", "target": "", "replacement": "print(1)"})
    assert bad_patch_ok is False
    assert "escape" in bad_msg.lower() or "traversal" in bad_msg.lower()

    env_patch_ok, _ = diag_svc._apply_safe_minimal_patch(ws, {"path": ".env", "target": "", "replacement": "SECRET=1"})
    assert env_patch_ok is False

    # 5. Ollama unavailable / malformed diagnosis handles gracefully without pretending diagnosis ran
    offline_cli = OllamaClient(transport=httpx.MockTransport(lambda _r: httpx.Response(503)))
    offline_diag = OllamaDiagnosticService(offline_cli)
    rep = offline_diag.build_failure_report(error_text="pytest failed", cwd=str(ws))
    out_rep = offline_diag.diagnose_with_ollama(model="qwen3-vl:4b", report=rep)
    assert out_rep.diagnosis_available is False
    assert out_rep.diagnosis_error

    # 6. Bounded max 2 attempts on repeated identical signature stops cleanly
    noop_cli = OllamaClient(transport=httpx.MockTransport(
        lambda _r: httpx.Response(200, json={"response": json.dumps({"root_cause": "still broken", "minimal_patch": {"path": "buggy.py", "target": "return a * b", "replacement": "return a * b"}})})
    ))
    noop_diag = OllamaDiagnosticService(noop_cli)
    (ws / "test_buggy.py").write_text("def test_always_fails():\n    assert False\n", encoding="utf-8")
    actual_ver = WorkspaceVerifier.verify_workspace(ws, require_tests=True)
    assert actual_ver.passed is False
    bounded = noop_diag.attempt_bounded_workspace_repair(
        workspace_path=str(ws),
        model="qwen3-vl:4b",
        initial_error=actual_ver.summary,
        max_attempts_per_signature=2,
    )
    assert bounded.repaired is False
    assert bounded.attempts == 2


@pytest.mark.unit
def test_ollama_service_lifecycle_ownership_cancellation_timeout_and_early_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked process tests verifying ownership-aware cleanup without touching user's real Ollama."""
    cli = OllamaClient(transport=httpx.MockTransport(lambda _r: httpx.Response(503)))
    disc = ModelDiscoveryService(cli)
    fake_exe = tmp_path / "ollama.exe"
    fake_exe.write_text("", encoding="utf-8")

    # Helper tracking terminate() calls safely via fake psutil.Process
    terminated_pids: list[int] = []

    class _FakePsProcess:
        def __init__(self, pid: int, name: str = "ollama.exe", running: bool = True) -> None:
            self.pid = pid
            self._name = name
            self._running = running

        def is_running(self) -> bool:
            return self._running

        def name(self) -> str:
            return self._name

        def terminate(self) -> None:
            terminated_pids.append(self.pid)
            self._running = False

        def wait(self, timeout: float = 3.0) -> int:
            return 0

        def kill(self) -> None:
            terminated_pids.append(self.pid)

    class _FakePopen:
        def __init__(self, pid: int, exit_after: int | None = None) -> None:
            self.pid = pid
            self.returncode: int | None = None
            self._polls = 0
            self._exit_after = exit_after

        def poll(self) -> int | None:
            self._polls += 1
            if self._exit_after is not None and self._polls >= self._exit_after:
                self.returncode = 2
                return 2
            return None

    fake_proc_map: dict[int, _FakePsProcess] = {}
    monkeypatch.setattr("ai.ollama_service.psutil.Process", lambda pid: fake_proc_map[pid])
    monkeypatch.setattr("ai.ollama_service.time.sleep", lambda _s: None)

    svc = OllamaServiceManager(cli, disc, log_dir=tmp_path / "logs")
    monkeypatch.setattr(svc, "find_ollama_executable", lambda: fake_exe)

    # 1. Pre-existing daemon is NEVER spawned or killed
    ok_cli = OllamaClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"version": "0.40.21"})))
    svc_existing = OllamaServiceManager(ok_cli, ModelDiscoveryService(ok_cli))
    r_exist = svc_existing.ensure_running(startup_timeout_seconds=5.0)
    assert r_exist.is_running is True and r_exist.started_by_mycoder is False
    svc_existing.stop_spawned()
    assert terminated_pids == []

    # 2. Startup cancellation cleans up owned spawned child
    fake_proc_map[10101] = _FakePsProcess(10101, "ollama.exe")
    monkeypatch.setattr("ai.ollama_service.subprocess.Popen", lambda *a, **kw: _FakePopen(10101))
    r_cancel = svc.ensure_running(startup_timeout_seconds=10.0, should_cancel=lambda: True)
    assert r_cancel.is_running is False
    assert r_cancel.started_by_mycoder is False
    assert 10101 in terminated_pids

    # 3. Early child exit before API ready cleans up and reports exit code + log path
    fake_proc_map[20202] = _FakePsProcess(20202, "ollama.exe")
    monkeypatch.setattr("ai.ollama_service.subprocess.Popen", lambda *a, **kw: _FakePopen(20202, exit_after=1))
    r_early = svc.ensure_running(startup_timeout_seconds=10.0)
    assert r_early.is_running is False
    assert "exit code 2" in r_early.error_message.lower()
    assert "ollama_server.log" in r_early.error_message

    # 4. Timeout cleans up owned child
    fake_now = [0.0]
    monkeypatch.setattr("ai.ollama_service.time.monotonic", lambda: fake_now.__setitem__(0, fake_now[0] + 1.5) or fake_now[0])
    fake_proc_map[30303] = _FakePsProcess(30303, "ollama.exe")
    monkeypatch.setattr("ai.ollama_service.subprocess.Popen", lambda *a, **kw: _FakePopen(30303))
    r_to = svc.ensure_running(startup_timeout_seconds=2.0)
    assert r_to.is_running is False
    assert 30303 in terminated_pids

    # 5. Unrelated process name matching PID is NEVER terminated
    terminated_pids.clear()
    fake_proc_map[40404] = _FakePsProcess(40404, "chrome.exe")
    svc._spawned_pid = 40404
    svc._spawned_exe_name = "ollama.exe"
    svc.stop_spawned()
    assert terminated_pids == []
