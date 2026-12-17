"""Regression tests for Antigravity 20-minute timeout, heartbeat monitoring, and duplicate-submission prevention."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from ai.ollama_service import OllamaServiceManager
from automation.engine import ExecutionController
from browser.chatgpt_adapter import BrowserSessionInfo, ChatGPTBrowserAdapter, ChatGPTPageState, ChatGPTResponse
from browser.detector import ChromeDetector
from computer.antigravity_adapter import (
    AntigravityAgentResponse,
    AntigravityDesktopAdapter,
    IDEWindowInfo,
)
from computer.detector import AntigravityDetector
from config.manager import ConfigManager
from config.settings import (
    ANTIGRAVITY_EXECUTION_TIMEOUT_SECONDS,
    ANTIGRAVITY_MAX_EXECUTION_TIMEOUT_SECONDS,
    ANTIGRAVITY_MIN_EXECUTION_TIMEOUT_SECONDS,
    ANTIGRAVITY_POLL_INTERVAL_SECONDS,
    AppConfig,
)
from core.exceptions import EmergencyStopError
from core.models import PhaseStatus, ProjectRecord, ProjectStatus, TaskStatus
from core.state_machine import TaskStateMachine
from core.task_manager import TaskManager
from database.db import DatabaseManager
from database.repositories import ProjectRepository, TaskLogRepository, TaskRepository
from notifications.service import NotificationService
from orchestrator.project_orchestrator import MultiPhaseProjectOrchestrator
from orchestrator.workflow import WorkflowOrchestrator


def _offline_mock_ollama() -> OllamaClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen3-vl:4b",
                            "size": 3_300_000_000,
                            "details": {"parameter_size": "4B", "quantization_level": "Q4_K_M"},
                        }
                    ]
                },
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"response": "OK"})
        if request.url.path == "/api/chat":
            import json as _json
            body = _json.dumps({"message": {"role": "assistant", "content": "COMPLETE: OK"}, "done": True}) + "\n"
            return httpx.Response(200, content=body.encode("utf-8"))
        return httpx.Response(404)

    return OllamaClient(transport=httpx.MockTransport(handler))


def test_config_antigravity_timeout_defaults_and_bounds() -> None:
    cfg = AppConfig()
    assert ANTIGRAVITY_EXECUTION_TIMEOUT_SECONDS == 1200
    assert ANTIGRAVITY_MIN_EXECUTION_TIMEOUT_SECONDS == 900
    assert ANTIGRAVITY_MAX_EXECUTION_TIMEOUT_SECONDS == 1200
    assert ANTIGRAVITY_POLL_INTERVAL_SECONDS == 5.0
    assert cfg.antigravity_execution_timeout_seconds == 1200
    assert cfg.antigravity_poll_interval_seconds == 5.0

    # Valid range 900..1200
    cfg_15m = AppConfig(antigravity_execution_timeout_seconds=900)
    assert cfg_15m.antigravity_execution_timeout_seconds == 900

    # Values below 900 or above 1200 rejected
    with pytest.raises(ValidationError):
        AppConfig(antigravity_execution_timeout_seconds=150)
    with pytest.raises(ValidationError):
        AppConfig(antigravity_execution_timeout_seconds=1500)


def test_heartbeat_continues_beyond_150s_and_submits_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws_long"
    ws.mkdir()
    adapter = AntigravityDesktopAdapter(AntigravityDetector())

    # Fake monotonic clock that advances 25s on each sleep without actually sleeping!
    fake_now = [1000.0]
    monkeypatch.setattr("computer.antigravity_adapter.time.monotonic", lambda: fake_now[0])
    monkeypatch.setattr("computer.antigravity_adapter.time.sleep", lambda sec: fake_now.__setitem__(0, fake_now[0] + max(sec, 25.0)))

    win = IDEWindowInfo(handle=12345, title="ws_long - Antigravity IDE", class_name="Chrome_WidgetWin_1", pid=99999, matches_workspace=True)
    doc = object()
    msg_inp = object()

    dispatch_calls: list[str] = []
    poll_step = [0]

    monkeypatch.setattr(adapter, "attach_or_launch", lambda *a, **kw: win)
    monkeypatch.setattr(adapter, "focus_window", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "find_agent_document", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "find_message_input", lambda *a, **kw: msg_inp)
    monkeypatch.setattr(adapter, "start_new_conversation", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "_connect_window", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "_search_agent_doc_bfs", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "_is_process_alive", lambda pid: True)
    monkeypatch.setattr(
        adapter,
        "_dispatch_prompt_via_uia",
        lambda w, d, m, p: (dispatch_calls.append(p) or (True, "")),
    )

    # First check before submission: not working. During polls 1..10 (~250s+ > 150s!), still working!
    # Then polls 11..13: finished!
    def fake_is_working(d: Any) -> bool:
        if not dispatch_calls:
            return False
        poll_step[0] += 1
        return poll_step[0] <= 10

    def fake_collect(d: Any, *, prefer_copy_button: bool = False) -> tuple[str, str]:
        if not dispatch_calls:
            return "", ""
        if poll_step[0] <= 5:
            return "Working on module...", ""
        return "Completed module and pytest passed (4/4).", "2 files changed"

    monkeypatch.setattr(adapter, "is_agent_working", fake_is_working)
    monkeypatch.setattr(adapter, "collect_latest_agent_response", fake_collect)

    heartbeats: list[dict[str, Any]] = []
    resp = adapter.submit_agent_prompt(
        workspace_path=str(ws),
        prompt="Build module step by step",
        timeout_seconds=1200.0,
        poll_interval_seconds=5.0,
        extraction_timeout_seconds=5.0,
        on_heartbeat=heartbeats.append,
    )

    assert resp.success is True
    assert resp.completion_detected is True
    assert resp.prompt_submitted is True
    assert len(dispatch_calls) == 1  # Submitted strictly once!
    assert resp.elapsed_seconds > 150.0  # Ran cleanly past old 150s cliff without terminating!
    assert any("Antigravity is working" in str(h.get("status_text")) for h in heartbeats)
    assert "4/4" in resp.response_text


def test_temporary_uia_failure_does_not_resubmit_and_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws_uia_flaky"
    ws.mkdir()
    adapter = AntigravityDesktopAdapter(AntigravityDetector())

    fake_now = [2000.0]
    monkeypatch.setattr("computer.antigravity_adapter.time.monotonic", lambda: fake_now[0])
    monkeypatch.setattr("computer.antigravity_adapter.time.sleep", lambda sec: fake_now.__setitem__(0, fake_now[0] + max(sec, 2.0)))

    win = IDEWindowInfo(handle=222, title="ws_uia_flaky - Antigravity IDE", class_name="Chrome_WidgetWin_1", pid=88888, matches_workspace=True)
    doc = object()
    dispatch_calls: list[str] = []

    monkeypatch.setattr(adapter, "attach_or_launch", lambda *a, **kw: win)
    monkeypatch.setattr(adapter, "focus_window", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "find_agent_document", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "find_message_input", lambda *a, **kw: object())
    monkeypatch.setattr(adapter, "start_new_conversation", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "_is_process_alive", lambda pid: True)
    monkeypatch.setattr(adapter, "_dispatch_prompt_via_uia", lambda w, d, m, p: (dispatch_calls.append(p) or (True, "")))

    uia_calls = [0]

    def flaky_connect(handle: int) -> Any:
        uia_calls[0] += 1
        if 2 <= uia_calls[0] <= 4:
            raise RuntimeError("Transient UIA COM busy error")
        return doc

    monkeypatch.setattr(adapter, "_connect_window", flaky_connect)
    monkeypatch.setattr(adapter, "_search_agent_doc_bfs", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "is_agent_working", lambda d: bool(dispatch_calls) and uia_calls[0] < 6)
    monkeypatch.setattr(adapter, "collect_latest_agent_response", lambda d, **kw: ("Final clean answer", "1 file") if uia_calls[0] >= 5 else ("", ""))

    resp = adapter.submit_agent_prompt(
        workspace_path=str(ws),
        prompt="Create file safely",
        timeout_seconds=900.0,
        poll_interval_seconds=5.0,
    )
    assert resp.success is True
    assert len(dispatch_calls) == 1  # Never re-submitted during UIA errors!
    assert "Final clean answer" in resp.response_text


def test_response_extraction_timeout_does_not_terminate_or_resubmit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws_extract_to"
    ws.mkdir()
    adapter = AntigravityDesktopAdapter(AntigravityDetector())

    fake_now = [3000.0]
    monkeypatch.setattr("computer.antigravity_adapter.time.monotonic", lambda: fake_now[0])
    monkeypatch.setattr("computer.antigravity_adapter.time.sleep", lambda sec: fake_now.__setitem__(0, fake_now[0] + max(sec, 2.0)))

    win = IDEWindowInfo(handle=333, title="ws_extract_to", class_name="Chrome_WidgetWin_1", pid=77777, matches_workspace=True)
    doc = object()
    dispatch_calls: list[str] = []

    monkeypatch.setattr(adapter, "attach_or_launch", lambda *a, **kw: win)
    monkeypatch.setattr(adapter, "focus_window", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "find_agent_document", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "find_message_input", lambda *a, **kw: object())
    monkeypatch.setattr(adapter, "start_new_conversation", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "_connect_window", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "_search_agent_doc_bfs", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "_is_process_alive", lambda pid: True)
    monkeypatch.setattr(adapter, "_dispatch_prompt_via_uia", lambda w, d, m, p: (dispatch_calls.append(p) or (True, "")))

    ticks = [0]

    def is_working(d: Any) -> bool:
        if not dispatch_calls:
            return False
        ticks[0] += 1
        return ticks[0] <= 2

    def collect(d: Any, *, prefer_copy_button: bool = False) -> tuple[str, str]:
        if prefer_copy_button:
            raise TimeoutError("Copy button UIA extraction timed out")
        if ticks[0] >= 2:
            return "Partial streamed response captured before copy timeout", ""
        return "", ""

    monkeypatch.setattr(adapter, "is_agent_working", is_working)
    monkeypatch.setattr(adapter, "collect_latest_agent_response", collect)

    resp = adapter.submit_agent_prompt(
        workspace_path=str(ws),
        prompt="Generate report",
        timeout_seconds=1200.0,
        poll_interval_seconds=5.0,
        extraction_timeout_seconds=3.0,
    )
    assert len(dispatch_calls) == 1
    assert resp.prompt_submitted is True
    assert resp.response_extraction_timed_out is True
    assert resp.success is True  # Fallback text preserved instead of throwing away work!
    assert "Partial streamed response" in resp.response_text


def test_duplicate_execution_blocked_while_active_in_adapter_and_orchestrator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws_dup"
    ws.mkdir()
    adapter = AntigravityDesktopAdapter(AntigravityDetector())

    # 1. Active execution lock inside adapter blocks second submit_agent_prompt
    ws_key = adapter._ws_key(str(ws))
    adapter._active_executions[ws_key] = {"execution_id": "exec-running-1", "active": True, "started_at": "2026-12-15T18:00:00+00:00"}
    dup_resp = adapter.submit_agent_prompt(workspace_path=str(ws), prompt="Duplicate prompt")
    assert dup_resp.success is False
    assert dup_resp.still_working is True
    assert dup_resp.prompt_submitted is False
    assert "duplicate" in dup_resp.error_message.lower()
    adapter._active_executions.clear()

    # 2. Orchestrator never re-submits prompt when prompt_submitted=True failure occurs!
    cfg_mgr = ConfigManager(config_path=tmp_path / "cfg.json")
    cfg_mgr.update(
        default_workspace=str(ws),
        allowed_workspace_roots=[str(ws)],
        db_path=str(tmp_path / "proj.db"),
        log_dir=str(tmp_path / "logs"),
        auto_start_ollama=False,
        antigravity_execution_timeout_seconds=1050,
        antigravity_poll_interval_seconds=4.0,
    )
    db = DatabaseManager(tmp_path / "proj.db")
    try:
        ollama = _offline_mock_ollama()
        disc = ModelDiscoveryService(ollama)

        class _PlanBrowser(ChatGPTBrowserAdapter):
            def __init__(self) -> None:
                super().__init__(ChromeDetector())
                self.turns = 0

            def start_session(self, **_kwargs) -> BrowserSessionInfo:
                return BrowserSessionInfo(connected=True, mode="sim", page_url="https://chatgpt.com/c/1", page_state=ChatGPTPageState.READY)

            def submit_prompt(self, prompt: str, **_kwargs) -> ChatGPTResponse:
                self.turns += 1
                txt = (
                    "PROJECT_STATUS: IN_PROGRESS\nTOTAL_PHASES: 1\nCURRENT_PHASE: 1\n"
                    "PHASE_STATUS: READY\nPHASE_TITLE: Work\nPHASE_OBJECTIVE: Build\n"
                    "ACCEPTANCE_CRITERIA: Build ok\nNEXT_ACTION: EXECUTE_PHASE\n"
                    "ANTIGRAVITY_PROMPT:\n```markdown\nCreate module\n```"
                )
                return ChatGPTResponse(success=True, prompt_sent=prompt, response_text=txt, prompt_submitted=True)

            def close_session(self) -> None:
                return None

        timeouts_seen: list[float] = []
        polls_seen: list[float] = []
        submits_seen: list[str] = []

        class _SubmittedFailIDE(AntigravityDesktopAdapter):
            def submit_agent_prompt(self, *, workspace_path: str, prompt: str, timeout_seconds: float = 1200.0, poll_interval_seconds: float = 5.0, **_kwargs) -> AntigravityAgentResponse:
                timeouts_seen.append(timeout_seconds)
                polls_seen.append(poll_interval_seconds)
                submits_seen.append(prompt)
                return AntigravityAgentResponse(
                    success=False,
                    prompt_sent=prompt,
                    execution_id="exec-submitted-once",
                    prompt_submitted=True,
                    still_working=False,
                    needs_user_action=False,
                    error_message="Antigravity process exited mid-phase.",
                )

        orch = MultiPhaseProjectOrchestrator(
            config_manager=cfg_mgr,
            project_repo=ProjectRepository(db),
            ollama_client=ollama,
            model_discovery=disc,
            ollama_service=OllamaServiceManager(ollama, disc),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            browser_adapter=_PlanBrowser(),
            ide_adapter=_SubmittedFailIDE(AntigravityDetector(), cfg_mgr.path_validator),
            notification_service=NotificationService(enabled=False),
        )
        proj = orch.create_project(name="NoDupTest", prompt="Build module", workspace_path=str(ws))
        res = orch.execute_project(proj)

        assert res.status == ProjectStatus.FAILED  # Entered safe failure recovery
        assert len(submits_seen) == 1  # CRITICAL: NEVER re-submitted after prompt_submitted=True!
        assert timeouts_seen == [1050.0]  # Used configured timeout instead of 150s!
        assert polls_seen == [4.0]
    finally:
        db.close()


def test_workflow_orchestrator_uses_configured_20m_timeout(tmp_path: Path) -> None:
    ws = tmp_path / "ws_single"
    ws.mkdir()
    cfg_mgr = ConfigManager(config_path=tmp_path / "cfg.json")
    cfg_mgr.update(
        default_workspace=str(ws),
        allowed_workspace_roots=[str(ws)],
        db_path=str(tmp_path / "single.db"),
        log_dir=str(tmp_path / "logs"),
        auto_start_ollama=False,
        dry_run_mode=False,
        notifications_enabled=False,
        antigravity_execution_timeout_seconds=1200,
        antigravity_poll_interval_seconds=5.0,
    )
    db = DatabaseManager(tmp_path / "single.db")
    try:
        task_mgr = TaskManager(
            task_repo=TaskRepository(db),
            log_repo=TaskLogRepository(db),
            state_machine=TaskStateMachine(),
            path_validator=cfg_mgr.path_validator,
        )
        ollama = _offline_mock_ollama()
        disc = ModelDiscoveryService(ollama)

        class _SingleBrowser(ChatGPTBrowserAdapter):
            def __init__(self) -> None:
                super().__init__(ChromeDetector())
                self.n = 0

            def start_session(self, **_kwargs) -> BrowserSessionInfo:
                return BrowserSessionInfo(connected=True, mode="sim", page_url="https://chatgpt.com/", page_state=ChatGPTPageState.READY)

            def submit_prompt(self, prompt: str, **_kwargs) -> ChatGPTResponse:
                self.n += 1
                txt = "Implement x.py" if self.n == 1 else "STATUS: COMPLETE"
                return ChatGPTResponse(success=True, prompt_sent=prompt, response_text=txt, prompt_submitted=True)

            def close_session(self) -> None:
                return None

        seen_timeouts: list[float] = []

        class _SingleIDE(AntigravityDesktopAdapter):
            def submit_agent_prompt(self, *, workspace_path: str, prompt: str, timeout_seconds: float = 1200.0, **_kwargs) -> AntigravityAgentResponse:
                seen_timeouts.append(timeout_seconds)
                (Path(workspace_path) / "x.py").write_text("def x() -> int:\n    return 1\n", encoding="utf-8")
                (Path(workspace_path) / "test_x.py").write_text("from x import x\n\ndef test_x():\n    assert x() == 1\n", encoding="utf-8")
                return AntigravityAgentResponse(
                    success=True,
                    prompt_sent=prompt,
                    prompt_submitted=True,
                    completion_detected=True,
                    response_text="Created x.py",
                )

        orch = WorkflowOrchestrator(
            config_manager=cfg_mgr,
            task_manager=task_mgr,
            ollama_client=ollama,
            model_discovery=disc,
            ollama_service=OllamaServiceManager(ollama, disc),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            browser_adapter=_SingleBrowser(),
            ide_adapter=_SingleIDE(AntigravityDetector(), cfg_mgr.path_validator),
            notification_service=NotificationService(enabled=False),
        )
        task = task_mgr.create_task(title="T", prompt="Build x", workspace_path=str(ws))
        done = orch.execute_task(task)
        assert done.status == TaskStatus.COMPLETED
        assert seen_timeouts == [1200.0]  # Not 120s!
    finally:
        db.close()


def test_genuinely_unresponsive_or_dead_ide_triggers_safe_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws_dead"
    ws.mkdir()
    adapter = AntigravityDesktopAdapter(AntigravityDetector())

    fake_now = [4000.0]
    monkeypatch.setattr("computer.antigravity_adapter.time.monotonic", lambda: fake_now[0])
    monkeypatch.setattr("computer.antigravity_adapter.time.sleep", lambda sec: fake_now.__setitem__(0, fake_now[0] + max(sec, 2.0)))

    win = IDEWindowInfo(handle=444, title="ws_dead", class_name="Chrome_WidgetWin_1", pid=66666, matches_workspace=True)
    doc = object()
    monkeypatch.setattr(adapter, "attach_or_launch", lambda *a, **kw: win)
    monkeypatch.setattr(adapter, "focus_window", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "find_agent_document", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "find_message_input", lambda *a, **kw: object())
    monkeypatch.setattr(adapter, "start_new_conversation", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "is_agent_working", lambda *a, **kw: False)
    monkeypatch.setattr(adapter, "collect_latest_agent_response", lambda *a, **kw: ("", ""))
    monkeypatch.setattr(adapter, "_dispatch_prompt_via_uia", lambda w, d, m, p: (True, ""))
    monkeypatch.setattr(adapter, "_connect_window", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Window gone")))
    monkeypatch.setattr(adapter, "_is_process_alive", lambda pid: False)

    resp = adapter.submit_agent_prompt(workspace_path=str(ws), prompt="Do work", timeout_seconds=900.0, poll_interval_seconds=5.0)
    assert resp.success is False
    assert resp.prompt_submitted is True
    assert resp.needs_user_action is True
    assert "exited or closed" in resp.error_message.lower()


@pytest.mark.gui
def test_project_dashboard_displays_antigravity_heartbeat_telemetry(tmp_path: Path) -> None:
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from interface.views.project_dashboard import ProjectExecutionView
    from security.guardrails import PathValidator

    app = QApplication.instance() or QApplication([])
    view = ProjectExecutionView(PathValidator([tmp_path]), str(tmp_path))
    proj = ProjectRecord(
        name="Telemetry Demo",
        original_prompt="Build API",
        workspace_path=str(tmp_path),
        status=ProjectStatus.RUNNING,
        total_phases=3,
        current_phase=2,
        antigravity_execution_id="exec-abc",
        antigravity_started_at="2026-12-15T18:00:00+00:00",
        antigravity_elapsed_seconds=185.0,
        antigravity_is_working=True,
        antigravity_timeout_seconds=1200,
        antigravity_status_text="Antigravity is working — waiting for completion.",
    )
    view.update_project_state(proj, [], is_running=True, is_paused=False)

    assert view.val_ag_start.text() == "2026-12-15T18:00:00+00:00"
    assert "185s" in view.val_ag_elapsed.text()
    assert view.val_ag_working.text() == "Yes"
    assert "1200s" in view.val_ag_timeout.text()
    assert view.val_ag_status.text() == "Antigravity is working — waiting for completion."
    assert view.stop_btn.isEnabled() is True
    view.close()
    app.processEvents()


def test_emergency_stop_interrupts_wait_for_agent_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws_estop"
    ws.mkdir()
    adapter = AntigravityDesktopAdapter(AntigravityDetector())
    win = IDEWindowInfo(handle=555, title="ws_estop", class_name="Chrome_WidgetWin_1", pid=55555, matches_workspace=True)
    doc = object()
    monkeypatch.setattr(adapter, "_connect_window", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "_search_agent_doc_bfs", lambda *a, **kw: doc)
    monkeypatch.setattr(adapter, "is_agent_working", lambda *a, **kw: True)
    monkeypatch.setattr(adapter, "collect_latest_agent_response", lambda *a, **kw: ("Working...", ""))

    ctrl = ExecutionController(timeout_seconds=1800)
    ctrl.reset()

    def trigger_stop() -> None:
        time.sleep(0.12)
        ctrl.emergency_stop()

    threading.Thread(target=trigger_stop, daemon=True).start()
    with pytest.raises(EmergencyStopError):
        adapter.wait_for_agent_completion(
            win_info=win,
            workspace_path=str(ws),
            prompt="Run long task",
            execution_id="exec-stop",
            started_at="2026-12-15T18:00:00+00:00",
            started_monotonic=time.monotonic(),
            before_resp_text="",
            before_ws_snap={},
            timeout_seconds=5.0,
            poll_interval_seconds=0.05,
            controller=ctrl,
        )


def test_is_agent_working_detects_background_tasks_running_indicator() -> None:
    class _Node:
        def __init__(self, ct: str, text: str, ch=None) -> None:
            self._ct = ct
            self._text = text
            self._ch = ch or []

        def friendly_class_name(self) -> str:
            return self._ct

        def window_text(self) -> str:
            return self._text

        def is_visible(self) -> bool:
            return True

        def children(self):
            return self._ch

    adapter = AntigravityDesktopAdapter(AntigravityDetector())
    busy_doc = _Node("Document", "Agent", [_Node("Button", "1 task running")])
    busy_two = _Node("Document", "Agent", [_Node("Static", "2 tasks running")])
    idle_doc = _Node("Document", "Agent", [_Node("Button", "Send message")])

    assert adapter.is_agent_working(busy_doc) is True
    assert adapter.is_agent_working(busy_two) is True
    assert adapter.is_agent_working(idle_doc) is False
