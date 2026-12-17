"""Unit and simulated tests for the PROMPT 4 multi-phase autonomous project engine."""

from __future__ import annotations

from pathlib import Path
import threading
import time
import httpx

from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from ai.ollama_service import OllamaServiceManager
from ai.project_protocol import parse_chatgpt_directive
from ai.supervisor import OllamaSupervisor
from browser.chatgpt_adapter import BrowserSessionInfo, ChatGPTBrowserAdapter, ChatGPTPageState, ChatGPTResponse
from browser.detector import ChromeDetector
from computer.antigravity_adapter import AntigravityAgentResponse, AntigravityDesktopAdapter
from computer.detector import AntigravityDetector
from config.manager import ConfigManager
from core.models import PhaseStatus, ProjectStatus
from database.db import DatabaseManager
from database.repositories import ProjectRepository
from notifications.service import NotificationService
from orchestrator.project_orchestrator import MultiPhaseProjectOrchestrator
from security.guardrails import PathValidator


def test_simulated_project_protocol_parsing_and_strict_completion() -> None:
    raw_plan = """
PROJECT_ID: proj-1
PROJECT_NAME: Demo App
PROJECT_STATUS: IN_PROGRESS
TOTAL_PHASES: 3
PHASE_LIST:
- PHASE_1: Foundation | app.py exists
- PHASE_2: Features & Tests | pytest passes
- PHASE_3: Docs & Final | README updated
CURRENT_PHASE: 1
PHASE_STATUS: READY
PHASE_TITLE: Foundation
PHASE_OBJECTIVE: Create base module
ACCEPTANCE_CRITERIA: app.py created and runs
NEXT_ACTION: EXECUTE_PHASE
ANTIGRAVITY_PROMPT:
```markdown
Create app.py with:
```python
def run():
    return "ok"
```
```
"""
    d = parse_chatgpt_directive(raw_plan)
    assert d.is_structured_valid is True
    assert d.total_phases == 3
    assert d.current_phase == 1
    assert len(d.planned_phases) == 3
    assert "def run()" in d.antigravity_prompt
    assert d.is_explicit_project_complete is False

    # Incomplete final declaration must NOT satisfy is_explicit_project_complete
    weak_done = parse_chatgpt_directive("PROJECT_STATUS: COMPLETE\nFINAL_SUMMARY: looks good")
    assert weak_done.is_explicit_project_complete is False

    strict_done = parse_chatgpt_directive(
        "PROJECT_STATUS: COMPLETE\nFINAL_REVIEW: PASSED\nALL_REQUIRED_PHASES: PASSED\nNEXT_ACTION: COMPLETE_PROJECT\nFINAL_SUMMARY: Done!"
    )
    assert strict_done.is_explicit_project_complete is True


def test_simulated_ollama_supervisor_checks(tmp_path: Path) -> None:
    sup = OllamaSupervisor(OllamaClient())
    seen = {sup.prompt_fingerprint("Create   hello.py  now")}
    assert sup.detect_duplicate_prompt("create hello.py now", seen) is True
    assert sup.detect_duplicate_prompt("create goodbye.py", seen) is False

    sig, cnt, exc = sup.update_repeated_failure(
        error_message="Timeout error", last_signature="", current_count=0, max_repeated=2
    )
    assert (cnt, exc) == (1, False)
    sig2, cnt2, exc2 = sup.update_repeated_failure(
        error_message="timeout   error", last_signature=sig, current_count=cnt, max_repeated=2
    )
    assert (cnt2, exc2) == (2, True)

    good_py = tmp_path / "calc.py"
    good_py.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    test_py = tmp_path / "test_calc.py"
    test_py.write_text("from calc import add\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")

    ev = sup.verify_phase_evidence(
        workspace_path=str(tmp_path),
        changed_files=["calc.py", "test_calc.py"],
        antigravity_response="Created files and pytest reported 1 passed (exit code: 0).",
    )
    assert ev.passed is True
    assert ev.test_evidence_found is True

    final_ok, final_note = sup.verify_final_project(str(tmp_path))
    assert final_ok is True
    assert "passed" in final_note.lower()


class _RecordingNotifier(NotificationService):
    def __init__(self) -> None:
        super().__init__(enabled=True)
        self.sent: list[tuple[str, str]] = []

    def notify(self, title: str, message: str) -> bool:
        self.sent.append((title, message))
        return True


class _SimulatedProjectBrowser(ChatGPTBrowserAdapter):
    def __init__(self) -> None:
        super().__init__(ChromeDetector())
        self.turn = 0
        self.prompts: list[str] = []
        self._page = type("FakePage", (), {"url": "https://chatgpt.com/c/sim-proj-1", "goto": lambda *a, **k: None, "wait_for_timeout": lambda *a, **k: None})()

    def start_session(self, **_kwargs) -> BrowserSessionInfo:
        return BrowserSessionInfo(
            connected=True,
            mode="simulated",
            page_url=self._page.url,
            page_state=ChatGPTPageState.READY,
        )

    def submit_prompt(self, prompt: str, **_kwargs) -> ChatGPTResponse:
        self.prompts.append(prompt)
        self.turn += 1
        if self.turn == 1:
            txt = (
                "PROJECT_STATUS: IN_PROGRESS\nTOTAL_PHASES: 3\n"
                "PHASE_LIST:\n- PHASE_1: Foundation | core.py\n- PHASE_2: Tests | pytest\n- PHASE_3: Docs | README.md\n"
                "CURRENT_PHASE: 1\nPHASE_STATUS: READY\nPHASE_TITLE: Foundation\n"
                "PHASE_OBJECTIVE: Build core.py\nACCEPTANCE_CRITERIA: core.py exists\nNEXT_ACTION: EXECUTE_PHASE\n"
                "ANTIGRAVITY_PROMPT:\n```markdown\nCreate core.py in workspace\n```"
            )
        elif self.turn == 2:
            txt = (
                "PROJECT_STATUS: IN_PROGRESS\nTOTAL_PHASES: 3\nCURRENT_PHASE: 2\n"
                "PHASE_STATUS: READY\nPHASE_TITLE: Features & Tests\n"
                "PHASE_OBJECTIVE: Create tests\nACCEPTANCE_CRITERIA: pytest passes\nNEXT_ACTION: EXECUTE_PHASE\n"
                "ANTIGRAVITY_PROMPT:\n```markdown\nCreate test_core.py and run pytest\n```"
            )
        elif self.turn == 3:
            # Simulated failure on Phase 2 -> ChatGPT triggers corrective retry!
            txt = (
                "PROJECT_STATUS: IN_PROGRESS\nTOTAL_PHASES: 3\nCURRENT_PHASE: 2\n"
                "PHASE_STATUS: NEEDS_WORK\nPHASE_TITLE: Features & Tests\n"
                "PHASE_OBJECTIVE: Fix failing assertion\nACCEPTANCE_CRITERIA: pytest passes\nNEXT_ACTION: RETRY_PHASE\n"
                "ANTIGRAVITY_PROMPT:\n```markdown\nFix test_core.py assertion and rerun pytest\n```"
            )
        elif self.turn == 4:
            txt = (
                "PROJECT_STATUS: IN_PROGRESS\nTOTAL_PHASES: 3\nCURRENT_PHASE: 3\n"
                "PHASE_STATUS: READY\nPHASE_TITLE: Docs & Final\n"
                "PHASE_OBJECTIVE: Create README.md\nACCEPTANCE_CRITERIA: README.md exists\nNEXT_ACTION: EXECUTE_PHASE\n"
                "ANTIGRAVITY_PROMPT:\n```markdown\nCreate README.md and run final verification\n```"
            )
        else:
            txt = (
                "PROJECT_STATUS: COMPLETE\nTOTAL_PHASES: 3\nCURRENT_PHASE: 3\n"
                "PHASE_STATUS: COMPLETE\nFINAL_REVIEW: PASSED\nALL_REQUIRED_PHASES: PASSED\n"
                "NEXT_ACTION: COMPLETE_PROJECT\nFINAL_SUMMARY: Built core.py, test_core.py, and README.md."
            )
        return ChatGPTResponse(success=True, prompt_sent=prompt, response_text=txt, prompt_submitted=True)

    def close_session(self) -> None:
        return None


class _SimulatedProjectIDE(AntigravityDesktopAdapter):
    def __init__(self, ws: Path, validator: PathValidator) -> None:
        super().__init__(AntigravityDetector(), path_validator=validator)
        self._ws = ws
        self.calls: list[str] = []

    def submit_agent_prompt(self, *, workspace_path: str, prompt: str, **_kwargs) -> AntigravityAgentResponse:
        self.calls.append(prompt)
        n = len(self.calls)
        if n == 1:
            (self._ws / "core.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
            return AntigravityAgentResponse(
                success=True, prompt_sent=prompt, window_title="SimIDE", response_text="Created core.py", changed_summary="1 file changed", completion_detected=True
            )
        if n == 2:
            # First Phase 2 attempt: intentionally write a failing test!
            (self._ws / "test_core.py").write_text("from core import greet\n\ndef test_greet():\n    assert greet() == 'wrong'\n", encoding="utf-8")
            return AntigravityAgentResponse(
                success=True, prompt_sent=prompt, window_title="SimIDE", response_text="0 passed, 1 failed", changed_summary="1 file changed", completion_detected=True
            )
        if n == 3:
            # Corrective retry: fix test!
            (self._ws / "test_core.py").write_text("from core import greet\n\ndef test_greet():\n    assert greet() == 'hi'\n", encoding="utf-8")
            return AntigravityAgentResponse(
                success=True, prompt_sent=prompt, window_title="SimIDE", response_text="1 passed (exit code: 0)", changed_summary="1 file changed", completion_detected=True
            )
        (self._ws / "README.md").write_text("# Demo\n", encoding="utf-8")
        return AntigravityAgentResponse(
            success=True, prompt_sent=prompt, window_title="SimIDE", response_text="Updated README.md, 1 passed", changed_summary="1 file changed", completion_detected=True
        )


def _offline_mock_ollama() -> OllamaClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3-vl:4b", "size": 3_300_000_000, "details": {"parameter_size": "4B", "quantization_level": "Q4_K_M"}}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"response": "Phase summary OK."})
        return httpx.Response(404)

    return OllamaClient(transport=httpx.MockTransport(handler))


def test_simulated_multiphase_3_phases_plus_retry_and_notifications(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg_mgr = ConfigManager(config_path=tmp_path / "cfg.json")
    cfg_mgr.update(
        default_workspace=str(ws),
        allowed_workspace_roots=[str(ws)],
        db_path=str(tmp_path / "proj.db"),
        log_dir=str(tmp_path / "logs"),
        auto_start_ollama=False,
    )
    db = DatabaseManager(tmp_path / "proj.db")
    try:
        ollama = _offline_mock_ollama()
        disc = ModelDiscoveryService(ollama)
        notifier = _RecordingNotifier()
        browser = _SimulatedProjectBrowser()
        ide = _SimulatedProjectIDE(ws, cfg_mgr.path_validator)
        orch = MultiPhaseProjectOrchestrator(
            config_manager=cfg_mgr,
            project_repo=ProjectRepository(db),
            ollama_client=ollama,
            model_discovery=disc,
            ollama_service=OllamaServiceManager(ollama, disc),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            browser_adapter=browser,
            ide_adapter=ide,
            notification_service=notifier,
        )

        project = orch.create_project(name="Demo Multi-Phase", prompt="Build demo app", workspace_path=str(ws))
        res = orch.execute_project(project)

        assert res.status == ProjectStatus.COMPLETED, res.error_message
        assert res.total_phases == 3
        assert len(ide.calls) == 4  # Phase 1 + Phase 2 fail + Phase 2 retry + Phase 3
        phases = orch.get_phases(project.id)
        assert [p.status for p in phases] == [PhaseStatus.COMPLETED, PhaseStatus.COMPLETED, PhaseStatus.COMPLETED]
        assert phases[1].retry_count == 1
        assert any("PROJECT COMPLETED SUCCESSFULLY!" in msg and "3/3" in msg and "Verification: PASSED" in msg for _, msg in notifier.sent)
    finally:
        db.close()


def test_simulated_project_restart_and_resume_recovery(tmp_path: Path) -> None:
    ws = tmp_path / "ws_resume"
    ws.mkdir()
    (ws / "core.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    cfg_mgr = ConfigManager(config_path=tmp_path / "cfg.json")
    cfg_mgr.update(
        default_workspace=str(ws),
        allowed_workspace_roots=[str(ws)],
        db_path=str(tmp_path / "resume.db"),
        log_dir=str(tmp_path / "logs"),
        auto_start_ollama=False,
    )
    db = DatabaseManager(tmp_path / "resume.db")
    try:
        repo = ProjectRepository(db)
        ollama = _offline_mock_ollama()
        disc = ModelDiscoveryService(ollama)
        notifier = _RecordingNotifier()

        # Persist an interrupted project where Phase 1 is COMPLETED and Phase 2 is PENDING
        from core.models import ProjectPhaseRecord, ProjectRecord
        proj = ProjectRecord(
            name="Resume Test",
            original_prompt="Build app",
            workspace_path=str(ws),
            status=ProjectStatus.PAUSED,
            total_phases=2,
            current_phase=2,
            chatgpt_conversation_url="https://chatgpt.com/c/sim-proj-1",
        )
        repo.create_project(proj)
        repo.upsert_phase(ProjectPhaseRecord(project_id=proj.id, phase_number=1, title="Phase 1", status=PhaseStatus.COMPLETED))
        repo.upsert_phase(ProjectPhaseRecord(project_id=proj.id, phase_number=2, title="Phase 2", antigravity_prompt="Create test_core.py", status=PhaseStatus.PENDING))

        class _ResumeBrowser(_SimulatedProjectBrowser):
            def submit_prompt(self, prompt: str, **_kwargs) -> ChatGPTResponse:
                self.prompts.append(prompt)
                txt = (
                    "PROJECT_STATUS: COMPLETE\nTOTAL_PHASES: 2\nCURRENT_PHASE: 2\n"
                    "PHASE_STATUS: COMPLETE\nFINAL_REVIEW: PASSED\nALL_REQUIRED_PHASES: PASSED\n"
                    "NEXT_ACTION: COMPLETE_PROJECT\nFINAL_SUMMARY: Resumed and finished Phase 2."
                )
                return ChatGPTResponse(success=True, prompt_sent=prompt, response_text=txt, prompt_submitted=True)

        class _ResumeIDE(AntigravityDesktopAdapter):
            def __init__(self):
                super().__init__(AntigravityDetector(), path_validator=cfg_mgr.path_validator)
                self.executed: list[str] = []

            def submit_agent_prompt(self, *, workspace_path: str, prompt: str, **_kwargs) -> AntigravityAgentResponse:
                self.executed.append(prompt)
                (ws / "test_core.py").write_text("from core import greet\n\ndef test_g():\n    assert greet() == 'hi'\n", encoding="utf-8")
                return AntigravityAgentResponse(success=True, prompt_sent=prompt, response_text="1 passed", completion_detected=True)

        ide = _ResumeIDE()
        orch = MultiPhaseProjectOrchestrator(
            config_manager=cfg_mgr,
            project_repo=repo,
            ollama_client=ollama,
            model_discovery=disc,
            ollama_service=OllamaServiceManager(ollama, disc),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            browser_adapter=_ResumeBrowser(),
            ide_adapter=ide,
            notification_service=notifier,
        )

        loaded = orch.get_project(proj.id)
        assert loaded is not None
        res = orch.execute_project(loaded)
        assert res.status == ProjectStatus.COMPLETED
        assert len(ide.executed) == 1  # Only Phase 2 ran; Phase 1 was preserved!
    finally:
        db.close()


def test_simulated_project_emergency_stop_and_duplicate_loop_guard(tmp_path: Path) -> None:
    ws = tmp_path / "ws_stop"
    ws.mkdir()
    cfg_mgr = ConfigManager(config_path=tmp_path / "cfg.json")
    cfg_mgr.update(
        default_workspace=str(ws),
        allowed_workspace_roots=[str(ws)],
        db_path=str(tmp_path / "stop.db"),
        log_dir=str(tmp_path / "logs"),
        auto_start_ollama=False,
        max_repeated_identical_failures=2,
    )
    db = DatabaseManager(tmp_path / "stop.db")
    try:
        ollama = _offline_mock_ollama()
        disc = ModelDiscoveryService(ollama)
        notifier = _RecordingNotifier()

        class _DupBrowser(_SimulatedProjectBrowser):
            def submit_prompt(self, prompt: str, **_kwargs) -> ChatGPTResponse:
                # Always emits the exact same retry prompt to trigger duplicate-loop stop!
                txt = (
                    "PROJECT_STATUS: IN_PROGRESS\nTOTAL_PHASES: 2\nCURRENT_PHASE: 1\n"
                    "PHASE_STATUS: NEEDS_WORK\nPHASE_TITLE: Loop\nNEXT_ACTION: RETRY_PHASE\n"
                    "ANTIGRAVITY_PROMPT:\n```markdown\nRun the exact same failing prompt forever\n```"
                )
                return ChatGPTResponse(success=True, prompt_sent=prompt, response_text=txt, prompt_submitted=True)

        class _SlowIDE(AntigravityDesktopAdapter):
            def submit_agent_prompt(self, *, workspace_path: str, prompt: str, controller=None, **_kwargs) -> AntigravityAgentResponse:
                time.sleep(0.2)
                if controller:
                    controller.checkpoint()
                return AntigravityAgentResponse(success=False, prompt_sent=prompt, error_message="fail")

        orch = MultiPhaseProjectOrchestrator(
            config_manager=cfg_mgr,
            project_repo=ProjectRepository(db),
            ollama_client=ollama,
            model_discovery=disc,
            ollama_service=OllamaServiceManager(ollama, disc),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            browser_adapter=_DupBrowser(),
            ide_adapter=_SlowIDE(AntigravityDetector(), path_validator=cfg_mgr.path_validator),
            notification_service=notifier,
        )

        proj = orch.create_project(name="Stop Test", prompt="Build X", workspace_path=str(ws))

        def stop_soon() -> None:
            time.sleep(0.1)
            orch.controller.emergency_stop()

        threading.Thread(target=stop_soon, daemon=True).start()
        res = orch.execute_project(proj)
        assert res.status == ProjectStatus.STOPPED
        assert not any("PROJECT COMPLETED SUCCESSFULLY!" in m for _, m in notifier.sent)
    finally:
        db.close()
