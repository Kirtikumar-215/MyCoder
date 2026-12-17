"""PROMPT 2/3 simulated unit tests for OllamaServiceManager, Browser, Antigravity UIA, and Autonomous Loop."""

from __future__ import annotations

import json
from pathlib import Path
import httpx

from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from ai.ollama_service import OllamaServiceManager
from browser.chatgpt_adapter import (
    BrowserSessionInfo,
    ChatGPTBrowserAdapter,
    ChatGPTPageState,
    ChatGPTResponse,
    extract_code_blocks_from_markdown,
)
from browser.detector import ChromeDetector
from computer.antigravity_adapter import AntigravityAgentResponse, AntigravityDesktopAdapter
from computer.detector import AntigravityDetector
from config.manager import ConfigManager
from core.models import TaskStatus
from core.state_machine import TaskStateMachine
from core.task_manager import TaskManager
from database.db import DatabaseManager
from database.repositories import TaskLogRepository, TaskRepository
from notifications.service import NotificationService
from orchestrator.workflow import WorkflowOrchestrator
from security.guardrails import PathValidator


def test_simulated_ollama_service_resource_and_missing_exe(monkeypatch, tmp_path: Path) -> None:
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client = OllamaClient(transport=httpx.MockTransport(offline_handler))
    svc = OllamaServiceManager(client, ModelDiscoveryService(client), log_dir=tmp_path)

    ok, msg = svc.can_safely_pull_model(required_disk_gb=5.0, min_free_headroom_gb=5.0)
    assert isinstance(ok, bool)
    assert "GB" in msg

    monkeypatch.setattr(svc, "find_ollama_executable", lambda: None)
    res = svc.ensure_running(startup_timeout_seconds=2.0)
    assert res.is_running is False
    assert "not found" in res.error_message.lower()


def test_simulated_markdown_code_block_extraction() -> None:
    md = (
        "Here is your solution:\n"
        "```python\n"
        "def square(x: int) -> int:\n"
        "    return x * x\n"
        "```\n"
        "And tests:\n"
        "```python\n"
        "assert square(4) == 16\n"
        "```\n"
    )
    blocks = extract_code_blocks_from_markdown(md)
    assert len(blocks) == 2
    assert blocks[0]["language"] == "python"
    assert "def square" in blocks[0]["code"]


def test_simulated_ide_adapter_syntax_check_and_path_safety(tmp_path: Path) -> None:
    validator = PathValidator([tmp_path])
    adapter = AntigravityDesktopAdapter(AntigravityDetector(), path_validator=validator)

    bad_res = adapter.apply_generated_artifacts(
        workspace_path=str(tmp_path),
        task_id="task1234",
        code_blocks=[{"language": "python", "code": "def broken(:\n    pass"}],
        summary_markdown="broken snippet",
        open_in_ide=False,
        launch_if_missing=False,
    )
    assert bad_res.success is False
    assert len(bad_res.syntax_errors) == 1

    blocked_res = adapter.apply_generated_artifacts(
        workspace_path=r"C:\Windows\System32",
        task_id="task9999",
        code_blocks=[],
        summary_markdown="test",
        open_in_ide=False,
    )
    assert blocked_res.success is False
    assert "blocked" in blocked_res.error_message.lower()


class _FakeUIANode:
    """Minimal fake UIA node for deterministic Agent Chat extraction & state testing."""

    def __init__(self, cls: str, text: str = "", aid: str = "", children=None, visible: bool = True) -> None:
        self._cls = cls
        self._text = text
        self._visible = visible
        self._children = children or []
        self.element_info = type("Info", (), {"automation_id": aid})()

    def friendly_class_name(self) -> str:
        return self._cls

    def window_text(self) -> str:
        return self._text

    def is_visible(self) -> bool:
        return self._visible

    def is_enabled(self) -> bool:
        return True

    def children(self):
        return self._children


def test_simulated_antigravity_uia_extraction_and_working_detection() -> None:
    adapter = AntigravityDesktopAdapter(AntigravityDetector())
    working_doc = _FakeUIANode(
        "Document",
        "Agent",
        "active-frame",
        children=[
            _FakeUIANode("ComboBox", "Message input"),
            _FakeUIANode("Button", "Cancel (Ctrl+D)", visible=True),
            _FakeUIANode("Static", "Agent working", visible=True),
        ],
    )
    assert adapter.find_message_input(working_doc) is not None
    assert adapter.is_agent_working(working_doc) is True

    done_doc = _FakeUIANode(
        "Document",
        "Agent",
        "active-frame",
        children=[
            _FakeUIANode("ComboBox", "Message input"),
            _FakeUIANode("Static", "You said"),
            _FakeUIANode("Static", "Build helper"),
            _FakeUIANode("Static", "Agent said"),
            _FakeUIANode("Static", "Created helper.py and all 4 tests passed."),
            _FakeUIANode("Static", "1 file changed"),
            _FakeUIANode("Button", "Copy"),
        ],
    )
    assert adapter.is_agent_working(done_doc) is False
    resp_text, changed = adapter.collect_latest_agent_response(done_doc)
    assert "Created helper.py" in resp_text
    assert changed == "1 file changed"
    assert "Copy" not in resp_text


class _FakeChatGPTLoopAdapter(ChatGPTBrowserAdapter):
    """Simulated ChatGPT browser adapter testing Prompt -> Antigravity -> Review -> Repeat -> Complete."""

    def __init__(self) -> None:
        super().__init__(ChromeDetector())
        self.prompts_received: list[str] = []

    def start_session(self, **_kwargs) -> BrowserSessionInfo:
        return BrowserSessionInfo(
            connected=True,
            mode="simulated",
            page_url="https://chatgpt.com/",
            page_state=ChatGPTPageState.READY,
        )

    def submit_prompt(self, prompt: str, **_kwargs) -> ChatGPTResponse:
        self.prompts_received.append(prompt)
        call_num = len(self.prompts_received)
        if call_num == 1:
            return ChatGPTResponse(
                success=True,
                prompt_sent=prompt,
                response_text="Implement helper.py with add(a, b) and unit tests.",
                page_state=ChatGPTPageState.READY,
            )
        if call_num == 2:
            # Review after Antigravity iteration 1: request a fix
            return ChatGPTResponse(
                success=True,
                prompt_sent=prompt,
                response_text="STATUS: NEEDS_WORK. Please also add type hints and run pytest.",
                page_state=ChatGPTPageState.READY,
            )
        # Review after Antigravity iteration 2: complete!
        return ChatGPTResponse(
            success=True,
            prompt_sent=prompt,
            response_text="STATUS: COMPLETE. All requirements and tests passed.",
            page_state=ChatGPTPageState.READY,
        )

    def close_session(self) -> None:
        return None


class _FakeAntigravityLoopAdapter(AntigravityDesktopAdapter):
    """Simulated Antigravity Agent Chat adapter testing iterative prompt execution."""

    def __init__(self, validator: PathValidator) -> None:
        super().__init__(AntigravityDetector(), path_validator=validator)
        self.prompts_executed: list[str] = []

    def submit_agent_prompt(self, *, workspace_path: str, prompt: str, **_kwargs) -> AntigravityAgentResponse:
        self.prompts_executed.append(prompt)
        idx = len(self.prompts_executed)
        ws = Path(workspace_path)
        if idx == 1:
            (ws / "helper.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
            return AntigravityAgentResponse(
                success=True,
                prompt_sent=prompt,
                window_title="MyCoder - Antigravity IDE",
                response_text="Created helper.py without type hints.",
                changed_summary="1 file changed",
                completion_detected=True,
                elapsed_seconds=1.2,
            )
        (ws / "helper.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
        (ws / "test_helper.py").write_text(
            "from helper import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            encoding="utf-8",
        )
        return AntigravityAgentResponse(
            success=True,
            prompt_sent=prompt,
            window_title="MyCoder - Antigravity IDE",
            response_text="Added type hints to helper.py and pytest passed (3/3).",
            changed_summary="2 files changed",
            completion_detected=True,
            elapsed_seconds=1.5,
        )


def test_simulated_autonomous_loop_chatgpt_antigravity_review_cycle(tmp_path: Path) -> None:
    cfg_mgr = ConfigManager(config_path=tmp_path / "config.json")
    cfg_mgr.update(
        default_workspace=str(tmp_path),
        allowed_workspace_roots=[str(tmp_path)],
        db_path=str(tmp_path / "auto.db"),
        log_dir=str(tmp_path / "logs"),
        notifications_enabled=False,
        dry_run_mode=False,
        auto_start_ollama=False,
        max_autonomous_iterations=3,
    )

    db = DatabaseManager(tmp_path / "auto.db")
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
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "qwen3-vl:4b",
                                "size": 3_300_000_000,
                                "details": {"parameter_size": "4.0B", "quantization_level": "Q4_K_M"},
                            }
                        ]
                    },
                )
            if request.url.path == "/api/chat":
                body = json.dumps({"message": {"content": "Plan ready."}, "done": True}) + "\n"
                return httpx.Response(200, content=body.encode("utf-8"))
            if request.url.path == "/api/generate":
                payload = json.loads(request.content.decode("utf-8"))
                p = payload.get("prompt", "")
                if "Did ChatGPT judge" in p:
                    verdict = "COMPLETE" if "STATUS: COMPLETE" in p else "NEEDS_WORK"
                    return httpx.Response(200, json={"response": verdict})
                return httpx.Response(200, json={"response": "Build helper.py and run pytest."})
            return httpx.Response(404)

        ollama = OllamaClient(transport=httpx.MockTransport(mock_ollama))
        fake_browser = _FakeChatGPTLoopAdapter()
        fake_ide = _FakeAntigravityLoopAdapter(cfg_mgr.path_validator)

        orchestrator = WorkflowOrchestrator(
            config_manager=cfg_mgr,
            task_manager=task_mgr,
            ollama_client=ollama,
            model_discovery=ModelDiscoveryService(ollama),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            browser_adapter=fake_browser,
            ide_adapter=fake_ide,
            notification_service=NotificationService(enabled=False),
        )

        task = task_mgr.create_task(
            title="Autonomous Review Loop",
            prompt="Create helper.py with add(a, b) and tests",
            workspace_path=str(tmp_path),
        )
        result = orchestrator.execute_task(task)

        assert result.status == TaskStatus.COMPLETED
        assert len(fake_ide.prompts_executed) == 2
        assert len(fake_browser.prompts_received) == 3  # 1 initial prompt + 2 reviews
        assert result.metadata["ide_handoff"]["completion_detected"] is True
        assert result.metadata["ide_handoff"]["changed_summary"] == "2 files changed"
    finally:
        db.close()
