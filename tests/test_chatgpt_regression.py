"""Regression tests for ChatGPT 2026 DOM extraction, composer disambiguation, virtualization, and duplicate protection."""

from __future__ import annotations

from pathlib import Path

from browser.chatgpt_adapter import ChatGPTBrowserAdapter, ChatGPTPageState, ChatGPTResponse
from browser.detector import ChromeDetector
from config.manager import ConfigManager
from core.models import AutomationStage, TaskStatus
from core.state_machine import TaskStateMachine
from core.task_manager import TaskManager
from database.db import DatabaseManager
from database.repositories import TaskLogRepository, TaskRepository
from notifications.service import NotificationService
from orchestrator.workflow import WorkflowOrchestrator
from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from computer.detector import AntigravityDetector


_CHATGPT_2026_DOM_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>ChatGPT 2026 Regression Harness</title></head>
<body>
  <div role="region" aria-label="Conversation">
    <div id="turns">
      <div data-content-search-unit-key="turn-1:assistant" data-chatgpt-assistant-response="" data-final-response="">
        <h4>ChatGPT said:</h4>
        <div data-testid="chatgpt-writing-block">
          <div>Writing</div>
          <div class="ProseMirror" contenteditable="true" role="textbox" aria-label="Start writing">Old writing block prompt</div>
        </div>
        <div class="cm-content" data-language="python">def old_fn():
    return 1</div>
      </div>
    </div>
  </div>
  <div id="composer" contenteditable="true" role="textbox" aria-label="Ask ChatGPT"></div>
  <button data-testid="send-button" type="button">Send</button>
  <script>
    window._sendClicks = 0;
    document.querySelector('[data-testid="send-button"]').addEventListener('click', () => {
      window._sendClicks += 1;
      const comp = document.getElementById('composer');
      const prompt = comp.innerText.trim();
      comp.innerText = '';
      const turns = document.getElementById('turns');
      // Simulate virtualized scroll list unmounting turn-1 when turn-2 renders!
      turns.innerHTML = '';
      const t2 = document.createElement('div');
      t2.setAttribute('data-content-search-unit-key', 'turn-2:assistant');
      t2.setAttribute('data-chatgpt-assistant-response', '');
      t2.setAttribute('data-final-response', '');
      t2.innerHTML = '<h4>ChatGPT said:</h4><div>Response to: ' + prompt + '</div>' +
        '<div class="cm-content" data-language="python">def new_fn():\\n    return 42</div>';
      turns.appendChild(t2);
    });
  </script>
</body>
</html>
"""


def test_regression_chatgpt_2026_dom_composer_writing_block_and_virtualization(tmp_path: Path) -> None:
    """Real Playwright test against simulated ChatGPT 2026 DOM verifying all 3 regression fixes."""
    html_file = tmp_path / "chatgpt_2026.html"
    html_file.write_text(_CHATGPT_2026_DOM_HTML, encoding="utf-8")

    adapter = ChatGPTBrowserAdapter(ChromeDetector(), target_url=html_file.as_uri())
    try:
        sess = adapter.start_session(
            headless=True,
            target_url=html_file.as_uri(),
            prefer_cdp=False,
            ephemeral=True,
        )
        assert sess.page_state == ChatGPTPageState.READY

        # 1. Composer must select "Ask ChatGPT", NOT "Start writing" inside writing block!
        comp = adapter._locate_composer(adapter._page)
        assert comp is not None
        assert comp.get_attribute("aria-label") == "Ask ChatGPT"

        # 2. Submit prompt; turn-1 unmounts (count stays 1 -> 1!), turnKey changes turn-1 -> turn-2
        resp = adapter.submit_prompt("Write new_fn()", timeout_seconds=10.0, idle_stability_seconds=0.8)
        assert resp.success is True, resp.error_message
        assert resp.extraction_strategy == "data-chatgpt-assistant-response"
        assert "def new_fn()" in resp.response_text
        assert len(resp.code_blocks) == 1
        assert resp.code_blocks[0]["language"] == "python"
        assert "return 42" in resp.code_blocks[0]["code"]

        # 3. Duplicate-submission guard: if _last_submitted_signature matches, send button is NOT clicked again
        adapter._last_submitted_signature = f"{adapter._page.url}::Write new_fn()"
        adapter._last_before_count = 0
        adapter._last_before_key = "turn-1:assistant"
        adapter._last_before_text = "Old writing block prompt"
        before_clicks = adapter._page.evaluate("() => window._sendClicks")
        dup_resp = adapter.submit_prompt("Write new_fn()", timeout_seconds=5.0, idle_stability_seconds=0.5)
        after_clicks = adapter._page.evaluate("() => window._sendClicks")
        assert dup_resp.success is True
        assert after_clicks == before_clicks == 1
    finally:
        adapter.close_session()


def test_regression_error_and_rate_limit_state_detection(tmp_path: Path) -> None:
    """Real Playwright test verifying error banner and rate-limit detection."""
    err_html = tmp_path / "err.html"
    err_html.write_text(
        "<html><body><div>No response from ChatGPT. Check your connection.</div>"
        "<button>Retry</button></body></html>",
        encoding="utf-8",
    )
    rl_html = tmp_path / "rl.html"
    rl_html.write_text(
        "<html><body><div role='alert'>You've reached our limit of messages. Try again later.</div></body></html>",
        encoding="utf-8",
    )

    adapter = ChatGPTBrowserAdapter(ChromeDetector(), target_url=err_html.as_uri())
    try:
        adapter.start_session(headless=True, target_url=err_html.as_uri(), prefer_cdp=False, ephemeral=True)
        assert adapter.detect_page_state() == ChatGPTPageState.ERROR

        adapter._page.goto(rl_html.as_uri(), wait_until="domcontentloaded")
        assert adapter.detect_page_state() == ChatGPTPageState.RATE_LIMITED
    finally:
        adapter.close_session()


def test_regression_orchestrator_never_resubmits_when_extraction_retries(tmp_path: Path) -> None:
    """Verify _submit_or_wait_user_gate retries extraction without re-calling submit_prompt."""
    cfg_mgr = ConfigManager(config_path=tmp_path / "config.json")
    cfg_mgr.update(
        default_workspace=str(tmp_path),
        allowed_workspace_roots=[str(tmp_path)],
        db_path=str(tmp_path / "reg.db"),
        log_dir=str(tmp_path / "logs"),
        notifications_enabled=False,
    )
    db = DatabaseManager(tmp_path / "reg.db")
    try:
        task_mgr = TaskManager(
            task_repo=TaskRepository(db),
            log_repo=TaskLogRepository(db),
            state_machine=TaskStateMachine(),
            path_validator=cfg_mgr.path_validator,
        )

        class _ExtractionRetryBrowser(ChatGPTBrowserAdapter):
            def __init__(self) -> None:
                super().__init__(ChromeDetector())
                self.submit_calls = 0
                self.extract_calls = 0
                self._last_before_count = 0

            def submit_prompt(self, prompt: str, **_kwargs) -> ChatGPTResponse:
                self.submit_calls += 1
                return ChatGPTResponse(
                    success=False,
                    prompt_sent=prompt,
                    prompt_submitted=True,
                    error_message="Initial extraction timed out",
                )

            def extract_latest_response(self, *, prompt: str, **_kwargs) -> ChatGPTResponse:
                self.extract_calls += 1
                return ChatGPTResponse(
                    success=True,
                    prompt_sent=prompt,
                    response_text="Recovered assistant output",
                    prompt_submitted=True,
                    extraction_strategy="retry",
                )

        browser = _ExtractionRetryBrowser()
        ollama = OllamaClient()
        orch = WorkflowOrchestrator(
            config_manager=cfg_mgr,
            task_manager=task_mgr,
            ollama_client=ollama,
            model_discovery=ModelDiscoveryService(ollama),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            browser_adapter=browser,
            notification_service=NotificationService(enabled=False),
        )
        task = task_mgr.create_task(
            title="No Duplicate Submit",
            prompt="Say hello",
            workspace_path=str(tmp_path),
            max_retries=2,
        )
        task_mgr.transition_task(task, TaskStatus.RUNNING, stage=AutomationStage.BROWSER_AUTOMATION)

        resp = orch._submit_or_wait_user_gate(
            task=task,
            prompt="Say hello",
            timeout_seconds=10.0,
            emit=lambda _t: None,
        )
        assert resp.success is True
        assert resp.response_text == "Recovered assistant output"
        assert browser.submit_calls == 1
        assert browser.extract_calls == 1
    finally:
        db.close()
