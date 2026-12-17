"""REAL live integration tests against Chrome/Playwright, Windows UIA Antigravity IDE, and local Ollama.

These tests never substitute mocks for the real application under test:
- `test_real_live_chatgpt_chrome_state_and_optional_prompt`: opens the real `https://chatgpt.com/` URL
  in headful Chrome via Playwright. If authenticated (`READY`), submits a real prompt and validates the live response.
  If unauthenticated (`LOGIN_REQUIRED`) or Cloudflare-gated (`CHALLENGE_GATE`), verifies accurate gate detection
  without bypassing credentials or anti-bot checks.
- `test_real_windows_uia_antigravity_agent_chat_inspection`: attaches to the real running Antigravity IDE window
  via Windows UI Automation (`WM_GETOBJECT` + `pywinauto`), locates the `Agent` document, `Message input` ComboBox,
  working-state indicators, and extracts the real conversation text.
- `test_real_playwright_dom_harness_end_to_end`: exercises real Playwright browser submission/extraction against
  a local HTML DOM page (explicitly labeled as local DOM harness).
- `test_real_ollama_startup_and_live_inference`: starts local `ollama serve` with bounded timeout and runs real
  inference against the installed `qwen3-vl:4b` model.
"""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from ai.ollama_service import OllamaServiceManager
from browser.chatgpt_adapter import ChatGPTBrowserAdapter, ChatGPTPageState
from browser.detector import ChromeDetector
from computer.antigravity_adapter import AntigravityDesktopAdapter
from computer.detector import AntigravityDetector
from security.guardrails import PathValidator


_LOCAL_DOM_HARNESS_HTML = """<!doctype html>
<html>
<head><meta charset="utf-8"><title>Local DOM Harness</title></head>
<body>
  <main id="chat"></main>
  <textarea id="prompt-textarea" placeholder="Message ChatGPT"></textarea>
  <button data-testid="send-button" type="button">Send</button>
  <script>
    document.querySelector('[data-testid="send-button"]').addEventListener('click', () => {
      const prompt = document.getElementById('prompt-textarea').value;
      const msg = document.createElement('div');
      msg.setAttribute('data-message-author-role', 'assistant');
      msg.innerHTML =
        '<p>Generated for: ' + prompt + '</p>' +
        '<pre><code class="language-python">def greet(name: str) -> str:\\n    return f"Hello, {name}!"\\n</code></pre>';
      document.getElementById('chat').appendChild(msg);
    });
  </script>
</body>
</html>
"""


_LIVE_OPT_IN_ENV = "MYCODER_RUN_LIVE_INTEGRATION"


def _require_live_opt_in(category: str) -> None:
    """Skip external/live tests unless explicitly opted in via environment variable."""
    if os.environ.get(_LIVE_OPT_IN_ENV, "").strip() != "1":
        pytest.skip(
            f"Live {category} test requires {_LIVE_OPT_IN_ENV}=1 (skipped in offline/default suite)."
        )


@pytest.mark.live_chatgpt
def test_real_live_chatgpt_chrome_state_and_optional_prompt() -> None:
    """REAL live Chrome check against https://chatgpt.com/ (honors login/CAPTCHA gates without bypassing)."""
    _require_live_opt_in("ChatGPT Chrome")
    adapter = ChatGPTBrowserAdapter(ChromeDetector(), target_url="https://chatgpt.com/")
    try:
        session = adapter.start_session(
            headless=False,
            target_url="https://chatgpt.com/",
            prefer_cdp=True,
            ephemeral=False,
        )
        assert session.connected is True
        assert "chatgpt.com" in session.page_url.lower()

        state = adapter.detect_page_state()
        assert state in (
            ChatGPTPageState.READY,
            ChatGPTPageState.LOGIN_REQUIRED,
            ChatGPTPageState.CHALLENGE_GATE,
            ChatGPTPageState.GENERATING,
        )

        if state == ChatGPTPageState.READY:
            # Authenticated session detected: run a real prompt against live chatgpt.com
            resp = adapter.submit_prompt("Reply with exactly: MY CODER LIVE OK", timeout_seconds=45.0)
            assert resp.success is True, resp.error_message
            assert len(resp.response_text.strip()) > 0
        else:
            # Unauthenticated / gated: verify MY CODER accurately reports needs_user_action=True
            resp = adapter.submit_prompt("Hello", timeout_seconds=10.0)
            assert resp.success is False
            assert resp.needs_user_action is True
    finally:
        adapter.close_session()


@pytest.mark.windows_integration
def test_real_windows_uia_antigravity_agent_chat_inspection() -> None:
    """REAL Windows UIA test: locates live Antigravity IDE Agent Chat controls & extracts real conversation."""
    _require_live_opt_in("Windows UIA Antigravity IDE")
    detector = AntigravityDetector()
    adapter = AntigravityDesktopAdapter(detector, path_validator=PathValidator([Path.cwd()]))

    windows = adapter.find_windows(workspace_hint=str(Path.cwd()))
    if not windows:
        pytest.skip("No live Antigravity IDE window is open during this test run.")

    primary = windows[0]
    snap = adapter.inspect_window_controls(primary.handle, max_elements=80)
    assert snap is not None
    assert snap.is_visible is True
    assert snap.agent_panel_open is True
    assert snap.has_message_input is True

    agent_doc = adapter.find_agent_document(primary.handle, open_if_closed=False)
    assert agent_doc is not None
    msg_input = adapter.find_message_input(agent_doc)
    assert msg_input is not None

    resp_text, _changed = adapter.collect_latest_agent_response(agent_doc)
    assert len(resp_text) > 0


@pytest.mark.simulated
def test_real_playwright_dom_harness_end_to_end(tmp_path: Path) -> None:
    """REAL Playwright browser test against a local HTML DOM harness (not live chatgpt.com)."""
    html_file = tmp_path / "chatgpt_harness.html"
    html_file.write_text(_LOCAL_DOM_HARNESS_HTML, encoding="utf-8")

    adapter = ChatGPTBrowserAdapter(ChromeDetector(), target_url=html_file.as_uri())
    try:
        session = adapter.start_session(
            headless=True,
            target_url=html_file.as_uri(),
            prefer_cdp=False,
            ephemeral=True,
        )
        assert session.connected is True
        assert session.page_state == ChatGPTPageState.READY

        resp = adapter.submit_prompt("Write greet(name) in Python", timeout_seconds=15.0)
        assert resp.success is True
        assert len(resp.code_blocks) == 1
        assert "def greet" in resp.code_blocks[0]["code"]
    finally:
        adapter.close_session()


@pytest.mark.live_ollama
def test_real_ollama_startup_and_live_inference(tmp_path: Path) -> None:
    """REAL local Ollama startup & inference test reusing installed model (no auto-download)."""
    _require_live_opt_in("Ollama daemon/inference")
    client = OllamaClient(base_url="http://127.0.0.1:11434", connect_timeout=2.0, read_timeout=90.0)
    discovery = ModelDiscoveryService(client, vram_gb=6.0, ram_gb=16.0)
    ollama_svc = OllamaServiceManager(client, discovery, log_dir=tmp_path / "logs")

    startup = ollama_svc.ensure_running(startup_timeout_seconds=35.0)
    assert startup.is_running is True, f"Ollama failed to start: {startup.error_message}"

    try:
        snapshot = discovery.inspect_environment()
        assert snapshot.recommended_model, "Expected an installed suitable Ollama model"
        ping = client.test_model(snapshot.recommended_model, timeout=45.0)
        assert ping.success is True, ping.error_message
        assert len(ping.response_preview.strip()) > 0
    finally:
        ollama_svc.stop_spawned()
