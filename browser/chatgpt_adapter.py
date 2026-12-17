"""Real Playwright-based Google Chrome and ChatGPT web automation adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import re
import time
from typing import Any, Callable

import httpx

from automation.engine import ExecutionController
from browser.detector import ChromeDetector
from core.exceptions import EmergencyStopError, TaskExecutionError
from core.logging_config import get_logger
from core.models import ComponentHealth


logger = get_logger("browser.chatgpt")

_CODE_BLOCK_RE = re.compile(r"```([a-zA-Z0-9_+\-]*)\n(.*?)```", re.DOTALL)

# Prioritize explicit main ChatGPT composer selectors and avoid matching writing-block editors!
_COMPOSER_SELECTORS = (
    'div[role="textbox"][aria-label*="Ask ChatGPT"]',
    'div[role="textbox"][aria-label*="Message ChatGPT"]',
    '[data-testid="composer-text-input"]',
    "#prompt-textarea",
    'div[contenteditable="true"][id="prompt-textarea"]',
    'textarea[name="prompt-textarea"]',
    'textarea[data-id="root"]',
)

_SEND_BUTTON_SELECTORS = (
    'button[data-testid="send-button"]',
    'button[aria-label="Send prompt"]',
    'button[aria-label*="Send prompt"]',
    'button[aria-label="Send"]',
    'button[aria-label*="Send"]',
)

_STOP_BUTTON_SELECTORS = (
    'button[data-testid="stop-button"]',
    'button[aria-label*="Stop streaming"]',
    'button[aria-label*="Stop generating"]',
    'button[aria-label="Stop"]',
)

_RATE_LIMIT_MARKERS = (
    "too many requests",
    "you've reached our limit",
    "you've reached the current usage cap",
    "usage cap",
    "rate limit",
    "try again later",
)

_ERROR_BANNER_MARKERS = (
    "something went wrong",
    "there was an error generating a response",
    "no response from chatgpt",
    "check your connection",
    "network error",
    "unable to load conversation",
)


class ChatGPTPageState(str, Enum):
    """Detected UI state of the ChatGPT browser tab."""

    READY = "ready"
    GENERATING = "generating"
    LOGIN_REQUIRED = "login_required"
    CHALLENGE_GATE = "challenge_gate"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class BrowserSessionInfo:
    """Metadata describing an active Playwright browser session."""

    connected: bool
    mode: str  # "cdp" | "persistent_context" | "ephemeral"
    page_url: str
    page_state: ChatGPTPageState
    detail: str = ""


@dataclass(slots=True)
class ChatGPTResponse:
    """Structured result returned from submitting a prompt to ChatGPT."""

    success: bool
    prompt_sent: str
    response_text: str = ""
    code_blocks: list[dict[str, str]] = field(default_factory=list)
    page_state: ChatGPTPageState = ChatGPTPageState.UNKNOWN
    elapsed_seconds: float = 0.0
    needs_user_action: bool = False
    prompt_submitted: bool = False
    extraction_strategy: str = ""
    error_message: str = ""


def extract_code_blocks_from_markdown(text: str) -> list[dict[str, str]]:
    """Parse fenced markdown code blocks into [{'language': ..., 'code': ...}]."""
    blocks: list[dict[str, str]] = []
    for match in _CODE_BLOCK_RE.finditer(text or ""):
        lang = (match.group(1) or "text").strip().lower()
        code = match.group(2).strip("\r\n")
        if code:
            blocks.append({"language": lang, "code": code})
    return blocks


_EXTRACT_ASSISTANT_TURNS_JS = r"""() => {
    const cleanText = (raw) => (raw || '').replace(/^\s*ChatGPT said:\s*/i, '').trim();

    const extractBlocks = (root) => {
        const blocks = [];
        const seenCode = new Set();
        for (const el of root.querySelectorAll('pre code')) {
            const txt = (el.innerText || el.textContent || '').replace(/^\n+|\n+$/g, '');
            if (!txt.trim()) continue;
            if (seenCode.has(txt)) continue;
            seenCode.add(txt);
            const cls = el.getAttribute('class') || '';
            const m = cls.match(/language-([a-zA-Z0-9_+\-]+)/);
            blocks.push({ language: m ? m[1].toLowerCase() : 'text', code: txt });
        }
        // CodeMirror 6 code blocks used in ChatGPT 2026 UI (.cm-content)
        for (const cm of root.querySelectorAll('.cm-content')) {
            const txt = (cm.innerText || cm.textContent || '').replace(/^\n+|\n+$/g, '');
            if (!txt.trim() || seenCode.has(txt)) continue;
            seenCode.add(txt);
            const langAttr = cm.getAttribute('data-language') || cm.closest('[data-language]')?.getAttribute('data-language') || '';
            const headerTxt = cm.closest('[class*="code"], [data-testid]')?.querySelector('span, div')?.innerText || '';
            const lang = (langAttr || headerTxt || 'text').trim().split(/\s+/)[0].toLowerCase();
            blocks.push({ language: lang || 'text', code: txt });
        }
        // Also capture ChatGPT Writing-Block / Canvas content if present
        for (const wb of root.querySelectorAll('[data-testid="chatgpt-writing-block"]')) {
            const pm = wb.querySelector('.ProseMirror, [role="textbox"]');
            const wbText = ((pm ? pm.innerText : wb.innerText) || '').replace(/^\s*Writing\s*/i, '').trim();
            if (wbText && !seenCode.has(wbText)) {
                seenCode.add(wbText);
                blocks.push({ language: 'markdown', code: wbText });
            }
        }
        return blocks;
    };

    const serializeTurn = (el, strategy) => {
        // Clone or read innerText while excluding user-message ancestors
        const rawText = el.innerText || el.textContent || '';
        const text = cleanText(rawText);
        const turnKey = el.getAttribute('data-content-search-unit-key')
            || el.getAttribute('data-chatgpt-search-unit-key')
            || el.getAttribute('data-message-id')
            || el.querySelector('[data-response-body]')?.getAttribute('data-response-body')
            || '';
        const hasFinal = el.hasAttribute('data-final-response') || el.querySelector('[data-final-response]') !== null;
        const hasCopy = el.querySelector('button[aria-label="Copy"], button[data-testid="copy-turn-action-button"]') !== null;
        const hasWritingBlock = el.querySelector('[data-testid="chatgpt-writing-block"]') !== null;
        return {
            strategy,
            turnKey,
            text,
            hasFinal,
            hasCopy,
            hasWritingBlock,
            blocks: extractBlocks(el)
        };
    };

    // Strategy 1: ChatGPT 2026 assistant response container
    let nodes = Array.from(document.querySelectorAll('[data-chatgpt-assistant-response]'));
    if (nodes.length > 0) {
        return { count: nodes.length, strategy: 'data-chatgpt-assistant-response', turns: nodes.map(n => serializeTurn(n, 'data-chatgpt-assistant-response')) };
    }

    // Strategy 2: Assistant markdown body / conversation role
    nodes = Array.from(document.querySelectorAll('[data-markdown-text-style="assistant-message"]'));
    if (nodes.length > 0) {
        return { count: nodes.length, strategy: 'data-markdown-assistant-message', turns: nodes.map(n => serializeTurn(n, 'data-markdown-assistant-message')) };
    }

    // Strategy 2: Legacy/standard role attribute
    nodes = Array.from(document.querySelectorAll('[data-message-author-role="assistant"]'));
    if (nodes.length > 0) {
        return { count: nodes.length, strategy: 'data-message-author-role', turns: nodes.map(n => serializeTurn(n, 'data-message-author-role')) };
    }

    // Strategy 3: Assistant search unit key
    nodes = Array.from(document.querySelectorAll('[data-content-search-unit-key$=":assistant"], [data-turn="assistant"]'));
    if (nodes.length > 0) {
        return { count: nodes.length, strategy: 'search-unit-assistant', turns: nodes.map(n => serializeTurn(n, 'search-unit-assistant')) };
    }

    // Strategy 4: Headings "ChatGPT said:" inside Conversation region (exclude user turns)
    const conv = document.querySelector('[role="region"][aria-label="Conversation"]') || document.querySelector('main') || document.body;
    const hMatches = Array.from(conv.querySelectorAll('h1,h2,h3,h4,h5,h6')).filter(h => /^\s*ChatGPT said:\s*$/i.test(h.innerText || ''));
    if (hMatches.length > 0) {
        const containers = hMatches.map(h => h.closest('[data-final-response], [data-chatgpt-assistant-response], article') || h.parentElement);
        return { count: containers.length, strategy: 'heading-chatgpt-said', turns: containers.map(n => serializeTurn(n, 'heading-chatgpt-said')) };
    }

    // Strategy 5: Generic test classes
    nodes = Array.from(document.querySelectorAll('.assistant-message, [data-testid="assistant-message"]'));
    if (nodes.length > 0) {
        return { count: nodes.length, strategy: 'assistant-fallback', turns: nodes.map(n => serializeTurn(n, 'assistant-fallback')) };
    }

    return { count: 0, strategy: 'none', turns: [] };
}"""


class ChatGPTBrowserAdapter:
    """Playwright automation adapter for ChatGPT running in Google Chrome."""

    def __init__(
        self,
        detector: ChromeDetector,
        *,
        profile_dir: Path | None = None,
        debug_port: int = 9222,
        target_url: str = "https://chatgpt.com/",
    ) -> None:
        self._detector = detector
        self._profile_dir = profile_dir or (Path(__file__).resolve().parent / ".chrome_profile")
        self._debug_port = debug_port
        self._target_url = target_url

        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._attached_via_cdp = False
        self._last_submitted_signature: str | None = None
        self._last_before_count: int = 0
        self._last_before_key: str = ""
        self._last_before_text: str = ""

    def check_readiness(self) -> ComponentHealth:
        return self._detector.inspect_status()

    def prepare_session_metadata(self, task_prompt: str) -> dict[str, str]:
        """Return structured readiness metadata (used by diagnostics)."""
        health = self.check_readiness()
        return {
            "target_url": self._target_url,
            "chrome_state": health.state.value,
            "chrome_executable": health.executable_path or "",
            "debug_port": str(self._debug_port),
            "cdp_available": str(self.is_cdp_endpoint_available()),
            "prompt_length": str(len(task_prompt)),
            "mode": "playwright_live_ready",
        }

    def is_cdp_endpoint_available(self) -> bool:
        """Check quickly if Chrome is exposing a local CDP debugging port."""
        try:
            resp = httpx.get(
                f"http://127.0.0.1:{self._debug_port}/json/version",
                timeout=0.8,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def start_session(
        self,
        *,
        headless: bool = False,
        target_url: str | None = None,
        prefer_cdp: bool = True,
        ephemeral: bool = False,
    ) -> BrowserSessionInfo:
        """Attach to an existing Chrome CDP session or launch a clean Playwright Chrome context."""
        from playwright.sync_api import sync_playwright

        url = target_url or self._target_url
        if self._page is not None:
            try:
                state = self.detect_page_state(self._page)
                return BrowserSessionInfo(
                    connected=True,
                    mode="cdp" if self._attached_via_cdp else "persistent_context",
                    page_url=self._page.url,
                    page_state=state,
                    detail="Reusing existing Playwright page session.",
                )
            except Exception:
                self.close_session()

        self._playwright = sync_playwright().start()
        chrome_exe = self._detector.find_chrome_executable()

        if prefer_cdp and self.is_cdp_endpoint_available():
            try:
                self._browser = self._playwright.chromium.connect_over_cdp(
                    f"http://127.0.0.1:{self._debug_port}"
                )
                self._attached_via_cdp = True
                contexts = self._browser.contexts
                self._context = contexts[0] if contexts else self._browser.new_context()
                existing_pages = self._context.pages
                chatgpt_page = next(
                    (p for p in existing_pages if "chatgpt.com" in (p.url or "").lower()),
                    None,
                )
                self._page = chatgpt_page or (existing_pages[0] if existing_pages else self._context.new_page())
                if url and (not self._page.url or self._page.url == "about:blank"):
                    self._page.goto(url, wait_until="domcontentloaded", timeout=30000)
                state = self.detect_page_state(self._page)
                logger.info(f"Connected over CDP port {self._debug_port}; url={self._page.url}; state={state.value}")
                return BrowserSessionInfo(
                    connected=True,
                    mode="cdp",
                    page_url=self._page.url,
                    page_state=state,
                    detail=f"Attached via Chrome CDP on port {self._debug_port}",
                )
            except Exception as exc:
                logger.warning(f"CDP attach failed, falling back to managed context: {exc}")
                self._attached_via_cdp = False

        launch_kwargs: dict[str, Any] = {
            "headless": headless,
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        if chrome_exe is not None:
            launch_kwargs["executable_path"] = str(chrome_exe)
        else:
            launch_kwargs["channel"] = "chrome"

        if ephemeral:
            try:
                self._browser = self._playwright.chromium.launch(**launch_kwargs)
            except Exception:
                launch_kwargs.pop("executable_path", None)
                launch_kwargs.pop("channel", None)
                self._browser = self._playwright.chromium.launch(**launch_kwargs)
            self._context = self._browser.new_context()
            self._page = self._context.new_page()
            mode = "ephemeral"
        else:
            self._profile_dir.mkdir(parents=True, exist_ok=True)
            try:
                self._context = self._playwright.chromium.launch_persistent_context(
                    str(self._profile_dir),
                    **launch_kwargs,
                )
            except Exception:
                launch_kwargs.pop("executable_path", None)
                launch_kwargs.pop("channel", None)
                self._context = self._playwright.chromium.launch_persistent_context(
                    str(self._profile_dir),
                    **launch_kwargs,
                )
            pages = self._context.pages
            self._page = pages[0] if pages else self._context.new_page()
            mode = "persistent_context"

        self._attached_via_cdp = False
        if url:
            self._page.goto(url, wait_until="domcontentloaded", timeout=30000)
        state = self.detect_page_state(self._page)
        logger.info(f"Started {mode} session; url={self._page.url}; state={state.value}")
        return BrowserSessionInfo(
            connected=True,
            mode=mode,
            page_url=self._page.url,
            page_state=state,
            detail=f"Launched Playwright {mode} session",
        )

    def detect_page_state(self, page: Any | None = None) -> ChatGPTPageState:
        """Inspect DOM and URL to determine whether ChatGPT is ready, generating, gated, or errored."""
        target = page or self._page
        if target is None:
            return ChatGPTPageState.UNKNOWN

        try:
            url = (target.url or "").lower()
            title = ""
            try:
                title = (target.title() or "").lower()
            except Exception:
                pass
            body_text = ""
            try:
                body_text = (target.locator("body").inner_text(timeout=1500) or "").lower()
            except Exception:
                pass

            # 1. CAPTCHA / Cloudflare / anti-bot gates
            if (
                "__cf_chl" in url
                or "just a moment" in title
                or "just a moment" in body_text
                or any(
                    marker in body_text
                    for marker in ("verify you are human", "checking your browser", "enable javascript and cookies")
                )
                or target.locator('iframe[src*="challenges.cloudflare.com"], #cf-turnstile, #challenge-running').count() > 0
            ):
                return ChatGPTPageState.CHALLENGE_GATE

            # 2. Active response streaming / stop button
            for stop_sel in _STOP_BUTTON_SELECTORS:
                loc = target.locator(stop_sel)
                if loc.count() > 0 and loc.first.is_visible():
                    return ChatGPTPageState.GENERATING

            # 3. Rate limits or explicit error banners (check alerts/recent banners)
            alert_text = ""
            try:
                alerts = target.locator('[role="alert"], .text-red-500')
                for idx in range(min(alerts.count(), 5)):
                    alert_text += " " + (alerts.nth(idx).inner_text(timeout=500) or "").lower()
            except Exception:
                pass
            if any(m in alert_text for m in _RATE_LIMIT_MARKERS) or any(
                m in body_text[-1200:] for m in _RATE_LIMIT_MARKERS
            ):
                return ChatGPTPageState.RATE_LIMITED

            if any(m in alert_text for m in _ERROR_BANNER_MARKERS) or any(
                m in body_text[-800:] for m in _ERROR_BANNER_MARKERS
            ):
                return ChatGPTPageState.ERROR

            # 4. Login walls
            has_login_cta = (
                "/auth/login" in url
                or target.locator('button[data-testid="login-button"]').count() > 0
                or target.locator('a[href*="/auth/login"]').count() > 0
            )
            if has_login_cta:
                return ChatGPTPageState.LOGIN_REQUIRED

            # 5. Composer ready check (excluding writing blocks)
            if self._locate_composer(target) is not None:
                return ChatGPTPageState.READY

            if "log in" in body_text and "sign up" in body_text:
                return ChatGPTPageState.LOGIN_REQUIRED

            return ChatGPTPageState.UNKNOWN
        except Exception as exc:
            logger.debug(f"detect_page_state exception: {exc}")
            return ChatGPTPageState.UNKNOWN

    def wait_until_ready(
        self,
        *,
        timeout_seconds: float = 180.0,
        controller: ExecutionController | None = None,
    ) -> ChatGPTPageState:
        """Wait (honoring Pause/Stop) until ChatGPT transitions from login/challenge to READY."""
        if self._page is None:
            return ChatGPTPageState.UNKNOWN
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if controller is not None:
                controller.checkpoint(poll_interval=0.2)
            state = self.detect_page_state(self._page)
            if state in (ChatGPTPageState.READY, ChatGPTPageState.GENERATING):
                return state
            self._page.wait_for_timeout(1000)
        return self.detect_page_state(self._page)

    def submit_prompt(
        self,
        prompt: str,
        *,
        timeout_seconds: float = 120.0,
        idle_stability_seconds: float = 1.2,
        controller: ExecutionController | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> ChatGPTResponse:
        """Submit a prompt into ChatGPT (with duplicate-submission protection) and wait for full response."""
        if self._page is None:
            raise TaskExecutionError("Browser session is not started.")

        started = time.monotonic()
        page = self._page
        state = self.detect_page_state(page)
        logger.info(f"ChatGPT submit_prompt entry: state={state.value}, url={page.url}")

        if state == ChatGPTPageState.CHALLENGE_GATE:
            return ChatGPTResponse(
                success=False,
                prompt_sent=prompt,
                page_state=state,
                needs_user_action=True,
                error_message="Browser is gated by a human-verification check. Complete it manually in Chrome and resume.",
            )

        if state == ChatGPTPageState.LOGIN_REQUIRED:
            return ChatGPTResponse(
                success=False,
                prompt_sent=prompt,
                page_state=state,
                needs_user_action=True,
                error_message="ChatGPT requires sign-in in the Chrome window before prompts can be submitted.",
            )

        if state == ChatGPTPageState.RATE_LIMITED:
            return ChatGPTResponse(
                success=False,
                prompt_sent=prompt,
                page_state=state,
                needs_user_action=True,
                error_message="ChatGPT reported a rate limit or usage cap. Wait or switch model in Chrome.",
            )

        # Duplicate-submission protection: if this exact prompt was already submitted in this turn
        # and an assistant response already exists, extract without re-submitting!
        prompt_sig = f"{page.url}::{prompt.strip()}"
        if self._last_submitted_signature == prompt_sig:
            logger.warning("Duplicate prompt submission detected; retrying response extraction without re-submitting.")
            return self.extract_latest_response(
                prompt=prompt,
                before_count=self._last_before_count,
                before_key=self._last_before_key,
                before_text=self._last_before_text,
                timeout_seconds=min(20.0, timeout_seconds),
                idle_stability_seconds=idle_stability_seconds,
                controller=controller,
                on_progress=on_progress,
                prompt_submitted=True,
            )

        composer = self._locate_composer(page)
        if composer is None:
            return ChatGPTResponse(
                success=False,
                prompt_sent=prompt,
                page_state=state,
                error_message="Could not locate ChatGPT prompt input element.",
            )

        before_snapshot = self._extract_turns(page)
        before_count = before_snapshot["count"]
        before_turns = before_snapshot.get("turns") or []
        before_key = (before_turns[-1].get("turnKey") or "") if before_turns else ""
        before_text = (before_turns[-1].get("text") or "").strip() if before_turns else ""
        logger.info(
            f"Before submission: strategy={before_snapshot['strategy']}, assistant_count={before_count}, key={before_key!r}"
        )

        try:
            composer.click(timeout=5000)
            tag_name = (composer.evaluate("el => el.tagName.toLowerCase()") or "").lower()
            if tag_name in ("textarea", "input"):
                composer.fill(prompt)
            else:
                page.keyboard.press("Control+A")
                page.keyboard.press("Backspace")
                page.keyboard.insert_text(prompt)

            page.wait_for_timeout(250)
            send_btn = self._locate_first_visible(page, _SEND_BUTTON_SELECTORS)
            if send_btn is not None and send_btn.is_enabled():
                send_btn.click(timeout=5000)
            else:
                composer.press("Enter")

            # Verify composer cleared (submission actually triggered); retry Send click once if still populated
            page.wait_for_timeout(450)
            try:
                remaining = (composer.inner_text(timeout=500) or "").strip() if tag_name not in ("textarea", "input") else (composer.input_value(timeout=500) or "").strip()
                if remaining and len(remaining) > 10:
                    retry_send = self._locate_first_visible(page, _SEND_BUTTON_SELECTORS)
                    if retry_send is not None and retry_send.is_enabled():
                        retry_send.click(timeout=3000)
                    else:
                        composer.press("Enter")
            except Exception:
                pass
        except Exception as exc:
            return ChatGPTResponse(
                success=False,
                prompt_sent=prompt,
                page_state=self.detect_page_state(page),
                elapsed_seconds=round(time.monotonic() - started, 2),
                error_message=f"Failed submitting prompt in Chrome: {exc}",
            )

        # Mark prompt as submitted so retries will not duplicate-send into ChatGPT!
        self._last_submitted_signature = prompt_sig
        self._last_before_count = before_count
        self._last_before_key = before_key
        self._last_before_text = before_text

        return self.extract_latest_response(
            prompt=prompt,
            before_count=before_count,
            before_key=before_key,
            before_text=before_text,
            timeout_seconds=timeout_seconds,
            idle_stability_seconds=idle_stability_seconds,
            controller=controller,
            on_progress=on_progress,
            started=started,
            prompt_submitted=True,
        )

    def extract_latest_response(
        self,
        *,
        prompt: str,
        before_count: int,
        before_key: str = "",
        before_text: str = "",
        timeout_seconds: float = 120.0,
        idle_stability_seconds: float = 1.2,
        controller: ExecutionController | None = None,
        on_progress: Callable[[str], None] | None = None,
        started: float | None = None,
        prompt_submitted: bool = True,
    ) -> ChatGPTResponse:
        """Poll for a newly completed assistant turn (resilient to DOM scroll virtualization)."""
        if self._page is None:
            raise TaskExecutionError("Browser session is not started.")

        page = self._page
        t0 = started if started is not None else time.monotonic()
        deadline = t0 + timeout_seconds
        poll_interval_ms = 400
        required_stable_ticks = max(2, int(round(idle_stability_seconds / (poll_interval_ms / 1000.0))))
        baseline_key = before_key or self._last_before_key
        baseline_text = before_text or self._last_before_text

        last_text = ""
        last_blocks: list[dict[str, str]] = []
        last_strategy = ""
        stable_ticks = 0
        saw_generating = False
        clicked_ui_retry = False

        while time.monotonic() < deadline:
            if controller is not None:
                try:
                    controller.checkpoint(poll_interval=0.1)
                except EmergencyStopError:
                    raise

            current_state = self.detect_page_state(page)
            if current_state == ChatGPTPageState.CHALLENGE_GATE:
                return ChatGPTResponse(
                    success=False,
                    prompt_sent=prompt,
                    page_state=current_state,
                    needs_user_action=True,
                    prompt_submitted=prompt_submitted,
                    elapsed_seconds=round(time.monotonic() - t0, 2),
                    error_message="Human verification check appeared during response generation.",
                )
            if current_state == ChatGPTPageState.RATE_LIMITED:
                return ChatGPTResponse(
                    success=False,
                    prompt_sent=prompt,
                    page_state=current_state,
                    needs_user_action=True,
                    prompt_submitted=prompt_submitted,
                    elapsed_seconds=round(time.monotonic() - t0, 2),
                    error_message="ChatGPT rate limit reached while generating response.",
                )
            if current_state == ChatGPTPageState.ERROR:
                if not clicked_ui_retry:
                    retry_btn = self._locate_first_visible(
                        page,
                        ('button:has-text("Retry")', 'button:has-text("Regenerate")'),
                    )
                    if retry_btn is not None:
                        logger.warning("ChatGPT reported transient error; clicking Retry button once without resubmitting.")
                        clicked_ui_retry = True
                        try:
                            retry_btn.click(timeout=3000)
                            page.wait_for_timeout(1000)
                            continue
                        except Exception:
                            pass
                return ChatGPTResponse(
                    success=False,
                    prompt_sent=prompt,
                    page_state=current_state,
                    prompt_submitted=prompt_submitted,
                    elapsed_seconds=round(time.monotonic() - t0, 2),
                    error_message="ChatGPT reported an error generating a response (e.g., connection lost).",
                )
            if current_state == ChatGPTPageState.GENERATING:
                saw_generating = True

            snap = self._extract_turns(page)
            current_count = snap["count"]
            turns = snap["turns"]
            last_strategy = snap["strategy"]

            if turns:
                latest = turns[-1]
                latest_text = (latest.get("text") or "").strip()
                latest_key = (latest.get("turnKey") or "").strip()
                dom_blocks = latest.get("blocks") or []
                has_final = bool(latest.get("hasFinal"))
                has_copy = bool(latest.get("hasCopy"))

                if baseline_key and latest_key:
                    is_same_baseline = (latest_key == baseline_key) and (current_count <= before_count)
                else:
                    is_same_baseline = (current_count <= before_count) and (
                        bool(baseline_text) and latest_text == baseline_text
                    )
                is_new_turn = (not is_same_baseline) and (
                    current_count > before_count
                    or (bool(latest_key) and latest_key != baseline_key)
                    or (bool(latest_text) and latest_text != baseline_text)
                )

                # Guard against accidentally reading back the user's own prompt
                if is_new_turn and latest_text and latest_text != prompt.strip():
                    if latest_text != last_text:
                        if on_progress:
                            delta = latest_text[len(last_text):] if latest_text.startswith(last_text) else latest_text
                            if delta:
                                on_progress(delta)
                        last_text = latest_text
                        last_blocks = dom_blocks
                        stable_ticks = 0
                    elif current_state != ChatGPTPageState.GENERATING:
                        stable_ticks += 1
                        if stable_ticks >= required_stable_ticks or (has_final and has_copy and stable_ticks >= 1):
                            blocks = dom_blocks or last_blocks or extract_code_blocks_from_markdown(latest_text)
                            logger.info(
                                f"ChatGPT response extracted: strategy={last_strategy}, "
                                f"chars={len(latest_text)}, blocks={len(blocks)}, "
                                f"has_final={has_final}, has_copy={has_copy}, saw_generating={saw_generating}"
                            )
                            self._last_submitted_signature = None
                            return ChatGPTResponse(
                                success=True,
                                prompt_sent=prompt,
                                response_text=latest_text,
                                code_blocks=blocks,
                                page_state=current_state,
                                elapsed_seconds=round(time.monotonic() - t0, 2),
                                prompt_submitted=True,
                                extraction_strategy=last_strategy,
                            )

            page.wait_for_timeout(poll_interval_ms)

        # Post-deadline extraction retries without resubmitting
        for retry_idx in range(1, 4):
            snap = self._extract_turns(page)
            turns = snap.get("turns") or []
            if turns:
                latest = turns[-1]
                txt = (latest.get("text") or "").strip()
                key = (latest.get("turnKey") or "").strip()
                if baseline_key and key:
                    is_same_baseline = (key == baseline_key) and (snap["count"] <= before_count)
                else:
                    is_same_baseline = (snap["count"] <= before_count) and (
                        bool(baseline_text) and txt == baseline_text
                    )
                is_new = (not is_same_baseline) and (
                    snap["count"] > before_count
                    or (bool(key) and key != baseline_key)
                    or (bool(txt) and txt != baseline_text)
                )
                if is_new and txt and txt != prompt.strip() and self.detect_page_state(page) != ChatGPTPageState.GENERATING:
                    blocks = latest.get("blocks") or extract_code_blocks_from_markdown(txt)
                    logger.info(f"ChatGPT response recovered on post-deadline extraction retry #{retry_idx}")
                    self._last_submitted_signature = None
                    return ChatGPTResponse(
                        success=True,
                        prompt_sent=prompt,
                        response_text=txt,
                        code_blocks=blocks,
                        page_state=self.detect_page_state(page),
                        elapsed_seconds=round(time.monotonic() - t0, 2),
                        prompt_submitted=True,
                        extraction_strategy=snap["strategy"],
                    )
            page.wait_for_timeout(500)

        final_state = self.detect_page_state(page)
        final_snap = self._extract_turns(page)
        logger.error(
            f"ChatGPT response timeout after {timeout_seconds:.0f}s: "
            f"state={final_state.value}, strategy={final_snap['strategy']}, "
            f"before_count={before_count}, current_count={final_snap['count']}, "
            f"last_text_len={len(last_text)}"
        )
        return ChatGPTResponse(
            success=False,
            prompt_sent=prompt,
            response_text=last_text,
            code_blocks=last_blocks or extract_code_blocks_from_markdown(last_text),
            page_state=final_state,
            elapsed_seconds=round(time.monotonic() - t0, 2),
            prompt_submitted=prompt_submitted,
            extraction_strategy=final_snap["strategy"],
            error_message=(
                f"Timed out waiting for ChatGPT response after {timeout_seconds:.0f}s "
                f"(state={final_state.value}, strategy={final_snap['strategy']}, "
                f"turns={before_count}->{final_snap['count']})."
            ),
        )

    def clear_submission_guard(self) -> None:
        """Reset duplicate-submission signature (e.g., when user manually resets conversation)."""
        self._last_submitted_signature = None
        self._last_before_count = 0

    def close_session(self) -> None:
        """Close Playwright resources cleanly (leaving user CDP Chrome running)."""
        try:
            if not self._attached_via_cdp and self._context is not None:
                self._context.close()
        except Exception:
            pass
        try:
            if not self._attached_via_cdp and self._browser is not None:
                self._browser.close()
        except Exception:
            pass
        try:
            if self._playwright is not None:
                self._playwright.stop()
        except Exception:
            pass
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None
        self._attached_via_cdp = False
        self._last_submitted_signature = None

    @staticmethod
    def _locate_composer(page: Any) -> Any | None:
        """Locate the main ChatGPT prompt composer, explicitly excluding writing-block editors."""
        for sel in _COMPOSER_SELECTORS:
            try:
                loc = page.locator(sel)
                cnt = loc.count()
                for idx in range(cnt):
                    candidate = loc.nth(idx)
                    if candidate.is_visible():
                        return candidate
            except Exception:
                continue

        # Generic fallback: visible textbox/textarea NOT inside a writing block and NOT 'Start writing'
        try:
            loc = page.locator('div[contenteditable="true"][role="textbox"], textarea')
            cnt = loc.count()
            for idx in range(cnt):
                candidate = loc.nth(idx)
                if not candidate.is_visible():
                    continue
                aria = (candidate.get_attribute("aria-label") or "").lower()
                in_writing = candidate.evaluate(
                    "el => Boolean(el.closest('[data-testid=\"chatgpt-writing-block\"]'))"
                )
                if in_writing or "start writing" in aria:
                    continue
                return candidate
        except Exception:
            pass
        return None

    @staticmethod
    def _locate_first_visible(page: Any, selectors: tuple[str, ...]) -> Any | None:
        for sel in selectors:
            try:
                loc = page.locator(sel)
                if loc.count() > 0 and loc.first.is_visible():
                    return loc.first
            except Exception:
                continue
        return None

    @staticmethod
    def _extract_turns(page: Any) -> dict[str, Any]:
        """Extract assistant turns via multi-strategy DOM evaluation."""
        try:
            data = page.evaluate(_EXTRACT_ASSISTANT_TURNS_JS)
            if isinstance(data, dict):
                return data
        except Exception as exc:
            logger.debug(f"_extract_turns evaluate failed: {exc}")
        return {"count": 0, "strategy": "error", "turns": []}
