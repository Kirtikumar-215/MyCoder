"""Real Windows UI Automation (pywinauto) adapter for Antigravity IDE & Agent Chat."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import py_compile
import re
import subprocess
import threading
import time
from typing import Any, Callable
import uuid

import psutil

from automation.engine import ExecutionController
from config.settings import (
    ANTIGRAVITY_EXECUTION_TIMEOUT_SECONDS,
    ANTIGRAVITY_POLL_INTERVAL_SECONDS,
    ANTIGRAVITY_RESPONSE_EXTRACTION_TIMEOUT_SECONDS,
    ANTIGRAVITY_UI_POLL_TIMEOUT_SECONDS,
)
from computer.detector import AntigravityDetector
from core.exceptions import EmergencyStopError, SecurityViolationError
from core.logging_config import get_logger
from core.models import ComponentHealth, utc_now_iso
from security.guardrails import PathValidator, SafetyPolicy


logger = get_logger("computer.antigravity")

_WM_GETOBJECT = 0x003D
_OBJID_CLIENT = 0xFFFFFFFC

_UI_CHROME_NOISE = frozenset({
    "copy",
    "good response",
    "bad response",
    "fork conversation",
    "review",
    "undo to this point",
    "expand message",
    "load older messages",
    "response actions",
    "conversation log",
    "add context",
    "record voice memo",
    "toggle sidebar",
    "search conversations",
    "more actions",
    "new conversation",
    "toggle side panel",
})


@dataclass(slots=True)
class IDEWindowInfo:
    """Metadata for a discovered Antigravity IDE top-level window."""

    handle: int
    title: str
    class_name: str
    pid: int
    matches_workspace: bool = False


@dataclass(slots=True)
class IDEControlSnapshot:
    """Bounded UIA control inventory for an Antigravity IDE window."""

    window_title: str
    handle: int
    is_visible: bool
    is_enabled: bool
    agent_panel_open: bool = False
    has_message_input: bool = False
    is_agent_working: bool = False
    control_counts: dict[str, int] = field(default_factory=dict)
    sample_labels: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AntigravityAgentResponse:
    """Actual response & execution context collected from Antigravity IDE Agent Chat."""

    success: bool
    prompt_sent: str
    window_title: str = ""
    window_handle: int | None = None
    response_text: str = ""
    changed_summary: str = ""
    completion_detected: bool = False
    elapsed_seconds: float = 0.0
    needs_user_action: bool = False
    error_message: str = ""
    execution_id: str = ""
    prompt_submitted: bool = False
    still_working: bool = False
    response_extraction_timed_out: bool = False
    started_at: str = ""
    workspace_changes_detected: list[str] = field(default_factory=list)
    progress_events: int = 0


@dataclass(slots=True)
class IDEApplyResult:
    """Result of saving/checking workspace artifacts and opening in Antigravity IDE."""

    success: bool
    workspace_path: str
    window_handle: int | None = None
    window_title: str = ""
    written_files: list[str] = field(default_factory=list)
    opened_in_ide: bool = False
    syntax_errors: list[str] = field(default_factory=list)
    error_message: str = ""


class AntigravityDesktopAdapter:
    """Windows UI Automation adapter for Antigravity IDE and its Agent Chat."""

    def __init__(
        self,
        detector: AntigravityDetector,
        path_validator: PathValidator | None = None,
    ) -> None:
        self._detector = detector
        self._path_validator = path_validator or PathValidator()
        self._exec_lock = threading.RLock()
        self._active_executions: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _ws_key(workspace_path: str) -> str:
        return str(Path(workspace_path).resolve(strict=False)).lower()

    @staticmethod
    def _prompt_fingerprint(prompt: str) -> str:
        normalized = " ".join((prompt or "").split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]

    def is_execution_active(self, workspace_path: str) -> bool:
        """Return True if an active Antigravity execution is currently registered for workspace."""
        key = self._ws_key(workspace_path)
        with self._exec_lock:
            rec = self._active_executions.get(key)
            return bool(rec and rec.get("active"))

    def get_active_execution(self, workspace_path: str) -> dict[str, Any] | None:
        """Return metadata for active execution on workspace, if any."""
        key = self._ws_key(workspace_path)
        with self._exec_lock:
            rec = self._active_executions.get(key)
            return dict(rec) if rec and rec.get("active") else None

    def _clear_active_execution(self, workspace_path: str, execution_id: str) -> None:
        key = self._ws_key(workspace_path)
        with self._exec_lock:
            rec = self._active_executions.get(key)
            if rec and rec.get("execution_id") == execution_id:
                rec["active"] = False
                self._active_executions.pop(key, None)

    @staticmethod
    def _is_process_alive(pid: int | None) -> bool:
        if not pid:
            return False
        try:
            proc = psutil.Process(int(pid))
            return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
        except Exception:
            return False

    @staticmethod
    def _snapshot_workspace(workspace_path: str) -> dict[str, tuple[float, int]]:
        """Return relative file -> (mtime, size) snapshot to detect live workspace activity."""
        root = Path(workspace_path)
        if not root.exists():
            return {}
        snap: dict[str, tuple[float, int]] = {}
        skip = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
        try:
            for item in root.rglob("*"):
                if any(part in skip for part in item.parts):
                    continue
                if item.is_file():
                    try:
                        st = item.stat()
                        snap[str(item.relative_to(root))] = (st.st_mtime, st.st_size)
                    except OSError:
                        pass
                if len(snap) >= 400:
                    break
        except OSError:
            pass
        return snap

    def update_path_validator(self, validator: PathValidator) -> None:
        self._path_validator = validator

    def check_readiness(self) -> ComponentHealth:
        return self._detector.inspect_status()

    def prepare_workspace_handoff(self, workspace_path: str) -> dict[str, str]:
        """Return structured readiness metadata for diagnostics and UI status."""
        health = self.check_readiness()
        windows = self.find_windows(workspace_hint=workspace_path)
        return {
            "workspace_path": workspace_path,
            "antigravity_state": health.state.value,
            "antigravity_executable": health.executable_path or "",
            "uia_backend": "uia" if self._detector.is_uia_available() else "unavailable",
            "detected_windows": str(len(windows)),
            "active_window_title": windows[0].title if windows else "",
            "mode": "uia_agent_chat_ready",
        }

    def find_windows(self, workspace_hint: str = "") -> list[IDEWindowInfo]:
        """Discover top-level Antigravity IDE windows via Windows UI Automation."""
        if os.name != "nt":
            return []

        try:
            from pywinauto import Desktop
        except ImportError:
            return []

        ws_name = Path(workspace_hint).name.lower() if workspace_hint else ""
        matches: list[IDEWindowInfo] = []

        try:
            for win in Desktop(backend="uia").windows():
                try:
                    title = (win.window_text() or "").strip()
                    pid = int(win.process_id())
                    proc_name = ""
                    try:
                        proc_name = psutil.Process(pid).name().lower()
                    except Exception:
                        pass

                    if "antigravity" in title.lower() or "antigravity" in proc_name:
                        matches.append(
                            IDEWindowInfo(
                                handle=int(win.handle),
                                title=title,
                                class_name=str(win.class_name() or ""),
                                pid=pid,
                                matches_workspace=bool(ws_name and ws_name in title.lower()),
                            )
                        )
                except Exception:
                    continue
        except Exception as exc:
            logger.warning(f"UIA window enumeration error: {exc}")

        matches.sort(key=lambda item: item.matches_workspace, reverse=True)
        return matches

    def wake_uia_accessibility(self, handle: int) -> None:
        """Send WM_GETOBJECT(OBJID_CLIENT) so Chromium/Electron exposes deep UIA elements."""
        if os.name != "nt":
            return
        try:
            ctypes.windll.user32.SendMessageTimeoutW(
                handle, _WM_GETOBJECT, 0, _OBJID_CLIENT, 2, 1000, None
            )
            time.sleep(0.35)
        except Exception:
            pass

    def _connect_window(self, handle: int):
        from pywinauto import Application

        app = Application(backend="uia").connect(handle=handle, timeout=5.0)
        return app.window(handle=handle)

    def attach_or_launch(
        self,
        workspace_path: str,
        *,
        launch_if_missing: bool = True,
        timeout_seconds: float = 20.0,
    ) -> IDEWindowInfo | None:
        """Attach to a workspace-matching Antigravity IDE window or launch one via CLI."""
        resolved_ws = self._path_validator.validate_path(workspace_path, must_exist=False)
        existing = self.find_windows(workspace_hint=str(resolved_ws))
        matched = [w for w in existing if w.matches_workspace]
        if matched:
            return matched[0]

        if not launch_if_missing:
            return existing[0] if existing else None

        exe = self._detector.find_executable()
        if exe is None:
            logger.warning("Cannot launch Antigravity IDE: executable not found.")
            return existing[0] if existing else None

        cli_cmd = exe.parent / "bin" / "antigravity-ide.cmd"
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            if cli_cmd.exists():
                subprocess.Popen(
                    ["cmd.exe", "/c", str(cli_cmd), "--new-window", str(resolved_ws)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    creationflags=creation_flags,
                    close_fds=True,
                )
            else:
                subprocess.Popen(
                    [str(exe), "--new-window", "--force-renderer-accessibility", str(resolved_ws)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    close_fds=True,
                )
        except OSError as exc:
            logger.error(f"Failed to launch Antigravity IDE: {exc}")
            return existing[0] if existing else None

        deadline = time.monotonic() + max(3.0, timeout_seconds)
        while time.monotonic() < deadline:
            found = self.find_windows(workspace_hint=str(resolved_ws))
            ws_matched = [w for w in found if w.matches_workspace]
            if ws_matched:
                return ws_matched[0]
            time.sleep(0.5)
        found = self.find_windows(workspace_hint=str(resolved_ws))
        return found[0] if found else None

    def focus_window(self, handle: int) -> bool:
        """Bring the specified Antigravity IDE window into foreground focus safely."""
        if os.name != "nt":
            return False
        try:
            win = self._connect_window(handle)
            if win.is_minimized():
                win.restore()
            win.set_focus()
            return True
        except Exception as exc:
            logger.warning(f"Failed focusing Antigravity window {hex(handle)}: {exc}")
            return False

    def find_agent_document(self, handle: int, *, open_if_closed: bool = True) -> Any | None:
        """Locate the Antigravity IDE Agent Chat UIA document (`active-frame` / `Agent`)."""
        if os.name != "nt":
            return None
        self.wake_uia_accessibility(handle)
        win = self._connect_window(handle)

        doc = self._search_agent_doc_bfs(win)
        if doc is not None or not open_if_closed:
            return doc

        # Try toggling the Agent panel via UIA CheckBox 'Toggle Agent (Ctrl+Alt+B)'
        toggle = self._find_descendant_bfs(
            win,
            predicate=lambda n: n.friendly_class_name() == "CheckBox"
            and "toggle agent" in (n.window_text() or "").lower(),
            max_nodes=350,
        )
        if toggle is not None:
            try:
                toggle.click_input()
                time.sleep(0.8)
                self.wake_uia_accessibility(handle)
                doc = self._search_agent_doc_bfs(win)
                if doc is not None:
                    return doc
            except Exception:
                pass

        # Keyboard shortcut fallback only when window is confirmed focused
        if self.focus_window(handle):
            try:
                from pywinauto.keyboard import send_keys

                send_keys("^%b")
                time.sleep(0.8)
                self.wake_uia_accessibility(handle)
                return self._search_agent_doc_bfs(win)
            except Exception:
                pass
        return None

    def find_message_input(self, agent_doc: Any) -> Any | None:
        """Locate the Antigravity Agent Chat input control (`ComboBox 'Message input'`)."""
        return self._find_descendant_bfs(
            agent_doc,
            predicate=lambda n: (
                n.friendly_class_name() in ("ComboBox", "Edit", "Document")
                and "message input" in (n.window_text() or "").lower()
            ),
            max_nodes=1500,
        )

    def is_agent_working(self, agent_doc: Any) -> bool:
        """Return True while Antigravity Agent Chat displays Cancel/Stop, working status, or running tasks."""
        indicator = self._find_descendant_bfs(
            agent_doc,
            predicate=lambda n: (
                (
                    n.friendly_class_name() == "Button"
                    and any(
                        tok in (n.window_text() or "").lower()
                        for tok in ("cancel (ctrl+d)", "stop", "cancel")
                    )
                    and n.is_visible()
                )
                or (
                    n.friendly_class_name() in ("Static", "Button", "Text")
                    and (
                        (n.window_text() or "").strip().lower() in ("agent working", "generating")
                        or bool(re.match(r"^\d+\s+tasks?\s+running$", (n.window_text() or "").strip(), re.IGNORECASE))
                    )
                    and n.is_visible()
                )
            ),
            max_nodes=1500,
        )
        return indicator is not None

    def start_new_conversation(self, agent_doc: Any) -> bool:
        """Click the 'New Conversation' button in Antigravity Agent Chat if visible."""
        btn = self._find_descendant_bfs(
            agent_doc,
            predicate=lambda n: (
                n.friendly_class_name() == "Button"
                and (n.window_text() or "").strip().lower() == "new conversation"
                and n.is_enabled()
            ),
            max_nodes=250,
        )
        if btn is None:
            return False
        try:
            btn.invoke()
            time.sleep(0.5)
            return True
        except Exception:
            try:
                btn.click_input()
                time.sleep(0.5)
                return True
            except Exception:
                return False

    def collect_latest_agent_response(
        self,
        agent_doc: Any,
        *,
        prefer_copy_button: bool = False,
    ) -> tuple[str, str]:
        """Extract the complete latest assistant response text and changed-file summary from UIA."""
        texts: list[str] = []
        changed_summary = ""
        last_agent_idx = -1
        copy_buttons: list[Any] = []

        q = [agent_doc]
        visited = 0
        while q and visited < 1800:
            node = q.pop(0)
            visited += 1
            try:
                ct = node.friendly_class_name()
                txt = (node.window_text() or "").strip()
                if txt and ct in ("Static", "Button", "ListItem"):
                    lower = txt.lower()
                    if lower == "agent said":
                        last_agent_idx = len(texts)
                    elif lower == "you said":
                        pass
                    elif "files changed" in lower or "file changed" in lower:
                        changed_summary = txt
                    elif ct == "Button" and lower == "copy":
                        copy_buttons.append(node)
                    elif lower not in _UI_CHROME_NOISE and not lower.startswith("select model"):
                        texts.append(txt)
                for ch in node.children()[:80]:
                    q.append(ch)
            except Exception:
                continue

        if last_agent_idx >= 0:
            relevant = texts[last_agent_idx:]
        else:
            relevant = texts[-40:]

        # Deduplicate adjacent identical strings produced by nested UIA labels
        deduped: list[str] = []
        for item in relevant:
            if not deduped or deduped[-1] != item:
                deduped.append(item)
        uia_text = "\n".join(deduped).strip()

        # Optional Copy-button fallback if UIA text looks truncated and Copy is available
        if prefer_copy_button and copy_buttons:
            copied = self._try_read_via_copy_button(copy_buttons[-1])
            if copied and len(copied) > len(uia_text):
                return copied, changed_summary

        return uia_text, changed_summary

    @staticmethod
    def _try_read_via_copy_button(copy_btn: Any) -> str:
        """Click an assistant-turn Copy button while preserving the user's clipboard."""
        try:
            import pyperclip
        except ImportError:
            return ""
        prev_clip = ""
        try:
            prev_clip = pyperclip.paste()
        except Exception:
            prev_clip = ""
        try:
            pyperclip.copy("")
            try:
                copy_btn.invoke()
            except Exception:
                copy_btn.click_input()
            time.sleep(0.2)
            copied = (pyperclip.paste() or "").strip()
            return copied
        except Exception:
            return ""
        finally:
            try:
                pyperclip.copy(prev_clip)
            except Exception:
                pass

    def inspect_window_controls(self, handle: int, max_elements: int = 80) -> IDEControlSnapshot | None:
        """Safely inspect UIA controls including Antigravity Agent Chat readiness."""
        if os.name != "nt":
            return None
        try:
            self.wake_uia_accessibility(handle)
            win = self._connect_window(handle)
            title = str(win.window_text() or "")
            is_vis = bool(win.is_visible())
            is_en = bool(win.is_enabled())

            counts: dict[str, int] = {}
            labels: list[str] = []
            q: list[tuple[Any, int]] = [(win, 0)]
            visited = 0
            while q and visited < max_elements:
                ctrl, depth = q.pop(0)
                visited += 1
                try:
                    ctype = str(ctrl.friendly_class_name() or "Control")
                    counts[ctype] = counts.get(ctype, 0) + 1
                    txt = str(ctrl.window_text() or "").strip()
                    if txt and txt not in labels and len(labels) < 15:
                        labels.append(txt[:80])
                    if depth < 12:
                        for sub in ctrl.children()[:20]:
                            q.append((sub, depth + 1))
                except Exception:
                    continue

            agent_doc = self._search_agent_doc_bfs(win)
            for _ in range(3):
                if agent_doc is not None:
                    break
                time.sleep(0.6)
                self.wake_uia_accessibility(handle)
                win = self._connect_window(handle)
                agent_doc = self._search_agent_doc_bfs(win)

            has_input = False
            working = False
            if agent_doc is not None:
                has_input = self.find_message_input(agent_doc) is not None
                working = self.is_agent_working(agent_doc)

            return IDEControlSnapshot(
                window_title=title,
                handle=handle,
                is_visible=is_vis,
                is_enabled=is_en,
                agent_panel_open=agent_doc is not None,
                has_message_input=has_input,
                is_agent_working=working,
                control_counts=counts,
                sample_labels=labels,
            )
        except Exception as exc:
            logger.warning(f"UIA control inspection failed for {hex(handle)}: {exc}")
            return None

    def submit_agent_prompt(
        self,
        *,
        workspace_path: str,
        prompt: str,
        timeout_seconds: float = float(ANTIGRAVITY_EXECUTION_TIMEOUT_SECONDS),
        poll_interval_seconds: float = ANTIGRAVITY_POLL_INTERVAL_SECONDS,
        ui_poll_timeout_seconds: float = ANTIGRAVITY_UI_POLL_TIMEOUT_SECONDS,
        extraction_timeout_seconds: float = ANTIGRAVITY_RESPONSE_EXTRACTION_TIMEOUT_SECONDS,
        max_extension_seconds: int = 300,
        overall_deadline: float | None = None,
        new_conversation: bool = True,
        launch_if_missing: bool = True,
        controller: ExecutionController | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_heartbeat: Callable[[dict[str, Any]], None] | None = None,
    ) -> AntigravityAgentResponse:
        """Submit a prompt once to Antigravity IDE Agent Chat and monitor via heartbeats until done."""
        started_monotonic = time.monotonic()
        started_at = utc_now_iso()
        SafetyPolicy.assert_no_credential_extraction(prompt)
        SafetyPolicy.assert_not_destructive(prompt, user_approved=False)

        ws_key = self._ws_key(workspace_path)
        prompt_fp = self._prompt_fingerprint(prompt)

        # Duplicate / active-execution guard: never start a second execution while one is running
        with self._exec_lock:
            existing = self._active_executions.get(ws_key)
            if existing and existing.get("active"):
                return AntigravityAgentResponse(
                    success=False,
                    prompt_sent=prompt,
                    execution_id=str(existing.get("execution_id", "")),
                    started_at=str(existing.get("started_at", "")),
                    prompt_submitted=False,
                    still_working=True,
                    needs_user_action=True,
                    error_message=(
                        f"Active Antigravity execution '{existing.get('execution_id')}' is still running; "
                        "duplicate prompt submission rejected."
                    ),
                )

        win_info = self.attach_or_launch(
            workspace_path,
            launch_if_missing=launch_if_missing,
            timeout_seconds=max(10.0, ui_poll_timeout_seconds),
        )
        if win_info is None:
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                needs_user_action=True,
                error_message="Antigravity IDE window was not found and could not be launched.",
            )

        if not self.focus_window(win_info.handle):
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                window_title=win_info.title,
                window_handle=win_info.handle,
                needs_user_action=True,
                error_message="Could not focus Antigravity IDE window.",
            )

        agent_doc = None
        ready_deadline = time.monotonic() + max(6.0, ui_poll_timeout_seconds)
        attempt = 0
        while time.monotonic() < ready_deadline:
            agent_doc = self.find_agent_document(win_info.handle, open_if_closed=(attempt == 0))
            if agent_doc is not None and (
                self.find_message_input(agent_doc) is not None or self.is_agent_working(agent_doc)
            ):
                break
            attempt += 1
            time.sleep(0.8)

        if agent_doc is None:
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                window_title=win_info.title,
                window_handle=win_info.handle,
                needs_user_action=True,
                error_message=(
                    "Could not locate Antigravity Agent Chat UIA panel ('active-frame'). "
                    "Ensure Antigravity IDE is open with Agent panel visible (Ctrl+Alt+B)."
                ),
            )

        # Check live IDE state BEFORE touching conversation or submitting!
        if self.is_agent_working(agent_doc):
            logger.warning("Antigravity Agent Chat is already active; refusing duplicate submission and attaching monitor.")
            exec_id = uuid.uuid4().hex[:12]
            return self.wait_for_agent_completion(
                win_info=win_info,
                workspace_path=workspace_path,
                prompt=prompt,
                execution_id=exec_id,
                started_at=started_at,
                started_monotonic=started_monotonic,
                before_resp_text="",
                before_ws_snap=self._snapshot_workspace(workspace_path),
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
                extraction_timeout_seconds=extraction_timeout_seconds,
                max_extension_seconds=max_extension_seconds,
                overall_deadline=overall_deadline,
                controller=controller,
                on_progress=on_progress,
                on_heartbeat=on_heartbeat,
                prompt_submitted=False,
            )

        if new_conversation:
            self.start_new_conversation(agent_doc)

        msg_input = None
        before_resp_text = ""
        input_deadline = time.monotonic() + max(5.0, min(ui_poll_timeout_seconds, 12.0))
        while time.monotonic() < input_deadline:
            agent_doc = self.find_agent_document(win_info.handle, open_if_closed=False) or agent_doc
            before_resp_text, _ = self.collect_latest_agent_response(agent_doc)
            msg_input = self.find_message_input(agent_doc)
            if msg_input is not None:
                break
            time.sleep(0.7)

        if msg_input is None:
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                window_title=win_info.title,
                window_handle=win_info.handle,
                needs_user_action=True,
                error_message="Located Antigravity Agent panel, but 'Message input' control was not found.",
            )

        exec_id = uuid.uuid4().hex[:12]
        before_ws_snap = self._snapshot_workspace(workspace_path)
        with self._exec_lock:
            self._active_executions[ws_key] = {
                "execution_id": exec_id,
                "prompt_fp": prompt_fp,
                "started_at": started_at,
                "started_monotonic": started_monotonic,
                "window_handle": win_info.handle,
                "pid": win_info.pid,
                "active": True,
            }

        submitted_ok = self._dispatch_prompt_via_uia(win_info, agent_doc, msg_input, prompt)
        if not submitted_ok[0]:
            self._clear_active_execution(workspace_path, exec_id)
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                execution_id=exec_id,
                started_at=started_at,
                prompt_submitted=False,
                window_title=win_info.title,
                window_handle=win_info.handle,
                elapsed_seconds=round(time.monotonic() - started_monotonic, 2),
                error_message=submitted_ok[1],
            )

        logger.info(
            f"Submitted Antigravity prompt once (execution_id={exec_id}, fp={prompt_fp}, timeout={timeout_seconds:.0f}s, poll={poll_interval_seconds:.1f}s)."
        )
        return self.wait_for_agent_completion(
            win_info=win_info,
            workspace_path=workspace_path,
            prompt=prompt,
            execution_id=exec_id,
            started_at=started_at,
            started_monotonic=started_monotonic,
            before_resp_text=before_resp_text,
            before_ws_snap=before_ws_snap,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            extraction_timeout_seconds=extraction_timeout_seconds,
            max_extension_seconds=max_extension_seconds,
            overall_deadline=overall_deadline,
            controller=controller,
            on_progress=on_progress,
            on_heartbeat=on_heartbeat,
            prompt_submitted=True,
        )

    def _dispatch_prompt_via_uia(
        self,
        win_info: IDEWindowInfo,
        agent_doc: Any,
        msg_input: Any,
        prompt: str,
    ) -> tuple[bool, str]:
        """Paste and submit prompt into Antigravity Agent Chat once, preserving clipboard."""
        import pyperclip
        from pywinauto.keyboard import send_keys

        prev_clip = ""
        try:
            prev_clip = pyperclip.paste()
        except Exception:
            prev_clip = ""

        try:
            self.focus_window(win_info.handle)
            msg_input.click_input()
            time.sleep(0.15)
            pyperclip.copy(prompt)
            send_keys("^a^v")
            time.sleep(0.25)

            send_btn = self._find_descendant_bfs(
                agent_doc,
                predicate=lambda n: (
                    n.friendly_class_name() == "Button"
                    and (n.window_text() or "").strip().lower() in ("send", "submit", "send message")
                    and n.is_enabled()
                    and n.is_visible()
                ),
                max_nodes=400,
            )
            if send_btn is not None:
                send_btn.click_input()
            else:
                send_keys("{ENTER}")
            return True, ""
        except Exception as exc:
            return False, f"Failed submitting prompt into Antigravity Agent Chat: {exc}"
        finally:
            try:
                pyperclip.copy(prev_clip)
            except Exception:
                pass

    def wait_for_agent_completion(
        self,
        *,
        win_info: IDEWindowInfo,
        workspace_path: str,
        prompt: str,
        execution_id: str,
        started_at: str,
        started_monotonic: float,
        before_resp_text: str,
        before_ws_snap: dict[str, tuple[float, int]],
        timeout_seconds: float = float(ANTIGRAVITY_EXECUTION_TIMEOUT_SECONDS),
        poll_interval_seconds: float = ANTIGRAVITY_POLL_INTERVAL_SECONDS,
        extraction_timeout_seconds: float = ANTIGRAVITY_RESPONSE_EXTRACTION_TIMEOUT_SECONDS,
        max_extension_seconds: int = 300,
        overall_deadline: float | None = None,
        controller: ExecutionController | None = None,
        on_progress: Callable[[str], None] | None = None,
        on_heartbeat: Callable[[dict[str, Any]], None] | None = None,
        prompt_submitted: bool = True,
    ) -> AntigravityAgentResponse:
        """Heartbeat-poll Antigravity until genuine completion without premature termination."""
        base_timeout = max(0.5, float(timeout_seconds))
        effective_deadline = started_monotonic + base_timeout
        max_deadline = effective_deadline + max(0.0, float(max_extension_seconds))
        if overall_deadline is not None:
            effective_deadline = min(effective_deadline, overall_deadline)
            max_deadline = min(max_deadline, overall_deadline)

        # Keep responsive polling for fast unit tests when timeout < 10s; otherwise use configured 3-5s heartbeat
        poll_sleep = (
            min(float(poll_interval_seconds), max(0.05, base_timeout / 10.0))
            if base_timeout < 10.0
            else max(1.0, float(poll_interval_seconds))
        )
        required_idle_ticks = 2 if poll_sleep >= 2.0 else 3

        saw_working = False
        idle_ticks = 0
        last_snapshot = before_resp_text
        last_changed_summary = ""
        last_ws_snap = dict(before_ws_snap)
        last_progress_time = started_monotonic
        progress_events = 0
        consecutive_uia_errors = 0
        extended_notified = False
        doc_now: Any = None

        try:
            while True:
                if controller is not None:
                    controller.checkpoint(poll_interval=0.1)

                now = time.monotonic()
                if now >= effective_deadline:
                    recent_progress = (now - last_progress_time) <= max(30.0, poll_sleep * 4.0)
                    active_or_progressing = saw_working and (idle_ticks == 0 or recent_progress)
                    if active_or_progressing and now < max_deadline:
                        effective_deadline = min(
                            max_deadline,
                            now + max(60.0, min(180.0, max_deadline - now)),
                        )
                        if not extended_notified:
                            extended_notified = True
                            logger.info(
                                f"Antigravity execution {execution_id} still active near {base_timeout:.0f}s timeout; extending wait smoothly."
                            )
                    else:
                        break

                time.sleep(poll_sleep)
                if controller is not None:
                    controller.checkpoint(poll_interval=0.1)

                now = time.monotonic()
                working = False
                resp_now = last_snapshot
                changed = last_changed_summary
                ws_snap_now = self._snapshot_workspace(workspace_path)
                disk_changes = sorted(
                    rel for rel, sig in ws_snap_now.items() if before_ws_snap.get(rel) != sig
                )

                try:
                    if hasattr(self, "_connect_window") and win_info.handle:
                        connected = self._connect_window(win_info.handle)
                        doc_now = self._search_agent_doc_bfs(connected) or doc_now
                    if doc_now is not None:
                        working = self.is_agent_working(doc_now)
                        resp_now, changed = self.collect_latest_agent_response(doc_now)
                    consecutive_uia_errors = 0
                except EmergencyStopError:
                    raise
                except Exception as exc:
                    consecutive_uia_errors += 1
                    alive = self._is_process_alive(win_info.pid)
                    logger.warning(
                        f"Temporary UIA polling failure ({consecutive_uia_errors}/6, pid_alive={alive}) "
                        f"for execution {execution_id}; NOT resubmitting: {exc}"
                    )
                    if not alive:
                        return AntigravityAgentResponse(
                            success=False,
                            prompt_sent=prompt,
                            execution_id=execution_id,
                            started_at=started_at,
                            prompt_submitted=prompt_submitted,
                            still_working=False,
                            needs_user_action=True,
                            window_title=win_info.title,
                            window_handle=win_info.handle,
                            response_text=last_snapshot,
                            workspace_changes_detected=disk_changes,
                            progress_events=progress_events,
                            elapsed_seconds=round(now - started_monotonic, 2),
                            error_message="Antigravity IDE process exited or closed before execution completed.",
                        )
                    if consecutive_uia_errors >= 6 and ws_snap_now == last_ws_snap:
                        return AntigravityAgentResponse(
                            success=False,
                            prompt_sent=prompt,
                            execution_id=execution_id,
                            started_at=started_at,
                            prompt_submitted=prompt_submitted,
                            still_working=False,
                            needs_user_action=True,
                            window_title=win_info.title,
                            window_handle=win_info.handle,
                            response_text=last_snapshot,
                            workspace_changes_detected=disk_changes,
                            progress_events=progress_events,
                            elapsed_seconds=round(now - started_monotonic, 2),
                            error_message=(
                                "Antigravity IDE UI Automation remained unreachable across 6 consecutive checks "
                                "(paused safely without resubmitting)."
                            ),
                        )
                    if ws_snap_now != last_ws_snap:
                        last_ws_snap = ws_snap_now
                        last_progress_time = now
                        progress_events += 1
                    continue

                made_progress = (
                    working
                    or (resp_now != last_snapshot)
                    or (changed != last_changed_summary)
                    or (ws_snap_now != last_ws_snap)
                )
                if made_progress:
                    last_progress_time = now
                    progress_events += 1

                if resp_now and resp_now != last_snapshot:
                    if on_progress:
                        delta = resp_now[len(last_snapshot):] if resp_now.startswith(last_snapshot) else ""
                        if delta:
                            on_progress(delta)
                    last_snapshot = resp_now
                if changed:
                    last_changed_summary = changed
                if ws_snap_now != last_ws_snap:
                    last_ws_snap = ws_snap_now

                if on_heartbeat:
                    on_heartbeat(
                        {
                            "execution_id": execution_id,
                            "started_at": started_at,
                            "elapsed_seconds": round(now - started_monotonic, 1),
                            "timeout_seconds": int(round(base_timeout)),
                            "is_working": working,
                            "progress_events": progress_events,
                            "changed_files": disk_changes,
                            "status_text": (
                                "Antigravity is working — waiting for completion."
                                if working
                                else "Monitoring Antigravity completion state..."
                            ),
                        }
                    )

                if working:
                    saw_working = True
                    idle_ticks = 0
                    continue

                has_new_output = bool(resp_now and resp_now != before_resp_text)
                if saw_working or has_new_output or disk_changes:
                    idle_ticks += 1
                    if idle_ticks >= required_idle_ticks:
                        return self.collect_execution_result(
                            doc=doc_now,
                            win_info=win_info,
                            workspace_path=workspace_path,
                            prompt=prompt,
                            execution_id=execution_id,
                            started_at=started_at,
                            started_monotonic=started_monotonic,
                            fallback_text=last_snapshot or resp_now,
                            fallback_changed=last_changed_summary or changed,
                            disk_changes=disk_changes,
                            progress_events=progress_events,
                            extraction_timeout_seconds=extraction_timeout_seconds,
                            prompt_submitted=prompt_submitted,
                        )
                elif (now - started_monotonic) > max(8.0, poll_sleep * 2) and has_new_output:
                    return self.collect_execution_result(
                        doc=doc_now,
                        win_info=win_info,
                        workspace_path=workspace_path,
                        prompt=prompt,
                        execution_id=execution_id,
                        started_at=started_at,
                        started_monotonic=started_monotonic,
                        fallback_text=last_snapshot or resp_now,
                        fallback_changed=last_changed_summary or changed,
                        disk_changes=disk_changes,
                        progress_events=progress_events,
                        extraction_timeout_seconds=extraction_timeout_seconds,
                        prompt_submitted=prompt_submitted,
                    )

            still_busy = False
            try:
                if doc_now is not None:
                    still_busy = self.is_agent_working(doc_now)
            except Exception:
                still_busy = saw_working and idle_ticks == 0

            disk_changes = sorted(
                rel for rel, sig in self._snapshot_workspace(workspace_path).items()
                if before_ws_snap.get(rel) != sig
            )
            elapsed = round(time.monotonic() - started_monotonic, 2)
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                execution_id=execution_id,
                started_at=started_at,
                prompt_submitted=prompt_submitted,
                still_working=still_busy,
                needs_user_action=True,
                window_title=win_info.title,
                window_handle=win_info.handle,
                response_text=last_snapshot,
                changed_summary=last_changed_summary,
                workspace_changes_detected=disk_changes,
                progress_events=progress_events,
                elapsed_seconds=elapsed,
                error_message=(
                    f"Antigravity is still working after reaching execution wait limit ({elapsed:.0f}s); "
                    "paused safely without terminating or resubmitting."
                    if still_busy
                    else f"Antigravity execution exceeded wait limit ({elapsed:.0f}s) without a completion signal."
                ),
            )
        finally:
            self._clear_active_execution(workspace_path, execution_id)

    def collect_execution_result(
        self,
        *,
        doc: Any,
        win_info: IDEWindowInfo,
        workspace_path: str,
        prompt: str,
        execution_id: str,
        started_at: str,
        started_monotonic: float,
        fallback_text: str = "",
        fallback_changed: str = "",
        disk_changes: list[str] | None = None,
        progress_events: int = 0,
        extraction_timeout_seconds: float = ANTIGRAVITY_RESPONSE_EXTRACTION_TIMEOUT_SECONDS,
        prompt_submitted: bool = True,
    ) -> AntigravityAgentResponse:
        """Extract final response within a dedicated bounded timeout (never triggers resubmission)."""
        extract_deadline = time.monotonic() + max(1.0, float(extraction_timeout_seconds))
        full_text = ""
        full_changed = ""
        timed_out = False

        while time.monotonic() < extract_deadline:
            try:
                if doc is not None:
                    full_text, full_changed = self.collect_latest_agent_response(
                        doc, prefer_copy_button=True
                    )
                if full_text:
                    break
            except Exception as exc:
                logger.warning(f"Retrying Antigravity response extraction after transient error: {exc}")
            time.sleep(0.2)
        else:
            timed_out = not bool(full_text)

        resolved_text = full_text or fallback_text
        resolved_changed = full_changed or fallback_changed
        elapsed = round(time.monotonic() - started_monotonic, 2)

        if timed_out and not resolved_text and not disk_changes:
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                execution_id=execution_id,
                started_at=started_at,
                prompt_submitted=prompt_submitted,
                still_working=False,
                response_extraction_timed_out=True,
                needs_user_action=True,
                window_title=win_info.title,
                window_handle=win_info.handle,
                elapsed_seconds=elapsed,
                progress_events=progress_events,
                error_message=(
                    f"Antigravity completed but response extraction timed out after {extraction_timeout_seconds:.0f}s "
                    "(prompt was NOT re-submitted)."
                ),
            )

        return AntigravityAgentResponse(
            success=True,
            prompt_sent=prompt,
            execution_id=execution_id,
            started_at=started_at,
            prompt_submitted=prompt_submitted,
            still_working=False,
            response_extraction_timed_out=timed_out,
            window_title=win_info.title,
            window_handle=win_info.handle,
            response_text=resolved_text or "(Antigravity completed with workspace changes detected.)",
            changed_summary=resolved_changed,
            workspace_changes_detected=list(disk_changes or []),
            progress_events=progress_events,
            completion_detected=True,
            elapsed_seconds=elapsed,
        )

    def open_file_in_ide(self, handle: int | None, file_path: Path) -> bool:
        """Open a validated workspace file inside Antigravity IDE."""
        exe = self._detector.find_executable()
        if exe is not None:
            try:
                subprocess.Popen(
                    [str(exe), "--reuse-window", str(file_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    close_fds=True,
                )
                if handle is not None:
                    self.focus_window(handle)
                return True
            except OSError as exc:
                logger.warning(f"IDE CLI reuse-window open failed: {exc}")
        return False

    def apply_generated_artifacts(
        self,
        *,
        workspace_path: str,
        task_id: str,
        code_blocks: list[dict[str, str]],
        summary_markdown: str,
        open_in_ide: bool = True,
        launch_if_missing: bool = False,
    ) -> IDEApplyResult:
        """Utility to persist audit artifacts safely under workspace/.mycoder_runs/<task_id>/."""
        try:
            ws_root = self._path_validator.validate_path(workspace_path, must_exist=False)
            SafetyPolicy.assert_no_credential_extraction(summary_markdown)
        except SecurityViolationError as exc:
            return IDEApplyResult(
                success=False,
                workspace_path=workspace_path,
                error_message=str(exc),
            )

        out_dir = self._path_validator.validate_path(
            ws_root / ".mycoder_runs" / task_id[:8],
            must_exist=False,
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        written: list[str] = []
        syntax_errors: list[str] = []

        plan_file = out_dir / "chatgpt_response.md"
        plan_file.write_text(summary_markdown or "", encoding="utf-8")
        written.append(str(plan_file))

        ext_map = {
            "python": ".py",
            "py": ".py",
            "javascript": ".js",
            "js": ".js",
            "typescript": ".ts",
            "ts": ".ts",
            "json": ".json",
            "powershell": ".ps1",
            "ps1": ".ps1",
            "html": ".html",
            "css": ".css",
        }
        for idx, block in enumerate(code_blocks, start=1):
            lang = (block.get("language") or "txt").lower()
            code = block.get("code") or ""
            if not code.strip():
                continue
            ext = ext_map.get(lang, ".txt")
            target_file = out_dir / f"snippet_{idx}{ext}"
            target_file.write_text(code + "\n", encoding="utf-8")
            written.append(str(target_file))

            if ext == ".py":
                try:
                    py_compile.compile(str(target_file), doraise=True)
                except py_compile.PyCompileError as exc:
                    syntax_errors.append(f"{target_file.name}: {exc.msg}")

        win_info = self.attach_or_launch(
            str(ws_root),
            launch_if_missing=launch_if_missing,
            timeout_seconds=15.0,
        )
        opened = False
        if open_in_ide and win_info is not None:
            target_to_open = Path(written[-1]) if len(written) > 1 else plan_file
            opened = self.open_file_in_ide(win_info.handle, target_to_open)

        return IDEApplyResult(
            success=len(syntax_errors) == 0,
            workspace_path=str(ws_root),
            window_handle=win_info.handle if win_info else None,
            window_title=win_info.title if win_info else "",
            written_files=written,
            opened_in_ide=opened,
            syntax_errors=syntax_errors,
            error_message="; ".join(syntax_errors) if syntax_errors else "",
        )

    @staticmethod
    def _search_agent_doc_bfs(root: Any) -> Any | None:
        return AntigravityDesktopAdapter._find_descendant_bfs(
            root,
            predicate=lambda n: (
                n.friendly_class_name() == "Document"
                and (
                    (n.window_text() or "").strip() == "Agent"
                    or (getattr(n.element_info, "automation_id", "") or "") == "active-frame"
                )
            ),
            max_nodes=1200,
        )

    @staticmethod
    def _find_descendant_bfs(
        root: Any,
        predicate: Callable[[Any], bool],
        max_nodes: int = 450,
    ) -> Any | None:
        q = [root]
        visited = 0
        while q and visited < max_nodes:
            node = q.pop(0)
            visited += 1
            try:
                if predicate(node):
                    return node
                for ch in node.children()[:45]:
                    q.append(ch)
            except Exception:
                continue
        return None
