"""High-level autonomous workflow orchestrator across Ollama, Chrome/ChatGPT, and Antigravity IDE."""

from __future__ import annotations

import time
from typing import Callable

from ai.diagnostics import OllamaDiagnosticService
from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from ai.ollama_service import OllamaServiceManager
from ai.reasoning import LocalReasoningEngine
from automation.engine import ExecutionController, run_with_retries
from browser.chatgpt_adapter import ChatGPTBrowserAdapter, ChatGPTResponse
from browser.detector import ChromeDetector
from computer.antigravity_adapter import AntigravityDesktopAdapter
from computer.detector import AntigravityDetector
from config.manager import ConfigManager
from core.exceptions import EmergencyStopError, OllamaError, TaskExecutionError
from core.logging_config import get_logger
from core.models import AutomationStage, TaskRecord, TaskStatus, utc_now_iso
from core.task_manager import TaskManager
from core.verifier import VerificationStatus, WorkspaceVerifier
from notifications.service import NotificationService


logger = get_logger("orchestrator.workflow")


class WorkflowOrchestrator:
    """Coordinates a task through MY CODER's autonomous local AI, browser, and IDE stages."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        task_manager: TaskManager,
        ollama_client: OllamaClient,
        model_discovery: ModelDiscoveryService,
        chrome_detector: ChromeDetector,
        antigravity_detector: AntigravityDetector,
        notification_service: NotificationService,
        ollama_service: OllamaServiceManager | None = None,
        browser_adapter: ChatGPTBrowserAdapter | None = None,
        ide_adapter: AntigravityDesktopAdapter | None = None,
        controller: ExecutionController | None = None,
    ) -> None:
        self._config_manager = config_manager
        self._task_manager = task_manager
        self._ollama_client = ollama_client
        self._model_discovery = model_discovery
        self._ollama_service = ollama_service or OllamaServiceManager(ollama_client, model_discovery)
        self._chrome_detector = chrome_detector
        self._antigravity_detector = antigravity_detector
        self._browser_adapter = browser_adapter or ChatGPTBrowserAdapter(chrome_detector)
        self._ide_adapter = ide_adapter or AntigravityDesktopAdapter(
            antigravity_detector,
            path_validator=config_manager.path_validator,
        )
        self._reasoning = LocalReasoningEngine(ollama_client)
        self._diagnostics = OllamaDiagnosticService(ollama_client)
        self._notifications = notification_service
        self._controller = controller or ExecutionController()

    def _record_checkpoint(self, task: TaskRecord, action: str, **details: object) -> None:
        cp_list = list(task.metadata.get("execution_checkpoints") or [])
        cp_list.append({"action": action, "timestamp": utc_now_iso(), **details})
        task.metadata["execution_checkpoints"] = cp_list[-30:]
        self._task_manager.save_task(task)

    @property
    def controller(self) -> ExecutionController:
        return self._controller

    def execute_task(
        self,
        task: TaskRecord,
        *,
        on_output_chunk: Callable[[str], None] | None = None,
        on_stage_changed: Callable[[AutomationStage, str], None] | None = None,
    ) -> TaskRecord:
        """Execute a task through initialization, Ollama planning, browser ChatGPT, and Antigravity IDE."""
        cfg = self._config_manager.config
        self._controller.reset(timeout_seconds=cfg.task_timeout_seconds)

        def emit(text: str) -> None:
            if on_output_chunk:
                on_output_chunk(text)

        def enter_stage(stage: AutomationStage, msg: str) -> None:
            self._controller.checkpoint()
            self._task_manager.update_stage(task, stage, msg)
            if on_stage_changed:
                on_stage_changed(stage, msg)

        try:
            if task.status in (TaskStatus.PENDING, TaskStatus.QUEUED, TaskStatus.FAILED):
                self._task_manager.transition_task(
                    task,
                    TaskStatus.RUNNING,
                    stage=AutomationStage.INITIALIZING,
                    reason="Task execution started",
                )

            # Stage 1: Initialization & Path Validation
            enter_stage(AutomationStage.INITIALIZING, "Validating task workspace and safety policies...")
            self._config_manager.path_validator.validate_path(task.workspace_path, must_exist=False)
            emit(f"[MY CODER] Initialized task: {task.title}\n")
            emit(f"[Workspace] {task.workspace_path}\n\n")

            # Stage 2: Environment Readiness & Safe Bounded Ollama Startup
            enter_stage(AutomationStage.VALIDATING_ENVIRONMENT, "Checking Ollama, Chrome, and Antigravity IDE...")
            snapshot, startup = self._ollama_service.inspect_with_optional_autostart(
                auto_start=cfg.auto_start_ollama,
                preferred_model=task.model_name or cfg.selected_model,
                startup_timeout_seconds=cfg.ollama_startup_timeout_seconds,
                should_cancel=lambda: self._controller.is_stopped,
            )
            if startup and startup.started_by_mycoder:
                if startup.is_running:
                    emit(f"[Ollama] Started local Ollama v{startup.version} in {startup.elapsed_seconds}s.\n")
                else:
                    emit(f"[Ollama] Bounded auto-start did not complete: {startup.error_message}\n")

            chrome_health = self._chrome_detector.inspect_status()
            ag_health = self._antigravity_detector.inspect_status()

            emit(f"[Environment] Ollama: {'RUNNING v' + snapshot.version if snapshot.is_running else 'OFFLINE'}\n")
            emit(f"[Environment] Chrome: {chrome_health.state.value.upper()} - {chrome_health.detail}\n")
            emit(f"[Environment] Antigravity: {ag_health.state.value.upper()} - {ag_health.detail}\n\n")

            selected_model = task.model_name or cfg.selected_model or snapshot.recommended_model
            if selected_model and not task.model_name:
                task.model_name = selected_model
                self._task_manager.save_task(task)

            # Stage 3: Local Ollama Planning
            enter_stage(AutomationStage.PLANNING_WITH_OLLAMA, f"Reasoning with local Ollama ({selected_model or 'none'})...")
            plan_buffer: list[str] = []

            if snapshot.is_running and selected_model:
                def _run_plan() -> str:
                    chunks: list[str] = []
                    for token in self._reasoning.stream_task_plan(
                        model=selected_model,
                        task_title=task.title,
                        task_prompt=task.prompt,
                        workspace_path=task.workspace_path,
                        should_cancel=lambda: self._controller.is_stopped,
                    ):
                        self._controller.checkpoint()
                        chunks.append(token)
                        emit(token)
                    return "".join(chunks)

                def _on_retry(attempt: int, exc: Exception) -> None:
                    task.retry_count = attempt
                    self._task_manager.save_task(task)
                    self._task_manager.log_task(
                        task.id,
                        "WARNING",
                        "orchestrator",
                        AutomationStage.PLANNING_WITH_OLLAMA.value,
                        f"Retrying Ollama planning ({attempt}/{task.max_retries}): {exc}",
                    )
                    emit(f"\n[Retry {attempt}/{task.max_retries}] {exc}\n")

                try:
                    plan_text = run_with_retries(
                        _run_plan,
                        max_retries=task.max_retries,
                        controller=self._controller,
                        on_retry=_on_retry,
                    )
                    plan_buffer.append(plan_text)
                except OllamaError as exc:
                    if not cfg.dry_run_mode:
                        raise TaskExecutionError(str(exc)) from exc
                    fallback_note = (
                        f"\n[Diagnostic Fallback] Ollama error encountered ({exc}). "
                        "Continuing in diagnostic mode.\n"
                    )
                    plan_buffer.append(fallback_note)
                    emit(fallback_note)
            else:
                if not cfg.dry_run_mode:
                    raise TaskExecutionError(
                        snapshot.recommendation_reason or "Ollama is unavailable or no suitable model is installed."
                    )
                diag_msg = (
                    "[Diagnostic Mode] Ollama is offline or no local model is installed yet.\n"
                    f"Recommendation: {snapshot.recommendation_reason}\n"
                    "Continuing in diagnostic mode.\n"
                )
                plan_buffer.append(diag_msg)
                emit(diag_msg)

            plan_text = "".join(plan_buffer).strip()

            # Diagnostic Mode vs Live Autonomous Loop
            if cfg.dry_run_mode:
                enter_stage(AutomationStage.BROWSER_AUTOMATION, "Checking Chrome / ChatGPT readiness (Diagnostic Mode)...")
                browser_meta = self._browser_adapter.prepare_session_metadata(task.prompt)
                task.metadata["browser_handoff"] = browser_meta
                emit(f"\n\n[Diagnostic - Chrome/ChatGPT] {browser_meta}\n")
                time.sleep(0.05)
                self._controller.checkpoint()

                enter_stage(AutomationStage.IDE_AUTOMATION, "Checking Antigravity IDE readiness (Diagnostic Mode)...")
                ide_meta = self._ide_adapter.prepare_workspace_handoff(task.workspace_path)
                task.metadata["ide_handoff"] = ide_meta
                emit(f"[Diagnostic - Antigravity IDE] {ide_meta}\n")
                time.sleep(0.05)
                self._controller.checkpoint()

                enter_stage(AutomationStage.VERIFYING_OUTPUT, "Verifying diagnostic execution...")
                verification_summary = plan_text or "Diagnostic foundation verification completed."
            else:
                verification_summary = self._run_autonomous_loop(
                    task=task,
                    selected_model=selected_model,
                    plan_text=plan_text,
                    browser_timeout=cfg.browser_timeout_seconds,
                    max_iterations=cfg.max_autonomous_iterations,
                    emit=emit,
                    enter_stage=enter_stage,
                )

            enter_stage(AutomationStage.FINALIZING, "Finalizing task record and persistence...")
            task.result_summary = verification_summary[:2500] if verification_summary else "Task completed."
            self._task_manager.save_task(task)

            self._task_manager.transition_task(
                task,
                TaskStatus.COMPLETED,
                stage=AutomationStage.COMPLETED,
                reason="Task completed successfully",
            )
            emit("\n[MY CODER] Task completed.\n")
            self._notifications.notify(
                "MY CODER - Task Completed",
                f"Finished: {task.title}",
            )
            return task

        except EmergencyStopError as exc:
            self._task_manager.transition_task(
                task,
                TaskStatus.STOPPED,
                stage=AutomationStage.EMERGENCY_STOPPED,
                reason=str(exc),
                error_message=str(exc),
            )
            emit(f"\n[EMERGENCY STOP] {exc}\n")
            self._notifications.notify("MY CODER - Emergency Stop", f"Stopped: {task.title}")
            return task

        except Exception as exc:
            diag = self._diagnostics.build_failure_report(
                error_text=str(exc),
                cwd=task.workspace_path,
            )
            task.metadata["last_failure_diagnosis"] = {
                "category": diag.category.value,
                "signature": diag.signature,
                "summary": diag.summary,
            }
            self._task_manager.transition_task(
                task,
                TaskStatus.FAILED,
                stage=AutomationStage.FAILED,
                reason="Execution failed",
                error_message=str(exc),
            )
            emit(f"\n[ERROR] ({diag.category.value}) {exc}\n")
            self._notifications.notify("MY CODER - Task Failed", f"{task.title}: {exc}")
            return task

    def _run_autonomous_loop(
        self,
        *,
        task: TaskRecord,
        selected_model: str,
        plan_text: str,
        browser_timeout: float,
        max_iterations: int,
        emit: Callable[[str], None],
        enter_stage: Callable[[AutomationStage, str], None],
    ) -> str:
        """Execute the real Ollama -> ChatGPT Browser -> Antigravity Agent Chat -> ChatGPT Review loop."""
        cfg = self._config_manager.config
        feedback = ""
        final_summary = plan_text
        latest_ag_prompt = ""

        try:
            for iteration in range(1, max_iterations + 1):
                self._controller.checkpoint()
                emit(f"\n=== Autonomous Iteration {iteration}/{max_iterations} ===\n")

                # 1. Browser stage: obtain development prompt from ChatGPT in Chrome
                enter_stage(
                    AutomationStage.BROWSER_AUTOMATION,
                    f"Requesting development prompt from ChatGPT in Chrome (iteration {iteration}/{max_iterations})...",
                )
                self._record_checkpoint(task, "before_browser", iteration=iteration)
                session_info = self._browser_adapter.start_session(headless=False)
                emit(
                    f"[Browser] Session mode={session_info.mode}, "
                    f"state={session_info.page_state.value}, url={session_info.page_url}\n"
                )

                if not latest_ag_prompt:
                    chatgpt_prompt = self._reasoning.craft_chatgpt_prompt(
                        model=selected_model,
                        task_title=task.title,
                        task_prompt=task.prompt,
                        plan_text=plan_text,
                        feedback=feedback,
                    )
                    chatgpt_resp: ChatGPTResponse = self._submit_or_wait_user_gate(
                        task=task,
                        prompt=chatgpt_prompt,
                        timeout_seconds=browser_timeout,
                        emit=emit,
                    )
                    if not chatgpt_resp.success:
                        raise TaskExecutionError(
                            chatgpt_resp.error_message or "ChatGPT browser prompt submission failed."
                        )

                    emit(
                        f"\n[Browser] Received ChatGPT development prompt ({len(chatgpt_resp.response_text)} chars, "
                        f"strategy={chatgpt_resp.extraction_strategy or 'default'}).\n"
                    )
                    latest_ag_prompt = self._reasoning.extract_antigravity_prompt(
                        model=selected_model,
                        task_prompt=task.prompt,
                        chatgpt_response=chatgpt_resp.response_text,
                        code_blocks=chatgpt_resp.code_blocks,
                    )
                else:
                    chatgpt_resp = ChatGPTResponse(
                        success=True,
                        prompt_sent="(from previous review)",
                        response_text=latest_ag_prompt,
                    )

                task.metadata["browser_handoff"] = {
                    "mode": session_info.mode,
                    "url": session_info.page_url,
                    "code_blocks": len(chatgpt_resp.code_blocks),
                    "response_chars": len(chatgpt_resp.response_text),
                    "extraction_strategy": chatgpt_resp.extraction_strategy,
                    "elapsed_seconds": chatgpt_resp.elapsed_seconds,
                }

                # 2. Desktop IDE stage: submit prompt to real Antigravity Agent Chat via Windows UIA
                enter_stage(
                    AutomationStage.IDE_AUTOMATION,
                    f"Automating Antigravity Agent Chat via UIA (iteration {iteration}/{max_iterations}, timeout={cfg.antigravity_execution_timeout_seconds}s)...",
                )
                self._record_checkpoint(task, "before_antigravity", iteration=iteration)
                before_ws_snap = self._snapshot_workspace_files(task.workspace_path)
                ag_resp = self._submit_antigravity_or_wait_user_gate(
                    task=task,
                    prompt=latest_ag_prompt,
                    timeout_seconds=float(cfg.antigravity_execution_timeout_seconds),
                    poll_interval_seconds=float(cfg.antigravity_poll_interval_seconds),
                    extraction_timeout_seconds=float(cfg.antigravity_response_extraction_timeout_seconds),
                    emit=emit,
                )
                if not ag_resp.success:
                    raise TaskExecutionError(
                        ag_resp.error_message or "Antigravity Agent Chat execution failed."
                    )

                after_ws_snap = self._snapshot_workspace_files(task.workspace_path)
                workspace_changes = sorted(
                    rel for rel, mtime in after_ws_snap.items()
                    if before_ws_snap.get(rel) != mtime
                )
                self._record_checkpoint(
                    task,
                    "after_antigravity",
                    iteration=iteration,
                    execution_id=ag_resp.execution_id,
                    changed_files=workspace_changes,
                )

                emit(
                    f"\n[Antigravity Agent] Completed in {ag_resp.elapsed_seconds}s "
                    f"(changes={ag_resp.changed_summary or 'none'}, disk_changes={workspace_changes}, "
                    f"chars={len(ag_resp.response_text)}).\n"
                )
                task.metadata["ide_handoff"] = {
                    "window_title": ag_resp.window_title,
                    "completion_detected": ag_resp.completion_detected,
                    "changed_summary": ag_resp.changed_summary,
                    "workspace_changes": workspace_changes,
                    "elapsed_seconds": ag_resp.elapsed_seconds,
                    "response_chars": len(ag_resp.response_text),
                }

                # 3. Return Antigravity's actual output back to ChatGPT for review
                enter_stage(
                    AutomationStage.VERIFYING_OUTPUT,
                    f"Returning Antigravity result to ChatGPT for review (iteration {iteration}/{max_iterations})...",
                )
                review_prompt = self._reasoning.build_chatgpt_review_prompt(
                    task_title=task.title,
                    task_prompt=task.prompt,
                    antigravity_response=ag_resp.response_text,
                    changed_summary=ag_resp.changed_summary,
                    workspace_changes=workspace_changes,
                )
                review_resp: ChatGPTResponse = self._submit_or_wait_user_gate(
                    task=task,
                    prompt=review_prompt,
                    timeout_seconds=browser_timeout,
                    emit=emit,
                )
                if not review_resp.success:
                    raise TaskExecutionError(
                        review_resp.error_message or "ChatGPT review step failed."
                    )

                is_complete, decision_note = self._reasoning.assess_review_decision(
                    model=selected_model,
                    chatgpt_review=review_resp.response_text,
                )
                emit(f"\n[Advisory Review Decision] complete={is_complete} | {decision_note[:240]}\n")

                # Mandatory deterministic local verification gate (ChatGPT/Ollama verdict alone cannot mark COMPLETED)
                ver_report = WorkspaceVerifier.verify_workspace(
                    task.workspace_path,
                    changed_files=workspace_changes,
                    require_tests=True,
                )
                if not ver_report.passed and ver_report.status != VerificationStatus.NOT_VERIFIED:
                    # Attempt bounded local Ollama diagnose -> minimal patch -> deterministic re-verify
                    emit(f"[Deterministic Verification] {ver_report.summary} — running bounded Ollama self-repair...\n")
                    repair = self._diagnostics.attempt_bounded_workspace_repair(
                        workspace_path=task.workspace_path,
                        model=selected_model,
                        initial_error=ver_report.summary,
                        max_attempts_per_signature=cfg.max_repeated_identical_failures,
                        on_event=lambda msg: emit(f"[Repair] {msg}\n"),
                    )
                    if repair.verification is not None:
                        ver_report = repair.verification

                task.metadata["deterministic_verification"] = {
                    "status": ver_report.status.value,
                    "passed": ver_report.passed,
                    "ecosystem": ver_report.ecosystem,
                    "test_files_found": ver_report.test_files_found,
                    "summary": ver_report.summary,
                }
                self._record_checkpoint(
                    task,
                    "after_verification",
                    iteration=iteration,
                    verification_status=ver_report.status.value,
                    passed=ver_report.passed,
                )
                emit(f"[Deterministic Verification] status={ver_report.status.value} passed={ver_report.passed} | {ver_report.summary}\n")

                final_summary = (
                    f"Iterations: {iteration}/{max_iterations}\n"
                    f"Antigravity Window: {ag_resp.window_title}\n"
                    f"Changes: {ag_resp.changed_summary or 'Reported in Agent output'}\n"
                    f"Deterministic Verification ({ver_report.status.value}): {ver_report.summary}\n\n"
                    f"ChatGPT Review:\n{review_resp.response_text[:1200]}\n\n"
                    f"Antigravity Output:\n{ag_resp.response_text[:1000]}"
                )

                if ver_report.passed and ver_report.status == VerificationStatus.PASSED and is_complete:
                    return final_summary

                if is_complete and not (ver_report.passed and ver_report.status == VerificationStatus.PASSED):
                    feedback = (
                        f"Advisory review claimed COMPLETE, but local deterministic verification reported "
                        f"{ver_report.status.value}: {ver_report.summary}"
                    )
                    emit(f"[Gate Blocked] {feedback}\n")
                else:
                    feedback = review_resp.response_text

                latest_ag_prompt = self._reasoning.extract_antigravity_prompt(
                    model=selected_model,
                    task_prompt=task.prompt,
                    chatgpt_response=feedback,
                    code_blocks=review_resp.code_blocks,
                )

            raise TaskExecutionError(
                f"Task failed deterministic verification or review after {max_iterations} iteration(s): {feedback[:300]}"
            )
        finally:
            try:
                self._browser_adapter.close_session()
            except Exception as close_exc:
                logger.warning(f"Ignoring browser cleanup error so original outcome is preserved: {close_exc}")

    @staticmethod
    def _snapshot_workspace_files(workspace_path: str) -> dict[str, float]:
        """Collect relative file paths and mtimes inside workspace (excluding caches) for diff checks."""
        from pathlib import Path

        root = Path(workspace_path)
        if not root.exists():
            return {}
        snap: dict[str, float] = {}
        skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
        try:
            for item in root.rglob("*"):
                if any(part in skip_dirs for part in item.parts):
                    continue
                if item.is_file():
                    try:
                        rel = str(item.relative_to(root))
                        snap[rel] = item.stat().st_mtime
                    except OSError:
                        pass
                if len(snap) >= 500:
                    break
        except OSError:
            pass
        return snap

    def _submit_antigravity_or_wait_user_gate(
        self,
        *,
        task: TaskRecord,
        prompt: str,
        timeout_seconds: float,
        poll_interval_seconds: float = 5.0,
        extraction_timeout_seconds: float = 45.0,
        emit: Callable[[str], None],
    ):
        """Submit prompt once into Antigravity Agent Chat; never duplicate an active or submitted run."""
        while True:
            resp = self._ide_adapter.submit_agent_prompt(
                workspace_path=task.workspace_path,
                prompt=prompt,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
                extraction_timeout_seconds=extraction_timeout_seconds,
                new_conversation=True,
                launch_if_missing=True,
                controller=self._controller,
                on_progress=emit,
            )
            if not resp.needs_user_action:
                return resp

            emit(f"\n[USER ACTION REQUIRED - ANTIGRAVITY IDE] {resp.error_message}\n")
            self._notifications.notify("MY CODER - Antigravity Attention Needed", resp.error_message)
            self._controller.pause()
            if task.status == TaskStatus.RUNNING:
                self._task_manager.transition_task(
                    task,
                    TaskStatus.PAUSED,
                    stage=AutomationStage.PAUSED,
                    reason=resp.error_message,
                )
            self._controller.checkpoint()
            if task.status == TaskStatus.PAUSED:
                self._task_manager.transition_task(
                    task,
                    TaskStatus.RUNNING,
                    stage=AutomationStage.IDE_AUTOMATION,
                    reason="User resumed Antigravity automation",
                )
            if resp.prompt_submitted or resp.still_working:
                return resp

    def _submit_or_wait_user_gate(
        self,
        *,
        task: TaskRecord,
        prompt: str,
        timeout_seconds: float,
        emit: Callable[[str], None],
    ) -> ChatGPTResponse:
        """Submit prompt to ChatGPT safely; retry extraction without resubmitting if already sent."""
        attempts_left = max(1, task.max_retries + 1)
        prompt_already_sent = False
        last_resp: ChatGPTResponse | None = None

        while attempts_left > 0:
            attempts_left -= 1
            if not prompt_already_sent:
                resp = self._browser_adapter.submit_prompt(
                    prompt,
                    timeout_seconds=timeout_seconds,
                    controller=self._controller,
                    on_progress=emit,
                )
                prompt_already_sent = resp.prompt_submitted
            else:
                emit("\n[Browser] Retrying ChatGPT response extraction without re-submitting prompt...\n")
                resp = self._browser_adapter.extract_latest_response(
                    prompt=prompt,
                    before_count=getattr(self._browser_adapter, "_last_before_count", 0),
                    timeout_seconds=min(30.0, timeout_seconds),
                    controller=self._controller,
                    on_progress=emit,
                    prompt_submitted=True,
                )

            last_resp = resp
            if resp.success:
                return resp

            if resp.needs_user_action:
                # Pause cleanly and notify user — never bypass login/CAPTCHA/rate-limit gates
                emit(f"\n[USER ACTION REQUIRED] {resp.error_message}\n")
                self._notifications.notify("MY CODER - Action Required in Chrome", resp.error_message)
                self._controller.pause()
                if task.status == TaskStatus.RUNNING:
                    self._task_manager.transition_task(
                        task,
                        TaskStatus.PAUSED,
                        stage=AutomationStage.PAUSED,
                        reason=resp.error_message,
                    )
                self._controller.checkpoint()
                if task.status == TaskStatus.PAUSED:
                    self._task_manager.transition_task(
                        task,
                        TaskStatus.RUNNING,
                        stage=AutomationStage.BROWSER_AUTOMATION,
                        reason="User resumed after Chrome gate",
                    )
                # Give user-gate another full attempt after resuming
                attempts_left = max(attempts_left, 1)
                continue

        assert last_resp is not None
        return last_resp
