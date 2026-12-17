"""Persistent autonomous multi-phase project orchestrator (ChatGPT <-> Antigravity <-> Ollama)."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Callable

from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from ai.ollama_service import OllamaServiceManager
from ai.project_protocol import (
    ParsedProjectDirective,
    build_initial_project_plan_prompt,
    build_phase_review_and_next_prompt,
    parse_chatgpt_directive,
)
from ai.supervisor import OllamaSupervisor
from automation.engine import ExecutionController
from browser.chatgpt_adapter import ChatGPTBrowserAdapter, ChatGPTResponse
from browser.detector import ChromeDetector
from computer.antigravity_adapter import (
    AntigravityAgentResponse,
    AntigravityDesktopAdapter,
    IDEWindowInfo,
)
from computer.detector import AntigravityDetector
from config.manager import ConfigManager
from config.settings import (
    ANTIGRAVITY_MAX_EXECUTION_TIMEOUT_SECONDS,
    ANTIGRAVITY_MIN_EXECUTION_TIMEOUT_SECONDS,
)
from core.exceptions import EmergencyStopError, MyCoderError, TaskExecutionError
from core.logging_config import get_logger
from core.models import (
    PhaseStatus,
    ProjectPhaseRecord,
    ProjectRecord,
    ProjectStatus,
    utc_now_iso,
)
from database.repositories import ProjectRepository
from notifications.service import NotificationService
from security.guardrails import SafetyPolicy


logger = get_logger("orchestrator.project")


class MultiPhaseProjectOrchestrator:
    """Orchestrates complete multi-phase software projects across ChatGPT, Antigravity, and Ollama."""

    def __init__(
        self,
        *,
        config_manager: ConfigManager,
        project_repo: ProjectRepository,
        ollama_client: OllamaClient,
        model_discovery: ModelDiscoveryService,
        ollama_service: OllamaServiceManager,
        chrome_detector: ChromeDetector,
        antigravity_detector: AntigravityDetector,
        browser_adapter: ChatGPTBrowserAdapter,
        ide_adapter: AntigravityDesktopAdapter,
        notification_service: NotificationService,
        controller: ExecutionController | None = None,
    ) -> None:
        self._config_manager = config_manager
        self._project_repo = project_repo
        self._ollama_client = ollama_client
        self._model_discovery = model_discovery
        self._ollama_service = ollama_service
        self._chrome_detector = chrome_detector
        self._antigravity_detector = antigravity_detector
        self._browser_adapter = browser_adapter
        self._ide_adapter = ide_adapter
        self._supervisor = OllamaSupervisor(ollama_client)
        self._notifications = notification_service
        self._controller = controller or ExecutionController()
        self._submitted_executions: dict[str, dict[str, object]] = {}

    @property
    def controller(self) -> ExecutionController:
        return self._controller

    def create_project(
        self,
        *,
        name: str,
        prompt: str,
        workspace_path: str,
        model_name: str = "",
    ) -> ProjectRecord:
        """Validate inputs and persist a new ProjectRecord."""
        clean_name = name.strip()
        clean_prompt = prompt.strip()
        if not clean_name:
            raise MyCoderError("Project name cannot be empty.")
        if not clean_prompt:
            raise MyCoderError("Project prompt cannot be empty.")

        SafetyPolicy.assert_no_credential_extraction(clean_prompt)
        SafetyPolicy.assert_not_destructive(clean_prompt, user_approved=False)

        resolved_ws = self._config_manager.path_validator.validate_path(
            workspace_path,
            must_exist=False,
        )
        project = ProjectRecord(
            name=clean_name,
            original_prompt=clean_prompt,
            workspace_path=str(resolved_ws),
            model_name=model_name.strip(),
        )
        self._project_repo.create_project(project)
        logger.info(f"Created project '{project.name}' ({project.id})")
        return project

    def list_projects(self, limit: int = 50) -> list[ProjectRecord]:
        return self._project_repo.list_projects(limit=limit)

    def get_project(self, project_id: str) -> ProjectRecord | None:
        return self._project_repo.get_project(project_id)

    def get_phases(self, project_id: str) -> list[ProjectPhaseRecord]:
        return self._project_repo.get_phases(project_id)

    def cancel_project(self, project: ProjectRecord) -> ProjectRecord:
        self._controller.emergency_stop()
        project.status = ProjectStatus.CANCELLED
        project.current_app = "Idle"
        project.updated_at = utc_now_iso()
        self._project_repo.update_project(project)
        return project

    def execute_project(
        self,
        project: ProjectRecord,
        *,
        on_project_updated: Callable[[ProjectRecord], None] | None = None,
        on_phases_updated: Callable[[list[ProjectPhaseRecord]], None] | None = None,
        on_activity: Callable[[str], None] | None = None,
    ) -> ProjectRecord:
        """Run or resume a full autonomous multi-phase project until verified completion or bounded stop."""
        cfg = self._config_manager.config
        self._controller.reset(timeout_seconds=cfg.project_max_execution_seconds)

        def emit_activity(msg: str) -> None:
            logger.info(msg)
            if on_activity:
                on_activity(f"[{utc_now_iso()}] {msg}")

        def save_and_emit_project() -> None:
            project.updated_at = utc_now_iso()
            self._project_repo.update_project(project)
            if on_project_updated:
                on_project_updated(project)

        def save_phase_and_emit(phase: ProjectPhaseRecord) -> None:
            phase.updated_at = utc_now_iso()
            self._project_repo.upsert_phase(phase)
            if on_phases_updated:
                on_phases_updated(self._project_repo.get_phases(project.id))

        def record_checkpoint(action: str, **details: object) -> None:
            cps = list(project.metadata.get("execution_checkpoints") or [])
            cps.append({"action": action, "timestamp": utc_now_iso(), "phase": project.current_phase, **details})
            project.metadata["execution_checkpoints"] = cps[-40:]
            save_and_emit_project()

        try:
            self._config_manager.path_validator.validate_path(project.workspace_path, must_exist=False)
            Path(project.workspace_path).mkdir(parents=True, exist_ok=True)

            is_resume = project.total_phases > 0 and project.status in (
                ProjectStatus.PAUSED,
                ProjectStatus.FAILED,
                ProjectStatus.STOPPED,
                ProjectStatus.RUNNING,
            )

            project.status = ProjectStatus.PLANNING if not is_resume else ProjectStatus.RUNNING
            if project.started_at is None:
                project.started_at = utc_now_iso()
            project.error_message = ""
            project.current_app = "Ollama"
            save_and_emit_project()

            emit_activity(
                f"{'Resuming' if is_resume else 'Starting'} autonomous project '{project.name}' "
                f"in {project.workspace_path}"
            )
            self._notifications.notify(
                "MY CODER - Project Started",
                f"Project: {project.name} ({'Resumed' if is_resume else 'Started'})",
            )

            # 1. Check/start Ollama & pick model
            snapshot, startup = self._ollama_service.inspect_with_optional_autostart(
                auto_start=cfg.auto_start_ollama,
                preferred_model=project.model_name or cfg.selected_model,
                startup_timeout_seconds=cfg.ollama_startup_timeout_seconds,
                should_cancel=lambda: self._controller.is_stopped,
            )
            if startup and startup.started_by_mycoder and startup.is_running:
                emit_activity(f"Started local Ollama v{startup.version} in {startup.elapsed_seconds}s.")

            selected_model = project.model_name or cfg.selected_model or snapshot.recommended_model
            if selected_model and project.model_name != selected_model:
                project.model_name = selected_model
                save_and_emit_project()

            # 2. Attach Chrome ChatGPT session (restoring project conversation URL on resume)
            project.current_app = "Chrome (ChatGPT)"
            project.current_chatgpt_op = "Connecting to ChatGPT browser session"
            save_and_emit_project()

            target_url = project.chatgpt_conversation_url or "https://chatgpt.com/"
            session_info = self._browser_adapter.start_session(
                headless=False,
                target_url=target_url,
                prefer_cdp=True,
            )
            if (
                not project.chatgpt_conversation_url
                and getattr(self._browser_adapter, "_page", None) is not None
                and "chatgpt.com/c/" in (self._browser_adapter._page.url or "").lower()
            ):
                # Ensure a brand new project begins on a clean chatgpt.com conversation
                self._browser_adapter._page.goto("https://chatgpt.com/", wait_until="domcontentloaded", timeout=30000)
                self._browser_adapter._page.wait_for_timeout(1500)
            elif project.chatgpt_conversation_url and getattr(self._browser_adapter, "_page", None) is not None:
                if project.chatgpt_conversation_url not in (self._browser_adapter._page.url or ""):
                    self._browser_adapter._page.goto(
                        project.chatgpt_conversation_url, wait_until="domcontentloaded", timeout=30000
                    )
                    self._browser_adapter._page.wait_for_timeout(1500)

            emit_activity(f"Connected to Chrome ({session_info.mode}): {session_info.page_url}")

            # 3. Phase 0 Planning (only if project has not been planned yet)
            existing_phases = self._project_repo.get_phases(project.id)
            if not existing_phases:
                project.status = ProjectStatus.PLANNING
                project.current_chatgpt_op = "Generating structured multi-phase project plan"
                save_and_emit_project()
                emit_activity("Requesting multi-phase project plan from ChatGPT...")

                plan_prompt = build_initial_project_plan_prompt(
                    project_id=project.id,
                    project_name=project.name,
                    user_prompt=project.original_prompt,
                    workspace_path=project.workspace_path,
                    max_phases=cfg.max_project_phases,
                )
                plan_resp = self._submit_chatgpt_resilient(
                    project=project,
                    prompt=plan_prompt,
                    timeout_seconds=cfg.browser_timeout_seconds,
                    save_cb=save_and_emit_project,
                    emit_cb=emit_activity,
                )
                if not plan_resp.success:
                    raise TaskExecutionError(plan_resp.error_message or "ChatGPT project planning failed.")

                self._capture_conversation_url(project)
                directive = self._parse_or_repair_directive(
                    project=project,
                    resp=plan_resp,
                    timeout_seconds=cfg.browser_timeout_seconds,
                    save_cb=save_and_emit_project,
                    emit_cb=emit_activity,
                )

                project.latest_chatgpt_review = plan_resp.response_text[:2500]
                project.total_phases = max(1, min(cfg.max_project_phases, directive.total_phases or len(directive.planned_phases) or 1))
                project.current_phase = max(1, directive.current_phase or 1)
                project.status = ProjectStatus.RUNNING
                save_and_emit_project()

                # Populate initial phase timeline in SQLite
                planned_map = {num: desc for num, desc in directive.planned_phases}
                for p_num in range(1, project.total_phases + 1):
                    raw_desc = planned_map.get(p_num, f"Phase {p_num}")
                    if "|" in raw_desc:
                        p_title, p_crit = [part.strip() for part in raw_desc.split("|", 1)]
                    else:
                        p_title, p_crit = raw_desc, ""

                    phase_rec = ProjectPhaseRecord(
                        project_id=project.id,
                        phase_number=p_num,
                        title=(directive.phase_title if p_num == project.current_phase and directive.phase_title else p_title),
                        objective=(directive.phase_objective if p_num == project.current_phase else ""),
                        acceptance_criteria=(directive.acceptance_criteria if p_num == project.current_phase and directive.acceptance_criteria else p_crit),
                        antigravity_prompt=(directive.antigravity_prompt if p_num == project.current_phase else ""),
                        status=PhaseStatus.PENDING,
                        max_retries=cfg.max_phase_retries,
                    )
                    save_phase_and_emit(phase_rec)

                emit_activity(
                    f"ChatGPT created {project.total_phases}-phase plan; starting Phase {project.current_phase}."
                )
            else:
                project.status = ProjectStatus.RUNNING
                next_pending = next((p for p in existing_phases if p.status != PhaseStatus.COMPLETED), None)
                if next_pending is not None:
                    project.current_phase = next_pending.phase_number
                ws_files_count = len(self._snapshot_workspace_files(project.workspace_path))
                ide_busy = self._ide_adapter.is_execution_active(project.workspace_path)
                record_checkpoint(
                    "reconciled_on_resume",
                    ws_files_count=ws_files_count,
                    ide_active=ide_busy,
                )
                emit_activity(
                    f"Reconciled resumed project state (phase={project.current_phase}, workspace_files={ws_files_count}, ide_active={ide_busy})."
                )
                save_and_emit_project()
                if on_phases_updated:
                    on_phases_updated(existing_phases)

            # 4. Autonomous Multi-Phase Execution Loop
            seen_prompt_fps: set[str] = set()
            project_deadline = time.monotonic() + float(cfg.project_max_execution_seconds)
            antigravity_timeout = int(
                max(
                    ANTIGRAVITY_MIN_EXECUTION_TIMEOUT_SECONDS,
                    min(ANTIGRAVITY_MAX_EXECUTION_TIMEOUT_SECONDS, cfg.antigravity_execution_timeout_seconds),
                )
            )
            project.antigravity_timeout_seconds = antigravity_timeout
            project.antigravity_status_text = "Idle"
            max_loop_iterations = max(cfg.max_project_phases * (cfg.max_phase_retries + 2), 6)

            while project.current_iteration < max_loop_iterations:
                self._controller.checkpoint()
                project.current_iteration += 1
                phases = self._project_repo.get_phases(project.id)
                active_phase = next(
                    (p for p in phases if p.phase_number == project.current_phase),
                    None,
                )
                if active_phase is None:
                    active_phase = ProjectPhaseRecord(
                        project_id=project.id,
                        phase_number=project.current_phase,
                        title=f"Phase {project.current_phase}",
                        max_retries=cfg.max_phase_retries,
                    )
                    save_phase_and_emit(active_phase)

                if active_phase.status == PhaseStatus.COMPLETED:
                    # Advance to next incomplete phase if resuming cleanly
                    nxt = next((p for p in phases if p.status != PhaseStatus.COMPLETED), None)
                    if nxt is not None:
                        project.current_phase = nxt.phase_number
                        save_and_emit_project()
                        continue
                    break

                # Ensure we have an executable prompt for the current phase
                if not active_phase.antigravity_prompt.strip():
                    raise TaskExecutionError(
                        f"Phase {active_phase.phase_number} has no ANTIGRAVITY_PROMPT to execute."
                    )

                # Duplicate prompt loop protection
                if self._supervisor.detect_duplicate_prompt(active_phase.antigravity_prompt, seen_prompt_fps):
                    emit_activity(
                        f"Duplicate Antigravity prompt detected for Phase {active_phase.phase_number}; "
                        "checking repeated-failure limits."
                    )
                    sig, cnt, exceeded = self._supervisor.update_repeated_failure(
                        error_message=f"duplicate_prompt_phase_{active_phase.phase_number}",
                        last_signature=project.last_error_signature,
                        current_count=project.repeated_failure_count,
                        max_repeated=cfg.max_repeated_identical_failures,
                    )
                    project.last_error_signature = sig
                    project.repeated_failure_count = cnt
                    save_and_emit_project()
                    if exceeded:
                        raise TaskExecutionError(
                            f"Stopped to prevent infinite duplicate prompt loop on Phase {active_phase.phase_number}."
                        )
                seen_prompt_fps.add(self._supervisor.prompt_fingerprint(active_phase.antigravity_prompt))

                # Step 4A: Execute current phase in Antigravity IDE Agent Chat
                active_phase.status = PhaseStatus.RUNNING
                if active_phase.started_at is None:
                    active_phase.started_at = utc_now_iso()
                save_phase_and_emit(active_phase)

                project.current_app = "Antigravity IDE"
                project.current_antigravity_op = (
                    f"Executing Phase {active_phase.phase_number}/{project.total_phases}: {active_phase.title}"
                )
                project.current_chatgpt_op = "Waiting for Antigravity completion"
                project.antigravity_execution_id = ""
                project.antigravity_started_at = utc_now_iso()
                project.antigravity_elapsed_seconds = 0.0
                project.antigravity_is_working = True
                project.antigravity_timeout_seconds = antigravity_timeout
                project.antigravity_status_text = "Antigravity is working — waiting for completion."
                save_and_emit_project()
                emit_activity(
                    f"Sending Phase {active_phase.phase_number}/{project.total_phases} "
                    f"('{active_phase.title}') prompt to Antigravity Agent Chat "
                    f"(timeout={antigravity_timeout}s, poll={cfg.antigravity_poll_interval_seconds}s)..."
                )

                before_snap = self._snapshot_workspace_files(project.workspace_path)
                record_checkpoint(
                    "before_antigravity",
                    prompt_fp=self._supervisor.prompt_fingerprint(active_phase.antigravity_prompt),
                )
                ag_resp = self._submit_antigravity_resilient(
                    project=project,
                    phase_number=active_phase.phase_number,
                    prompt=active_phase.antigravity_prompt,
                    timeout_seconds=float(antigravity_timeout),
                    poll_interval_seconds=float(cfg.antigravity_poll_interval_seconds),
                    ui_poll_timeout_seconds=float(cfg.antigravity_ui_poll_timeout_seconds),
                    extraction_timeout_seconds=float(cfg.antigravity_response_extraction_timeout_seconds),
                    max_extension_seconds=int(cfg.antigravity_progress_extension_seconds),
                    overall_deadline=project_deadline,
                    on_project_updated=on_project_updated,
                    save_cb=save_and_emit_project,
                    emit_cb=emit_activity,
                )

                project.antigravity_execution_id = ag_resp.execution_id or project.antigravity_execution_id
                if ag_resp.started_at:
                    project.antigravity_started_at = ag_resp.started_at
                project.antigravity_elapsed_seconds = ag_resp.elapsed_seconds
                project.antigravity_is_working = ag_resp.still_working

                if not ag_resp.success:
                    project.antigravity_status_text = (
                        "Antigravity paused while still working"
                        if ag_resp.still_working
                        else (ag_resp.error_message or "Execution failed")[:160]
                    )
                    err_msg = ag_resp.error_message or f"Antigravity execution failed in Phase {active_phase.phase_number}"
                    active_phase.error_message = err_msg
                    if ag_resp.response_text:
                        active_phase.antigravity_response = ag_resp.response_text[:12000]
                        project.latest_antigravity_result = ag_resp.response_text[:3000]
                    active_phase.retry_count += 1
                    sig, cnt, exceeded = self._supervisor.update_repeated_failure(
                        error_message=err_msg,
                        last_signature=project.last_error_signature,
                        current_count=project.repeated_failure_count,
                        max_repeated=cfg.max_repeated_identical_failures,
                    )
                    project.last_error_signature = sig
                    project.repeated_failure_count = cnt
                    save_phase_and_emit(active_phase)
                    save_and_emit_project()

                    # CRITICAL: Never blindly resubmit a prompt that was already submitted to Antigravity!
                    if ag_resp.prompt_submitted or ag_resp.still_working or exceeded or active_phase.retry_count > active_phase.max_retries:
                        active_phase.status = PhaseStatus.FAILED
                        save_phase_and_emit(active_phase)
                        self._notifications.notify(
                            "MY CODER - Phase Failed",
                            f"Project {project.name}: Phase {active_phase.phase_number} halted safely ({err_msg[:120]})",
                        )
                        raise TaskExecutionError(err_msg)

                    emit_activity(
                        f"Retrying Phase {active_phase.phase_number} pre-submission setup "
                        f"({active_phase.retry_count}/{active_phase.max_retries}): {err_msg}"
                    )
                    continue

                project.antigravity_status_text = "Completed"
                project.antigravity_is_working = False

                after_snap = self._snapshot_workspace_files(project.workspace_path)
                changed_files = sorted(
                    rel for rel, mtime in after_snap.items()
                    if before_snap.get(rel) != mtime
                )
                record_checkpoint(
                    "after_antigravity",
                    execution_id=ag_resp.execution_id,
                    changed_files=changed_files,
                )

                # Step 4B: Local Ollama Supervisor Evidence Check
                project.current_app = "Ollama"
                save_and_emit_project()
                evidence = self._supervisor.verify_phase_evidence(
                    workspace_path=project.workspace_path,
                    changed_files=changed_files,
                    antigravity_response=ag_resp.response_text,
                )
                if not evidence.passed and selected_model:
                    repair = self._supervisor.diagnostics.attempt_bounded_workspace_repair(
                        workspace_path=project.workspace_path,
                        model=selected_model,
                        initial_error=evidence.summary_note,
                        max_attempts_per_signature=cfg.max_repeated_identical_failures,
                        on_event=emit_activity,
                    )
                    if repair.repaired:
                        evidence = self._supervisor.verify_phase_evidence(
                            workspace_path=project.workspace_path,
                            changed_files=changed_files,
                            antigravity_response=ag_resp.response_text,
                        )

                active_phase.antigravity_response = ag_resp.response_text[:12000]
                active_phase.changed_files = changed_files
                active_phase.verification_notes = evidence.summary_note
                project.latest_antigravity_result = ag_resp.response_text[:3000]
                save_phase_and_emit(active_phase)
                save_and_emit_project()

                emit_activity(
                    f"Antigravity finished Phase {active_phase.phase_number} in {ag_resp.elapsed_seconds}s "
                    f"(disk_changes={changed_files}, {evidence.summary_note})."
                )

                # Step 4C: Return complete Antigravity output to same ChatGPT conversation for review
                project.current_app = "Chrome (ChatGPT)"
                project.current_antigravity_op = "Idle"
                project.current_chatgpt_op = f"Reviewing Phase {active_phase.phase_number} evidence"
                save_and_emit_project()
                emit_activity(f"Returning Phase {active_phase.phase_number} result to ChatGPT for review...")

                completed_hist = self._format_completed_history(project.id)
                review_prompt = build_phase_review_and_next_prompt(
                    project_id=project.id,
                    project_name=project.name,
                    workspace_path=project.workspace_path,
                    original_prompt=project.original_prompt,
                    total_phases=project.total_phases,
                    current_phase=active_phase.phase_number,
                    phase_title=active_phase.title,
                    phase_objective=active_phase.objective,
                    acceptance_criteria=active_phase.acceptance_criteria,
                    antigravity_response=ag_resp.response_text,
                    workspace_changes=changed_files,
                    local_verification_notes=evidence.summary_note,
                    completed_phases_summary=completed_hist,
                )

                self._ensure_on_project_chat(project)
                review_resp = self._submit_chatgpt_resilient(
                    project=project,
                    prompt=review_prompt,
                    timeout_seconds=cfg.browser_timeout_seconds,
                    save_cb=save_and_emit_project,
                    emit_cb=emit_activity,
                )
                if not review_resp.success:
                    raise TaskExecutionError(
                        review_resp.error_message or f"ChatGPT review failed on Phase {active_phase.phase_number}."
                    )

                self._capture_conversation_url(project)
                directive = self._parse_or_repair_directive(
                    project=project,
                    resp=review_resp,
                    timeout_seconds=cfg.browser_timeout_seconds,
                    save_cb=save_and_emit_project,
                    emit_cb=emit_activity,
                )

                active_phase.chatgpt_review = review_resp.response_text[:4000]
                project.latest_chatgpt_review = review_resp.response_text[:2500]
                save_phase_and_emit(active_phase)
                save_and_emit_project()

                # Handle manual approval request
                if directive.next_action == "WAIT_USER_APPROVAL" or directive.project_status == "NEEDS_APPROVAL":
                    msg = f"Manual approval required after Phase {active_phase.phase_number}: {directive.phase_objective or directive.raw_text[:200]}"
                    emit_activity(msg)
                    self._notifications.notify("MY CODER - Manual Approval Required", msg)
                    self._pause_project_for_user(project, save_and_emit_project)
                    continue

                # Handle Phase Retry / Corrective Phase
                if (
                    directive.next_action == "RETRY_PHASE"
                    or directive.phase_status in ("NEEDS_WORK", "FAILED")
                ):
                    active_phase.retry_count += 1
                    err_reason = f"Phase {active_phase.phase_number} needs correction ({directive.phase_status})"
                    sig, cnt, exceeded = self._supervisor.update_repeated_failure(
                        error_message=err_reason + ":" + (directive.antigravity_prompt[:80] or ""),
                        last_signature=project.last_error_signature,
                        current_count=project.repeated_failure_count,
                        max_repeated=cfg.max_repeated_identical_failures,
                    )
                    project.last_error_signature = sig
                    project.repeated_failure_count = cnt

                    if active_phase.retry_count > active_phase.max_retries or exceeded:
                        active_phase.status = PhaseStatus.FAILED
                        active_phase.error_message = "Exceeded phase retry or repeated-failure limit."
                        save_phase_and_emit(active_phase)
                        self._notifications.notify(
                            "MY CODER - Phase Failed",
                            f"{project.name}: Phase {active_phase.phase_number} failed after {active_phase.retry_count} retries.",
                        )
                        raise TaskExecutionError(active_phase.error_message)

                    if directive.antigravity_prompt:
                        active_phase.antigravity_prompt = directive.antigravity_prompt
                    active_phase.status = PhaseStatus.PENDING
                    save_phase_and_emit(active_phase)
                    save_and_emit_project()
                    emit_activity(
                        f"ChatGPT requested corrective retry #{active_phase.retry_count} for Phase {active_phase.phase_number}."
                    )
                    continue

                # Check if ChatGPT declared COMPLETE_PROJECT
                if directive.is_explicit_project_complete or directive.next_action == "COMPLETE_PROJECT":
                    if not directive.is_explicit_project_complete:
                        raise TaskExecutionError(
                            "ChatGPT indicated completion without required PROJECT_STATUS: COMPLETE, "
                            "FINAL_REVIEW: PASSED, and ALL_REQUIRED_PHASES: PASSED fields."
                        )

                    # Independent final verification before marking completed!
                    project.current_app = "Ollama"
                    save_and_emit_project()
                    final_ok, final_note = self._supervisor.verify_final_project(project.workspace_path)
                    emit_activity(f"Independent final project verification: passed={final_ok} ({final_note})")

                    if not final_ok:
                        active_phase.retry_count += 1
                        if active_phase.retry_count > active_phase.max_retries:
                            active_phase.status = PhaseStatus.FAILED
                            active_phase.error_message = final_note
                            save_phase_and_emit(active_phase)
                            raise TaskExecutionError(f"Final verification failed: {final_note}")

                        # Ask ChatGPT for a corrective prompt based on verification failure
                        active_phase.status = PhaseStatus.PENDING
                        active_phase.antigravity_prompt = (
                            f"Fix the following final verification failures inside {project.workspace_path} "
                            f"and re-run tests until all pass:\n{final_note}"
                        )
                        save_phase_and_emit(active_phase)
                        continue

                    # Mark current phase & any remaining active state completed
                    active_phase.status = PhaseStatus.COMPLETED
                    active_phase.completed_at = utc_now_iso()
                    active_phase.verification_notes = final_note
                    save_phase_and_emit(active_phase)

                    all_phases = self._project_repo.get_phases(project.id)
                    completed_count = sum(1 for p in all_phases if p.status == PhaseStatus.COMPLETED)
                    project.total_phases = max(project.total_phases, len(all_phases))
                    project.status = ProjectStatus.COMPLETED
                    project.completed_at = utc_now_iso()
                    project.current_app = "Idle"
                    project.current_chatgpt_op = "Completed"
                    project.current_antigravity_op = "Completed"
                    project.final_summary = (
                        f"{directive.final_summary or 'All project phases completed.'}\n\n"
                        f"Independent Verification: {final_note}"
                    )
                    save_and_emit_project()

                    self._notifications.notify(
                        "MY CODER - Phase Completed",
                        f"Project {project.name}: Phase {active_phase.phase_number} completed.",
                    )
                    self._notifications.notify(
                        "MY CODER",
                        f"PROJECT COMPLETED SUCCESSFULLY!\n"
                        f"Project: {project.name}\n"
                        f"Completed Phases: {completed_count}/{project.total_phases}\n"
                        f"Verification: PASSED",
                    )
                    emit_activity(f"PROJECT COMPLETED SUCCESSFULLY ({completed_count}/{project.total_phases} phases).")
                    return project

                # Otherwise: current phase succeeded and ChatGPT supplied the next phase!
                if not evidence.passed and not changed_files:
                    emit_activity(
                        f"Warning: Phase {active_phase.phase_number} had limited local disk diff; trusting ChatGPT review."
                    )

                phase_summary = self._supervisor.summarize_phase(
                    model=selected_model,
                    phase_number=active_phase.phase_number,
                    phase_title=active_phase.title,
                    changed_files=changed_files,
                    antigravity_response=ag_resp.response_text,
                    chatgpt_review=review_resp.response_text,
                )
                active_phase.status = PhaseStatus.COMPLETED
                active_phase.completed_at = utc_now_iso()
                active_phase.verification_notes = f"{phase_summary} | {evidence.summary_note}"
                save_phase_and_emit(active_phase)

                self._notifications.notify(
                    "MY CODER - Phase Completed",
                    f"Project {project.name}: Phase {active_phase.phase_number}/{project.total_phases} completed.",
                )
                emit_activity(f"Phase {active_phase.phase_number} completed. Advancing to next phase...")

                next_phase_num = directive.current_phase if directive.current_phase > active_phase.phase_number else active_phase.phase_number + 1
                if next_phase_num > cfg.max_project_phases:
                    raise TaskExecutionError(
                        f"Exceeded maximum allowed project phases ({cfg.max_project_phases})."
                    )

                if directive.total_phases > 0:
                    project.total_phases = min(cfg.max_project_phases, max(directive.total_phases, next_phase_num))
                else:
                    project.total_phases = max(project.total_phases, next_phase_num)

                project.current_phase = next_phase_num
                project.repeated_failure_count = 0
                project.last_error_signature = ""
                save_and_emit_project()

                next_rec = self._project_repo.get_phase(project.id, next_phase_num)
                if next_rec is None:
                    next_rec = ProjectPhaseRecord(
                        project_id=project.id,
                        phase_number=next_phase_num,
                        title=directive.phase_title or f"Phase {next_phase_num}",
                        objective=directive.phase_objective,
                        acceptance_criteria=directive.acceptance_criteria,
                        antigravity_prompt=directive.antigravity_prompt,
                        status=PhaseStatus.PENDING,
                        max_retries=cfg.max_phase_retries,
                    )
                else:
                    if directive.phase_title:
                        next_rec.title = directive.phase_title
                    if directive.phase_objective:
                        next_rec.objective = directive.phase_objective
                    if directive.acceptance_criteria:
                        next_rec.acceptance_criteria = directive.acceptance_criteria
                    if directive.antigravity_prompt:
                        next_rec.antigravity_prompt = directive.antigravity_prompt
                    next_rec.status = PhaseStatus.PENDING
                save_phase_and_emit(next_rec)

            raise TaskExecutionError(
                f"Reached maximum project iteration bound ({max_loop_iterations}) before completion."
            )

        except EmergencyStopError as exc:
            project.status = ProjectStatus.STOPPED
            project.error_message = str(exc)
            project.current_app = "Idle"
            save_and_emit_project()
            emit_activity(f"Project stopped by Emergency Stop: {exc}")
            self._notifications.notify("MY CODER - Project Stopped", f"{project.name}: {exc}")
            return project

        except Exception as exc:
            diag = self._supervisor.diagnostics.build_failure_report(
                error_text=str(exc),
                cwd=project.workspace_path,
            )
            project.metadata["last_failure_diagnosis"] = {
                "category": diag.category.value,
                "signature": diag.signature,
                "summary": diag.summary,
            }
            project.status = ProjectStatus.FAILED
            project.error_message = str(exc)
            project.current_app = "Idle"
            save_and_emit_project()
            emit_activity(f"Project stopped due to error ({diag.category.value}): {exc}")
            self._notifications.notify(
                "MY CODER - Project Stopped",
                f"{project.name} stopped: {str(exc)[:140]}",
            )
            return project

        finally:
            try:
                self._browser_adapter.close_session()
            except Exception as close_exc:
                logger.warning(f"Ignoring browser cleanup error so original outcome is preserved: {close_exc}")

    def pause_project(self, project: ProjectRecord | None = None) -> None:
        self._controller.pause()
        if project is not None and project.status in (ProjectStatus.RUNNING, ProjectStatus.PLANNING):
            project.status = ProjectStatus.PAUSED
            project.updated_at = utc_now_iso()
            self._project_repo.update_project(project)
            self._notifications.notify("MY CODER - Automation Paused", f"Paused project: {project.name}")

    def resume_project(self, project: ProjectRecord | None = None) -> None:
        if project is not None and project.status == ProjectStatus.PAUSED:
            project.status = ProjectStatus.RUNNING
            project.updated_at = utc_now_iso()
            self._project_repo.update_project(project)
        self._controller.resume()

    def _pause_project_for_user(
        self,
        project: ProjectRecord,
        save_cb: Callable[[], None],
    ) -> None:
        prev_status = project.status
        self._controller.pause()
        project.status = ProjectStatus.PAUSED
        save_cb()
        self._controller.checkpoint()
        project.status = prev_status if prev_status != ProjectStatus.PAUSED else ProjectStatus.RUNNING
        save_cb()

    def _capture_conversation_url(self, project: ProjectRecord) -> None:
        page = getattr(self._browser_adapter, "_page", None)
        if page is not None:
            url = (page.url or "").strip()
            if "chatgpt.com/c/" in url.lower() and url != project.chatgpt_conversation_url:
                project.chatgpt_conversation_url = url
                self._project_repo.update_project(project)

    def _ensure_on_project_chat(self, project: ProjectRecord) -> None:
        page = getattr(self._browser_adapter, "_page", None)
        if page is not None and project.chatgpt_conversation_url:
            if project.chatgpt_conversation_url not in (page.url or ""):
                page.goto(project.chatgpt_conversation_url, wait_until="domcontentloaded", timeout=30000)
                page.wait_for_timeout(1200)

    def _submit_chatgpt_resilient(
        self,
        *,
        project: ProjectRecord,
        prompt: str,
        timeout_seconds: float,
        save_cb: Callable[[], None],
        emit_cb: Callable[[str], None],
    ) -> ChatGPTResponse:
        cfg = self._config_manager.config
        attempts_left = max(1, cfg.max_retries + 1)
        prompt_sent = False
        last_resp: ChatGPTResponse | None = None

        while attempts_left > 0:
            attempts_left -= 1
            if not prompt_sent:
                resp = self._browser_adapter.submit_prompt(
                    prompt,
                    timeout_seconds=timeout_seconds,
                    controller=self._controller,
                )
                prompt_sent = resp.prompt_submitted
            else:
                emit_cb("Retrying ChatGPT response extraction without re-submitting prompt...")
                resp = self._browser_adapter.extract_latest_response(
                    prompt=prompt,
                    before_count=getattr(self._browser_adapter, "_last_before_count", 0),
                    timeout_seconds=min(35.0, timeout_seconds),
                    controller=self._controller,
                    prompt_submitted=True,
                )

            last_resp = resp
            if resp.success:
                return resp

            if resp.needs_user_action:
                emit_cb(f"Manual action required in Chrome: {resp.error_message}")
                self._notifications.notify("MY CODER - Manual Approval Required", resp.error_message)
                self._pause_project_for_user(project, save_cb)
                attempts_left = max(attempts_left, 1)

        assert last_resp is not None
        return last_resp

    def _parse_or_repair_directive(
        self,
        *,
        project: ProjectRecord,
        resp: ChatGPTResponse,
        timeout_seconds: float,
        save_cb: Callable[[], None],
        emit_cb: Callable[[str], None],
    ) -> ParsedProjectDirective:
        directive = parse_chatgpt_directive(resp.response_text, resp.code_blocks)
        valid, reason = self._supervisor.validate_directive(directive)
        if valid:
            return directive

        emit_cb(f"Protocol validation noted missing fields ({reason}); requesting structured format from ChatGPT...")
        repair_prompt = (
            f"Your previous response could not be parsed cleanly ({reason}). "
            "Please repeat the decision using the exact uppercase keys:\n"
            "PROJECT_STATUS, TOTAL_PHASES, CURRENT_PHASE, PHASE_STATUS, PHASE_TITLE, "
            "PHASE_OBJECTIVE, ACCEPTANCE_CRITERIA, NEXT_ACTION, and ANTIGRAVITY_PROMPT (or FINAL_REVIEW: PASSED and ALL_REQUIRED_PHASES: PASSED if complete)."
        )
        repair_resp = self._submit_chatgpt_resilient(
            project=project,
            prompt=repair_prompt,
            timeout_seconds=timeout_seconds,
            save_cb=save_cb,
            emit_cb=emit_cb,
        )
        if repair_resp.success:
            repaired = parse_chatgpt_directive(repair_resp.response_text, repair_resp.code_blocks)
            ok2, _ = self._supervisor.validate_directive(repaired)
            if ok2:
                return repaired
            return repaired
        return directive

    def _submit_antigravity_resilient(
        self,
        *,
        project: ProjectRecord,
        phase_number: int,
        prompt: str,
        timeout_seconds: float,
        poll_interval_seconds: float,
        ui_poll_timeout_seconds: float,
        extraction_timeout_seconds: float,
        max_extension_seconds: int,
        overall_deadline: float,
        on_project_updated: Callable[[ProjectRecord], None] | None,
        save_cb: Callable[[], None],
        emit_cb: Callable[[str], None],
    ) -> AntigravityAgentResponse:
        prompt_fp = self._supervisor.prompt_fingerprint(prompt)
        reg_key = f"{project.id}:{phase_number}:{prompt_fp}"

        # Reject duplicate submission if same phase prompt already has an active or unrecovered submission
        prior = self._submitted_executions.get(reg_key)
        if prior and prior.get("active"):
            exec_id = str(prior.get("execution_id", ""))
            emit_cb(
                f"Active execution '{exec_id}' already in progress for Phase {phase_number}; "
                "blocking duplicate prompt submission."
            )
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                execution_id=exec_id,
                prompt_submitted=True,
                still_working=True,
                needs_user_action=True,
                error_message="Duplicate prompt submission blocked while previous execution is still active.",
            )

        if self._ide_adapter.is_execution_active(project.workspace_path):
            active_meta = self._ide_adapter.get_active_execution(project.workspace_path) or {}
            emit_cb("Antigravity workspace already has an active execution; pausing instead of duplicating.")
            return AntigravityAgentResponse(
                success=False,
                prompt_sent=prompt,
                execution_id=str(active_meta.get("execution_id", "")),
                prompt_submitted=True,
                still_working=True,
                needs_user_action=True,
                error_message="Antigravity execution already running in workspace; duplicate submission prevented.",
            )

        last_heartbeat_log = 0.0

        def handle_heartbeat(hb: dict[str, object]) -> None:
            nonlocal last_heartbeat_log
            project.antigravity_execution_id = str(hb.get("execution_id", ""))
            project.antigravity_started_at = str(hb.get("started_at", ""))
            project.antigravity_elapsed_seconds = float(hb.get("elapsed_seconds", 0.0))
            project.antigravity_is_working = bool(hb.get("is_working", False))
            project.antigravity_timeout_seconds = int(hb.get("timeout_seconds", int(timeout_seconds)))
            project.antigravity_status_text = str(hb.get("status_text", "Antigravity is working — waiting for completion."))
            if on_project_updated:
                on_project_updated(project)
            now = time.monotonic()
            if now - last_heartbeat_log >= 30.0:
                last_heartbeat_log = now
                emit_cb(
                    f"[Heartbeat {project.antigravity_execution_id}] "
                    f"{project.antigravity_status_text} "
                    f"(elapsed={project.antigravity_elapsed_seconds:.0f}s/{project.antigravity_timeout_seconds}s, "
                    f"progress_events={hb.get('progress_events', 0)})"
                )

        while True:
            resp = self._ide_adapter.submit_agent_prompt(
                workspace_path=project.workspace_path,
                prompt=prompt,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
                ui_poll_timeout_seconds=ui_poll_timeout_seconds,
                extraction_timeout_seconds=extraction_timeout_seconds,
                max_extension_seconds=max_extension_seconds,
                overall_deadline=overall_deadline,
                new_conversation=True,
                launch_if_missing=True,
                controller=self._controller,
                on_heartbeat=handle_heartbeat,
            )

            if resp.prompt_submitted or resp.execution_id:
                self._submitted_executions[reg_key] = {
                    "execution_id": resp.execution_id,
                    "prompt_submitted": resp.prompt_submitted,
                    "active": bool(resp.still_working),
                    "completed": bool(resp.success),
                }

            if not resp.needs_user_action:
                return resp

            # If extraction timed out after completion OR Antigravity is still working past wait limit,
            # NEVER re-submit the prompt automatically! Retry extraction or pause safely for recovery.
            if resp.response_extraction_timed_out and resp.prompt_submitted:
                emit_cb("Response extraction timed out; retrying extraction without re-submitting prompt...")
                if resp.window_handle:
                    win_info = IDEWindowInfo(
                        handle=resp.window_handle,
                        title=resp.window_title,
                        class_name="Chrome_WidgetWin_1",
                        pid=0,
                        matches_workspace=True,
                    )
                    doc = self._ide_adapter.find_agent_document(resp.window_handle, open_if_closed=False)
                    retry_resp = self._ide_adapter.collect_execution_result(
                        doc=doc,
                        win_info=win_info,
                        workspace_path=project.workspace_path,
                        prompt=prompt,
                        execution_id=resp.execution_id,
                        started_at=resp.started_at,
                        started_monotonic=time.monotonic() - resp.elapsed_seconds,
                        fallback_text=resp.response_text,
                        fallback_changed=resp.changed_summary,
                        disk_changes=resp.workspace_changes_detected,
                        progress_events=resp.progress_events,
                        extraction_timeout_seconds=extraction_timeout_seconds,
                        prompt_submitted=True,
                    )
                    if retry_resp.success:
                        return retry_resp

            emit_cb(f"Antigravity IDE attention required: {resp.error_message}")
            self._notifications.notify("MY CODER - Manual Approval Required", resp.error_message)
            self._pause_project_for_user(project, save_cb)

            if resp.prompt_submitted or resp.still_working:
                # User intervened after an already-submitted/active execution: extract result without resubmitting!
                if resp.window_handle:
                    win_info = IDEWindowInfo(
                        handle=resp.window_handle,
                        title=resp.window_title,
                        class_name="Chrome_WidgetWin_1",
                        pid=0,
                        matches_workspace=True,
                    )
                    doc = self._ide_adapter.find_agent_document(resp.window_handle, open_if_closed=False)
                    if doc is not None and not self._ide_adapter.is_agent_working(doc):
                        return self._ide_adapter.collect_execution_result(
                            doc=doc,
                            win_info=win_info,
                            workspace_path=project.workspace_path,
                            prompt=prompt,
                            execution_id=resp.execution_id,
                            started_at=resp.started_at,
                            started_monotonic=time.monotonic() - resp.elapsed_seconds,
                            fallback_text=resp.response_text,
                            fallback_changed=resp.changed_summary,
                            disk_changes=resp.workspace_changes_detected,
                            progress_events=resp.progress_events,
                            extraction_timeout_seconds=extraction_timeout_seconds,
                            prompt_submitted=True,
                        )
                return resp

    def _format_completed_history(self, project_id: str) -> str:
        phases = self._project_repo.get_phases(project_id)
        lines = [
            f"- Phase {p.phase_number} ({p.title}): COMPLETED | files={p.changed_files} | {p.verification_notes[:180]}"
            for p in phases
            if p.status == PhaseStatus.COMPLETED
        ]
        return "\n".join(lines)

    @staticmethod
    def _snapshot_workspace_files(workspace_path: str) -> dict[str, float]:
        root = Path(workspace_path)
        if not root.exists():
            return {}
        snap: dict[str, float] = {}
        skip = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
        try:
            for item in root.rglob("*"):
                if any(part in skip for part in item.parts):
                    continue
                if item.is_file():
                    try:
                        snap[str(item.relative_to(root))] = item.stat().st_mtime
                    except OSError:
                        pass
                if len(snap) >= 500:
                    break
        except OSError:
            pass
        return snap
