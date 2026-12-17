"""Structured ChatGPT multi-phase project planning, review, and completion protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
import re


@dataclass(slots=True)
class ParsedProjectDirective:
    """Structured directive parsed from a ChatGPT planning or review response."""

    project_id: str = ""
    project_name: str = ""
    project_status: str = ""  # IN_PROGRESS | COMPLETE | NEEDS_APPROVAL | FAILED
    total_phases: int = 0
    current_phase: int = 0
    phase_status: str = ""  # PENDING | READY | COMPLETE | NEEDS_WORK | FAILED
    phase_title: str = ""
    phase_objective: str = ""
    acceptance_criteria: str = ""
    antigravity_prompt: str = ""
    next_action: str = ""  # EXECUTE_PHASE | RETRY_PHASE | COMPLETE_PROJECT | WAIT_USER_APPROVAL
    final_review: str = ""
    all_required_phases: str = ""
    final_summary: str = ""
    planned_phases: list[tuple[int, str]] = field(default_factory=list)
    raw_text: str = ""
    is_structured_valid: bool = False

    @property
    def is_explicit_project_complete(self) -> bool:
        """Return True only when all required strict project-completion fields are PASSED/COMPLETE."""
        return (
            self.project_status.upper() == "COMPLETE"
            and self.final_review.upper() == "PASSED"
            and self.all_required_phases.upper() == "PASSED"
        )


def build_initial_project_plan_prompt(
    *,
    project_id: str,
    project_name: str,
    user_prompt: str,
    workspace_path: str,
    max_phases: int = 8,
) -> str:
    """Build the Phase-0 project planning prompt for ChatGPT."""
    return (
        "You are the Lead Software Architect for MY CODER.\n"
        "Analyze the full project request below, break it into logical sequential development phases "
        f"(choose the right number of phases for this project, between 2 and {max_phases}), "
        "define acceptance criteria for every phase, and generate the complete executable coding prompt "
        "for Phase 1 to be sent directly into Antigravity IDE Agent Chat.\n\n"
        f"PROJECT_ID: {project_id}\n"
        f"PROJECT_NAME: {project_name}\n"
        f"WORKSPACE: {workspace_path}\n"
        f"USER_PROJECT_REQUEST:\n{user_prompt}\n\n"
        "STRICT OUTPUT PROTOCOL (use exact uppercase keys so MY CODER can parse automatically):\n"
        f"PROJECT_ID: {project_id}\n"
        f"PROJECT_NAME: {project_name}\n"
        "PROJECT_STATUS: IN_PROGRESS\n"
        "TOTAL_PHASES: <integer>\n"
        "PHASE_LIST:\n"
        "- PHASE_1: <short title> | <acceptance criteria>\n"
        "- PHASE_2: <short title> | <acceptance criteria>\n"
        "(list all phases)\n"
        "CURRENT_PHASE: 1\n"
        "PHASE_STATUS: READY\n"
        "PHASE_TITLE: <Phase 1 short title>\n"
        "PHASE_OBJECTIVE: <concise objective for Phase 1>\n"
        "ACCEPTANCE_CRITERIA: <concrete verifiable files, behavior, and test criteria for Phase 1>\n"
        "NEXT_ACTION: EXECUTE_PHASE\n"
        "ANTIGRAVITY_PROMPT:\n"
        "```markdown\n"
        f"Execute Phase 1 directly inside {workspace_path}. Do not ask questions and do not output another prompt.\n"
        "<Complete, self-contained instructions, file paths, code/architecture requirements, and pytest/verification commands for Phase 1. "
        "Restrict all edits strictly to the workspace. Report created/edited files, commands executed, and exact test output.>\n"
        "```\n"
    )


def build_phase_review_and_next_prompt(
    *,
    project_id: str,
    project_name: str,
    workspace_path: str,
    original_prompt: str,
    total_phases: int,
    current_phase: int,
    phase_title: str,
    phase_objective: str,
    acceptance_criteria: str,
    antigravity_response: str,
    workspace_changes: list[str],
    local_verification_notes: str,
    completed_phases_summary: str,
) -> str:
    """Build the review + next-phase transition prompt returning Antigravity's real result to ChatGPT."""
    disk_diff = ", ".join(workspace_changes) if workspace_changes else "NONE detected on disk"
    return (
        f"Review Phase {current_phase}/{total_phases} execution from Antigravity IDE.\n\n"
        f"PROJECT_ID: {project_id}\n"
        f"PROJECT_NAME: {project_name}\n"
        f"WORKSPACE: {workspace_path}\n"
        f"ORIGINAL_GOAL: {original_prompt[:1200]}\n"
        f"COMPLETED_HISTORY:\n{completed_phases_summary or 'None yet'}\n\n"
        f"CURRENT_PHASE: {current_phase} ({phase_title})\n"
        f"PHASE_OBJECTIVE: {phase_objective}\n"
        f"ACCEPTANCE_CRITERIA: {acceptance_criteria}\n"
        f"OBSERVED_DISK_CHANGES: {disk_diff}\n"
        f"LOCAL_VERIFICATION: {local_verification_notes}\n\n"
        f"COMPLETE_ANTIGRAVITY_RESPONSE:\n{antigravity_response[:4500]}\n\n"
        "Evaluate the actual Antigravity evidence against ACCEPTANCE_CRITERIA and respond using the EXACT protocol below:\n"
        "- If Phase failed or evidence/tests are missing, set PHASE_STATUS: NEEDS_WORK, NEXT_ACTION: RETRY_PHASE, "
        "and provide a corrective ANTIGRAVITY_PROMPT for the current phase.\n"
        "- If Phase passed AND more phases remain (or plan needs adjustment), set PHASE_STATUS: COMPLETE, "
        "set CURRENT_PHASE to the next phase number, NEXT_ACTION: EXECUTE_PHASE, update TOTAL_PHASES if adjusted, "
        "and provide the complete ANTIGRAVITY_PROMPT for that next phase.\n"
        "- ONLY if ALL phases are truly complete and verified on disk with passing tests, set:\n"
        "  PROJECT_STATUS: COMPLETE\n"
        "  FINAL_REVIEW: PASSED\n"
        "  ALL_REQUIRED_PHASES: PASSED\n"
        "  NEXT_ACTION: COMPLETE_PROJECT\n"
        "  FINAL_SUMMARY: <concise summary of built files, features, and verified tests>\n\n"
        "Required keys:\n"
        f"PROJECT_ID: {project_id}\n"
        f"PROJECT_NAME: {project_name}\n"
        "PROJECT_STATUS: <IN_PROGRESS | COMPLETE | NEEDS_APPROVAL>\n"
        "TOTAL_PHASES: <integer>\n"
        "CURRENT_PHASE: <integer>\n"
        "PHASE_STATUS: <COMPLETE | READY | NEEDS_WORK | FAILED>\n"
        "PHASE_TITLE: <short title>\n"
        "PHASE_OBJECTIVE: <objective>\n"
        "ACCEPTANCE_CRITERIA: <criteria>\n"
        "NEXT_ACTION: <EXECUTE_PHASE | RETRY_PHASE | COMPLETE_PROJECT | WAIT_USER_APPROVAL>\n"
        "(Include FINAL_REVIEW, ALL_REQUIRED_PHASES, FINAL_SUMMARY if COMPLETE; otherwise include ANTIGRAVITY_PROMPT in a ```markdown block.)\n"
    )


_FIELD_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*|`)?([A-Z][A-Z0-9_]{2,})(?:\*\*|`)?\s*:\s*(.*)$"
)
_PHASE_LIST_ITEM_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*\*|`)?PHASE[_\s-]?(\d+)(?:\*\*|`)?\s*:\s*(.+)$",
    re.IGNORECASE,
)


def _clean_val(val: str) -> str:
    return val.strip().strip("*`").strip()


def _extract_section_prompt(text: str, code_blocks: list[dict[str, str]] | None) -> str:
    """Extract the complete Antigravity prompt without stripping code blocks or instructions."""
    raw = text or ""

    # 1. Check explicit ANTIGRAVITY_PROMPT: section
    match = re.search(
        r"(?:^|\n)\s*(?:\*\*|`)?ANTIGRAVITY_PROMPT(?:\*\*|`)?\s*:\s*\n?(.*)$",
        raw,
        re.DOTALL | re.IGNORECASE,
    )
    if match:
        tail = match.group(1).strip()
        # If the section starts with a fenced markdown/text block, unwrap outer fence only
        fence = re.match(r"^```(?:markdown|md|text|prompt)?\s*\n(.*?)\n```(?:\s|$)", tail, re.DOTALL | re.IGNORECASE)
        if fence:
            inner = fence.group(1).strip()
            if len(inner) > 25:
                return inner
        # If ChatGPT rendered a Writing block right after ANTIGRAVITY_PROMPT:
        if tail.startswith("Writing\n"):
            tail = tail[len("Writing\n"):].strip()
        if len(tail) > 25:
            return tail

    # 2. Check ChatGPT 2026 Writing-Block or markdown block from DOM
    if code_blocks:
        for blk in code_blocks:
            code = (blk.get("code") or "").strip()
            lang = (blk.get("language") or "").lower()
            if len(code) > 40 and lang in ("markdown", "md", "text", "prompt"):
                return code

    # 3. Fallback: fenced markdown block anywhere in response
    fenced = re.search(r"```(?:markdown|md|prompt)\s*\n(.*?)\n```", raw, re.DOTALL | re.IGNORECASE)
    if fenced and len(fenced.group(1).strip()) > 30:
        return fenced.group(1).strip()

    return ""


def parse_chatgpt_directive(
    response_text: str,
    code_blocks: list[dict[str, str]] | None = None,
) -> ParsedProjectDirective:
    """Parse structured multi-phase protocol fields from ChatGPT's response."""
    directive = ParsedProjectDirective(raw_text=response_text or "")
    fields: dict[str, str] = {}
    planned: list[tuple[int, str]] = []

    in_prompt_block = False
    for line in (response_text or "").splitlines():
        if in_prompt_block:
            # Stop collecting header key/value pairs once inside ANTIGRAVITY_PROMPT body
            continue

        phase_match = _PHASE_LIST_ITEM_RE.match(line)
        if phase_match:
            p_num = int(phase_match.group(1))
            p_desc = _clean_val(phase_match.group(2))
            if not any(existing_num == p_num for existing_num, _ in planned):
                planned.append((p_num, p_desc))
            continue

        field_match = _FIELD_LINE_RE.match(line)
        if field_match:
            key = field_match.group(1).upper()
            val = _clean_val(field_match.group(2))
            if key == "ANTIGRAVITY_PROMPT":
                in_prompt_block = True
                continue
            fields[key] = val

    directive.project_id = fields.get("PROJECT_ID", "")
    directive.project_name = fields.get("PROJECT_NAME", "")
    directive.project_status = fields.get("PROJECT_STATUS", "").upper()
    directive.phase_status = fields.get("PHASE_STATUS", "").upper()
    directive.phase_title = fields.get("PHASE_TITLE", "")
    directive.phase_objective = fields.get("PHASE_OBJECTIVE", "")
    directive.acceptance_criteria = fields.get("ACCEPTANCE_CRITERIA", "")
    directive.next_action = fields.get("NEXT_ACTION", "").upper()
    directive.final_review = fields.get("FINAL_REVIEW", "").upper()
    directive.all_required_phases = fields.get("ALL_REQUIRED_PHASES", "").upper()
    directive.final_summary = fields.get("FINAL_SUMMARY", "")
    directive.planned_phases = sorted(planned, key=lambda x: x[0])

    for num_key, attr in (("TOTAL_PHASES", "total_phases"), ("CURRENT_PHASE", "current_phase")):
        raw_num = fields.get(num_key, "")
        m = re.search(r"\d+", raw_num)
        if m:
            setattr(directive, attr, int(m.group(0)))

    directive.antigravity_prompt = _extract_section_prompt(response_text, code_blocks)

    # Infer reasonable defaults if ChatGPT omitted a secondary field
    if not directive.next_action:
        if directive.is_explicit_project_complete:
            directive.next_action = "COMPLETE_PROJECT"
        elif directive.phase_status == "NEEDS_WORK":
            directive.next_action = "RETRY_PHASE"
        elif directive.antigravity_prompt:
            directive.next_action = "EXECUTE_PHASE"

    has_action = bool(directive.next_action)
    has_payload = bool(directive.antigravity_prompt) or directive.is_explicit_project_complete
    directive.is_structured_valid = bool(
        (directive.project_status or directive.current_phase or directive.total_phases)
        and has_action
        and has_payload
    )
    return directive
