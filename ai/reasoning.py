"""Local AI reasoning helpers using Ollama for task planning, prompt crafting, and review routing."""

from __future__ import annotations

from typing import Callable, Iterator

from ai.ollama_client import OllamaClient, strip_think_tags


SYSTEM_ORCHESTRATOR_PROMPT = (
    "You are MY CODER's local AI orchestration engine running on Windows. "
    "You coordinate development tasks between ChatGPT (in Chrome) and Antigravity IDE Agent Chat. "
    "Produce concise, structured, actionable engineering prompts and clear completion assessments. "
    "Never invent credentials, never emit destructive shell commands."
)


class LocalReasoningEngine:
    """Uses local Ollama models to analyze tasks and coordinate ChatGPT <-> Antigravity."""

    def __init__(self, client: OllamaClient) -> None:
        self._client = client

    def stream_task_plan(
        self,
        *,
        model: str,
        task_title: str,
        task_prompt: str,
        workspace_path: str,
        should_cancel: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Stream an initial analysis & execution plan from the selected local Ollama model."""
        user_msg = (
            f"Task Title: {task_title}\n"
            f"Workspace: {workspace_path}\n"
            f"Development Request:\n{task_prompt}\n\n"
            "Provide:\n"
            "1. A short numbered implementation plan (3-6 steps).\n"
            "2. Key edge cases and verification checks for Antigravity IDE."
        )
        yield from self._client.stream_chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_ORCHESTRATOR_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            options={"temperature": 0.2, "num_predict": 400},
            think=False,
            should_cancel=should_cancel,
        )

    def craft_chatgpt_prompt(
        self,
        *,
        model: str,
        task_title: str,
        task_prompt: str,
        plan_text: str,
        feedback: str = "",
    ) -> str:
        """Build a clear prompt asking ChatGPT for a direct IDE execution instruction."""
        clean_plan = strip_think_tags(plan_text)
        prompt = (
            f"Task Title: {task_title}\n"
            f"User Goal: {task_prompt}\n"
            f"Local Analysis:\n{clean_plan[:900]}\n"
        )
        if feedback:
            prompt += f"\nPrevious Verification Feedback:\n{feedback[:700]}\n"
        prompt += (
            "\nWrite a short message to ChatGPT asking it to output a direct, imperative execution instruction "
            "for an autonomous coding IDE agent (beginning with 'Execute this task directly in the workspace. "
            "Do not ask questions and do not output a meta-prompt:'). Keep it concise."
        )
        reply = strip_think_tags(
            self._client.generate(
                model=model,
                prompt=prompt,
                system=SYSTEM_ORCHESTRATOR_PROMPT,
                options={"temperature": 0.15, "num_predict": 260},
                think=False,
            )
        )
        # Guard against 4B model echoing a prompt-to-write-a-prompt
        if not reply or "write a" in reply.lower()[:40] or "create an exact" in reply.lower()[:40]:
            return (
                f"Generate a direct, imperative coding instruction for Antigravity IDE Agent Chat to execute "
                f"immediately (NOT a meta-prompt). Begin the instruction with: "
                f"'Execute this coding task directly in {task_title} without asking questions:'\n\n"
                f"Task requirements:\n{task_prompt}\n\n"
                "Require the agent to create/edit the files, run tests, and report exact test output."
            )
        return reply

    def extract_antigravity_prompt(
        self,
        *,
        model: str,
        task_prompt: str,
        chatgpt_response: str,
        code_blocks: list[dict[str, str]] | None = None,
    ) -> str:
        """Extract the direct actionable prompt from ChatGPT's response for Antigravity Agent Chat."""
        # Prefer explicit Writing-Block content extracted from ChatGPT 2026 UI
        if code_blocks:
            for blk in code_blocks:
                code = (blk.get("code") or "").strip()
                if len(code) > 40 and blk.get("language") in ("markdown", "text", "prompt"):
                    return code

        # Otherwise check if ChatGPT wrote an explicit follow-up prompt section
        raw = strip_think_tags(chatgpt_response or "")
        for marker in (
            "Send this exact follow-up prompt to Antigravity IDE Agent Chat:",
            "Here is the complete, ready-to-send prompt for Antigravity IDE Agent Chat.",
            "Writing\n",
        ):
            if marker in raw:
                tail = raw.split(marker, 1)[1].strip()
                if tail.startswith("Writing\n"):
                    tail = tail[len("Writing\n"):].strip()
                if len(tail) > 40:
                    return tail

        if len(raw) > 40:
            return raw

        prompt = (
            f"Original User Task: {task_prompt}\n\n"
            f"ChatGPT Response:\n{raw[:2500]}\n\n"
            "Extract ONLY the direct instruction prompt to send into Antigravity IDE Agent Chat."
        )
        reply = self._client.generate(
            model=model,
            prompt=prompt,
            system=SYSTEM_ORCHESTRATOR_PROMPT,
            options={"temperature": 0.1, "num_predict": 350},
            think=False,
        ).strip()
        return strip_think_tags(reply) or raw or task_prompt

    def build_chatgpt_review_prompt(
        self,
        *,
        task_title: str,
        task_prompt: str,
        antigravity_response: str,
        changed_summary: str,
        workspace_changes: list[str] | None = None,
    ) -> str:
        """Build the review prompt returning Antigravity's actual output and disk diff to ChatGPT."""
        disk_diff = ", ".join(workspace_changes) if workspace_changes else "NONE (no workspace files created or modified on disk)"
        return (
            f"Review the execution result from Antigravity IDE for task '{task_title}'.\n"
            f"Original Goal: {task_prompt}\n"
            f"IDE Changes Summary: {changed_summary or 'Not reported'}\n"
            f"Observed Workspace Files Changed on Disk: {disk_diff}\n\n"
            f"Antigravity Agent Output:\n{antigravity_response[:3000]}\n\n"
            "Reply with:\n"
            "1. STATUS: COMPLETE ONLY if the required files exist on disk AND tests passed, "
            "otherwise STATUS: NEEDS_WORK.\n"
            "2. If NEEDS_WORK, output a direct imperative prompt telling Antigravity IDE to execute the task directly "
            "(not write another prompt)."
        )

    def assess_review_decision(
        self,
        *,
        model: str,
        chatgpt_review: str,
    ) -> tuple[bool, str]:
        """Parse ChatGPT's advisory completion opinion ONLY; never sufficient without local verification."""
        lower = (chatgpt_review or "").lower()
        if "status: needs_work" in lower or "needs_work" in lower:
            return False, "Advisory: ChatGPT review returned STATUS: NEEDS_WORK"
        if "status: complete" in lower:
            return True, "Advisory: ChatGPT review returned STATUS: COMPLETE (subject to local verification)"

        if not model:
            return False, "Advisory: No explicit STATUS: COMPLETE and no local Ollama model for classification"

        prompt = (
            f"ChatGPT Review Response:\n{chatgpt_review[:2000]}\n\n"
            "Did ChatGPT judge the task COMPLETE, or does it request further work? "
            "Reply on the first line with exactly `COMPLETE` or `NEEDS_WORK`, followed by a brief reason."
        )
        verdict = strip_think_tags(
            self._client.generate(
                model=model,
                prompt=prompt,
                system=SYSTEM_ORCHESTRATOR_PROMPT,
                options={"temperature": 0.0, "num_predict": 120},
                think=False,
            )
        )
        is_complete = verdict.upper().startswith("COMPLETE")
        return is_complete, verdict

    def review_generated_output(
        self,
        *,
        model: str,
        task_title: str,
        response_text: str,
        written_files: list[str],
        syntax_errors: list[str],
    ) -> str:
        """Summarize and verify execution outputs with local Ollama."""
        prompt = (
            f"Task: {task_title}\n"
            f"Artifacts: {', '.join(written_files) if written_files else 'Antigravity workspace'}\n"
            f"Errors: {syntax_errors or 'None'}\n"
            f"Output excerpt:\n{response_text[:1200]}\n\n"
            "Provide a concise 2-3 sentence completion summary."
        )
        return self._client.generate(
            model=model,
            prompt=prompt,
            system=SYSTEM_ORCHESTRATOR_PROMPT,
            options={"temperature": 0.1, "num_predict": 180},
            think=False,
        ).strip()
