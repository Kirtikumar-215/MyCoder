# MY CODER — User & Installation Guide

## 1. Prerequisites

- **OS**: Windows 11 64-bit (non-Administrator standard user account recommended)
- **Local AI**: [Ollama](https://ollama.com/) installed locally with at least one instruction-following model (for 6 GB VRAM / 16 GB RAM laptops, a compact or quantized 4B–8B model such as `qwen3-vl:4b`, `qwen2.5-coder:7b`, or `llama3.1:8b` is recommended)
- **Browser**: Google Chrome installed (for ChatGPT web automation)
- **IDE**: Antigravity IDE installed (with Agent Chat panel available via `Ctrl+Alt+B`)

## 2. First-Time Setup

1. **Launch MY CODER** via `dist\MyCoder\MyCoder.exe` or `.\.venv\Scripts\python.exe app\main.py`.
2. **Sign in to ChatGPT**:
   - On the **Dashboard**, click **Open ChatGPT (Chrome)**.
   - Chrome opens `https://chatgpt.com/` using MY CODER's isolated profile (`browser\.chrome_profile`) with remote debugging port `9222`.
   - Sign into your ChatGPT account normally in that Chrome window. Your session is remembered across runs without MY CODER ever reading or storing passwords.
3. **Verify Ollama Status**:
   - Open the **Ollama Status** page to inspect detected models, VRAM fit scores, and run **Test Model Connectivity** or **Quick Stream Test**.
   - If Ollama is stopped when you start a task, MY CODER safely starts `ollama serve` in the background (with a 30-second bounded timeout).
4. **Open Antigravity IDE**:
   - Open your target project workspace in Antigravity IDE (or let MY CODER launch it automatically when a task starts).

## 3. Running a Multi-Phase Autonomous Project (Recommended)

1. Open **Project Execution** in the left sidebar.
2. Enter a **Project Name**, verify the **Workspace Path**, and enter your complete multi-phase **Project Prompt** (or overall project requirements).
3. Click **Start Project**.
4. MY CODER runs the entire loop automatically with zero manual copy-paste:
   - **Planning**: Sends your project specification to ChatGPT in Chrome to generate the structured phase plan and Phase 1 prompt.
   - **Execution & Heartbeat Waiting**: Submits each phase's `ANTIGRAVITY_PROMPT` into Antigravity IDE Agent Chat once (with active-execution locking to prevent duplicate submissions), polls UIA & workspace activity every `5s` with a configurable `900–1200s` (`15–20` min, default `1200s`) execution timeout plus bounded progress extensions, and collects the full agent response plus workspace file changes.
   - **Review & Next Phase**: Sends Antigravity's full response back to the **same** ChatGPT project conversation (`chatgpt_conversation_url`) to verify acceptance criteria and generate either a corrective prompt or the next phase.
   - **Phase Timeline & Live Feed**: Watch real-time phase status (`Pending`, `Running`, `Completed`, `Failed`), Antigravity start time, elapsed time, timeout configuration, active-working indicator, latest Antigravity output, latest ChatGPT review, and live logs inside the dashboard.

## 4. Pause, Resume, Emergency Stop & Cancel

- **Pause**: Suspends execution cleanly at the next safe checkpoint and sends a Windows notification (`Automation Paused`).
- **Resume**: Continues the currently paused project from its exact checkpoint.
- **EMERGENCY STOP**: Immediately interrupts Ollama waits, Playwright polling, and Antigravity UIA polling via `ExecutionController`.
- **Cancel Project**: Gracefully cancels the active project while preserving recorded phase history in SQLite.

## 5. Recovering an Interrupted Project

Every phase, conversation URL, and iteration count is saved continuously in `database\mycoder.db` (`projects` and `project_phases` tables):

1. Open **Project Execution** and switch to the **Project History** tab (or select a prior project from the history selector).
2. Click **Resume Previous Project**.
3. MY CODER skips all already `COMPLETED` phases, reconnects to the saved ChatGPT conversation URL (or re-establishes context if unavailable), and resumes cleanly from the first unfinished phase without repeating completed work.

## 6. Handling Manual Approval & Verification Gates

- If ChatGPT requires login or human security verification (such as CAPTCHA/Turnstile), or if Antigravity Agent Chat needs workspace trust or manual confirmation, MY CODER **never bypasses security controls** and **never fakes completion**.
- Instead, it pauses execution, marks the state as `paused`, and sends a **Manual Approval Required** Windows Toast notification explaining what action is needed.
- Complete the requested step directly in Chrome or Antigravity IDE, then click **Resume** (or **Resume Previous Project**) to continue automatically.

## 7. How Completion Is Verified

MY CODER never marks a task or project complete solely because ChatGPT or Ollama outputs `"STATUS: COMPLETE"` or `"Done"`:

- **Single-Task & Multi-Phase Deterministic Gate (`WorkspaceVerifier`)**: Before completing any task or declaring final project completion, MY CODER validates that all changed paths remain strictly inside the workspace (blocking `..`, absolute paths, drive letters, UNC paths, symlink escapes, and missing claimed files), runs Python compilation (`py_compile` / `compileall`) or safe `package.json` checks, and executes `pytest` / configured project tests. Zero collected tests or missing test suites return `NOT_VERIFIED` rather than `PASSED`.
- **Per-Phase Evidence & Bounded Diagnosis (`OllamaDiagnosticService`)**: When a deterministic check fails, MY CODER classifies the error (syntax/import, assertion, build, timeout, UIA, browser gate, Ollama, filesystem security), sanitizes credentials/tokens before invoking local Ollama diagnosis, applies at most two validated minimal workspace fixes per normalized error signature, and stops cleanly with an unresolved diagnostic report if progress stalls.

## 8. Ollama Lifecycle & Troubleshooting

- **Ownership-Aware Startup**: If Ollama is stopped when a task starts and auto-start is enabled, MY CODER launches `ollama serve` with a bounded timeout and tracks its spawned PID.
- **Safe Cleanup**: If startup is cancelled, times out, or exits prematurely, MY CODER terminates only its own spawned child PID (verifying the process name matches `ollama`) and reports the child exit code plus `logs\ollama_server.log`. Pre-existing user-managed Ollama processes are never terminated.
- **Offline Testing vs. Live Integration Testing**: Run `.\.venv\Scripts\python.exe -m pytest -q` for deterministic offline verification. Only set `$env:MYCODER_RUN_LIVE_INTEGRATION="1"` when intentionally testing live Chrome (`-m live_chatgpt`), live Antigravity UIA (`-m windows_integration`), or live Ollama (`-m live_ollama`).

## 9. Running a Single-Cycle Task

1. Go to **New Task**.
2. Enter a **Task Title**, select a validated **Workspace Path**, and write your **Development Task Instructions**.
3. Click **Create & Start Task** and monitor live execution in **Automation Monitor**.

## 10. Diagnostic Mode vs. Live Autonomous Mode

- In **Settings**, keep **Diagnostic Mode** unchecked for live Chrome + Antigravity Agent Chat automation.
- Check **Diagnostic Mode** if you want to verify local Ollama planning and readiness checks without driving Chrome or Antigravity IDE windows.

## 11. Security & Privacy

- MY CODER never requires paid API keys or cloud AI subscriptions.
- Filesystem access is validated by `PathValidator` (`C:\Windows`, `C:\Program Files`, UNC paths, and drive roots are blocked).
- Destructive shell/filesystem operations and automatic credential/password extraction are blocked by `SafetyPolicy`.
- All task history and logs stay local in `database\mycoder.db` and `logs\mycoder.log`.
