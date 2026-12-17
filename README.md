# MY CODER

Autonomous local AI desktop automation agent for Windows 11, orchestrating development workflows across **Ollama**, **Google Chrome (ChatGPT)**, and **Antigravity IDE** — with zero paid APIs or external API keys required.

## Autonomous Workflows

MY CODER supports both single-cycle tasks (**New Task**) and full autonomous multi-phase project orchestration (**Project Execution**):

### Multi-Phase Project Execution (Recommended)

1. **Enter One Complete Project Prompt**: Go to **Project Execution**, set a project name, validated workspace path, and full project specification, then click **Start Project**.
2. **ChatGPT Project Planning**: MY CODER opens `https://chatgpt.com/` in Chrome and instructs ChatGPT to design a structured phase plan (`PROJECT_ID`, `TOTAL_PHASES`, `CURRENT_PHASE`, `ANTIGRAVITY_PROMPT`, `ACCEPTANCE_CRITERIA`, `NEXT_ACTION`).
3. **Antigravity IDE Execution (Windows UIA + Heartbeat Monitor)**: MY CODER automatically targets the workspace window in Antigravity IDE (`WM_GETOBJECT` + `pywinauto`), submits ChatGPT's complete `ANTIGRAVITY_PROMPT` into Agent Chat (`ComboBox 'Message input'`) exactly once, monitors active progress every `5s` via heartbeat polling (`Cancel (Ctrl+D)`, `Agent working`, `N task running`, output growth, and workspace file diffs) for up to `1200s` (configurable `900–1200s`) without premature termination or duplicate prompt resubmission, and collects Antigravity's complete response plus changed-file metadata.
4. **ChatGPT Review & Automatic Phase Progression**: MY CODER posts Antigravity's execution output back into the **same** ChatGPT conversation thread (`chatgpt_conversation_url`). ChatGPT verifies acceptance criteria and either issues a corrective prompt or advances to the next phase automatically — zero manual copy-paste.
5. **Local Ollama Supervision**: Local Ollama (`qwen3-vl:4b` or the best detected local model) validates structured directives, detects duplicate prompts and repeated identical failures, enforces bounded retries, and summarizes execution without rewriting ChatGPT's development prompts.
6. **Strict Completion & Independent Verification**: A project finishes only when ChatGPT explicitly outputs `PROJECT_STATUS: COMPLETE`, `FINAL_REVIEW: PASSED`, and `ALL_REQUIRED_PHASES: PASSED`, **and** MY CODER independently verifies workspace files, Python syntax compilation (`py_compile`), and `pytest` results before delivering the final Windows Toast notification.
7. **Persistence & Recovery**: Every phase and iteration is checkpointed in SQLite (`projects` and `project_phases` tables), allowing interrupted or paused projects to resume safely via **Resume Previous Project** without repeating completed phases.

### Single-Cycle Tasks

1. **User Task**: Enter a development task title, prompt, and validated workspace in **New Task**.
2. **Local Ollama Analysis**: MY CODER checks local Ollama (starting `ollama serve` with a bounded timeout if stopped), selects a suitable installed model for 6 GB VRAM / 16 GB RAM, and plans the task.
3. **ChatGPT ↔ Antigravity Loop**: Runs the existing single-cycle `WorkflowOrchestrator` across Chrome (ChatGPT) and Antigravity Agent Chat, persisting task history in SQLite.

## Architecture

- `app/` — Application entry point (`main.py`) and dependency container (`container.py`)
- `core/` — Domain models, `TaskStateMachine`, `TaskManager`, `WorkspaceVerifier` (deterministic completion gate & path containment), exceptions, and secret-sanitized JSON logging
- `ai/` — `OllamaClient`, `ModelDiscoveryService`, `OllamaServiceManager` (ownership-aware startup/cleanup), `LocalReasoningEngine`, `project_protocol`, `OllamaSupervisor`, and `OllamaDiagnosticService` (failure classification & bounded repair)
- `browser/` — `ChromeDetector` and real Playwright `ChatGPTBrowserAdapter`
- `computer/` — `AntigravityDetector` and real Windows UIA `AntigravityDesktopAdapter`
- `automation/` — `ExecutionController` (Pause / Resume / Emergency Stop / Timeout) and retry runner
- `orchestrator/` — `WorkflowOrchestrator` (single-cycle) and `MultiPhaseProjectOrchestrator` (multi-phase autonomous engine)
- `security/` — `PathValidator`, `SafetyPolicy`, non-admin checks, secret sanitization
- `database/` — Thread-safe SQLite manager (schema v2) and repositories (`TaskRepository`, `TaskLogRepository`, `ProjectRepository`)
- `notifications/` — Windows toast notifications (`winotify`) with Qt tray fallback
- `interface/` — Dark-themed PySide6 GUI (`Dashboard`, `New Task`, `Automation Monitor`, `Activity Logs`, `Settings`, `Ollama Status`, `Project Execution`)
- `config/` — Pydantic `AppConfig` and atomic `ConfigManager` (including bounded multi-phase retry/phase limits)
- `tests/` — Simulated unit tests (`34` automated tests) and real live integration verification
- `packaging/` — PyInstaller spec (`mycoder.spec`) and build script (`build_exe.ps1`)

## Installation (From Source)

1. Ensure **Windows 11 64-bit**, **Python 3.11–3.13**, **Google Chrome**, **Antigravity IDE**, and **Ollama** are installed.
2. Create and activate the virtual environment, then install dependencies:

```powershell
uv venv .venv --python 3.13
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

3. Ensure Playwright browser binaries are installed if needed:

```powershell
.\.venv\Scripts\playwright.exe install chromium
```

4. Launch MY CODER:

```powershell
.\.venv\Scripts\python.exe app\main.py
```

## Building the Windows Executable (`MyCoder.exe`)

```powershell
powershell -ExecutionPolicy Bypass -File .\packaging\build_exe.ps1
```

The packaged application is written to `dist\MyCoder\MyCoder.exe`.

## Running Tests

### Default Offline-Safe Test Suite

By default, `pytest` runs only deterministic `unit`, `simulated`, local HTML DOM, and offscreen `gui` tests. Tests that touch a real signed-in Chrome profile, active Antigravity UIA window, or live Ollama daemon are excluded automatically:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Explicit offline category runs:

```powershell
.\.venv\Scripts\python.exe -m pytest -m "unit" -q
.\.venv\Scripts\python.exe -m pytest -m "simulated" -q
.\.venv\Scripts\python.exe -m pytest -m "not windows_integration and not live_chatgpt and not live_ollama" -q
```

### Opt-In Live Integration Tests

Live service tests require setting `MYCODER_RUN_LIVE_INTEGRATION=1` explicitly and selecting the target marker:

```powershell
$env:MYCODER_RUN_LIVE_INTEGRATION="1"
.\.venv\Scripts\python.exe -m pytest -m "live_ollama" -v
.\.venv\Scripts\python.exe -m pytest -m "windows_integration" -v
.\.venv\Scripts\python.exe -m pytest -m "live_chatgpt" -v
```

CI runs automated Linux (`3.11–3.13`) and Windows (`3.13`) offline suites via [.github/workflows/ci.yml](.github/workflows/ci.yml) without signing into ChatGPT or pulling Ollama models.

See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for detailed usage, verification gates, Ollama lifecycle behavior, and troubleshooting.
