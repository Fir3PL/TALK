# TALK — Terminal Agent Linux Kit

TALK is a single-file terminal agent runtime with a browser UI, a shared xterm.js terminal, native tool/function calling, multi-session terminal control, session memory, streaming LLM output, and optional session snapshot/restore support.

## Features in v1.3

v1.3 keeps the v1.2 runtime model and adds stronger long-running-agent controls, safer shell execution, snapshot persistence, and optional `tmux`-backed terminal sessions.

### Core features carried forward from v1.2

- OpenAI-compatible Chat Completions mode through `openai.AsyncOpenAI`.
- Native Ollama `/api/chat` mode with streaming, thinking, and tools.
- FastFlowLM defaults with `reasoning_effort=high`.
- Native terminal tools:
  - `terminal_read`
  - `terminal_send_text`
  - `terminal_send_keys`
  - `terminal_resize`
  - `terminal_create_session`
  - `terminal_list_sessions`
  - `terminal_switch_session`
  - `terminal_close_session`
- File tools:
  - `file_search`
  - `file_read`
  - `file_write`
- Session memory tools:
  - `memory_save`
  - `memory_search`
  - `memory_list`
  - `memory_forget`
- Task coordination tools:
  - `task_declare`
  - `task_mark_done`
  - `task_status`
- Multiple terminal sessions with `session_id` targeting.
- Automatic new terminal session creation when the current session is busy/Working and a new command is sent without `session_id`.
- Session state tracking: `Working` / idle, active app, active command, current working directory, prompt state, and PID.
- Automatic terminal output capture after terminal-writing tools.
- Strong `finish_task` discipline: the agent must verify terminal output before claiming completion.
- Fallback parser for fake or inline tool calls emitted inside normal text.
- FastFlowLM inline tool mode for backends that stream reasoning but hide native OpenAI tool calls.
- Context compaction and oversized tool-result trimming to reduce max-context failures.
- Browser UI with shared human/AI terminal, LLM debug panel, and terminal session state updates.
- JSONL logs for debugging, LLM conversation traces, and session memory.

### New and improved in v1.3

- **Optional terminal backend selection**
  - Added `--terminal-backend auto|pty|tmux`.
  - `auto` uses `tmux` when available and falls back to plain PTY otherwise.
  - `tmux` mode creates named sessions and can reattach them from saved snapshots.
  - `pty` keeps the previous direct PTY behavior.

- **Session save/load snapshots**
  - Added browser UI actions for saving and loading raw TALK session snapshots.
  - Snapshots include agent messages, task state, root goal, control directives, supervisor state, memory, terminal session metadata, selected terminal scrollback, current session id, and LLM debug history.
  - Loading a snapshot restores the in-memory agent state and terminal sessions.
  - With `tmux`, TALK can reattach existing live terminal sessions when available.
  - Without `tmux`, TALK restores terminal metadata and scrollback but starts fresh PTY shells.

- **Pause, resume, and skip generation**
  - The old start/step UI behavior is replaced by a single agent action control that can start, pause, or resume the agent.
  - `Pause` requests a safe stop around the current stream/tool boundary.
  - `Resume` continues the same task from the saved in-memory state.
  - `Skip generation` cancels the active LLM stream, discards partial generated content, and adds a corrective nudge so the next step pivots instead of repeating stale text.

- **Persistent root goal tracking**
  - The initial human task is captured as a root goal.
  - TALK creates a compact mission summary and injects it into future LLM requests so the agent stays aligned after long conversations or context compaction.
  - If summary generation fails, TALK falls back to a compacted version of the original task.

- **Passive supervisor and control directives**
  - Added a passive supervisor that periodically reviews progress and can create short course-correction directives.
  - Added `ControlDirectiveManager` for short-lived human/supervisor directives.
  - Human chat messages sent while the agent is running or paused are treated as high-priority control directives rather than unrelated new tasks.
  - Directives have a TTL measured in agent steps and are injected into the request context while active.

- **Safer shell command handling**
  - Added detection of shell continuation prompts such as `dquote>`, `quote>`, `bquote>`, `heredoc>`, `pipe>`, `cmdsubst>`, and related prompts.
  - Added pre-send checks for incomplete shell text, including unclosed quotes, trailing escaping backslashes, unclosed backticks, and missing heredoc delimiters.
  - Terminal results now report `shell_continuation_prompt`, `continuation_prompt`, and a recovery hint when the shell is stuck waiting for syntax completion.
  - The system prompt and inline mode prompt now recommend quoted heredocs or simple `printf` instead of fragile `echo -e` for multiline or quote-heavy text.

- **Better tool-call and request-history resilience**
  - Added request-history sanitization for orphan tool messages, missing tool-call IDs, and missing tool responses.
  - Added synthetic tool results when an assistant tool call is present in history without a matching tool response.
  - Added fallback behavior that can disable backend-native tools and retry with inline `<|tool_call>` blocks when a backend rejects native tool handling.
  - Added stricter handling for missing required tool arguments with explicit `error_code="missing_required_argument"`, retry hints, and discipline feedback.

- **Failure pivot discipline**
  - Added repeated-failure tracking.
  - If the same tool/command/action fails repeatedly, the agent is instructed to pivot to a different method instead of retrying the same path.
  - Added stronger detection for assistant responses that only describe a future action instead of actually using tools.

- **Web UI improvements**
  - Added `Save session` and `Load session` controls.
  - Added `Skip generation` control for active streams.
  - Added dynamic agent state display: idle, running, or paused.
  - Added resizable terminal/LLM panels.
  - Added richer LLM event formatting for pause, skip, snapshot, supervisor, and root-goal events.

- **Health/status improvements**
  - `/health` now exposes additional runtime state such as root goal status, native-tooling fallback status, pause status, active directive status, supervisor status, and selected terminal backend.

## Requirements

- Linux, macOS, or WSL. Native Windows terminals are not supported because TALK uses PTY APIs.
- Python 3.10+ recommended.
- One of:
  - FastFlowLM or another OpenAI-compatible Chat Completions backend.
  - Native Ollama server.
- Optional: `tmux` for durable terminal sessions and best snapshot reattachment behavior.

Install Python dependencies:

```bash
pip install fastapi uvicorn openai httpx
```

`httpx` is required for native Ollama streaming. v1.3 does not add new Python package dependencies beyond v1.2; `tmux` is an optional system binary.

## Quick start

### FastFlowLM / OpenAI-compatible backend

Start a compatible model server:

```bash
flm serve gemma4-it:e4b
# or:
flm serve qwen3.5:9b
```

Run TALK:

```bash
python talk.py \
  --api-provider openai \
  --model gemma4-it:e4b \
  --prompt "Check the working directory"
```

Open the web UI:

```text
http://127.0.0.1:8000
```

### Native Ollama backend

Start Ollama and pull a model:

```bash
ollama serve
ollama pull qwen3.5:9b
```

Run TALK with native Ollama API:

```bash
python talk.py \
  --api-provider ollama \
  --model qwen3.5:9b \
  --prompt "Check the working directory"
```

Open the web UI:

```text
http://127.0.0.1:8000
```

### Optional tmux-backed sessions

Use `tmux` explicitly when you want best-effort session reattachment from snapshots:

```bash
python talk.py \
  --api-provider openai \
  --model gemma4-it:e4b \
  --terminal-backend tmux \
  --prompt "Inspect this repository"
```

The default `--terminal-backend auto` uses `tmux` when the binary is available and falls back to direct PTY otherwise.

## CLI help

```text
usage: talk.py [-h] [--api-provider {openai,ollama}]
               [--base-url BASE_URL] [--api-key API_KEY] [--model MODEL]
               [--host HOST] [--port PORT] [--shell SHELL] [--cwd CWD]
               [--terminal-backend {auto,pty,tmux}]
               [--prompt PROMPT] [--temperature TEMPERATURE]
               [--max-steps MAX_STEPS]
               [--tool-choice {required,auto,none,omit}]
               [--flm-tools-mode {auto,native,inline}]
               [--empty-retries EMPTY_RETRIES]
               [--llm-error-retries LLM_ERROR_RETRIES]
               [--terminal-context-chars TERMINAL_CONTEXT_CHARS]
               [--terminal-tool-delay-ms TERMINAL_TOOL_DELAY_MS]
               [--memory-enabled | --no-memory-enabled]
               [--memory-max-items MEMORY_MAX_ITEMS]
               [--memory-context-items MEMORY_CONTEXT_ITEMS]
               [--supervisor-enabled | --no-supervisor-enabled]
               [--no-supervisor]
               [--supervisor-interval-steps SUPERVISOR_INTERVAL_STEPS]
               [--supervisor-timeout-seconds SUPERVISOR_TIMEOUT_SECONDS]
               [--control-directive-ttl-steps CONTROL_DIRECTIVE_TTL_STEPS]
               [--max-request-chars MAX_REQUEST_CHARS]
               [--compact-keep-recent-messages COMPACT_KEEP_RECENT_MESSAGES]
               [--compact-tool-result-chars COMPACT_TOOL_RESULT_CHARS]
               [--reasoning-effort {none,low,medium,high}]
               [--no-think] [--think] [--log-dir LOG_DIR]

TALK — Terminal Agent Linux Kit: a single-file terminal agent for
FastFlowLM, OpenAI-compatible APIs, and native Ollama
```

## Configuration

TALK can be configured with CLI flags or environment variables.

| Option | Default | Description |
| --- | --- | --- |
| `--api-provider` | `TALK_API_PROVIDER`, `LLM_API_PROVIDER`, or `openai` | Backend mode: `openai` for OpenAI-compatible `/v1` Chat Completions, `ollama` for native Ollama `/api/chat`. |
| `--base-url` | Provider-dependent | For `openai`: `FASTFLOWLM_BASE_URL` or `http://127.0.0.1:52625/v1`. For `ollama`: `OLLAMA_HOST` or `http://127.0.0.1:11434`. |
| `--api-key` | Provider-dependent | For `openai`: `FASTFLOWLM_API_KEY` or `flm`. For `ollama`: `OLLAMA_API_KEY` or empty string. |
| `--model` | Provider-dependent | For `openai`: `FASTFLOWLM_MODEL` or `qwen3.5:9b`. For `ollama`: `OLLAMA_MODEL`, `FASTFLOWLM_MODEL`, or `qwen3.5:9b`. |
| `--host` | `127.0.0.1` | Web server host. |
| `--port` | `8000` | Web server port. |
| `--shell` | `$SHELL` or `/bin/bash` | Shell launched in the terminal backend. |
| `--cwd` | current working directory | Terminal working directory. |
| `--terminal-backend` | `TALK_TERMINAL_BACKEND` or `auto` | Terminal runtime backend: `auto`, `pty`, or `tmux`. `auto` uses `tmux` when available. |
| `--prompt` | none | Startup prompt; if omitted, enter it in the UI. |
| `--temperature` | `0.0` | LLM sampling temperature. |
| `--max-steps` | `40` | Maximum agent loop steps per run. |
| `--tool-choice` | `FASTFLOWLM_TOOL_CHOICE` or `required` | Tool-choice strategy for OpenAI-compatible mode: `required`, `auto`, `none`, or `omit`. |
| `--flm-tools-mode` | `TALK_FLM_TOOLS_MODE` or `auto` | FastFlowLM tool mode: `auto`, `native`, or `inline`. `inline` lets TALK parse `<|tool_call>` blocks itself. |
| `--empty-retries` | `2` | Retries when the model returns no content and no tool calls; also used for thinking-only retry budget. |
| `--llm-error-retries` | `5` | Retries for transient LLM/backend transport errors such as read timeouts. |
| `--terminal-context-chars` | `6000` | Trailing terminal characters attached to each LLM request. |
| `--terminal-tool-delay-ms` | `500` | Delay before attaching fresh terminal output after terminal-changing tools. |
| `--memory-enabled` / `--no-memory-enabled` | enabled | Enable or disable small session RAG memory. |
| `--memory-max-items` | `200` | Maximum number of facts kept in session memory. |
| `--memory-context-items` | `5` | Relevant memory items automatically attached to each LLM request. |
| `--supervisor-enabled` / `--no-supervisor-enabled` | enabled | Enable or disable the passive supervisor. |
| `--no-supervisor` | off | Compatibility shortcut that disables the passive supervisor. |
| `--supervisor-interval-steps` | `5` | Run passive supervisor review after this many completed agent steps. |
| `--supervisor-timeout-seconds` | `8.0` | Maximum time for one background supervisor review before the result is ignored. |
| `--control-directive-ttl-steps` | `5` | How many agent steps a human/supervisor control directive remains active. |
| `--max-request-chars` | `60000` | Approximate request character budget before conversation compaction. |
| `--compact-keep-recent-messages` | `30` | Number of newest messages kept verbatim during compaction. |
| `--compact-tool-result-chars` | `4000` | Maximum size of large strings inside tool results in the request copy. |
| `--reasoning-effort` | `TALK_REASONING_EFFORT`, `FASTFLOWLM_REASONING_EFFORT`, or `high` | Thinking/reasoning level: `none`, `low`, `medium`, `high`. |
| `--no-think` | off | Shortcut for `--reasoning-effort none`. |
| `--think` | off | Compatibility flag; thinking is already high by default. |
| `--log-dir` | `logs` | Directory for debug, conversation, and memory logs. |

## Web UI controls

- **Start agent** starts a new agent run from the prompt box.
- **Pause** requests the active run to pause without clearing conversation or terminal state.
- **Resume** continues a paused run from the current in-memory state.
- **Save session** exports a raw `.talk-session.json` snapshot.
- **Load session** imports a raw session snapshot and replaces the current agent/session state.
- **Skip generation** cancels the active LLM stream when it appears stuck or repetitive.
- **Clear conversation** clears the UI and backend model context.
- The terminal/LLM panels can be resized with the divider.

## Snapshot security

Session snapshots are raw JSON files and may contain sensitive local context, including conversation history, terminal scrollback, file paths, task state, and memory items. Store them like private logs.

When loading a snapshot:

- The current agent state is replaced.
- The agent is restored paused by default.
- `tmux` sessions are reattached when possible.
- If live `tmux` sessions are missing, TALK creates replacement shells and preserves available metadata/scrollback.

## Safety warning

TALK gives an LLM access to a real local terminal. Run it only in environments where command execution is acceptable.

Recommended safety practices:

- Use a temporary test directory, container, disposable VM, or restricted user account.
- Keep the web server bound to `127.0.0.1` unless you fully understand the risks.
- Do not run destructive commands without explicit review.
- Treat all generated terminal actions as untrusted until verified.
- Treat saved session snapshots as private data.

## Changelog

### v1.3

v1.3 is the current version and focuses on long-running-agent control, recoverability, safer shell interaction, and stronger backend/tool-call resilience.

#### Added

- **Terminal backend selection**
  - Added `--terminal-backend auto|pty|tmux`.
  - Added `tmux` session creation, attachment, pane capture, current-path detection, and foreground-command detection.
  - Added per-run `terminal_run_id` and deterministic per-session `tmux` names.

- **Session snapshots**
  - Added `SessionSnapshotManager`.
  - Added session export/import for messages, memory, root goal, tasks, terminal sessions, pending verifications, tool-call recovery metadata, supervisor state, control directives, and LLM UI history.
  - Added UI save/load controls and `.talk-session.json` export/import flow.

- **Agent pause/resume/skip controls**
  - Added agent pause state.
  - Added generation skip/cancel support for active streams.
  - Added resume behavior that continues from existing in-memory context.
  - Added WebSocket message types for `skip_generation`, `pause_agent`, `resume_agent`, `save_session`, and `load_session`.

- **Root goal management**
  - Added `RootGoalManager`.
  - Added asynchronous root-goal summary generation.
  - Added persistent `[root_user_goal]` system block for long tasks.

- **Passive supervisor**
  - Added `SupervisorManager`.
  - Added periodic background progress review.
  - Added supervisor decisions: `no_action`, `add_directive`, `replace_directive`, `mark_consumed`, and `keep_directive`.

- **Control directives**
  - Added `ControlDirectiveManager`.
  - Added short-lived human/supervisor directives with TTL.
  - Added directive injection into model context.

- **Shell continuation safety**
  - Added shell continuation prompt detection.
  - Added shell text safety analysis before sending newline-terminated commands.
  - Added blocked-result metadata and recovery hints for incomplete shell commands.

- **Request-history repair**
  - Added tool-call ID normalization.
  - Added repair of orphan tool messages.
  - Added synthetic tool results for assistant tool calls missing matching tool responses.

#### Changed

- The UI action model changed from `Start agent` / `Step` to a stateful `Start` / `Pause` / `Resume` flow.
- The right-side panel is now resizable.
- `terminal_read` results now include shell continuation state and recovery hints.
- Terminal delayed-output capture now reports `shell_continuation_prompt`, `continuation_prompt`, and richer state metadata.
- `terminal_send_text` descriptions and system instructions now prefer quoted heredocs for multiline/quote-heavy text.
- Human chat while the agent is active is treated as a control directive rather than a separate new task.
- LLM request construction now includes root goal and active control directives when available.
- `/health` now exposes root goal, pause, supervisor, directive, native-tooling fallback, and terminal backend state.

#### Fixed / improved

- Improved protection against commands that leave the shell stuck at continuation prompts.
- Improved recovery when the model omits required tool arguments.
- Improved behavior when the model describes a future command/action but does not actually call a tool.
- Improved repeated-failure handling: the agent is nudged to pivot after repeated failed attempts.
- Improved transient LLM error handling with clearer retry nudges.
- Improved compatibility with backend-native tool-call failures by retrying with inline tool mode when appropriate.
- Improved request compatibility by repairing invalid tool-call/tool-result history before sending it back to the model.
- Improved Ollama/OpenAI-compatible routing when the configured Ollama base URL already points at `/v1`.
- Improved terminal verification handling around control keys and shell continuation prompts.

#### Dependency changes

- No new Python package dependency compared with v1.2.
- Optional `tmux` system dependency for best snapshot/reattach behavior.

### v1.2

v1.2 was a substantial runtime upgrade over v1.1.

#### Added

- **Native Ollama provider**
  - Added `--api-provider openai|ollama`.
  - Added native Ollama `/api/chat` streaming through `httpx`.
  - Added conversion between OpenAI-style tool calls and Ollama tool calls.
  - Added Ollama-aware thinking support through the `think` request field.
  - Added provider-specific defaults for base URL, API key, and model.

- **Multi-terminal PTY sessions**
  - Added `TerminalSession` management.
  - Added `terminal_create_session`.
  - Added `terminal_list_sessions`.
  - Added `terminal_switch_session`.
  - Added `terminal_close_session`.
  - Added `session_id` support to terminal tools.
  - Added `session_id` support to file tools so file operations can resolve paths relative to a chosen terminal session.
  - Added automatic session creation when the current session is `Working` and a new command is submitted without a target `session_id`.

- **Terminal session state tracking**
  - Tracks idle/Working state.
  - Tracks active app and active command.
  - Tracks prompt visibility.
  - Tracks terminal current working directory.
  - Broadcasts session state to the web UI.
  - Adds a background session status monitor.

- **Task coordination**
  - Added `task_declare`.
  - Added `task_mark_done`.
  - Added `task_status`.
  - Tasks can declare dependencies so the runtime can avoid starting dependent work too early.

- **FastFlowLM inline tool mode**
  - Added `--flm-tools-mode auto|native|inline`.
  - Added `<|tool_call>call:tool_name{...}<tool_call|>` parser.
  - Useful for FastFlowLM/Gemma-style backends that stream reasoning text but do not expose OpenAI-native tool calls reliably.

- **Improved LLM error handling**
  - Added `--llm-error-retries`.
  - Retries transient transport/backend errors with backoff.
  - Keeps the task unfinished instead of marking completion after backend failure.

- **Stronger completion verification**
  - The agent is instructed to inspect terminal results before `finish_task`.
  - `finish_task` is blocked when terminal commands were sent but their results were not verified.
  - Starting a command is no longer treated as successful completion.

#### Changed

- `terminal_read`, `terminal_send_text`, `terminal_send_keys`, and `terminal_resize` accept an optional `session_id`.
- `file_search`, `file_read`, and `file_write` accept an optional `session_id`.
- Terminal output attached after terminal-writing tools comes from the targeted session.
- The system prompt requires `terminal_list_sessions` before terminal operations.
- Tool-use discipline is stricter: the model is nudged to call tools instead of only describing the next command.
- The web UI receives terminal session metadata, not only raw terminal output.
- Runtime defaults are provider-aware instead of assuming only FastFlowLM/OpenAI-compatible APIs.

#### Fixed

- Fixed a workflow issue where a UI step could force `max_steps=1` and stop the agent too early.
- Improved recovery from malformed fake tool-call JSON.
- Added repair for bare `_request_...` marker keys injected into streamed JSON.
- Improved parsing of loose JSON/Python-style tool arguments.
- Reduced risk of false completion after terminal actions.
- Improved behavior when a session is busy with an interactive app, REPL, editor, or long-running command.
- Improved resilience when backends reject `tool_choice=required`.

#### Dependency changes

- Added `httpx` for native Ollama streaming.

### v1.1

v1.1 is the baseline version.

#### Included

- OpenAI-compatible Chat Completions client through `openai.AsyncOpenAI`.
- FastFlowLM-oriented defaults.
- Single PTY terminal session.
- Native terminal tools:
  - `terminal_read`
  - `terminal_send_text`
  - `terminal_send_keys`
  - `terminal_resize`
  - `sleep`
  - `finish_task`
- File tools:
  - `file_search`
  - `file_read`
  - `file_write`
- Session memory tools:
  - `memory_save`
  - `memory_search`
  - `memory_list`
  - `memory_forget`
- Streaming LLM output with optional thinking/reasoning fields.
- Fallback parser for fake tool calls inside normal text.
- Browser UI with xterm.js and right-side LLM conversation/debug panel.
- Conversation reset button.
- JSONL logs for debug and conversation traces.
- Context compaction and large tool-result trimming.

## Project status

TALK is a compact experimental agent runtime. Backend compatibility can vary across OpenAI-compatible providers, especially around streaming tool calls, reasoning/thinking fields, and tool-call formatting. v1.3 improves long-running task reliability by adding root-goal tracking, pause/resume/skip controls, session snapshots, optional `tmux` reattachment, passive supervision, control directives, shell-continuation safety, repeated-failure pivoting, and stronger tool-call history repair.
