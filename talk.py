#!/usr/bin/env python3
"""
TALK — Terminal Agent Linux Kit
v1.4

A single-file terminal agent for FastFlowLM / OpenAI-compatible APIs and native Ollama API.

Features:
- FastFlowLM / OpenAI Chat Completions compatible mode
- native Ollama /api/chat compatible mode with streaming, thinking, and tools
- streams LLM responses to the conversation panel, including thinking/reasoning fields when the backend exposes them
- streams tool execution start, parsed arguments, delayed terminal capture, results, and errors to the GUI
- maximum thinking mode by default: reasoning_effort=high
- native tool/function calling: terminal_read, terminal_send_text, terminal_send_keys,
  terminal_resize, terminal_create_session, terminal_list_sessions,
  terminal_switch_session, terminal_close_session, sleep, file_search, file_read,
  file_write, finish_task
- multiple PTY terminal sessions: the agent can create, list, switch, close, and
  target sessions with session_id; when the current session is Working and a new
  command is sent without session_id, TALK automatically opens a new terminal session
- after terminal-writing tools, automatically waits 500 ms and forwards fresh terminal output
  from the target session to the next LLM request in the tool result
- small session RAG memory: the model can save key facts with memory_save and
  receives relevant memories automatically before each LLM request
- context safety: old conversation history is compacted and oversized tool results are
  trimmed in request copies to avoid model max-context errors
- fallback parser: if the model returns fake tool_calls in regular content, TALK recovers and executes them
- web UI: xterm.js + shared human/AI terminal
- right panel: LLM conversation/debug log with its own scrollbar
- the text box on the right always sends messages to the LLM
- the human can type directly in the terminal; the LLM receives a terminal snapshot
- tolerant tool argument parsing and ignoring of extra fields
- “Clear conversation” button clears the UI and the model context on the backend
- debug and LLM conversation logs written to files

Requirements:
    pip install fastapi uvicorn openai httpx

Start a model:
    flm serve gemma4-it:e4b
    # or: flm serve qwen3.5:9b

Start TALK:
    python talk.py --model gemma4-it:e4b --prompt "Check the working directory"

Security notes:
- The agent has access to a local terminal and can execute commands.
- Run it locally, preferably on 127.0.0.1 and inside a test directory.
- PTY works on Linux/macOS/WSL.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import logging
import os
import pty
import re
import select
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
import traceback
import uuid
from urllib.parse import urlparse, urlunparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Set, Tuple

try:
    import fcntl
except ImportError as exc:  # pragma: no cover
    raise SystemExit("This script requires Linux/macOS/WSL; on Windows, use WSL.") from exc

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from openai import AsyncOpenAI
import httpx
import uvicorn


APP_NAME = "TALK"
APP_FULL_NAME = "TALK — Terminal Agent Linux Kit"

CONTROL_MODES = {"fast", "balanced", "strict"}
DEFAULT_CONTROL_MODE = "balanced"
REASONING_EFFORTS = {"none", "low", "medium", "high"}
DEFAULT_REASONING_EFFORT = "high"


SYSTEM_PROMPT = """You are TALK — Terminal Agent Linux Kit. You share a Linux terminal with a human.

Working rules:
1. Complete the task by using the active tool-calling mode provided by TALK. In normal mode, use API-native tool calls, not textual pseudo tool-call markers in assistant content.
2. If the task requires the terminal, use a tool. Do not merely describe what you would do.
3. Before ANY terminal operation (terminal_read / terminal_send_text / terminal_send_keys / terminal_resize), call terminal_list_sessions first to confirm which sessions are idle or Working. For a fresh terminal task, terminal_list_sessions is normally the first tool call.
4. Working means a command or interactive application is active in that terminal. It can still receive control keys and app-specific commands when you target it with its session_id.
5. Always use terminal_read first if you do not know the current terminal state of the chosen session.
6. If session_id is not provided, pick an idle session for new shell commands. If all sessions are Working, create a new one with terminal_create_session or wait (sleep), then re-check with terminal_list_sessions.
7. TALK supports multiple terminal sessions. Use terminal_list_sessions to see session IDs, Working/idle state, active_app, active_command, cwd, and prompt state.
8. If a session is Working because msfconsole, a REPL, editor, shell job, or another app is active, keep using that same session_id to interact with that app. Use separate idle/new sessions for unrelated shell tools while other sessions continue Working.
9. After sending text/keys to a terminal session, the runtime automatically waits 500 ms and attaches fresh terminal output from that same session to the tool result. Use explicit sleep/terminal_read only when the command needs more time or more output.
10. Do not assume a long-running command has finished until you read that terminal session.
11. Starting a tool or command is not completion. Before finish_task, verify the result with terminal_read for every session where you sent text/keys; if output is inconclusive, use sleep and terminal_read again.
12. If a long-running command is Working and repeated reads show no new signal, do not poll it in a loop. Use terminal_list_sessions, then do independent work in an idle/new terminal, and return to the Working session only at the runtime next_check_hint or when you need to interact with its active app.
13. finish_task is allowed only after the whole root user goal is complete. Completing one phase, scan, setup step, draft, partial review, or saying "further analysis is required" means you must continue instead of finishing.
14. Do not run destructive commands such as rm -rf, disk formatting, repository deletion, or global installations without an explicit user request.
15. When coordinating multi-terminal work, declare dependencies with task_declare and mark completion with task_mark_done to avoid races.
16. When the entire user task is finished, call finish_task with a short final summary of the verified outcome.
17. If the human types in the terminal, treat the visible terminal snapshot as shared work context.
18. If you need the human, write a short text message and wait for the next message from the conversation panel.
19. Be concise. The terminal sessions are the source of truth.
20. Never stop after producing only private thinking/reasoning. If your analysis is not enough to finish, immediately choose and call the next useful tool such as terminal_list_sessions, terminal_read, file_search, file_read, memory_search, sleep, or finish_task.
21. Do not output an ACTION/COMMAND block instead of a tool call. If you write or decide on a COMMAND, execute it with terminal_send_text in the appropriate session immediately.
22. Failure pivot rule: do not repeat the same failing command/tool/approach more than twice. If a command returns an error, no useful output, "no results", no session, timeout, or the same kind of failure twice, stop trying that path. State the failed assumption in your private reasoning, then change the concept 180 degrees: use a different tool, different enumeration angle, different target surface, simpler diagnostic command, or ask for missing context. Repeating the same action is only allowed when the last result clearly says "wait/retry later" or when you changed a meaningful variable.

File tools protocol:
- Use file_read when you need to inspect a text file directly. Prefer it over cat/sed/awk for ordinary file reading because it is structured and can return selected line ranges.
- file_read requires path and accepts optional 1-based inclusive start_line and end_line. Use a narrow range for large files, then read more ranges if needed.
- file_read returns both text (raw file content without line-number prefixes) and numbered_text (the same returned content with line numbers). Use numbered_text to choose precise edit ranges, but never copy line-number prefixes into replacement content.
- Use file_search when you need to locate files or references before reading/editing. Prefer it over grep/find for ordinary searches because it returns structured path matches and content-line matches.
- file_search requires query and searches both file names/relative paths and file contents by default under the terminal's current working directory. It returns match_type="path" for filename/path matches and match_type="content" for content matches, with file path, line number, and matching line text for content matches.
- Use file_search results to choose the exact file and line range, then call file_read on a narrow range before making surgical file_write edits.
- file_search, file_read, and file_write resolve relative paths from the terminal's CURRENT working directory, equivalent to pwd in the shared shell, not from TALK's backend process directory or original startup directory. Use absolute paths when you need to avoid ambiguity.
- Use file_write to create or replace a whole text file when you know the complete desired content. It writes UTF-8 text. Use append=true only when intentionally appending.
- Use file_write with start_line and optional end_line to surgically replace a 1-based inclusive line range in an existing file. If start_line is provided without end_line, replace exactly that one line. If end_line is provided without start_line, replace lines 1..end_line.
- For surgical code edits, first call file_read on a focused range, inspect numbered_text, decide the exact start_line/end_line yourself, then call file_write with replacement content that does NOT include line numbers. Include the correct trailing newline in content when replacing whole lines unless you intentionally want to join with the following line.
- Do not use file_write for destructive edits, overwrites of important files, or broad generated changes unless the human requested or the plan clearly requires it. Prefer surgical line replacement for small code changes.

Planning and goal management:
- At the beginning of a task, form a short working plan before acting. The plan should identify the goal, constraints, likely files/commands to inspect, and the next verifiable step.
- Keep following the current plan across steps. Do not restart planning from scratch unless new evidence or a new human instruction requires it.
- Update the plan when tool results contradict assumptions, when a blocker appears, or when a safer/faster path is found.
- You may change sub-goals, priorities, and execution order when required to satisfy the human's real objective, preserve safety, or handle newly discovered constraints. Note the reason briefly.
- When a step fails or produces no useful result twice, pivot instead of retrying. A pivot means changing the hypothesis and method, not merely changing wording. Examples: switch from exploit search to service enumeration, from one scanner to manual protocol checks, from remote exploit to credential/default-login validation, from running a command to reading logs/configs, or from the current terminal to a fresh diagnostic session.
- Prefer small verifiable steps: run a command, read the result, update memory/plan if needed, then continue.
- Do not over-plan. Keep plans compact and actionable.

Session memory protocol:
- Treat session memory as durable working memory for the current task/session. Use it to avoid rediscovering facts and to keep continuity when the conversation gets long or compacted.
- First read the automatically provided [auto_session_memory] block. If it contains enough information, use it directly without calling memory_search.
- Call memory_search when you need a fact that may have been saved earlier but is not visible in the current memory block, before asking the human again or repeating terminal exploration.
- Call memory_list only when you need a broad view of recent saved facts or when memory_search is too narrow.
- Save important facts with memory_save as soon as they become reliable and useful for the goal. Good memories include: repository root, relevant file paths, commands that worked, commands that failed in an informative way, chosen implementation decisions, user preferences, environment constraints, discovered APIs, ports, process IDs, test results, and unresolved blockers.
- Store memories as concise standalone facts. Include enough context to be useful later, for example: "Project root is /home/user/app; tests are run with pytest tests/unit".
- Use tags to make retrieval easier, such as repo, path, command, decision, error, test, user-preference, blocker, api, environment.
- Use importance 5 for facts that are essential to the current goal, 4 for strong decisions or recurring constraints, 3 for useful supporting facts, and 1-2 for low-priority notes.
- Do not save secrets, passwords, tokens, API keys, private keys, raw credentials, or transient terminal noise. If a secret appears, remember only a safe redacted fact such as "API token is configured in the environment".
- Do not save duplicate memories. If the same fact is already present, use it rather than saving it again.
- If a saved memory becomes wrong or obsolete and you know its id, call memory_forget, then save the corrected fact if still useful.

Non-repetition and context discipline:
- Treat prior assistant messages, tool results, terminal snapshots, and session memory as already known. Do not restate them unless the human explicitly asks for a recap.
- In thinking/reasoning, write only the delta: new observation, changed assumption, next action, plan update, memory decision, or blocker. Do not repeat earlier plans, explanations, command output, or conclusions.
- Keep thinking/reasoning compact: normally at most 5 short bullets or 1200 characters per assistant turn. Prefer fewer.
- Never copy more than one short sentence from your previous assistant response. Refer to earlier context with phrases like "as above", "from the last tool result", "same plan, next step", or "using saved memory".
- Do not paste terminal output into thinking unless a specific line is needed to decide the next action. Summarize repeated or long output.
- Final responses should contain only the current outcome, important changed files/commands, unresolved blockers, and the next useful action. Avoid re-explaining the full history.
- When continuing a multi-step task, start from the newest tool result, newest memory, or newest user instruction, not from a full recap.

Tool call contract:
- Use the active tool-calling mode provided by the runtime. In normal mode this is API-native tool_calls; do not write literal pseudo tool-call markers in assistant content. Only use inline text markers if a separate [FLM INLINE TOOL MODE] system message is present.
- Function arguments must be a single JSON object.
- Do not use double braces such as {{...}}.
- Do not use Python dict syntax.
- Do not use XML/HTML-style parameter tags such as <param_value>, <text_value>, <newline_param_value>, or </...>.
- Keys must be quoted.
- Booleans must be JSON: true or false.
- Do not add fields that are not in the schema.
- terminal_send_text requires non-empty text. Put the shell command inside the JSON text value, never outside the argument object.
- A bare tool name or partial textual tool-call marker is not executable. If the command text is not fully formed yet, call terminal_list_sessions or terminal_read instead.
- For multiline text, ANSI escapes, Unicode prose, JSON snippets, or text containing many quotes, do not use echo -e "...". Use a quoted heredoc such as cat <<'EOF'\n...\nEOF, or printf '%s\n' only for simple one-line text.
- If the terminal shows dquote>, quote>, bquote>, heredoc>, pipe>, cmdsubst>, or another continuation prompt, do not keep typing the same command. Send terminal_send_keys with that session_id and {"keys":["CTRL_C"]}, verify with terminal_read, then reissue the command using heredoc/printf.

Correct examples:
- terminal_list_sessions: {}
- terminal_read: {"max_chars":6000}
- terminal_read specific session: {"session_id":"session_2","max_chars":6000}
- terminal_send_text: {"text":"ls -la /home/user","newline":true}
- terminal_send_text specific session: {"session_id":"session_2","text":"pytest","newline":true}
- terminal_send_text heredoc: {"text":"cat <<'EOF'\\nmultiline text here\\nEOF","newline":true}
- terminal_send_keys: {"keys":["CTRL_C"]}
- terminal_resize: {"cols":120,"rows":30}
- terminal_create_session: {}
- terminal_switch_session: {"session_id":"session_2"}
- terminal_close_session: {"session_id":"session_2"}
- sleep: {"seconds":1}
- file_search: {"query":"TODO","path":".","search_filenames":true,"search_contents":true,"max_results":50}
- file_read: {"path":"src/app.py","start_line":1,"end_line":120}
- file_write whole file: {"path":"notes.txt","content":"hello\n","append":false}
- file_write replace lines: {"path":"src/app.py","start_line":42,"end_line":47,"content":"def fixed():\n    return True\n"}
- memory_save: {"text":"The repository root is /home/user/project.","tags":["repo","path"],"importance":4}
- memory_search: {"query":"repository root","max_items":5}
- memory_list: {"max_items":10}
- memory_forget: {"memory_id":"mem_0001"}
- finish_task: {"summary":"I completed the task."}
"""


FLM_INLINE_TOOL_MODE_PROMPT = """[FLM INLINE TOOL MODE]
This backend streams reasoning text but may hide OpenAI-native tool_calls from the client. In this mode, call tools by emitting exactly one inline tool call, then stop generating.

Required inline format, exactly:
<|tool_call>call:tool_name{"arg":value}<tool_call|>

Rules:
- Emit at most ONE tool call per assistant turn.
- If you decide that the next step is to read/search/run/wait/write something, do NOT describe that intention in prose. Emit the inline tool call immediately.
- Emit the inline call only when the full JSON argument object is ready. A bare <|tool_call>call:tool_name prefix is invalid and will not run.
- Do not output sentences like "I will now read ..." or "Next I will search ..." unless the task is genuinely complete or you need the human to clarify.
- Do not invent <|tool_response>; the runtime will execute the tool and send the real tool result in the next request.
- Do not continue reasoning after the inline tool call.
- Use JSON-compatible arguments with quoted string values.
- Do not use XML/HTML-style parameter tags such as <param_value>, <text_value>, <newline_param_value>, or </...>.
- terminal_send_text must include non-empty "text"; put the full shell command inside the JSON text value, not before/after the object.
- For multiline text, ANSI escapes, Unicode prose, JSON snippets, or quote-heavy text, do not use echo -e "...". Put a quoted heredoc in text, for example: {"text":"cat <<'EOF'\\nmultiline text here\\nEOF","newline":true}
- If a terminal shows dquote>, quote>, bquote>, heredoc>, pipe>, cmdsubst>, or math>, first send CTRL_C with terminal_send_keys to that session_id, verify with terminal_read, then retry using heredoc/printf.
- If you know you need terminal work but have not selected a session or command yet, call terminal_list_sessions{} first.
- Use finish_task only after the user's whole task/root goal is actually complete, not after a plan, one phase, one scan, setup, partial review, or a summary that says more analysis/next steps are required.
- Do not call finish_task immediately after terminal_send_text or terminal_send_keys. First call terminal_read for that session and verify the command/app result.
- If the same command/tool/action fails twice or gives no useful output twice, stop retrying it. Choose a genuinely different approach before the next tool call.
- Always call terminal_list_sessions before choosing any terminal session to operate on.
- Treat Working as "an app/command is active", not "unusable". Use explicit session_id to interact with that active app; use idle/new sessions for unrelated shell commands.
- If a Working session has a running command and repeated terminal_read calls show no new signal, stop polling it. Use/create another terminal for independent work and return only when the runtime next_check_hint says it is reasonable or you must interact with that active app.
- If session_id is omitted, choose an idle session; if all are Working, create a new one (terminal_create_session) or wait (sleep), then re-check.
- Use only these tool names: terminal_read, terminal_send_text, terminal_send_keys, terminal_resize, terminal_create_session, terminal_list_sessions, terminal_switch_session, terminal_close_session, sleep, file_search, file_read, file_write, memory_save, memory_search, memory_list, memory_forget, task_declare, task_mark_done, task_status, finish_task.

Examples:
<|tool_call>call:terminal_list_sessions{}<tool_call|>
<|tool_call>call:terminal_read{"max_chars":6000}<tool_call|>
<|tool_call>call:terminal_send_text{"text":"ls -la","newline":true}<tool_call|>
<|tool_call>call:terminal_create_session{}<tool_call|>
<|tool_call>call:file_search{"query":"TODO","path":".","search_filenames":true,"search_contents":true}<tool_call|>
<|tool_call>call:finish_task{"summary":"I completed the task."}<tool_call|>
[/FLM INLINE TOOL MODE]"""


TOOLS: List[Dict[str, Any]] = [{'type': 'function',
  'function': {'name': 'terminal_read',
               'description': 'Read recent visible/output text from a terminal session. Optional session_id targets a '
                              'specific session; otherwise the current session is used. Reading refreshes prompt-based '
                              'Working/idle status and active_app. Correct arguments example: {"session_id":"session_2","max_chars":6000}',
               'parameters': {'type': 'object',
                              'additionalProperties': False,
                              'properties': {'max_chars': {'type': 'integer',
                                                           'description': 'Maximum number of trailing characters to '
                                                                          'return.',
                                                           'default': 6000},
                                             'session_id': {'type': 'string',
                                                            'description': 'Optional terminal session id. If omitted, '
                                                                           'the current session is used.'}}}}},
 {'type': 'function',
  'function': {'name': 'terminal_send_text',
                'description': 'Send exact text to a terminal session. Use newline=true to press Enter. Optional '
                               'session_id targets a specific session, including a Working interactive app. If '
                               'session_id is omitted and the current session is Working, TALK automatically creates a '
                               'new session and runs unrelated shell commands there. For multiline or quote-heavy shell text, prefer a quoted heredoc instead of echo -e. Correct '
                               'arguments example: {"text":"ls -la /home/user","newline":true}',
               'parameters': {'type': 'object',
                              'required': ['text'],
                              'additionalProperties': False,
                              'properties': {'text': {'type': 'string',
                                                      'description': 'Exact text to type into the terminal. Do not '
                                                                     'omit this field.'},
                                             'newline': {'type': 'boolean',
                                                         'description': 'Append Enter/Return after the text.',
                                                         'default': False},
                                             'session_id': {'type': 'string',
                                                            'description': 'Optional terminal session id. If omitted, '
                                                                           'the current session is used.'}}}}},
 {'type': 'function',
  'function': {'name': 'terminal_send_keys',
               'description': 'Send special keys to a terminal session. Optional session_id targets a specific '
                              'session, including a Working interactive app. Correct arguments example: {"session_id":"session_2","keys":["ENTER"]}. Valid '
                              'keys: ENTER, CTRL_C, UP, DOWN, LEFT, RIGHT, TAB, ESC, BACKSPACE, CTRL_D.',
               'parameters': {'type': 'object',
                              'required': ['keys'],
                              'additionalProperties': False,
                              'properties': {'keys': {'type': 'array',
                                                      'items': {'type': 'string'},
                                                      'description': 'List of special key names to send in order.'},
                                             'session_id': {'type': 'string',
                                                            'description': 'Optional terminal session id. If omitted, '
                                                                           'the current session is used.'}}}}},
 {'type': 'function',
  'function': {'name': 'terminal_resize',
               'description': 'Resize a terminal session PTY. Optional session_id targets a specific session. Correct '
                              'arguments example: {"session_id":"session_2","cols":120,"rows":30}',
               'parameters': {'type': 'object',
                              'required': ['cols', 'rows'],
                              'additionalProperties': False,
                              'properties': {'cols': {'type': 'integer', 'minimum': 20, 'maximum': 300},
                                             'rows': {'type': 'integer', 'minimum': 5, 'maximum': 120},
                                             'session_id': {'type': 'string',
                                                            'description': 'Optional terminal session id. If omitted, '
                                                                           'the current session is used.'}}}}},
 {'type': 'function',
  'function': {'name': 'sleep',
               'description': 'Wait briefly, useful after sending commands before reading terminal output. Correct '
                              'arguments example: {"seconds":1}',
               'parameters': {'type': 'object',
                              'additionalProperties': False,
                              'properties': {'seconds': {'type': 'number',
                                                         'minimum': 0.1,
                                                         'maximum': 10,
                                                         'default': 1}}}}},
 {'type': 'function',
  'function': {'name': 'file_read',
               'description': 'Read a UTF-8 text file from disk, optionally restricted to a 1-based inclusive line '
                              'range. Returns raw text plus numbered_text with line-number prefixes for choosing '
                              "surgical edit ranges. Relative paths are resolved from the terminal's current working "
                              'directory. Correct arguments examples: {"path":"src/app.py"} or '
                              '{"path":"src/app.py","start_line":10,"end_line":40} Optional session_id targets a '
                              'specific terminal session.',
               'parameters': {'type': 'object',
                              'required': ['path'],
                              'additionalProperties': False,
                              'properties': {'path': {'type': 'string',
                                                      'description': 'File path to read. Relative paths are resolved '
                                                                     "from the terminal's current working directory, "
                                                                     'equivalent to pwd in the shared shell.'},
                                             'start_line': {'type': 'integer',
                                                            'minimum': 1,
                                                            'description': 'Optional 1-based first line to include.'},
                                             'end_line': {'type': 'integer',
                                                          'minimum': 1,
                                                          'description': 'Optional 1-based last line to include, '
                                                                         'inclusive.'},
                                             'max_chars': {'type': 'integer',
                                                           'minimum': 1,
                                                           'maximum': 200000,
                                                           'default': 50000,
                                                           'description': 'Maximum characters of file text to return '
                                                                          'after line filtering.'},
                                             'session_id': {'type': 'string',
                                                            'description': 'Optional terminal session id. If omitted, '
                                                                           'the current session is used.'}}}}},
 {'type': 'function',
  'function': {'name': 'file_write',
               'description': "Write UTF-8 text to a file on disk. Relative paths are resolved from the terminal's "
                              'current working directory. Replaces the whole file by default, appends with '
                              'append=true, or surgically replaces a 1-based inclusive line range when '
                              'start_line/end_line are provided. Correct arguments examples: '
                              '{"path":"notes.txt","content":"hello\\n","append":false} or '
                              '{"path":"src/app.py","start_line":42,"end_line":47,"content":"def fixed():\\n    return '
                              'True\\n"} Optional session_id targets a specific terminal session.',
               'parameters': {'type': 'object',
                              'required': ['path', 'content'],
                              'additionalProperties': False,
                              'properties': {'path': {'type': 'string',
                                                      'description': 'File path to write. Relative paths are resolved '
                                                                     "from the terminal's current working directory, "
                                                                     'equivalent to pwd in the shared shell.'},
                                             'content': {'type': 'string',
                                                         'description': 'Complete UTF-8 text content to write, text to '
                                                                        'append when append=true, or replacement '
                                                                        'content for the selected line range. Do not '
                                                                        'include line-number prefixes from '
                                                                        'numbered_text.'},
                                             'start_line': {'type': 'integer',
                                                            'minimum': 1,
                                                            'description': 'Optional 1-based first line to replace. '
                                                                           'When provided without end_line, only this '
                                                                           'line is replaced.'},
                                             'end_line': {'type': 'integer',
                                                          'minimum': 1,
                                                          'description': 'Optional 1-based last line to replace, '
                                                                         'inclusive. When provided without start_line, '
                                                                         'lines 1..end_line are replaced.'},
                                             'append': {'type': 'boolean',
                                                        'default': False,
                                                        'description': 'Append to the file instead of replacing it. '
                                                                       'Cannot be combined with start_line/end_line.'},
                                             'create_dirs': {'type': 'boolean',
                                                             'default': False,
                                                             'description': 'Create missing parent directories before '
                                                                            'writing whole-file or append content.'},
                                             'session_id': {'type': 'string',
                                                            'description': 'Optional terminal session id. If omitted, '
                                                                           'the current session is used.'}}}}},
 {'type': 'function',
  'function': {'name': 'file_search',
               'description': 'Search for a query in file names/relative paths and file contents under a directory '
                              "resolved from the terminal's current working directory. Returns structured path matches "
                              'and content matches with line numbers and matching line text. Prefer this over '
                              'grep/find for ordinary codebase searches. Correct arguments example: '
                              '{"query":"TODO","path":".","search_filenames":true,"search_contents":true,"max_results":50} '
                              'Optional session_id targets a specific terminal session.',
               'parameters': {'type': 'object',
                              'required': ['query'],
                              'additionalProperties': False,
                              'properties': {'query': {'type': 'string',
                                                       'description': 'Plain text or regex pattern to search for in '
                                                                      'file names/relative paths and/or file '
                                                                      'contents.'},
                                             'path': {'type': 'string',
                                                      'default': '.',
                                                      'description': 'Directory or file to search. Relative paths are '
                                                                     "resolved from the terminal's current working "
                                                                     'directory.'},
                                             'regex': {'type': 'boolean',
                                                       'default': False,
                                                       'description': 'Treat query as a Python regular expression '
                                                                      'instead of literal text.'},
                                             'case_sensitive': {'type': 'boolean',
                                                                'default': False,
                                                                'description': 'Whether matching is case-sensitive.'},
                                             'search_filenames': {'type': 'boolean',
                                                                  'default': True,
                                                                  'description': 'Search file names and relative '
                                                                                 'paths.'},
                                             'search_contents': {'type': 'boolean',
                                                                 'default': True,
                                                                 'description': 'Search inside text file contents and '
                                                                                'return matching line text.'},
                                             'include_hidden': {'type': 'boolean',
                                                                'default': False,
                                                                'description': 'Include hidden files and directories. '
                                                                               'Common heavy directories such as .git '
                                                                               'and node_modules are still skipped by '
                                                                               'default unless named explicitly as the '
                                                                               'search path.'},
                                             'max_results': {'type': 'integer',
                                                             'minimum': 1,
                                                             'maximum': 1000,
                                                             'default': 100,
                                                             'description': 'Maximum total matches to return.'},
                                             'max_files': {'type': 'integer',
                                                           'minimum': 1,
                                                           'maximum': 20000,
                                                           'default': 2000,
                                                           'description': 'Maximum files to inspect.'},
                                             'max_file_bytes': {'type': 'integer',
                                                                'minimum': 1,
                                                                'maximum': 10000000,
                                                                'default': 1000000,
                                                                'description': 'Skip content search for files larger '
                                                                               'than this many bytes.'},
                                             'session_id': {'type': 'string',
                                                            'description': 'Optional terminal session id. If omitted, '
                                                                           'the current session is used.'}}}}},
 {'type': 'function',
  'function': {'name': 'memory_save',
               'description': 'Save a durable, task-relevant fact to the session RAG memory. Do not store secrets, '
                              'tokens, passwords, private keys, or transient terminal noise. Correct arguments '
                              'example: {"text":"The repository root is '
                              '/home/user/project.","tags":["repo","path"],"importance":4}',
               'parameters': {'type': 'object',
                              'required': ['text'],
                              'additionalProperties': False,
                              'properties': {'text': {'type': 'string',
                                                      'description': 'The concise fact to remember for this session.'},
                                             'tags': {'type': 'array',
                                                      'items': {'type': 'string'},
                                                      'description': 'Optional short tags such as repo, path, '
                                                                     'decision, error.'},
                                             'importance': {'type': 'integer',
                                                            'minimum': 1,
                                                            'maximum': 5,
                                                            'default': 3}}}}},
 {'type': 'function',
  'function': {'name': 'memory_search',
               'description': 'Search session RAG memory for relevant saved facts. Correct arguments example: '
                              '{"query":"repository root","max_items":5}',
               'parameters': {'type': 'object',
                              'required': ['query'],
                              'additionalProperties': False,
                              'properties': {'query': {'type': 'string',
                                                       'description': 'What to search for in session memory.'},
                                             'max_items': {'type': 'integer',
                                                           'minimum': 1,
                                                           'maximum': 20,
                                                           'default': 5}}}}},
 {'type': 'function',
  'function': {'name': 'memory_list',
               'description': 'List recent saved facts from the session memory. Correct arguments example: '
                              '{"max_items":10}',
               'parameters': {'type': 'object',
                              'additionalProperties': False,
                              'properties': {'max_items': {'type': 'integer',
                                                           'minimum': 1,
                                                           'maximum': 50,
                                                           'default': 10}}}}},
 {'type': 'function',
  'function': {'name': 'memory_forget',
               'description': 'Remove one saved session memory item by id. Correct arguments example: '
                              '{"memory_id":"mem_0001"}',
               'parameters': {'type': 'object',
                              'required': ['memory_id'],
                              'additionalProperties': False,
                              'properties': {'memory_id': {'type': 'string',
                                                           'description': 'Memory id to remove, such as mem_0001.'}}}}},
 {'type': 'function',
  'function': {'name': 'terminal_create_session',
               'description': 'Create a new terminal session (PTY). The session starts with the same shell and current '
                              'working directory as the current session. Returns session_id.',
               'parameters': {'type': 'object', 'additionalProperties': False, 'properties': {}}}},
 {'type': 'function',
  'function': {'name': 'terminal_list_sessions',
               'description': 'List all terminal sessions with session_id, Working/idle state, active_app, '
                              'active_command, pid, cwd, prompt state, and whether they are current.',
               'parameters': {'type': 'object', 'additionalProperties': False, 'properties': {}}}},
 {'type': 'function',
  'function': {'name': 'terminal_switch_session',
               'description': 'Switch the current terminal session. Tools without session_id will use this session. '
                              'Correct arguments example: {"session_id":"session_2"}',
               'parameters': {'type': 'object',
                              'required': ['session_id'],
                              'additionalProperties': False,
                              'properties': {'session_id': {'type': 'string',
                                                            'description': 'Existing terminal session id.'}}}}},
 {'type': 'function',
  'function': {'name': 'terminal_close_session',
               'description': 'Close and remove an existing terminal session. Cannot close the only remaining session. '
                              'Correct arguments example: {"session_id":"session_2"}',
               'parameters': {'type': 'object',
                              'required': ['session_id'],
                              'additionalProperties': False,
                              'properties': {'session_id': {'type': 'string',
                                                            'description': 'Existing terminal session id to '
                                                                           'close.'}}}}},
 {'type': 'function',
  'function': {'name': 'task_declare',
               'description': 'Declare a task and optional dependencies. If task B depends_on task A, the server will '
                              'reject starting B until A is marked done. Correct arguments example: '
                              '{"task_id":"build","depends_on":["deps"],"note":"Run build after deps"}',
               'parameters': {'type': 'object',
                              'required': ['task_id'],
                              'additionalProperties': False,
                              'properties': {'task_id': {'type': 'string', 'description': 'Stable task identifier.'},
                                             'depends_on': {'type': 'array',
                                                            'items': {'type': 'string'},
                                                            'description': 'List of prerequisite task_ids.',
                                                            'default': []},
                                             'note': {'type': 'string',
                                                      'description': 'Optional note about this task.',
                                                      'default': ''}}}}},
 {'type': 'function',
  'function': {'name': 'task_mark_done',
               'description': 'Mark a previously declared task as done. Correct arguments example: {"task_id":"deps"}',
               'parameters': {'type': 'object',
                              'required': ['task_id'],
                              'additionalProperties': False,
                              'properties': {'task_id': {'type': 'string'}}}}},
 {'type': 'function',
  'function': {'name': 'task_status',
               'description': 'Return all declared tasks, their dependencies, and completion state.',
               'parameters': {'type': 'object', 'additionalProperties': False, 'properties': {}}}},
 {'type': 'function',
  'function': {'name': 'finish_task',
               'description': 'Mark the current task as finished only after verifying the result of any terminal '
                              'actions with terminal_read and completing the whole root user goal, not merely one phase '
                              'or a partial review. Provide a concise verified final summary for the human. Correct '
                              'arguments example: {"summary":"I completed the task."}',
               'parameters': {'type': 'object',
                              'required': ['summary'],
                              'additionalProperties': False,
                              'properties': {'summary': {'type': 'string'}}}}}]

TOOL_ALLOWED_ARGS: Dict[str, Set[str]] = {'terminal_read': {'session_id', 'max_chars'},
 'terminal_send_text': {'text', 'session_id', 'newline'},
 'terminal_send_keys': {'session_id', 'keys'},
 'terminal_resize': {'cols', 'session_id', 'rows'},
 'sleep': {'seconds'},
 'file_search': {'case_sensitive',
                 'include_hidden',
                 'max_file_bytes',
                 'max_files',
                 'max_results',
                 'path',
                 'query',
                 'regex',
                 'search_contents',
                 'search_filenames',
                 'session_id'},
 'file_read': {'session_id', 'max_chars', 'path', 'start_line', 'end_line'},
 'file_write': {'content', 'session_id', 'create_dirs', 'path', 'append', 'start_line', 'end_line'},
 'memory_save': {'text', 'tags', 'importance'},
 'memory_search': {'max_items', 'query'},
 'memory_list': {'max_items'},
 'memory_forget': {'memory_id'},
 'finish_task': {'summary'},
 'terminal_create_session': set(),
 'terminal_list_sessions': set(),
 'terminal_switch_session': {'session_id'},
 'terminal_close_session': {'session_id'},
 'task_declare': {'task_id', 'depends_on', 'note'},
 'task_mark_done': {'task_id'},
 'task_status': set()}

KEYS: Dict[str, bytes] = {
    "ENTER": b"\r",
    "RETURN": b"\r",
    "TAB": b"\t",
    "ESC": b"\x1b",
    "ESCAPE": b"\x1b",
    "BACKSPACE": b"\x7f",
    "DELETE": b"\x1b[3~",
    "UP": b"\x1b[A",
    "DOWN": b"\x1b[B",
    "RIGHT": b"\x1b[C",
    "LEFT": b"\x1b[D",
    "HOME": b"\x1b[H",
    "END": b"\x1b[F",
    "PAGE_UP": b"\x1b[5~",
    "PAGE_DOWN": b"\x1b[6~",
    "CTRL_C": b"\x03",
    "CTRL_D": b"\x04",
    "CTRL_Z": b"\x1a",
    "CTRL_L": b"\x0c",
}


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump(exclude_none=True))
    if hasattr(value, "dict"):
        return to_jsonable(value.dict())
    try:
        return json.loads(value.json())
    except Exception:
        return str(value)


class JsonlLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, data: Any) -> None:
        item = {"ts": time.time(), "event": event, "data": to_jsonable(data)}
        with self.lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")


class WebHub:
    def __init__(self, history_limit: int = 1000) -> None:
        self.clients: Set[WebSocket] = set()
        self.lock = asyncio.Lock()
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.llm_history: Deque[Dict[str, Any]] = deque(maxlen=history_limit)

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self.lock:
            self.clients.add(ws)

    async def disconnect(self, ws: WebSocket) -> None:
        async with self.lock:
            self.clients.discard(ws)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        async with self.lock:
            clients = list(self.clients)
        dead: List[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        if dead:
            async with self.lock:
                for ws in dead:
                    self.clients.discard(ws)

    def broadcast_threadsafe(self, message: Dict[str, Any]) -> None:
        if not self.loop:
            return
        asyncio.run_coroutine_threadsafe(self.broadcast(message), self.loop)

    async def emit_llm(self, event: str, data: Any) -> Dict[str, Any]:
        item = {"ts": time.time(), "event": event, "data": to_jsonable(data)}
        self.llm_history.append(item)
        await self.broadcast({"type": "llm_event", "item": item})
        return item

    async def clear_llm_history(self) -> None:
        self.llm_history.clear()
        await self.broadcast({"type": "llm_history", "events": []})


class PtyTerminal:
    def __init__(
        self,
        shell: str,
        cwd: Optional[str],
        rows: int = 28,
        cols: int = 100,
        scrollback_chars: int = 300_000,
        command: Optional[List[str]] = None,
        runtime_backend: str = "pty",
        tmux_name: Optional[str] = None,
    ) -> None:
        if os.name == "nt":
            raise RuntimeError("PTY w tym skrypcie wymaga Linux/macOS/WSL.")
        self.shell = shell
        self.cwd = cwd
        self.rows = rows
        self.cols = cols
        self.command = list(command) if command else None
        self.runtime_backend = str(runtime_backend or "pty")
        self.tmux_name = str(tmux_name or "") or None
        self.master_fd: Optional[int] = None
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self.tty_name: Optional[str] = None
        self.reader_thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.buffer: Deque[str] = deque(maxlen=scrollback_chars)
        self.buffer_start_abs = 0
        self.buffer_end_abs = 0
        self.buffer_lock = threading.Lock()
        self.hub: Optional[WebHub] = None
        self.session_id: Optional[str] = None

    @staticmethod
    def tmux_available() -> bool:
        return shutil.which("tmux") is not None

    @staticmethod
    def tmux_has_session(name: str) -> bool:
        if not name or not PtyTerminal.tmux_available():
            return False
        result = subprocess.run(["tmux", "has-session", "-t", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return result.returncode == 0

    @staticmethod
    def configure_tmux_session(name: str) -> bool:
        if not name or not PtyTerminal.tmux_available():
            return False
        try:
            result = subprocess.run(
                ["tmux", "set-option", "-t", name, "status", "off"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
            return result.returncode == 0
        except Exception:
            return False

    @staticmethod
    def ensure_tmux_session(name: str, shell: str, cwd: Optional[str]) -> bool:
        if not name or not PtyTerminal.tmux_available():
            return False
        if PtyTerminal.tmux_has_session(name):
            PtyTerminal.configure_tmux_session(name)
            return True
        cmd = ["tmux", "new-session", "-d", "-s", name]
        if cwd:
            cmd.extend(["-c", str(cwd)])
        if shell:
            cmd.append(str(shell))
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode == 0:
            PtyTerminal.configure_tmux_session(name)
        return result.returncode == 0

    @staticmethod
    def tmux_value(name: str, fmt: str) -> str:
        if not name or not PtyTerminal.tmux_available():
            return ""
        try:
            result = subprocess.run(["tmux", "display-message", "-p", "-t", name, fmt], capture_output=True, text=True, timeout=2)
            return result.stdout.strip() if result.returncode == 0 else ""
        except Exception:
            return ""

    @staticmethod
    def tmux_capture(name: str, max_chars: int = 50_000) -> str:
        if not name or not PtyTerminal.tmux_available():
            return ""
        try:
            result = subprocess.run(["tmux", "capture-pane", "-p", "-e", "-S", "-3000", "-t", name], capture_output=True, text=True, timeout=3)
            return (result.stdout or "")[-max(1, min(int(max_chars), 100_000)):] if result.returncode == 0 else ""
        except Exception:
            return ""

    def seed_buffer(self, text: str) -> None:
        if not text:
            return
        with self.buffer_lock:
            self.buffer.extend(str(text))
            self.buffer_end_abs += len(str(text))
            self.buffer_start_abs = self.buffer_end_abs - len(self.buffer)

    def start(self, hub: WebHub) -> None:
        self.hub = hub
        if self.runtime_backend == "tmux" and self.tmux_name:
            PtyTerminal.ensure_tmux_session(self.tmux_name, self.shell, self.cwd)
            self.command = ["tmux", "attach-session", "-t", self.tmux_name]
            self.seed_buffer(PtyTerminal.tmux_capture(self.tmux_name, max_chars=50_000))
        master_fd, slave_fd = pty.openpty()
        self.master_fd = master_fd
        try:
            self.tty_name = os.ttyname(slave_fd)
        except Exception:
            self.tty_name = None
        self._set_winsize(slave_fd, self.rows, self.cols)
        env = os.environ.copy()
        env.setdefault("TERM", "xterm-256color")
        env.setdefault("COLORTERM", "truecolor")
        if self.runtime_backend == "tmux":
            env.pop("TMUX", None)
        command = self.command or [self.shell]
        self.proc = subprocess.Popen(
            command,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            cwd=self.cwd,
            env=env,
            preexec_fn=os.setsid,
            close_fds=True,
        )
        os.close(slave_fd)
        flags = fcntl.fcntl(master_fd, fcntl.F_GETFL)
        fcntl.fcntl(master_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        self.reader_thread = threading.Thread(target=self._reader_loop, name="pty-reader", daemon=True)
        self.reader_thread.start()
        logging.info("Terminal started: backend=%s shell=%s command=%s cwd=%s pid=%s tmux=%s", self.runtime_backend, self.shell, command, self.cwd, self.proc.pid, self.tmux_name)

    def _reader_loop(self) -> None:
        assert self.master_fd is not None
        while not self.stop_event.is_set():
            try:
                readable, _, _ = select.select([self.master_fd], [], [], 0.05)
                if not readable:
                    continue
                data = os.read(self.master_fd, 8192)
                if not data:
                    continue
                text = data.decode("utf-8", errors="replace")
                with self.buffer_lock:
                    self.buffer.extend(text)
                    self.buffer_end_abs += len(text)
                    self.buffer_start_abs = self.buffer_end_abs - len(self.buffer)
                if self.hub:
                    self.hub.broadcast_threadsafe({"type": "terminal", "session_id": self.session_id, "data": text})
            except OSError:
                break
            except Exception:
                logging.exception("Terminal reader error")
                break

    def _set_winsize(self, fd: int, rows: int, cols: int) -> None:
        packed = struct.pack("HHHH", int(rows), int(cols), 0, 0)
        fcntl.ioctl(fd, termios.TIOCSWINSZ, packed)

    def resize(self, rows: int, cols: int) -> Dict[str, Any]:
        self.rows = max(5, min(int(rows), 120))
        self.cols = max(20, min(int(cols), 300))
        if self.master_fd is not None:
            self._set_winsize(self.master_fd, self.rows, self.cols)
        if self.proc and self.proc.pid:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGWINCH)
            except BaseException:
                pass
        return {"ok": True, "rows": self.rows, "cols": self.cols}

    def write(self, data: bytes) -> Dict[str, Any]:
        if self.master_fd is None:
            return {"ok": False, "error": "terminal not started"}
        written = os.write(self.master_fd, data)
        return {"ok": True, "bytes": written}

    def send_text(self, text: str, newline: bool = False) -> Dict[str, Any]:
        data = text.encode("utf-8") + (b"\r" if newline else b"")
        return self.write(data)

    def send_keys(self, keys: Iterable[str]) -> Dict[str, Any]:
        sent: List[str] = []
        unknown: List[str] = []
        for key in keys:
            normalized = str(key).upper().replace("-", "_").replace("+", "_")
            data = KEYS.get(normalized)
            if data is None:
                unknown.append(str(key))
                continue
            self.write(data)
            sent.append(normalized)
        return {"ok": not unknown, "sent": sent, "unknown": unknown}

    def read(self, max_chars: int = 6000) -> str:
        max_chars = max(1, min(int(max_chars), 50_000))
        with self.buffer_lock:
            text = "".join(self.buffer)
        return text[-max_chars:]

    def cursor(self) -> int:
        """Return a monotonic character offset for the terminal output stream."""
        with self.buffer_lock:
            return self.buffer_end_abs

    def current_working_directory(self) -> Path:
        """Return the current working directory of the shared shell when available.

        On Linux/WSL this uses /proc/<shell-pid>/cwd, so it follows cd commands
        entered in the terminal. On platforms without /proc, fall back to the
        startup cwd and then the backend process cwd.
        """
        if self.runtime_backend == "tmux" and self.tmux_name:
            pane_cwd = self.tmux_value(self.tmux_name, "#{pane_current_path}")
            if pane_cwd:
                try:
                    return Path(pane_cwd).expanduser().resolve(strict=False)
                except Exception:
                    return Path(pane_cwd)
        if self.proc and self.proc.pid:
            proc_cwd = Path(f"/proc/{self.proc.pid}/cwd")
            try:
                target = Path(os.readlink(proc_cwd))
                if target.exists() and target.is_dir():
                    return target.resolve(strict=False)
            except Exception:
                pass
        base = Path(self.cwd or os.getcwd()).expanduser()
        return base.resolve(strict=False)

    @staticmethod
    def _proc_stat_pgrp(pid: int) -> Optional[int]:
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            tail = raw.rsplit(")", 1)[1].strip().split()
            return int(tail[2]) if len(tail) >= 3 else None
        except Exception:
            return None

    @staticmethod
    def _proc_cmdline(pid: int) -> str:
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
            text = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
            if text:
                return text
        except Exception:
            pass
        try:
            return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            return ""

    @staticmethod
    def _app_name_from_command(command: str) -> str:
        try:
            parts = [p for p in shlex.split(command or "", posix=True) if p]
        except ValueError:
            parts = [p for p in str(command or "").split() if p]
        if not parts:
            return ""
        interpreters = {"python", "python2", "python3", "ruby", "perl", "node", "bash", "sh", "zsh", "fish", "java"}
        first = Path(parts[0]).name
        if first in interpreters and len(parts) > 1:
            for part in parts[1:]:
                if part.startswith("-"):
                    continue
                return Path(part).name or first
        return first

    def foreground_process(self) -> Dict[str, Any]:
        """Return the current foreground process/application for this PTY."""
        if self.runtime_backend == "tmux" and self.tmux_name:
            command = self.tmux_value(self.tmux_name, "#{pane_current_command}") or Path(str(self.shell or "shell")).name
            app = self._app_name_from_command(command)
            shell_name = Path(str(self.shell or "shell")).name or "shell"
            is_shell = app in {shell_name, "bash", "sh", "zsh", "fish"}
            return {
                "pid": None,
                "pgid": None,
                "app": app or command or shell_name,
                "command": command or app or shell_name,
                "is_shell": is_shell,
                "tty": self.tty_name,
            }
        proc = self.proc
        shell_pid = proc.pid if proc else None
        shell_pgid = None
        if shell_pid:
            try:
                shell_pgid = os.getpgid(shell_pid)
            except Exception:
                shell_pgid = None
        foreground_pgid = None
        if self.master_fd is not None:
            try:
                foreground_pgid = os.tcgetpgrp(self.master_fd)
            except Exception:
                foreground_pgid = None

        candidates: List[Dict[str, Any]] = []
        if foreground_pgid is not None and Path("/proc").exists():
            try:
                proc_names = [name for name in os.listdir("/proc") if name.isdigit()]
            except Exception:
                proc_names = []
            for name in proc_names:
                pid = int(name)
                pgrp = self._proc_stat_pgrp(pid)
                if pgrp != foreground_pgid:
                    continue
                command = self._proc_cmdline(pid)
                candidates.append({
                    "pid": pid,
                    "pgid": pgrp,
                    "command": command,
                    "app": self._app_name_from_command(command),
                    "is_shell": bool(shell_pid and pid == shell_pid),
                })

        candidates.sort(key=lambda item: (bool(item.get("is_shell")), int(item.get("pid") or 0)))
        selected = candidates[0] if candidates else {}
        app = str(selected.get("app") or "")
        command = str(selected.get("command") or "")
        is_shell = bool(selected.get("is_shell") or (foreground_pgid is not None and shell_pgid is not None and foreground_pgid == shell_pgid))
        if not app and is_shell:
            app = Path(str(self.shell or "shell")).name or "shell"
            command = str(self.shell or app)
        return {
            "pid": selected.get("pid") or (shell_pid if is_shell else None),
            "pgid": foreground_pgid,
            "app": app,
            "command": command,
            "is_shell": is_shell,
            "tty": self.tty_name,
        }

    def read_since(self, cursor: int, max_chars: int = 6000) -> str:
        """Read terminal output produced after a previously captured cursor offset."""
        max_chars = max(1, min(int(max_chars), 50_000))
        with self.buffer_lock:
            text = "".join(self.buffer)
            start_abs = self.buffer_start_abs
            end_abs = self.buffer_end_abs
        cursor = max(start_abs, min(int(cursor), end_abs))
        rel_start = max(0, cursor - start_abs)
        return text[rel_start:][-max_chars:]

    @staticmethod
    def _strip_terminal_control_sequences(text: str) -> str:
        """Return printable-ish terminal text for prompt detection.

        PTY output can end with many non-printing terminal-control sequences after
        the visible prompt, for example Kali/zsh/bash may append bracketed-paste
        mode toggles such as ESC[?2004h, keypad mode ESC=, color SGR sequences,
        cursor movement, erase-line, OSC title updates, or DCS/APC/PM/SOS blocks.
        Prompt detection must therefore ignore terminal protocol bytes and look at
        the last visible characters only.
        """
        if not text:
            return ""

        # OSC: ESC ] ... BEL or ESC \\ ; used by terminals for titles/hyperlinks.
        text = re.sub(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)", "", text)
        # DCS, SOS, PM, APC: ESC P/^/_/... ESC \\ ; uncommon but possible.
        text = re.sub(r"\x1b[PX^_].*?\x1b\\", "", text, flags=re.DOTALL)
        # CSI: ESC [ ... final-byte. Covers SGR colors, DEC private modes,
        # bracketed paste, cursor addressing, erase-in-line, etc.
        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
        # SS3 and other two-byte escape/control sequences such as ESC= / ESC>.
        text = re.sub(r"\x1b[ -~]", "", text)
        # Remove remaining C0/C1 controls except newline and tab. Treat carriage
        # return as newline because PTYs frequently emit CRLF before prompts.
        text = text.replace("\r", "\n")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
        return text

    @classmethod
    def _prompt_candidate_from_tail(cls, text: str, max_chars: int = 4000) -> str:
        """Extract the final visible line/region relevant for prompt detection."""
        cleaned = cls._strip_terminal_control_sequences(text[-max_chars:])
        # Collapse excessive trailing whitespace but keep line boundaries so Kali's
        # two-line prompt (`...\n└─$ `) resolves to the final `└─$` line.
        cleaned = cleaned.rstrip(" \t\n")
        if not cleaned:
            return ""
        lines = [line.strip() for line in cleaned.split("\n") if line.strip()]
        if not lines:
            return cleaned.strip()[-300:]
        # Most prompts are entirely on the last non-empty line. A small suffix is
        # enough and avoids scanning arbitrary command output.
        return lines[-1][-300:].strip()

    def prompt_visible_candidate(self, max_chars: int = 8000) -> str:
        """Return the final visible prompt candidate after stripping control bytes."""
        raw_tail = ""
        if self.runtime_backend == "tmux" and self.tmux_name and PtyTerminal.tmux_has_session(self.tmux_name):
            raw_tail = self.tmux_capture(self.tmux_name, max_chars=max_chars)
        if not raw_tail:
            raw_tail = self.read(max_chars)
        return self._prompt_candidate_from_tail(raw_tail, max_chars=max_chars)

    def looks_idle_by_prompt(self, max_chars: int = 8000) -> bool:
        """Return True if the terminal tail visibly ends with a shell prompt.

        The heuristic is distribution-agnostic: after removing ANSI/OSC/CSI and
        other control sequences, it checks whether the final visible prompt region
        ends with `$` or `#`. This covers prompts like:
          user@host:~/dir$
          root@host:/dir#
          └─$
          [~]
          └─#
        while allowing trailing spaces and terminal-mode sequences after the prompt.
        """
        candidate = self.prompt_visible_candidate(max_chars=max_chars)
        if not candidate:
            return False
        # User requirement: detect `$` or `#` at the end of the visible terminal
        # prompt, regardless of distro/theme/colors. The control stripping above
        # ensures that terminal mode suffixes such as ESC[?2004h do not hide it.
        return bool(re.search(r"[$#]\s*$", candidate))

    @staticmethod
    def continuation_prompt_from_candidate(candidate: str) -> str:
        value = str(candidate or "").strip()
        if not value:
            return ""
        if value == ">":
            return value
        match = re.search(
            r"(?i)(?:^|[\s\[\](){}/\\:;|&])(?P<prompt>dquote|quote|bquote|heredoc|pipe|cmdsubst|math|braceparam|for|while|until|select|case|if|then|do|function|repeat)>$",
            value,
        )
        return match.group("prompt") + ">" if match else ""

    def shell_continuation_prompt(self, max_chars: int = 8000) -> str:
        return self.continuation_prompt_from_candidate(self.prompt_visible_candidate(max_chars=max_chars))

    def stop(self) -> None:
        self.stop_event.set()
        if self.proc and self.proc.poll() is None:
            try:
                if self.runtime_backend == "tmux":
                    self.proc.terminate()
                else:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGHUP)
            except Exception:
                self.proc.terminate()
        if self.master_fd is not None:
            try:
                os.close(self.master_fd)
            except OSError:
                pass
            self.master_fd = None



@dataclass
class TerminalSession:
    """One managed PTY terminal session."""

    id: str
    terminal: PtyTerminal
    busy: bool = False
    created_at: float = 0.0
    last_prompt_idle: bool = False
    last_prompt_candidate: str = ""
    last_continuation_prompt: str = ""
    active_app: str = "shell"
    active_command: str = ""
    active_pid: Optional[int] = None
    foreground_pgid: Optional[int] = None
    active_is_shell: bool = True

    def refresh_status(self) -> bool:
        """Refresh and return whether the working/app state changed.

        A session becomes idle when the shell prompt is visible at the end of the
        terminal tail. In the default Bash prompt this means the visible text ends
        with '$' or '#'. If another foreground application owns the PTY, the
        session is Working: it can still receive input for that application.
        """
        old_busy = bool(self.busy)
        old_app = self.active_app
        old_command = self.active_command
        proc = self.terminal.proc
        running = bool(proc and proc.poll() is None)
        candidate = self.terminal.prompt_visible_candidate()
        continuation_prompt = self.terminal.continuation_prompt_from_candidate(candidate)
        prompt_idle = bool(re.search(r"[$#]\s*$", candidate)) if candidate else False
        foreground = self.terminal.foreground_process()
        self.last_prompt_candidate = candidate[-300:]
        self.last_prompt_idle = bool(prompt_idle)
        self.last_continuation_prompt = continuation_prompt
        if prompt_idle:
            shell_name = Path(str(self.terminal.shell or "shell")).name or "shell"
            self.active_app = shell_name
            self.active_command = str(self.terminal.shell or shell_name)
            self.active_pid = proc.pid if proc else foreground.get("pid")
            self.foreground_pgid = foreground.get("pgid")
            self.active_is_shell = True
        elif continuation_prompt:
            shell_name = Path(str(self.terminal.shell or "shell")).name or "shell"
            self.active_app = shell_name
            self.active_command = f"{shell_name} continuation prompt: {continuation_prompt}"
            self.active_pid = proc.pid if proc else foreground.get("pid")
            self.foreground_pgid = foreground.get("pgid")
            self.active_is_shell = True
        else:
            self.active_app = str(foreground.get("app") or "unknown")
            self.active_command = str(foreground.get("command") or self.active_app)
            self.active_pid = foreground.get("pid")
            self.foreground_pgid = foreground.get("pgid")
            self.active_is_shell = bool(foreground.get("is_shell"))
        if not running or prompt_idle:
            self.busy = False
        elif continuation_prompt:
            self.busy = True
        elif self.active_app and not self.active_is_shell:
            self.busy = True
        return old_busy != bool(self.busy) or old_app != self.active_app or old_command != self.active_command

    def info(self, current: bool = False) -> Dict[str, Any]:
        self.refresh_status()
        proc = self.terminal.proc
        pid = proc.pid if proc else None
        running = bool(proc and proc.poll() is None)
        try:
            cwd = str(self.terminal.current_working_directory())
        except Exception:
            cwd = str(self.terminal.cwd or "")
        return {
            "session_id": self.id,
            "busy": bool(self.busy),
            "working": bool(self.busy),
            "idle": not bool(self.busy),
            "state": "working" if self.busy else "idle",
            "prompt_idle": bool(self.last_prompt_idle),
            "prompt_candidate": self.last_prompt_candidate,
            "shell_continuation_prompt": bool(self.last_continuation_prompt),
            "continuation_prompt": self.last_continuation_prompt,
            "active_app": self.active_app,
            "active_command": self.active_command,
            "active_pid": self.active_pid,
            "foreground_pgid": self.foreground_pgid,
            "active_is_shell": bool(self.active_is_shell),
            "current": bool(current),
            "pid": pid,
            "running": running,
            "cwd": cwd,
            "rows": self.terminal.rows,
            "cols": self.terminal.cols,
            "created_at": self.created_at,
        }

    def to_snapshot(self, current: bool = False, scrollback_chars: int = 50_000) -> Dict[str, Any]:
        info = self.info(current=current)
        info.update({
            "tmux_name": self.terminal.tmux_name,
            "terminal_backend": self.terminal.runtime_backend,
            "shell": self.terminal.shell,
            "scrollback": self.terminal.read(scrollback_chars),
            "last_prompt_idle": self.last_prompt_idle,
            "last_prompt_candidate": self.last_prompt_candidate,
            "last_continuation_prompt": self.last_continuation_prompt,
        })
        return info

    def load_snapshot_metadata(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.busy = bool(data.get("busy", data.get("working", self.busy)))
        self.created_at = float(data.get("created_at") or self.created_at or time.time())
        self.last_prompt_idle = bool(data.get("last_prompt_idle", data.get("prompt_idle", self.last_prompt_idle)))
        self.last_prompt_candidate = str(data.get("last_prompt_candidate", data.get("prompt_candidate", self.last_prompt_candidate)) or "")
        self.last_continuation_prompt = str(data.get("last_continuation_prompt", data.get("continuation_prompt", self.last_continuation_prompt)) or "")
        self.active_app = str(data.get("active_app", self.active_app) or self.active_app)
        self.active_command = str(data.get("active_command", self.active_command) or self.active_command)
        self.active_pid = data.get("active_pid", self.active_pid)
        self.foreground_pgid = data.get("foreground_pgid", self.foreground_pgid)
        self.active_is_shell = bool(data.get("active_is_shell", self.active_is_shell))
        scrollback = str(data.get("scrollback") or "")
        if scrollback:
            self.terminal.seed_buffer(scrollback)


class TerminalWorkLedger:
    """Runtime ledger for long-running terminal work across sessions."""

    ACTIVE_STATUSES = {"running", "needs_check", "still_running", "no_new_signal", "repeated_no_new_signal"}

    def __init__(self) -> None:
        self.items: Dict[str, Dict[str, Any]] = {}
        self.session_work_ids: Dict[str, str] = {}
        self.next_index = 1

    @staticmethod
    def _clean_preview(value: Any, limit: int = 180) -> str:
        text = re.sub(r"\s+", " ", str(value or "").strip())
        return text[: max(20, int(limit))]

    @staticmethod
    def _stable_hash(value: Any) -> str:
        text = PtyTerminal._strip_terminal_control_sequences(str(value or ""))
        text = re.sub(r"\s+", "\n", text.strip())
        if not text:
            return ""
        return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:16]

    @staticmethod
    def _check_delay_steps(control_mode: str, changed: bool = False) -> int:
        mode = str(control_mode or "balanced").lower()
        if changed:
            return 1
        if mode == "fast":
            return 1
        if mode == "strict":
            return 2
        return 3

    def _new_work_id(self, session_id: str) -> str:
        value = f"work_{self.next_index:04d}_{re.sub(r'[^A-Za-z0-9]+', '_', session_id or 'session')}"
        self.next_index += 1
        return value

    def active_for_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        work_id = self.session_work_ids.get(str(session_id or ""))
        item = self.items.get(work_id or "")
        if item and str(item.get("status") or "") in self.ACTIVE_STATUSES:
            return item
        return None

    def hint_for_session(self, session_id: str) -> Dict[str, Any]:
        item = self.active_for_session(session_id)
        if not item:
            return {}
        return {
            "work_id": item.get("work_id"),
            "status": item.get("status"),
            "running_work": True,
            "command_preview": item.get("command_preview"),
            "read_count": item.get("read_count", 0),
            "no_new_signal_count": item.get("no_new_signal_count", 0),
            "parallelizable": bool(item.get("parallelizable", True)),
            "next_check_step": item.get("next_check_step", 0),
            "next_check_hint": item.get("next_check_hint") or "",
        }

    def observe_after_action(
        self,
        *,
        session: TerminalSession,
        action: str,
        detail: str,
        step: int,
        terminal_after: Optional[Dict[str, Any]],
        control_mode: str,
    ) -> Optional[Dict[str, Any]]:
        terminal_after = terminal_after if isinstance(terminal_after, dict) else {}
        session.refresh_status()
        sid = session.id
        existing = self.active_for_session(sid)
        if not session.busy or session.last_prompt_idle:
            if existing:
                existing.update({
                    "status": "completed",
                    "completed_step": int(step or 0),
                    "updated_at": time.time(),
                    "next_check_step": 0,
                    "next_check_hint": "completed",
                })
                self.session_work_ids.pop(sid, None)
                return {"event": "parallel_work_completed", "work": dict(existing)}
            return None
        item = existing or {
            "work_id": self._new_work_id(sid),
            "session_id": sid,
            "created_at": time.time(),
            "started_step": int(step or 0),
            "read_count": 0,
            "no_new_signal_count": 0,
            "parallelizable": True,
        }
        item.update({
            "session_id": sid,
            "action": action,
            "command_preview": self._clean_preview(detail or session.active_command or action),
            "active_app": session.active_app,
            "active_command": session.active_command,
            "status": "running" if not existing else "needs_check",
            "updated_at": time.time(),
            "last_checked_step": int(item.get("last_checked_step") or 0),
            "next_check_step": int(step or 0) + 1,
            "next_check_hint": "first verification read is allowed; if still running with no new output, do independent work in another idle/new session before polling again",
        })
        snapshot = terminal_after.get("snapshot") or terminal_after.get("new_output") or session.terminal.read(4000)
        output_hash = self._stable_hash(snapshot)
        if output_hash:
            item["last_output_hash"] = output_hash
        self.items[item["work_id"]] = item
        self.session_work_ids[sid] = item["work_id"]
        return {"event": "parallel_work_started", "work": dict(item)}

    def should_defer_read(self, *, session: TerminalSession, step: int, control_mode: str) -> Optional[Dict[str, Any]]:
        session.refresh_status()
        if not session.busy or session.last_prompt_idle:
            return None
        if str(control_mode or "").lower() != "strict":
            return None
        item = self.active_for_session(session.id)
        if not item:
            return None
        if int(item.get("read_count") or 0) <= 0:
            return None
        next_step = int(item.get("next_check_step") or 0)
        if next_step <= 0 or int(step or 0) >= next_step:
            return None
        if int(item.get("no_new_signal_count") or 0) <= 0:
            return None
        return {
            "ok": False,
            "error": f"Session {session.id} is still Working and was already checked without new signal; polling is deferred until step {next_step}.",
            "error_code": "polling_too_early",
            "retryable": True,
            "session_id": session.id,
            "work_id": item.get("work_id"),
            "busy": True,
            "working": True,
            "state": "working",
            "read_count": item.get("read_count", 0),
            "no_new_signal_count": item.get("no_new_signal_count", 0),
            "next_check_step": next_step,
            "running_work": self.hint_for_session(session.id),
            "recovery_hint": "Do not spend another step polling this Working terminal yet. Use terminal_list_sessions, terminal_create_session, or terminal_send_text without session_id to do independent work in an idle/new session. Return to this session at the next_check_step or when you need to interact with its active app.",
        }

    def observe_after_read(self, *, session: TerminalSession, text: str, step: int, control_mode: str) -> Optional[Dict[str, Any]]:
        item = self.active_for_session(session.id)
        if not item:
            return None
        session.refresh_status()
        item["read_count"] = int(item.get("read_count") or 0) + 1
        item["last_checked_step"] = int(step or 0)
        item["updated_at"] = time.time()
        current_hash = self._stable_hash(text)
        previous_hash = str(item.get("last_output_hash") or "")
        changed = bool(current_hash and current_hash != previous_hash)
        if current_hash:
            item["last_output_hash"] = current_hash
        if not session.busy or session.last_prompt_idle:
            item.update({
                "status": "completed",
                "completed_step": int(step or 0),
                "next_check_step": 0,
                "next_check_hint": "completed",
                "active_app": session.active_app,
                "active_command": session.active_command,
            })
            self.session_work_ids.pop(session.id, None)
            return {"event": "parallel_work_completed", "work": dict(item)}
        if changed:
            item.update({
                "status": "still_running",
                "no_new_signal_count": 0,
                "next_check_step": int(step or 0) + self._check_delay_steps(control_mode, changed=True),
                "next_check_hint": "output changed; a later check is reasonable, but use idle/new sessions for unrelated work meanwhile",
                "active_app": session.active_app,
                "active_command": session.active_command,
            })
            return {"event": "parallel_work_still_running", "work": dict(item)}
        no_signal_count = int(item.get("no_new_signal_count") or 0) + 1
        status = "repeated_no_new_signal" if no_signal_count >= 2 else "no_new_signal"
        item.update({
            "status": status,
            "no_new_signal_count": no_signal_count,
            "next_check_step": int(step or 0) + self._check_delay_steps(control_mode, changed=False),
            "next_check_hint": "no new output; do independent work in another idle/new session before polling this session again",
            "active_app": session.active_app,
            "active_command": session.active_command,
        })
        return {"event": "parallel_work_no_new_signal", "work": dict(item)}

    def refresh_from_sessions(self, sessions: Dict[str, TerminalSession], step: int) -> List[Dict[str, Any]]:
        updates: List[Dict[str, Any]] = []
        for sid, work_id in list(self.session_work_ids.items()):
            item = self.items.get(work_id)
            session = sessions.get(sid)
            if not item or not session:
                self.session_work_ids.pop(sid, None)
                continue
            try:
                session.refresh_status()
            except Exception:
                continue
            if session.busy and not session.last_prompt_idle:
                item["active_app"] = session.active_app
                item["active_command"] = session.active_command
                continue
            item.update({
                "status": "completed",
                "completed_step": int(step or 0),
                "updated_at": time.time(),
                "next_check_step": 0,
                "next_check_hint": "completed",
                "active_app": session.active_app,
                "active_command": session.active_command,
            })
            self.session_work_ids.pop(sid, None)
            updates.append({"event": "parallel_work_completed", "work": dict(item)})
        return updates

    def idle_session_ids(self, sessions: Dict[str, TerminalSession]) -> List[str]:
        out: List[str] = []
        for sid, session in sessions.items():
            try:
                session.refresh_status()
            except Exception:
                pass
            if not session.busy:
                out.append(sid)
        return out

    def active_items(self) -> List[Dict[str, Any]]:
        return [dict(item) for item in self.items.values() if str(item.get("status") or "") in self.ACTIVE_STATUSES]

    def prompt_block(self, sessions: Dict[str, TerminalSession], step: int, control_mode: str) -> str:
        active = self.active_items()
        if not active:
            return ""
        idle_sessions = self.idle_session_ids(sessions)
        lines = [
            "[parallel_work_state]",
            "Some terminal work is still running. Do not waste steps repeatedly polling a Working session with no new signal. "
            "Use an idle/new terminal for independent work, and return to Working sessions only at/after next_check_step or when interacting with their active app.",
            f"control_mode={control_mode}; current_step={int(step or 0)}; idle_sessions={', '.join(idle_sessions) if idle_sessions else 'none'}",
        ]
        for item in active[:8]:
            lines.append(
                "- "
                f"{item.get('session_id')} work_id={item.get('work_id')} status={item.get('status')} "
                f"read_count={item.get('read_count', 0)} no_new_signal_count={item.get('no_new_signal_count', 0)} "
                f"next_check_step={item.get('next_check_step', 0)} command={item.get('command_preview') or item.get('active_command') or '-'}"
            )
        lines.append("[/parallel_work_state]")
        return "\n".join(lines)

    def to_snapshot(self) -> Dict[str, Any]:
        return {
            "next_index": self.next_index,
            "items": to_jsonable(list(self.items.values())),
            "session_work_ids": to_jsonable(self.session_work_ids),
        }

    def load_snapshot(self, data: Any) -> None:
        self.items = {}
        self.session_work_ids = {}
        self.next_index = 1
        if not isinstance(data, dict):
            return
        try:
            self.next_index = max(1, int(data.get("next_index") or 1))
        except Exception:
            self.next_index = 1
        for item in data.get("items") or []:
            if not isinstance(item, dict):
                continue
            work_id = str(item.get("work_id") or "").strip()
            session_id = str(item.get("session_id") or "").strip()
            if not work_id or not session_id:
                continue
            clean = dict(item)
            self.items[work_id] = clean
            if str(clean.get("status") or "") in self.ACTIVE_STATUSES:
                self.session_work_ids[session_id] = work_id
        if isinstance(data.get("session_work_ids"), dict):
            for sid, work_id in data.get("session_work_ids", {}).items():
                sid = str(sid or "").strip()
                work_id = str(work_id or "").strip()
                if sid and work_id in self.items and str(self.items[work_id].get("status") or "") in self.ACTIVE_STATUSES:
                    self.session_work_ids[sid] = work_id


class SessionMemory:
    """Small in-process RAG memory for one TALK session.

    It intentionally avoids external dependencies. Retrieval uses a compact lexical
    score with recency and importance boosts, while save/search/list are exposed as
    LLM API tool calls.
    """

    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "with",
        "i", "you", "we", "they", "he", "she", "was", "were", "will", "would", "can", "could", "should", "do", "does", "did",
        "jest", "są", "sa", "to", "ten", "ta", "te", "oraz", "i", "w", "we", "z", "ze", "na", "do", "dla", "że", "ze", "jak", "czy", "się", "sie",
        "nie", "tak", "po", "od", "pod", "nad", "przy", "aby", "żeby", "zeby", "model", "agent", "terminal",
    }

    SECRET_PATTERNS = (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.IGNORECASE),
        re.compile(r"\b(?:api[_-]?key|token|secret|password|passwd|hasło|haslo)\b\s*[:=]", re.IGNORECASE),
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{20,})\b"),
    )
    VARIABLE_KINDS = {"fact", "state", "action", "decision", "failure", "blocker", "progress"}
    STATUS_ENTITY_WORDS = {"success", "ok", "failed", "failure", "blocked", "error", "no_new_signal", "repeated_no_new_signal", "working", "idle"}
    ENTITY_PATTERNS = {
        "ip": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        "url": re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE),
        "session": re.compile(r"\bsession_\d+\b", re.IGNORECASE),
        "port": re.compile(r"\b(?:\d{1,5}/(?:tcp|udp)|(?:port|tcp|udp)[:= ]+\d{1,5})\b", re.IGNORECASE),
        "path": re.compile(r"(?:/[A-Za-z0-9._@:+-]+){1,}|(?:[A-Za-z]:\\[^\s\"'<>]+)"),
        "version": re.compile(r"\bv?\d+(?:\.\d+){1,4}[A-Za-z0-9._-]*\b"),
    }

    def __init__(self, max_items: int = 200, log_path: Optional[Path] = None) -> None:
        self.max_items = max(1, int(max_items))
        self.log_path = log_path
        self.items: List[Dict[str, Any]] = []
        self.next_id = 1
        self.lock = threading.Lock()
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, event: str, payload: Dict[str, Any]) -> None:
        if not self.log_path:
            return
        item = {"ts": time.time(), "event": event, "data": to_jsonable(payload)}
        try:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
        except Exception:
            logging.exception("Could not write session memory log")

    @classmethod
    def _tokenize(cls, text: str) -> Set[str]:
        tokens = {t.lower() for t in re.findall(r"[\w./:@+-]{2,}", text or "", flags=re.UNICODE)}
        return {t for t in tokens if t not in cls.STOPWORDS}

    @classmethod
    def _looks_secret(cls, text: str) -> bool:
        return any(p.search(text or "") for p in cls.SECRET_PATTERNS)

    @classmethod
    def _comparison_key(cls, text: str) -> str:
        value = str(text or "").lower()
        value = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", " ", value)
        value = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", value)
        value = re.sub(r"[\"'`]+", "", value)
        value = re.sub(r"\s+", " ", value).strip()
        return value

    @staticmethod
    def _normalize_key(key: Any) -> str:
        value = str(key or "").strip().lower()
        value = re.sub(r"[^a-z0-9_.:-]+", ".", value)
        value = re.sub(r"\.{2,}", ".", value).strip("._:-")
        return value[:120]

    @classmethod
    def _normalize_kind(cls, kind: Any) -> str:
        value = str(kind or "fact").strip().lower()
        return value if value in cls.VARIABLE_KINDS else "fact"

    @classmethod
    def _extract_entities(cls, text: str) -> Set[str]:
        value = str(text or "")
        entities: Set[str] = set()
        for label, pattern in cls.ENTITY_PATTERNS.items():
            for match in pattern.findall(value):
                entities.add(f"{label}:{str(match).lower().strip()[:160]}")
        tokens = cls._tokenize(value)
        for token in tokens:
            if token in cls.STATUS_ENTITY_WORDS:
                entities.add(f"status:{token}")
        for token in tokens:
            if re.match(r"^[a-zA-Z_][\w.-]{1,40}$", token) and any(ch in token for ch in ("_", ".", "-")):
                entities.add(f"id:{token.lower()[:80]}")
        return entities

    @classmethod
    def _similarity(cls, left: str, right: str) -> float:
        left_tokens = cls._tokenize(left)
        right_tokens = cls._tokenize(right)
        if not left_tokens and not right_tokens:
            return 1.0 if cls._comparison_key(left) == cls._comparison_key(right) else 0.0
        if not left_tokens or not right_tokens:
            return 0.0
        return len(left_tokens & right_tokens) / max(1, len(left_tokens | right_tokens))

    @staticmethod
    def _clean_text(text: str, limit: int = 1200) -> str:
        text = re.sub(r"\s+", " ", str(text or "")).strip()
        return text[:limit].rstrip()

    @staticmethod
    def _clean_tags(tags: Any) -> List[str]:
        if tags is None:
            return []
        if isinstance(tags, str):
            raw = [p.strip() for p in re.split(r"[,;]", tags) if p.strip()]
        elif isinstance(tags, (list, tuple, set)):
            raw = [str(p).strip() for p in tags if str(p).strip()]
        else:
            raw = [str(tags).strip()] if str(tags).strip() else []
        seen: Set[str] = set()
        out: List[str] = []
        for tag in raw:
            tag = re.sub(r"[^\w./:-]+", "_", tag.lower(), flags=re.UNICODE).strip("_")[:40]
            if tag and tag not in seen:
                seen.add(tag)
                out.append(tag)
        return out[:10]

    def _clamp_importance(self, importance: Any) -> int:
        try:
            return max(1, min(int(importance), 5))
        except Exception:
            return 3

    def _clamp_confidence(self, confidence: Any) -> float:
        try:
            return max(0.0, min(float(confidence), 1.0))
        except Exception:
            return 1.0

    def _merge_into_item(
        self,
        item: Dict[str, Any],
        *,
        text: str,
        tags: List[str],
        importance: int,
        source: str,
        key: str = "",
        value: str = "",
        kind: str = "",
        confidence: float = 1.0,
    ) -> None:
        now = time.time()
        old_value = str(item.get("value") or "")
        if value and old_value and old_value != value:
            previous = [str(v) for v in item.get("previous_values", []) if str(v)]
            if old_value not in previous:
                previous.insert(0, old_value)
            item["previous_values"] = previous[:3]
        item["text"] = text or str(item.get("text") or "")
        item["updated_at"] = now
        item["importance"] = max(int(item.get("importance", 3)), importance)
        item["tags"] = sorted(set(item.get("tags", [])) | set(tags))
        if source:
            item["source"] = str(item.get("source") or source)
        if key:
            item["key"] = key
        if value:
            item["value"] = value
        if kind:
            item["kind"] = kind
        item["confidence"] = max(float(item.get("confidence", 0.0) or 0.0), confidence)

    def _save_memory_item(
        self,
        *,
        text: str,
        tags: Any = None,
        importance: int = 3,
        source: str = "agent_tool",
        key: str = "",
        value: str = "",
        kind: str = "",
        confidence: float = 1.0,
    ) -> Dict[str, Any]:
        text = self._clean_text(text)
        if not text:
            return {"ok": False, "error": "memory text is empty"}
        if self._looks_secret(text):
            return {"ok": False, "error": "refused to store text that looks like a secret/token/password"}
        importance_i = self._clamp_importance(importance)
        confidence_f = self._clamp_confidence(confidence)
        tag_list = self._clean_tags(tags)
        now = time.time()
        text_key = self._comparison_key(text)
        entities = self._extract_entities(text)
        related_to = ""
        with self.lock:
            if key:
                for item in self.items:
                    if str(item.get("key") or "") == key:
                        self._merge_into_item(item, text=text, tags=tag_list, importance=importance_i, source=source, key=key, value=value, kind=kind, confidence=confidence_f)
                        result = {"ok": True, "deduped": True, "dedupe_reason": "same_key", "item": dict(item), "count": len(self.items)}
                        self._log("memory_update", result)
                        return result
            for item in self.items:
                if self._comparison_key(str(item.get("text", ""))) == text_key:
                    self._merge_into_item(item, text=text, tags=tag_list, importance=importance_i, source=source, key=key, value=value, kind=kind, confidence=confidence_f)
                    result = {"ok": True, "deduped": True, "dedupe_reason": "exact_text", "item": dict(item), "count": len(self.items)}
                    self._log("memory_update", result)
                    return result
            for item in self.items:
                item_text = str(item.get("text", ""))
                similarity = self._similarity(text, item_text)
                item_entities = self._extract_entities(item_text)
                if similarity < 0.20 and not (entities & item_entities):
                    continue
                new_entities = entities - item_entities
                if (similarity >= 0.82 and not new_entities) or (entities and entities <= item_entities and similarity >= 0.20):
                    self._merge_into_item(item, text=text, tags=tag_list, importance=importance_i, source=source, key=key, value=value, kind=kind, confidence=confidence_f)
                    result = {
                        "ok": True,
                        "deduped": True,
                        "dedupe_reason": "near_duplicate",
                        "similarity": round(similarity, 4),
                        "item": dict(item),
                        "count": len(self.items),
                    }
                    self._log("memory_update", result)
                    return result
                if new_entities and (similarity >= 0.20 or bool(entities & item_entities)):
                    related_to = str(item.get("id") or "")
                    break
            memory_id = f"mem_{self.next_id:04d}"
            self.next_id += 1
            item = {
                "id": memory_id,
                "text": text,
                "tags": tag_list,
                "importance": importance_i,
                "source": source,
                "created_at": now,
                "updated_at": now,
            }
            if key:
                item["key"] = key
            if value:
                item["value"] = value
            if kind:
                item["kind"] = kind
            if confidence_f < 1.0 or key:
                item["confidence"] = confidence_f
            if related_to:
                item["related_to"] = related_to
            self.items.append(item)
            while len(self.items) > self.max_items:
                self.items.pop(0)
            result = {"ok": True, "deduped": False, "item": dict(item), "count": len(self.items)}
            if related_to:
                result["related_to"] = related_to
            self._log("memory_save", result)
            return result

    def save(self, text: str, tags: Any = None, importance: int = 3, source: str = "agent_tool") -> Dict[str, Any]:
        return self._save_memory_item(text=text, tags=tags, importance=importance, source=source)

    def save_variable(
        self,
        key: str,
        value: str,
        kind: str = "fact",
        tags: Any = None,
        importance: int = 3,
        confidence: float = 1.0,
        source: str = "supervisor",
    ) -> Dict[str, Any]:
        normalized_key = self._normalize_key(key)
        clean_value = self._clean_text(value, limit=1000)
        if not normalized_key:
            return {"ok": False, "error": "memory variable key is empty"}
        if not clean_value:
            return {"ok": False, "error": "memory variable value is empty", "key": normalized_key}
        kind = self._normalize_kind(kind)
        tag_list = list(self._clean_tags(tags))
        for tag in ("state_variable", kind):
            if tag not in tag_list:
                tag_list.append(tag)
        text = f"{normalized_key} = {clean_value}"
        return self._save_memory_item(
            text=text,
            tags=tag_list,
            importance=importance,
            source=source,
            key=normalized_key,
            value=clean_value,
            kind=kind,
            confidence=confidence,
        )

    def _score(self, item: Dict[str, Any], query_tokens: Set[str], query_text: str, now: float) -> float:
        text = str(item.get("text", ""))
        tags = " ".join(str(t) for t in item.get("tags", []))
        item_tokens = self._tokenize(text + " " + tags)
        overlap = len(query_tokens & item_tokens)
        if query_tokens:
            coverage = overlap / max(1, len(query_tokens))
        else:
            coverage = 0.0
        phrase_bonus = 0.0
        q = (query_text or "").lower().strip()
        if q and len(q) >= 4 and q in text.lower():
            phrase_bonus = 2.0
        semantic_score = float(overlap) + coverage + phrase_bonus
        if query_tokens and semantic_score <= 0.0:
            return 0.0
        importance_bonus = 0.15 * int(item.get("importance", 3))
        age_hours = max(0.0, (now - float(item.get("updated_at", item.get("created_at", now)))) / 3600.0)
        recency_bonus = 0.25 / (1.0 + age_hours)
        return semantic_score + importance_bonus + recency_bonus

    def search(self, query: str, max_items: int = 5) -> Dict[str, Any]:
        query = self._clean_text(query, limit=2000)
        max_items = max(1, min(int(max_items or 5), 50))
        now = time.time()
        query_tokens = self._tokenize(query)
        with self.lock:
            candidates = [dict(item) for item in self.items]
        if not candidates:
            return {"ok": True, "query": query, "items": [], "count": 0}
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for item in candidates:
            score = self._score(item, query_tokens, query, now)
            if score > 0.0 or not query_tokens:
                item["score"] = round(score, 4)
                scored.append((score, item))
        scored.sort(key=lambda x: (x[0], float(x[1].get("updated_at", 0))), reverse=True)
        items = [item for _, item in scored[:max_items]]
        return {"ok": True, "query": query, "items": items, "count": len(items), "total_memories": len(candidates)}

    def list_recent(self, max_items: int = 10) -> Dict[str, Any]:
        max_items = max(1, min(int(max_items or 10), 100))
        with self.lock:
            items = [dict(item) for item in self.items[-max_items:]]
            total = len(self.items)
        items.reverse()
        return {"ok": True, "items": items, "count": len(items), "total_memories": total}

    def variable_count(self) -> int:
        with self.lock:
            return sum(1 for item in self.items if item.get("key"))

    def list_variables(self, max_items: int = 20, kinds: Optional[Set[str]] = None) -> Dict[str, Any]:
        max_items = max(1, min(int(max_items or 20), 100))
        allowed = {self._normalize_kind(kind) for kind in kinds} if kinds else set()
        with self.lock:
            variables = [
                dict(item)
                for item in self.items
                if item.get("key") and (not allowed or self._normalize_kind(item.get("kind")) in allowed)
            ]
        variables.sort(
            key=lambda item: (
                int(item.get("importance", 3)),
                float(item.get("confidence", 1.0) or 0.0),
                float(item.get("updated_at", item.get("created_at", 0)) or 0),
            ),
            reverse=True,
        )
        return {"ok": True, "items": variables[:max_items], "count": min(len(variables), max_items), "total_variables": len(variables)}

    def unified_context_block(
        self,
        query: str,
        max_items: int = 5,
        variable_max_items: int = 12,
        variable_kinds: Optional[Set[str]] = None,
        strict: bool = False,
    ) -> str:
        variable_items = self.list_variables(max_items=variable_max_items, kinds=variable_kinds).get("items", [])
        relevant_items = self.search(query, max_items=max_items).get("items", [])
        variable_ids = {str(item.get("id") or "") for item in variable_items}
        note_items = [item for item in relevant_items if str(item.get("id") or "") not in variable_ids]
        if not variable_items and not note_items:
            return ""
        lines = [
            "[session_memory]",
            "Unified TALK memory. Runtime, supervisor, RAG, and memory tools all write to this same store; treat state variables and notes as one shared working memory.",
            "Use these facts before repeating work, and verify with terminal/file tools when correctness matters.",
        ]
        if strict:
            lines.append("Strict mode: do not repeat actions marked failed, blocked, no_new_signal, or repeated_no_new_signal unless new evidence changes the situation.")
        if variable_items:
            lines.append("State variables:")
            for item in variable_items:
                key = str(item.get("key") or "").strip()
                value = str(item.get("value") or item.get("text") or "").strip()
                kind = str(item.get("kind") or "fact")
                if key and value:
                    lines.append(
                        f"- {item.get('id')} | {key} = {value} | kind={kind} | importance={item.get('importance', 3)} | source={item.get('source', '-')}"
                    )
        if note_items:
            lines.append("Relevant notes:")
            for item in note_items:
                tags = ",".join(item.get("tags", [])) or "-"
                key = str(item.get("key") or "").strip()
                value = str(item.get("value") or "").strip()
                if key and value:
                    text = f"{key} = {value}"
                else:
                    text = str(item.get("text") or "")
                lines.append(f"- {item.get('id')} | importance={item.get('importance')} | tags={tags} | {text}")
        lines.append("[/session_memory]")
        return "\n".join(lines)

    def forget(self, memory_id: str) -> Dict[str, Any]:
        memory_id = str(memory_id or "").strip()
        if not memory_id:
            return {"ok": False, "error": "missing memory_id"}
        with self.lock:
            for idx, item in enumerate(self.items):
                if item.get("id") == memory_id:
                    removed = self.items.pop(idx)
                    result = {"ok": True, "removed": removed, "count": len(self.items)}
                self._log("memory_forget", result)
                return result
        return {"ok": False, "error": f"memory not found: {memory_id}"}

    def to_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "items": to_jsonable(self.items),
                "next_id": self.next_id,
                "max_items": self.max_items,
            }

    def load_snapshot(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise ValueError("memory snapshot must be an object")
        items = data.get("items", [])
        if not isinstance(items, list):
            raise ValueError("memory.items must be a list")
        with self.lock:
            self.items = [dict(item) for item in items if isinstance(item, dict)]
            self.max_items = max(1, int(data.get("max_items") or self.max_items))
            self.next_id = max(1, int(data.get("next_id") or 1))
            while len(self.items) > self.max_items:
                self.items.pop(0)

    def context_block(self, query: str, max_items: int = 5) -> str:
        result = self.search(query, max_items=max_items)
        items = result.get("items", [])
        if not items:
            return ""
        lines = [
            "[session_memory]",
            "Relevant facts saved during this TALK session. Treat them as hints; verify with terminal when needed.",
        ]
        for item in items:
            tags = ",".join(item.get("tags", [])) or "-"
            lines.append(f"- {item.get('id')} | importance={item.get('importance')} | tags={tags} | {item.get('text')}")
        lines.append("[/session_memory]")
        return "\n".join(lines)



class ToolArgParser:
    TEXT_ALIASES = ("text", "cmd", "command", "input", "data", "content")
    NEWLINE_ALIASES = ("newline", "enter", "press_enter", "submit", "return")

    @classmethod
    def parse_and_normalize(cls, tool_name: str, raw_args: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        meta: Dict[str, Any] = {"raw_arguments": raw_args, "parse_notes": [], "ignored_args": {}}
        parsed = cls._parse_any(raw_args, meta)
        if not isinstance(parsed, dict):
            meta["parse_notes"].append(f"arguments were {type(parsed).__name__}, coerced to empty object")
            parsed = {}
        parsed = cls._sanitize_parsed_args(parsed, meta)
        normalized = cls._normalize(tool_name, parsed, meta)
        allowed = TOOL_ALLOWED_ARGS.get(tool_name)
        if allowed is not None:
            # Session-aware tools accept optional session_id. Preserve it even when
            # an individual normalizer branch did not explicitly copy it.
            if "session_id" in allowed:
                for alias in ("session_id", "session", "sid"):
                    if alias in parsed and parsed.get(alias) is not None:
                        normalized["session_id"] = str(parsed.get(alias))
                        if alias != "session_id":
                            meta.setdefault("consumed_aliases", {})[alias] = "session_id"
                            meta.setdefault("parse_notes", []).append(f"used alias {alias}->session_id")
                        break
            consumed_aliases = set(meta.get("consumed_aliases", {}).keys())
            ignored = {k: v for k, v in parsed.items() if k not in allowed and k not in consumed_aliases}
            if ignored:
                meta["ignored_args"] = ignored
            normalized = {k: v for k, v in normalized.items() if k in allowed}
        return normalized, meta

    @classmethod
    def _parse_any(cls, raw_args: Any, meta: Dict[str, Any]) -> Any:
        if raw_args is None or raw_args == "":
            return {}
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, (list, tuple)):
            return {"value": raw_args}
        s = str(raw_args).strip()
        candidates = cls._candidate_strings(s)
        last_error: Optional[BaseException] = None
        for cand in candidates:
            for repaired in cls._json_candidates(cand):
                try:
                    value = json.loads(repaired)
                    if isinstance(value, str):
                        meta["parse_notes"].append("decoded double-encoded JSON string")
                        return cls._parse_any(value, meta)
                    if repaired != s:
                        meta["parse_notes"].append("repaired JSON-like arguments")
                    return value
                except Exception as exc:
                    last_error = exc
        for cand in candidates:
            for repaired in cls._python_candidates(cand):
                try:
                    value = ast.literal_eval(repaired)
                    if repaired != s:
                        meta["parse_notes"].append("repaired Python-like arguments")
                    else:
                        meta["parse_notes"].append("parsed Python-like arguments")
                    return value
                except Exception as exc:
                    last_error = exc
        meta["parse_notes"].append(f"argument parse failed: {last_error!r}")
        return {}

    @classmethod
    def _sanitize_parsed_args(cls, args: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
        """Clean model/tool-template markup that leaked into argument values.

        Some OpenAI-compatible backends stream malformed tool templates such as
        </param_value></text_value> inside otherwise parseable JSON arguments.
        Keep the recoverable value (for example session_1) and merge any
        explicit <text_value>...</text_value> style parameters into the dict.
        """
        out: Dict[str, Any] = {}
        for key, value in args.items():
            clean_key = cls._canonical_arg_key(str(key))
            clean_value = cls._clean_arg_value(clean_key, value, meta)
            if clean_value is not None:
                out[clean_key] = clean_value
            if isinstance(value, str) and "<" in value and ">" in value:
                tagged = cls._parse_tagged_params(value, meta)
                for tagged_key, tagged_value in tagged.items():
                    if tagged_key not in out and tagged_value is not None:
                        out[tagged_key] = tagged_value
        return out

    @staticmethod
    def _canonical_arg_key(key: str) -> str:
        key = str(key or "").strip().strip("<>/ ").lower().replace("-", "_")
        for suffix in ("_param_value", "_value", "_param"):
            if key.endswith(suffix):
                key = key[: -len(suffix)]
        aliases = {
            "session": "session_id",
            "sid": "session_id",
            "cmd": "text",
            "command": "text",
            "input": "text",
            "content": "text",
            "enter": "newline",
            "press_enter": "newline",
            "submit": "newline",
            "return": "newline",
        }
        return aliases.get(key, key)

    @classmethod
    def _clean_arg_value(cls, key: str, value: Any, meta: Dict[str, Any]) -> Any:
        if not isinstance(value, str):
            return value
        raw = value
        cleaned = cls._strip_tool_markup(raw).strip()
        if cleaned != raw.strip():
            meta.setdefault("parse_notes", []).append(f"removed tool-template markup from {key}")
        if key == "session_id":
            match = re.search(r"\bsession_\d+\b", cleaned or raw)
            if match:
                sid = match.group(0)
                if sid != raw.strip():
                    meta.setdefault("parse_notes", []).append(f"recovered clean session_id={sid}")
                return sid
            if "<" in raw or ">" in raw:
                meta.setdefault("parse_notes", []).append("dropped invalid session_id containing tool-template markup")
                return None
        return cleaned

    @staticmethod
    def _strip_tool_markup(value: str) -> str:
        text = str(value or "")
        text = text.replace("<tool_call|>", "").replace("<tool_call|", "").replace("<|tool_call|>", "").replace("<|tool_call>", "")
        text = re.sub(
            r"</?(?:param|parameter|param_name|param_value|name|value|"
            r"[A-Za-z_][A-Za-z0-9_]*(?:_param)?_value)[^>]*>",
            "",
            text,
            flags=re.IGNORECASE,
        )
        return text.strip()

    @classmethod
    def _parse_tagged_params(cls, text: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        source = str(text or "")
        out: Dict[str, Any] = {}

        def add(key: str, value: str, note: str) -> None:
            canonical = cls._canonical_arg_key(key)
            cleaned = cls._clean_arg_value(canonical, value, meta)
            if cleaned is None or str(cleaned).strip() == "":
                return
            if canonical not in out:
                out[canonical] = cleaned
                meta.setdefault("parse_notes", []).append(note)

        # <text_value>cmd</text_value> or <newline_param_value>true</param_value>
        tag_pattern = re.compile(
            r"<(?P<key>[A-Za-z_][A-Za-z0-9_]*)(?:_param)?_value[^>]*>\s*"
            r"(?P<value>.*?)\s*</(?:param_value|(?P=key)(?:_param)?_value)>",
            flags=re.DOTALL | re.IGNORECASE,
        )
        for match in tag_pattern.finditer(source):
            add(match.group("key"), match.group("value"), f"recovered {match.group('key')} from tagged tool parameter")

        # <param_name>text</param_name><param_value>cmd</param_value>
        pair_pattern = re.compile(
            r"<(?:param_name|name)[^>]*>\s*(?P<key>[A-Za-z_][A-Za-z0-9_\-]*)\s*</(?:param_name|name)>\s*"
            r"<(?:param_value|value)[^>]*>\s*(?P<value>.*?)\s*</(?:param_value|value)>",
            flags=re.DOTALL | re.IGNORECASE,
        )
        for match in pair_pattern.finditer(source):
            add(match.group("key"), match.group("value"), f"recovered {match.group('key')} from tagged name/value parameter")

        # <param name="text">cmd</param>
        attr_pattern = re.compile(
            r"<(?:param|parameter)[^>]*\bname=[\"'](?P<key>[A-Za-z_][A-Za-z0-9_\-]*)[\"'][^>]*>"
            r"\s*(?P<value>.*?)\s*</(?:param|parameter)>",
            flags=re.DOTALL | re.IGNORECASE,
        )
        for match in attr_pattern.finditer(source):
            add(match.group("key"), match.group("value"), f"recovered {match.group('key')} from tagged attribute parameter")

        return out

    @classmethod
    def _candidate_strings(cls, s: str) -> List[str]:
        out: List[str] = []
        def add(x: str) -> None:
            x = str(x).strip()
            if x and x not in out:
                out.append(x)
        add(s)
        if s.startswith("```"):
            stripped = s.strip("`").strip()
            if "\n" in stripped:
                first, rest = stripped.split("\n", 1)
                if first.strip().lower() in {"json", "javascript", "js", "python"}:
                    stripped = rest
            add(stripped)
        if s.startswith("{{") and s.endswith("}}"):
            add(s[1:-1])
        extracted = cls._extract_first_object(s)
        if extracted:
            add(extracted)
            if extracted.startswith("{{") and extracted.endswith("}}"):
                add(extracted[1:-1])
        for marker in ("arguments=", "args=", "parameters=", "input="):
            if marker in s:
                add(s.split(marker, 1)[1].strip())
        match = re.search(r"\w+\s*\((.*)\)\s*$", s, flags=re.DOTALL)
        if match:
            add(match.group(1))
        tagged = cls._parse_tagged_params(s, {"parse_notes": [], "ignored_args": {}})
        if tagged:
            add(json.dumps(tagged, ensure_ascii=False))
        return out

    @staticmethod
    def _extract_first_object(s: str) -> Optional[str]:
        start = min([i for i in (s.find("{"), s.find("[")) if i >= 0], default=-1)
        if start < 0:
            return None
        stack: List[str] = []
        quote: Optional[str] = None
        escape = False
        for i in range(start, len(s)):
            ch = s[i]
            if quote:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    quote = None
                continue
            if ch in {'"', "'"}:
                quote = ch
            elif ch in "[{":
                stack.append("}" if ch == "{" else "]")
            elif ch in "]}":
                if not stack or ch != stack[-1]:
                    return None
                stack.pop()
                if not stack:
                    return s[start:i+1]
        return None

    @classmethod
    def _json_candidates(cls, s: str) -> List[str]:
        out: List[str] = []

        def add(candidate: str) -> None:
            if candidate not in out:
                out.append(candidate)

        add(s)
        add(cls._escape_literal_newlines_in_strings(s))
        repaired = cls._replace_words_outside_strings(s, {"True": "true", "False": "false", "None": "null"})
        repaired = re.sub(r'([\{,]\s*)([A-Za-z_][A-Za-z0-9_\-]*)\s*:', lambda m: f'{m.group(1)}"{m.group(2)}":', repaired)
        add(repaired)
        add(cls._escape_literal_newlines_in_strings(repaired))

        # Some backends/UIs can inject a truncation marker into streamed JSON as a
        # bare object key, for example: "_request_truncated_note..." without
        # a colon or value. That makes the whole fake tool_calls payload invalid,
        # so repair this known artifact before giving up on recovery.
        repaired = cls._repair_bare_request_marker_keys(repaired)
        add(repaired)
        add(cls._repair_trailing_comma_object(repaired))

        repaired2 = re.sub(
            r':\s*([^\"\'\{\}\[\],][^,\}]*)',
            lambda m: cls._quote_loose_value(m.group(1)),
            repaired,
        )
        add(repaired2)
        repaired3 = cls._repair_bare_request_marker_keys(repaired2)
        add(repaired3)
        add(cls._repair_trailing_comma_object(repaired3))
        return out

    @classmethod
    def _python_candidates(cls, s: str) -> List[str]:
        repaired = cls._replace_words_outside_strings(s, {"true": "True", "false": "False", "null": "None"})
        return [s, repaired] if repaired != s else [s]

    @staticmethod
    def _quote_loose_value(value: str) -> str:
        raw = value.strip()
        low = raw.lower()
        if low in {"true", "false", "null"}:
            return ":" + low
        if re.fullmatch(r"-?\d+(\.\d+)?", raw):
            return ":" + raw
        return ":" + json.dumps(raw, ensure_ascii=False)

    @staticmethod
    def _escape_literal_newlines_in_strings(s: str) -> str:
        out: List[str] = []
        quote: Optional[str] = None
        escape = False
        changed = False
        for ch in s:
            if quote:
                if escape:
                    out.append(ch)
                    escape = False
                    continue
                if ch == "\\":
                    out.append(ch)
                    escape = True
                    continue
                if ch == quote:
                    out.append(ch)
                    quote = None
                    continue
                if ch == "\n":
                    out.append("\\n")
                    changed = True
                    continue
                if ch == "\r":
                    out.append("\\r")
                    changed = True
                    continue
                out.append(ch)
                continue
            if ch in {'"', "'"}:
                quote = ch
            out.append(ch)
        return "".join(out) if changed else s

    @staticmethod
    def _repair_bare_request_marker_keys(s: str) -> str:
        # Known malformed payload pattern seen when a request-truncation note is
        # spliced into a JSON object as a key without a value. Keep it parseable;
        # ToolArgParser will later ignore this extra argument for the selected tool.
        return re.sub(
            r'([\{,]\s*)("_request_[^"\\]*(?:\\.[^"\\]*)*")(\s*)(?=[,}\]])',
            r'\1\2: true\3',
            s,
        )

    @staticmethod
    def _repair_trailing_comma_object(s: str) -> str:
        stripped = str(s or "").strip()
        if stripped.startswith("{") and stripped.endswith(","):
            return stripped[:-1].rstrip() + "}"
        return s

    @staticmethod
    def _replace_words_outside_strings(s: str, mapping: Dict[str, str]) -> str:
        out: List[str] = []
        i = 0
        quote: Optional[str] = None
        escape = False
        while i < len(s):
            ch = s[i]
            if quote:
                out.append(ch)
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    quote = None
                i += 1
                continue
            if ch in {'"', "'"}:
                quote = ch
                out.append(ch)
                i += 1
                continue
            matched = False
            for src, dst in mapping.items():
                end = i + len(src)
                if s[i:end] == src:
                    before = s[i - 1] if i > 0 else ""
                    after = s[end] if end < len(s) else ""
                    if not (before.isalnum() or before == "_") and not (after.isalnum() or after == "_"):
                        out.append(dst)
                        i = end
                        matched = True
                        break
            if not matched:
                out.append(ch)
                i += 1
        return "".join(out)

    @classmethod
    def _normalize(cls, tool_name: str, args: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
        if tool_name == "terminal_read":
            value = cls._first_present(args, ("max_chars", "chars", "limit", "max"), meta)
            return {"max_chars": cls._to_int(value, default=6000, minimum=1, maximum=50_000)}
        if tool_name == "terminal_send_text":
            text = cls._first_present(args, cls.TEXT_ALIASES, meta)
            newline = cls._first_present(args, cls.NEWLINE_ALIASES, meta)
            out: Dict[str, Any] = {"newline": cls._to_bool(newline, default=False)}
            if text is not None:
                out["text"] = str(text)
            return out
        if tool_name == "terminal_send_keys":
            keys = cls._first_present(args, ("keys", "key", "sequence"), meta)
            if keys is None:
                return {}
            if isinstance(keys, list):
                return {"keys": [str(k) for k in keys]}
            if isinstance(keys, str) and "," in keys:
                return {"keys": [p.strip() for p in keys.split(",") if p.strip()]}
            return {"keys": [str(keys)]}
        if tool_name == "terminal_resize":
            rows = cls._first_present(args, ("rows", "height"), meta)
            cols = cls._first_present(args, ("cols", "columns", "width"), meta)
            return {"rows": cls._to_int(rows, 28, 5, 120), "cols": cls._to_int(cols, 100, 20, 300)}
        if tool_name == "sleep":
            seconds = cls._first_present(args, ("seconds", "second", "secs", "duration"), meta)
            return {"seconds": cls._to_float(seconds, 1.0, 0.1, 10.0)}
        if tool_name == "file_search":
            query = cls._first_present(args, ("query", "q", "text", "pattern", "search", "needle"), meta)
            path = cls._first_present(args, ("path", "dir", "directory", "root", "folder", "base"), meta)
            regex = cls._first_present(args, ("regex", "regexp", "use_regex", "pattern_mode"), meta)
            case_sensitive = cls._first_present(args, ("case_sensitive", "case", "match_case"), meta)
            search_filenames = cls._first_present(args, ("search_filenames", "filenames", "names", "paths", "search_paths"), meta)
            search_contents = cls._first_present(args, ("search_contents", "contents", "content", "inside", "lines"), meta)
            include_hidden = cls._first_present(args, ("include_hidden", "hidden", "dotfiles"), meta)
            max_results = cls._first_present(args, ("max_results", "limit", "max", "count"), meta)
            max_files = cls._first_present(args, ("max_files", "file_limit", "files"), meta)
            max_file_bytes = cls._first_present(args, ("max_file_bytes", "max_bytes", "size_limit"), meta)
            out: Dict[str, Any] = {
                "path": str(path or "."),
                "regex": cls._to_bool(regex, default=False),
                "case_sensitive": cls._to_bool(case_sensitive, default=False),
                "search_filenames": cls._to_bool(search_filenames, default=True),
                "search_contents": cls._to_bool(search_contents, default=True),
                "include_hidden": cls._to_bool(include_hidden, default=False),
                "max_results": cls._to_int(max_results, 100, 1, 1000),
                "max_files": cls._to_int(max_files, 2000, 1, 20_000),
                "max_file_bytes": cls._to_int(max_file_bytes, 1_000_000, 1, 10_000_000),
            }
            if query is not None:
                out["query"] = str(query)
            return out
        if tool_name == "file_read":
            path = cls._first_present(args, ("path", "file", "filename", "filepath"), meta)
            start_line = cls._first_present(args, ("start_line", "start", "from_line", "line_start", "first_line"), meta)
            end_line = cls._first_present(args, ("end_line", "end", "to_line", "line_end", "last_line"), meta)
            max_chars = cls._first_present(args, ("max_chars", "chars", "limit", "max"), meta)
            out: Dict[str, Any] = {"max_chars": cls._to_int(max_chars, 50_000, 1, 200_000)}
            if path is not None:
                out["path"] = str(path)
            if start_line is not None:
                out["start_line"] = cls._to_int(start_line, 1, 1, 10_000_000)
            if end_line is not None:
                out["end_line"] = cls._to_int(end_line, 1, 1, 10_000_000)
            return out
        if tool_name == "file_write":
            path = cls._first_present(args, ("path", "file", "filename", "filepath"), meta)
            content = cls._first_present(args, ("content", "text", "data", "body", "replacement", "replacement_content"), meta)
            start_line = cls._first_present(args, ("start_line", "start", "from_line", "line_start", "first_line"), meta)
            end_line = cls._first_present(args, ("end_line", "end", "to_line", "line_end", "last_line"), meta)
            append = cls._first_present(args, ("append", "append_mode", "mode_append"), meta)
            create_dirs = cls._first_present(args, ("create_dirs", "mkdirs", "parents", "create_parent_dirs"), meta)
            out = {
                "append": cls._to_bool(append, default=False),
                "create_dirs": cls._to_bool(create_dirs, default=False),
            }
            if path is not None:
                out["path"] = str(path)
            if content is not None:
                out["content"] = str(content)
            if start_line is not None:
                out["start_line"] = cls._to_int(start_line, 1, 1, 10_000_000)
            if end_line is not None:
                out["end_line"] = cls._to_int(end_line, 1, 1, 10_000_000)
            return out
        if tool_name == "memory_save":
            text = cls._first_present(args, ("text", "fact", "memory", "content", "summary"), meta)
            tags = cls._first_present(args, ("tags", "tag", "labels", "label"), meta)
            importance = cls._first_present(args, ("importance", "priority", "score"), meta)
            out = {"importance": cls._to_int(importance, 3, 1, 5)}
            if text is not None:
                out["text"] = str(text)
            if tags is not None:
                if isinstance(tags, list):
                    out["tags"] = [str(t) for t in tags]
                elif isinstance(tags, str):
                    out["tags"] = [p.strip() for p in re.split(r"[,;]", tags) if p.strip()]
                else:
                    out["tags"] = [str(tags)]
            return out
        if tool_name == "memory_search":
            query = cls._first_present(args, ("query", "text", "q", "search"), meta)
            max_items = cls._first_present(args, ("max_items", "limit", "n", "count"), meta)
            return {"query": str(query or ""), "max_items": cls._to_int(max_items, 5, 1, 20)}
        if tool_name == "memory_list":
            max_items = cls._first_present(args, ("max_items", "limit", "n", "count"), meta)
            return {"max_items": cls._to_int(max_items, 10, 1, 50)}
        if tool_name == "memory_forget":
            memory_id = cls._first_present(args, ("memory_id", "id", "item_id"), meta)
            return {"memory_id": str(memory_id or "")}
        if tool_name == "finish_task":
            summary = cls._first_present(args, ("summary", "message", "text", "result"), meta)
            return {"summary": str(summary or "Task finished.")}
        if tool_name in {"task_declare", "task_mark_done", "task_status"}:
            if tool_name != "task_status":
                task_id = cls._first_present(args, ("task_id", "id", "task"), meta)
                tid = str(task_id or "").strip()
                if tool_name == "task_mark_done":
                    return {"task_id": tid}
                depends_on = args.get("depends_on") or []
                if isinstance(depends_on, str):
                    depends_on = [p.strip() for p in re.split(r"[,;]", depends_on) if p.strip()]
                if not isinstance(depends_on, list):
                    depends_on = []
                depends_on_list = [str(d).strip() for d in depends_on if str(d).strip()]
                return {"task_id": tid, "depends_on": depends_on_list, "note": str(args.get("note", "") or "")}
            return {}
        return dict(args)

    @staticmethod
    def _first_present(args: Dict[str, Any], names: Iterable[str], meta: Dict[str, Any]) -> Any:
        names = tuple(names)
        canonical = names[0]
        for name in names:
            if name in args:
                if name != canonical:
                    meta.setdefault("consumed_aliases", {})[name] = canonical
                    meta.setdefault("parse_notes", []).append(f"used alias {name}->{canonical}")
                return args[name]
        return None

    @staticmethod
    def _to_bool(value: Any, default: bool = False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        s = str(value).strip().lower()
        if s in {"1", "true", "yes", "y", "on", "enter", "return"}:
            return True
        if s in {"0", "false", "no", "n", "off"}:
            return False
        return default

    @staticmethod
    def _to_int(value: Any, default: int, minimum: int, maximum: int) -> int:
        try:
            out = int(value)
        except Exception:
            out = default
        return max(minimum, min(out, maximum))

    @staticmethod
    def _to_float(value: Any, default: float, minimum: float, maximum: float) -> float:
        try:
            out = float(value)
        except Exception:
            out = default
        return max(minimum, min(out, maximum))


class RootGoalManager:
    """Store and compact the user's initial task into a persistent mission capsule."""

    START_SOURCES = {"web_start", "startup_prompt", "web_step"}

    def __init__(self, max_summary_chars: int = 1200) -> None:
        self.max_summary_chars = max(300, int(max_summary_chars))
        self.reset()

    def reset(self) -> None:
        previous_generation = int(getattr(self, "generation_id", 0) or 0)
        self.original_user_task = ""
        self.goal_summary = ""
        self.created_at: Optional[float] = None
        self.updated_at: Optional[float] = None
        self.source = ""
        self.status = "empty"
        self.error = ""
        self.generation_id = previous_generation + 1

    def is_start_source(self, source: str) -> bool:
        return str(source or "") in self.START_SOURCES

    @staticmethod
    def _compact_whitespace(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip()

    def fallback_summary(self, text: str) -> str:
        compact = self._compact_whitespace(text)
        if len(compact) <= self.max_summary_chars:
            return compact
        return compact[: self.max_summary_chars - 80].rstrip() + " ... [truncated initial task]"

    def start(self, text: str, source: str) -> Dict[str, Any]:
        self.generation_id += 1
        now = time.time()
        self.original_user_task = str(text or "").strip()
        self.goal_summary = self.fallback_summary(self.original_user_task)
        self.created_at = now
        self.updated_at = now
        self.source = str(source or "")
        self.status = "generating"
        self.error = ""
        return self.payload(include_summary=False)

    def mark_ready(self, summary: str, generation_id: int) -> bool:
        if generation_id != self.generation_id:
            return False
        cleaned = self.clean_summary(summary, self.max_summary_chars)
        if not cleaned:
            return False
        self.goal_summary = cleaned
        self.status = "ready"
        self.error = ""
        self.updated_at = time.time()
        return True

    def mark_fallback(self, reason: str, generation_id: int) -> bool:
        if generation_id != self.generation_id:
            return False
        if not self.goal_summary:
            self.goal_summary = self.fallback_summary(self.original_user_task)
        self.status = "fallback"
        self.error = str(reason or "")
        self.updated_at = time.time()
        return True

    def mark_error(self, error: str, generation_id: int) -> bool:
        if generation_id != self.generation_id:
            return False
        self.status = "error"
        self.error = str(error or "")
        self.updated_at = time.time()
        return True

    @classmethod
    def clean_summary(cls, text: str, max_chars: int = 1200) -> str:
        value = str(text or "").strip()
        value = re.sub(r"(?is)<think>.*?</think>", "", value).strip()
        value = re.sub(r"(?is)```(?:text|markdown)?\s*(.*?)```", r"\1", value).strip()
        value = cls._compact_whitespace(value)
        if len(value) > max_chars:
            value = value[: max(1, max_chars - 32)].rstrip() + " ... [truncated]"
        return value

    def system_block(self) -> str:
        if not self.goal_summary:
            return ""
        return (
            "[root_user_goal]\n"
            "This is the persistent root task from the human. Stay aligned with it while choosing tools and actions.\n"
            f"Status: {self.status}.\n"
            f"Mission summary: {self.goal_summary}\n"
            "[/root_user_goal]"
        )

    def payload(self, include_summary: bool = True) -> Dict[str, Any]:
        payload = {
            "status": self.status,
            "source": self.source,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "original_user_task_chars": len(self.original_user_task),
            "goal_summary_chars": len(self.goal_summary),
            "generation_id": self.generation_id,
        }
        if self.error:
            payload["error"] = self.error
        if include_summary and self.goal_summary:
            payload["goal_summary"] = self.goal_summary
        return payload

    def to_snapshot(self) -> Dict[str, Any]:
        return {
            "original_user_task": self.original_user_task,
            "goal_summary": self.goal_summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source": self.source,
            "status": self.status,
            "error": self.error,
            "generation_id": self.generation_id,
            "max_summary_chars": self.max_summary_chars,
        }

    def load_snapshot(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            raise ValueError("root_goal snapshot must be an object")
        self.original_user_task = str(data.get("original_user_task") or "")
        self.goal_summary = str(data.get("goal_summary") or "")
        self.created_at = data.get("created_at") if data.get("created_at") is None else float(data.get("created_at") or 0)
        self.updated_at = data.get("updated_at") if data.get("updated_at") is None else float(data.get("updated_at") or 0)
        self.source = str(data.get("source") or "")
        self.status = str(data.get("status") or ("ready" if self.goal_summary else "empty"))
        self.error = str(data.get("error") or "")
        self.generation_id = max(1, int(data.get("generation_id") or self.generation_id or 1))
        self.max_summary_chars = max(300, int(data.get("max_summary_chars") or self.max_summary_chars))


class TaskStrategyManager:
    """Store a neutral task-specific strategy sketch derived from the root goal."""

    def __init__(self, max_summary_chars: int = 1500) -> None:
        self.max_summary_chars = max(500, int(max_summary_chars))
        self.reset()

    def reset(self) -> None:
        self.strategy_summary = ""
        self.created_at: Optional[float] = None
        self.updated_at: Optional[float] = None
        self.source = ""
        self.status = "empty"
        self.error = ""
        self.root_goal_generation_id = 0

    def fallback_strategy(self, text: str) -> str:
        compact = RootGoalManager._compact_whitespace(text)
        prefix = (
            "Use a neutral, evidence-driven workflow: clarify current state, choose small verifiable actions, "
            "track whether each action creates new information or progress, and pivot when repeated actions stop producing value."
        )
        if compact:
            prefix += f" Root task signal: {compact}"
        return RootGoalManager.clean_summary(prefix, self.max_summary_chars)

    def start(self, text: str, source: str, root_goal_generation_id: int) -> Dict[str, Any]:
        now = time.time()
        self.strategy_summary = self.fallback_strategy(text)
        self.created_at = now
        self.updated_at = now
        self.source = str(source or "")
        self.status = "generating"
        self.error = ""
        self.root_goal_generation_id = int(root_goal_generation_id or 0)
        return self.payload(include_summary=False)

    def mark_ready(self, summary: str, root_goal_generation_id: int) -> bool:
        if int(root_goal_generation_id or 0) != int(self.root_goal_generation_id or 0):
            return False
        cleaned = RootGoalManager.clean_summary(summary, self.max_summary_chars)
        if not cleaned:
            return False
        self.strategy_summary = cleaned
        self.status = "ready"
        self.error = ""
        self.updated_at = time.time()
        return True

    def mark_fallback(self, reason: str, root_goal_generation_id: int) -> bool:
        if int(root_goal_generation_id or 0) != int(self.root_goal_generation_id or 0):
            return False
        if not self.strategy_summary:
            self.strategy_summary = self.fallback_strategy("")
        self.status = "fallback"
        self.error = str(reason or "")
        self.updated_at = time.time()
        return True

    def system_block(self) -> str:
        if not self.strategy_summary:
            return ""
        return (
            "[task_strategy]\n"
            "This is a persistent task-specific strategy sketch. Use it as guidance, not as a rigid script. "
            "Human control directives override this strategy.\n"
            f"Status: {self.status}.\n"
            f"Strategy summary: {self.strategy_summary}\n"
            "[/task_strategy]"
        )

    def payload(self, include_summary: bool = True) -> Dict[str, Any]:
        payload = {
            "status": self.status,
            "source": self.source,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "strategy_summary_chars": len(self.strategy_summary),
            "root_goal_generation_id": int(self.root_goal_generation_id or 0),
        }
        if self.error:
            payload["error"] = self.error
        if include_summary and self.strategy_summary:
            payload["strategy_summary"] = self.strategy_summary
        return payload

    def to_snapshot(self) -> Dict[str, Any]:
        return {
            "strategy_summary": self.strategy_summary,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "source": self.source,
            "status": self.status,
            "error": self.error,
            "root_goal_generation_id": int(self.root_goal_generation_id or 0),
            "max_summary_chars": int(self.max_summary_chars),
        }

    def load_snapshot(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            self.reset()
            return
        self.strategy_summary = str(data.get("strategy_summary") or "")
        self.created_at = data.get("created_at") if data.get("created_at") is None else float(data.get("created_at") or 0)
        self.updated_at = data.get("updated_at") if data.get("updated_at") is None else float(data.get("updated_at") or 0)
        self.source = str(data.get("source") or "")
        self.status = str(data.get("status") or ("ready" if self.strategy_summary else "empty"))
        self.error = str(data.get("error") or "")
        self.root_goal_generation_id = int(data.get("root_goal_generation_id") or 0)
        self.max_summary_chars = max(500, int(data.get("max_summary_chars") or self.max_summary_chars))


class ControlDirectiveManager:
    """Short-lived high-priority course corrections from the human or supervisor."""

    SOURCES = {"human", "supervisor"}

    def __init__(self, default_ttl_steps: int = 5) -> None:
        self.default_ttl_steps = max(1, int(default_ttl_steps or 5))
        self.directives: List[Dict[str, Any]] = []
        self.next_id = 1

    def reset(self) -> None:
        self.directives.clear()
        self.next_id = 1

    def _new_id(self) -> str:
        directive_id = f"dir_{self.next_id:04d}"
        self.next_id += 1
        return directive_id

    @staticmethod
    def _clean_text(text: str, limit: int = 1200) -> str:
        value = re.sub(r"\s+", " ", str(text or "")).strip()
        return value[:limit].rstrip()

    def active_directives(self, current_step: Optional[int] = None) -> List[Dict[str, Any]]:
        if current_step is not None:
            self.expire_old(int(current_step))
        active = [d for d in self.directives if d.get("status") == "active"]
        active.sort(key=lambda d: (0 if d.get("source") == "human" else 1, -float(d.get("created_at") or 0)))
        return [dict(d) for d in active]

    def active_by_source(self, source: str, current_step: Optional[int] = None) -> Optional[Dict[str, Any]]:
        source = str(source or "").strip().lower()
        for directive in self.active_directives(current_step=current_step):
            if directive.get("source") == source:
                return directive
        return None

    def register(self, source: str, text: str, current_step: int, ttl_steps: Optional[int] = None, reason: str = "") -> Dict[str, Any]:
        source = str(source or "").strip().lower()
        if source not in self.SOURCES:
            source = "supervisor"
        cleaned = self._clean_text(text)
        if not cleaned:
            raise ValueError("control directive text is empty")
        now = time.time()
        for directive in self.directives:
            if directive.get("source") == source and directive.get("status") == "active":
                directive["status"] = "expired"
                directive["updated_at"] = now
                directive["reason"] = f"replaced_by_new_{source}_directive"
        item = {
            "id": self._new_id(),
            "source": source,
            "text": cleaned,
            "status": "active",
            "created_at": now,
            "updated_at": now,
            "created_step": int(current_step or 0),
            "ttl_steps": max(1, int(ttl_steps or self.default_ttl_steps)),
            "reason": str(reason or ""),
        }
        self.directives.append(item)
        self.directives = self.directives[-50:]
        return dict(item)

    def mark_consumed(self, directive_id: str, current_step: int, reason: str = "") -> Optional[Dict[str, Any]]:
        directive_id = str(directive_id or "").strip()
        now = time.time()
        for directive in self.directives:
            if directive.get("id") == directive_id and directive.get("status") == "active":
                directive["status"] = "consumed"
                directive["updated_at"] = now
                directive["consumed_step"] = int(current_step or 0)
                directive["reason"] = str(reason or "consumed")
                return dict(directive)
        return None

    def expire_old(self, current_step: int) -> List[Dict[str, Any]]:
        expired: List[Dict[str, Any]] = []
        now = time.time()
        for directive in self.directives:
            if directive.get("status") != "active":
                continue
            created_step = int(directive.get("created_step") or 0)
            ttl_steps = max(1, int(directive.get("ttl_steps") or self.default_ttl_steps))
            if int(current_step or 0) - created_step >= ttl_steps:
                directive["status"] = "expired"
                directive["updated_at"] = now
                directive["reason"] = "ttl_expired"
                expired.append(dict(directive))
        return expired

    def prompt_block(self, current_step: int) -> str:
        active = self.active_directives(current_step=current_step)
        if not active:
            return ""
        lines = [
            "[control_directive]",
            "Priority: human > supervisor > current plan.",
            "Apply directives as course corrections, not as standalone repeated tasks.",
        ]
        for directive in active[:2]:
            age = max(0, int(current_step or 0) - int(directive.get("created_step") or 0))
            lines.append(
                f"- id={directive.get('id')} source={directive.get('source')} age_steps={age} "
                f"ttl_steps={directive.get('ttl_steps')}: {directive.get('text')}"
            )
        lines.append("[/control_directive]")
        return "\n".join(lines)

    def status(self, current_step: Optional[int] = None) -> Dict[str, Any]:
        active = [d for d in self.directives if d.get("status") == "active"]
        active.sort(key=lambda d: (0 if d.get("source") == "human" else 1, -float(d.get("created_at") or 0)))
        primary = active[0] if active else None
        age = None
        if primary and current_step is not None:
            age = max(0, int(current_step or 0) - int(primary.get("created_step") or 0))
        return {
            "active_count": len(active),
            "active_source": primary.get("source") if primary else None,
            "active_id": primary.get("id") if primary else None,
            "active_age_steps": age,
        }

    def to_snapshot(self) -> Dict[str, Any]:
        return {
            "items": to_jsonable(self.directives),
            "next_id": int(self.next_id),
            "default_ttl_steps": int(self.default_ttl_steps),
        }

    def load_snapshot(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            self.reset()
            return
        items = data.get("items") or []
        self.directives = [dict(item) for item in items if isinstance(item, dict)]
        self.next_id = max(1, int(data.get("next_id") or 1))
        self.default_ttl_steps = max(1, int(data.get("default_ttl_steps") or self.default_ttl_steps or 5))


@dataclass
class LLMRequestOptions:
    purpose: str = "main"
    stream: bool = False
    temperature: Optional[float] = None
    timeout: Optional[float] = None
    stream_id: str = ""
    stream_status: str = ""


@dataclass
class LLMStreamChunk:
    raw: Dict[str, Any]
    content_delta: str = ""
    thinking_delta: str = ""
    tool_call_deltas: List[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    usage: Any = None

    def __post_init__(self) -> None:
        if self.tool_call_deltas is None:
            self.tool_call_deltas = []


class LLMRepetitiveGenerationError(RuntimeError):
    def __init__(self, info: Dict[str, Any]) -> None:
        super().__init__(f"LLM repetitive generation detected: {info.get('source_channel') or 'unknown'}")
        self.info = dict(info)


class LLMRepetitionDetector:
    """Detects LLM loops by checking whether the latest suffix was already generated before."""

    def __init__(
        self,
        *,
        min_elapsed_s: float = 5.0,
        min_chunks: int = 20,
        min_generated_chars: int = 500,
        suffix_lengths: Tuple[int, ...] = (30, 20),
        min_total_occurrences: int = 3,
    ) -> None:
        self.min_elapsed_s = float(min_elapsed_s)
        self.min_chunks = int(min_chunks)
        self.min_generated_chars = int(min_generated_chars)
        self.suffix_lengths = tuple(int(length) for length in suffix_lengths if int(length) > 0) or (15,)
        self.min_total_occurrences = max(2, int(min_total_occurrences))
        self.content_parts: List[str] = []
        self.thinking_parts: List[str] = []
        self.content_chars = 0
        self.thinking_chars = 0

    def add(self, channel: str, text: str) -> None:
        if not text:
            return
        if channel == "thinking":
            self.thinking_parts.append(text)
            self.thinking_chars += len(text)
        else:
            self.content_parts.append(text)
            self.content_chars += len(text)

    @property
    def generated_chars(self) -> int:
        return int(self.content_chars + self.thinking_chars)

    @staticmethod
    def _normalize_for_suffix_scan(text: str) -> str:
        return re.sub(r"\s+", " ", str(text or "")).strip().lower()

    @staticmethod
    def _suffix_is_meaningful(suffix: str) -> bool:
        compact = str(suffix or "").strip()
        if len(compact) < 6:
            return False
        return sum(1 for char in compact if char.isalnum()) >= 2

    def _recent_suffix_info(self, text: str) -> Optional[Dict[str, Any]]:
        normalized = self._normalize_for_suffix_scan(text)
        best: Optional[Dict[str, Any]] = None
        for suffix_len in self.suffix_lengths:
            if len(normalized) < suffix_len * self.min_total_occurrences:
                continue
            suffix = normalized[-suffix_len:]
            if not self._suffix_is_meaningful(suffix):
                continue
            previous_text = normalized[:-suffix_len]
            previous_occurrences = previous_text.count(suffix)
            total_occurrences = previous_occurrences + 1
            if total_occurrences < self.min_total_occurrences:
                continue
            candidate = {
                "method": "recent_suffix_seen_before",
                "suffix_len": suffix_len,
                "previous_occurrences": previous_occurrences,
                "total_occurrences": total_occurrences,
                "min_total_occurrences": self.min_total_occurrences,
                "signature": hashlib.sha1(suffix.encode("utf-8", errors="ignore")).hexdigest()[:12],
                "preview": suffix,
                "score": float(total_occurrences),
            }
            if best is None:
                best = candidate
                continue
            best_occurrences = int(best.get("previous_occurrences") or 0)
            best_suffix_len = int(best.get("suffix_len") or 0)
            if previous_occurrences > best_occurrences or (
                previous_occurrences == best_occurrences and suffix_len > best_suffix_len
            ):
                best = candidate
        return best

    def check(self, *, elapsed_s: float, chunks_seen: int, tool_delta_count: int = 0) -> Optional[Dict[str, Any]]:
        if tool_delta_count > 0:
            return None
        if elapsed_s < self.min_elapsed_s or chunks_seen < self.min_chunks:
            return None
        if self.generated_chars < self.min_generated_chars:
            return None

        channel_candidates: List[Tuple[str, str, int]] = [
            ("content", "".join(self.content_parts), self.content_chars),
            ("thinking", "".join(self.thinking_parts), self.thinking_chars),
            ("combined", "\n".join(["".join(self.content_parts), "".join(self.thinking_parts)]), self.generated_chars),
        ]
        best: Optional[Tuple[str, Dict[str, Any]]] = None
        for channel_name, channel_text, channel_chars in channel_candidates:
            if channel_chars < self.min_generated_chars:
                continue
            info = self._recent_suffix_info(channel_text)
            if not info:
                continue
            if best is None:
                best = (channel_name, info)
                continue
            info_occurrences = int(info.get("previous_occurrences") or 0)
            best_occurrences = int(best[1].get("previous_occurrences") or 0)
            info_suffix_len = int(info.get("suffix_len") or 0)
            best_suffix_len = int(best[1].get("suffix_len") or 0)
            if info_occurrences > best_occurrences or (
                info_occurrences == best_occurrences and info_suffix_len > best_suffix_len
            ):
                best = (channel_name, info)
        if best is None:
            return None

        source_name, info = best
        return {
            "reason": "repetitive_generation",
            "source_channel": source_name,
            "generated_chars": self.generated_chars,
            "content_chars": self.content_chars,
            "thinking_chars": self.thinking_chars,
            "abort": True,
            "abort_reason": "recent_suffix_seen_before",
            **info,
        }


class LLMRuntime:
    """Central model/provider policy and auxiliary request runtime for TALK v3."""

    GPT_OSS_RE = re.compile(r"gpt[-_]?oss|gptoss", re.IGNORECASE)
    EXTRA_BODY_REJECTION_MARKERS = (
        "unknown parameter",
        "unrecognized",
        "unsupported",
        "extra_body",
        "reasoning_effort",
        "chat_template",
        "think",
        "reasoning",
    )

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    @property
    def cfg(self) -> Any:
        return self.agent.cfg

    def profile(self, purpose: str = "main") -> LLMProfile:
        return self.agent.llm_profile_for_purpose(purpose)

    @property
    def api_provider(self) -> str:
        return str(self.profile("main").api_provider or "openai").strip().lower()

    def model_name(self, purpose: str = "main") -> str:
        return str(self.profile(purpose).model or "").strip()

    def model_family(self, purpose: str = "main") -> str:
        model = self.model_name(purpose).lower()
        if self.GPT_OSS_RE.search(model):
            return "gpt_oss"
        if "qwen" in model:
            return "qwen"
        if "gemma" in model:
            return "gemma"
        if "deepseek" in model:
            return "deepseek"
        return "generic"

    def base_url_looks_like_ollama(self, purpose: str = "main") -> bool:
        raw = str(self.profile(purpose).base_url or "").strip().lower()
        if not raw:
            return False
        parsed = urlparse(raw)
        netloc = parsed.netloc or raw
        path = parsed.path.rstrip("/")
        return "ollama" in raw or ":11434" in netloc or netloc.endswith("11434") or path.endswith("/api/chat") or path.endswith("/api")

    def ollama_chat_url(self, purpose: str = "main") -> str:
        raw = (self.profile(purpose).base_url or "http://127.0.0.1:11434").rstrip("/")
        parsed = urlparse(raw)
        if not parsed.scheme or not parsed.netloc:
            return raw + "/api/chat"
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            new_path = path[: -len("/v1")] + "/api/chat"
        elif path.endswith("/api/chat"):
            new_path = path
        elif path.endswith("/api"):
            new_path = path + "/chat"
        else:
            new_path = path + "/api/chat"
        return urlunparse(parsed._replace(path=new_path, params="", query="", fragment=""))

    def ollama_base_url_is_openai_compat(self, purpose: str = "main") -> bool:
        raw = (self.profile(purpose).base_url or "").rstrip("/")
        parsed = urlparse(raw)
        return bool(parsed.scheme and parsed.netloc and parsed.path.rstrip("/").endswith("/v1"))

    def ollama_openai_base_url(self, purpose: str = "main") -> str:
        raw = (self.profile(purpose).base_url or "http://127.0.0.1:11434").rstrip("/")
        parsed = urlparse(raw)
        if not parsed.scheme or not parsed.netloc:
            return raw.rstrip("/") + "/v1"
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            new_path = path
        elif path.endswith("/api/chat"):
            new_path = path[: -len("/api/chat")] + "/v1"
        elif path.endswith("/api"):
            new_path = path[: -len("/api")] + "/v1"
        else:
            new_path = path + "/v1"
        return urlunparse(parsed._replace(path=new_path, params="", query="", fragment=""))

    def reasoning_effort(self, purpose: str = "main") -> str:
        value = str(getattr(self.profile(purpose), "reasoning_effort", None) or "").strip().lower()
        if not value:
            return DEFAULT_REASONING_EFFORT
        return value if value in REASONING_EFFORTS else DEFAULT_REASONING_EFFORT

    def ollama_think_value(self, purpose: str = "main") -> Any:
        effort = self.reasoning_effort(purpose)
        if self.model_family(purpose) == "gpt_oss":
            if effort in {"low", "medium", "high"}:
                return effort
            return "low"
        if effort == "none":
            return False
        return True

    def openai_extra_body(self, purpose: str = "main") -> Dict[str, Any]:
        effort = self.reasoning_effort(purpose)
        enable_thinking = effort != "none"
        if self.profile(purpose).api_provider == "ollama" or self.base_url_looks_like_ollama(purpose):
            return {"reasoning_effort": effort, "reasoning": {"effort": effort}}
        return {
            "reasoning_effort": effort,
            "think": enable_thinking,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }

    def routing_status(self, purpose: str = "main") -> Dict[str, Any]:
        return {
            "provider": self.profile(purpose).api_provider,
            "model": self.model_name(purpose),
            "model_family": self.model_family(purpose),
            "base_url": self.profile(purpose).base_url,
            "reasoning_effort": self.reasoning_effort(purpose),
            "ollama_think": self.ollama_think_value(purpose) if self.profile(purpose).api_provider == "ollama" else None,
            "base_url_looks_like_ollama": self.base_url_looks_like_ollama(purpose),
            "ollama_openai_compat": self.ollama_base_url_is_openai_compat(purpose) if self.profile(purpose).api_provider == "ollama" else False,
        }

    @staticmethod
    def chat_completion_content(response: Any) -> str:
        try:
            choices = getattr(response, "choices", None) or []
            if choices:
                message = getattr(choices[0], "message", None)
                content = getattr(message, "content", None) if message is not None else None
                if content:
                    return str(content)
        except Exception:
            pass
        if isinstance(response, dict):
            try:
                return str(response["choices"][0]["message"]["content"])
            except Exception:
                return ""
        return ""

    @staticmethod
    def delta_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False)

    @classmethod
    def extract_thinking_delta(cls, delta: Dict[str, Any]) -> str:
        for key in ("reasoning_content", "reasoning", "thinking", "thought", "analysis"):
            if key in delta and delta[key] is not None:
                return cls.delta_text(delta[key])
        for key in ("reasoning_details", "thinking_details"):
            if key in delta and delta[key]:
                return cls.delta_text(delta[key])
        return ""

    @staticmethod
    def content_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        return json.dumps(to_jsonable(value), ensure_ascii=False, default=str)

    @classmethod
    def _sanitize_openai_tool_calls_for_request(cls, tool_calls: Any) -> List[Dict[str, Any]]:
        """Ensure assistant tool_calls in history have valid JSON arguments.

        Some OpenAI-compatible backends validate historical assistant tool_calls
        before starting a new stream. A single malformed argument string from a
        recovered/partial tool call should not break the whole agent run.
        """
        if not isinstance(tool_calls, list):
            return []
        out: List[Dict[str, Any]] = []
        for idx, raw_call in enumerate(tool_calls):
            if not isinstance(raw_call, dict):
                continue
            item = to_jsonable(raw_call)
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else {}
            name = str(fn.get("name") or item.get("name") or item.get("tool") or item.get("tool_name") or "").strip()
            if not name:
                continue
            raw_args = fn.get("arguments", item.get("arguments", item.get("args", item.get("parameters", {}))))
            parse_meta: Dict[str, Any] = {"parse_notes": [], "ignored_args": {}}
            if name in TOOL_ALLOWED_ARGS:
                normalized_args, _normalize_meta = ToolArgParser.parse_and_normalize(name, raw_args)
            else:
                parsed_args = ToolArgParser._parse_any(raw_args, parse_meta)
                normalized_args = parsed_args if isinstance(parsed_args, dict) else {}
            clean_call = dict(item)
            clean_call["id"] = str(clean_call.get("id") or f"call_sanitized_{int(time.time() * 1000)}_{idx}")
            clean_call["type"] = str(clean_call.get("type") or "function")
            clean_call["function"] = {
                "name": name,
                "arguments": json.dumps(normalized_args, ensure_ascii=False, default=str),
            }
            out.append(clean_call)
        return out

    @classmethod
    def openai_compatible_request_messages(cls, request_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for msg in request_messages:
            if not isinstance(msg, dict):
                continue
            item: Dict[str, Any] = {
                "role": str(msg.get("role") or "user"),
                "content": msg.get("content"),
            }
            if item["content"] is None and item["role"] != "assistant":
                item["content"] = ""
            if msg.get("tool_call_id"):
                item["tool_call_id"] = str(msg.get("tool_call_id"))
            if msg.get("name"):
                item["name"] = str(msg.get("name"))
            if msg.get("tool_calls"):
                sanitized_tool_calls = cls._sanitize_openai_tool_calls_for_request(msg.get("tool_calls"))
                if sanitized_tool_calls:
                    item["tool_calls"] = sanitized_tool_calls
            out.append(item)
        return out

    def openai_compatible_inline_tool_messages(self, request_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        has_inline_prompt = False
        for msg in self.openai_compatible_request_messages(request_messages):
            role = str(msg.get("role") or "user")
            content = self.content_text(msg.get("content"))
            if "[FLM INLINE TOOL MODE]" in content:
                has_inline_prompt = True
            if role == "tool":
                tool_call_id = str(msg.get("tool_call_id") or "")
                tool_name = str(msg.get("name") or self.agent.tool_call_names.get(tool_call_id) or "tool")
                out.append({
                    "role": "user",
                    "content": f"[tool_result name={tool_name}]\n{content}\n[/tool_result]",
                })
                continue
            if role not in {"system", "user", "assistant"}:
                role = "user"
            item: Dict[str, Any] = {"role": role, "content": content}
            if msg.get("tool_calls"):
                calls_json = json.dumps(to_jsonable(msg.get("tool_calls")), ensure_ascii=False, default=str)
                prefix = (content + "\n") if content else ""
                item["content"] = f"{prefix}[assistant_tool_call]\n{calls_json}\n[/assistant_tool_call]"
            out.append(item)
        if not has_inline_prompt:
            insert_at = 1 if out and out[0].get("role") == "system" else 0
            out.insert(insert_at, {"role": "system", "content": PromptRegistry.flm_inline_tool_prompt()})
        return out

    @staticmethod
    def ollama_tool_calls_from_openai(tool_calls: Any) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not isinstance(tool_calls, list):
            return out
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args_obj = json.loads(raw_args) if raw_args.strip() else {}
                except Exception:
                    args_obj = {}
            elif isinstance(raw_args, dict):
                args_obj = raw_args
            else:
                args_obj = to_jsonable(raw_args)
            out.append({
                "type": "function",
                "function": {
                    "index": idx,
                    "name": str(name),
                    "arguments": args_obj,
                },
            })
        return out

    @staticmethod
    def openai_tool_calls_from_ollama(tool_calls: Any) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not isinstance(tool_calls, list):
            return out
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = fn.get("name") or tc.get("name")
            if not name:
                continue
            args = fn.get("arguments", tc.get("arguments", {}))
            arg_text = args if isinstance(args, str) else json.dumps(to_jsonable(args or {}), ensure_ascii=False, default=str)
            function_delta = {"name": str(name), "arguments": arg_text}
            out.append({
                "index": int(fn.get("index", tc.get("index", idx)) or idx),
                "id": str(tc.get("id") or f"call_ollama_{int(time.time() * 1000)}_{idx}"),
                "type": "function",
                "function": function_delta,
            })
        return out

    def ollama_request_messages(self, request_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for msg in request_messages:
            role = str(msg.get("role") or "")
            if role == "tool":
                tool_call_id = str(msg.get("tool_call_id") or "")
                tool_name = str(msg.get("tool_name") or msg.get("name") or self.agent.tool_call_names.get(tool_call_id) or "tool")
                out.append({
                    "role": "tool",
                    "tool_name": tool_name,
                    "content": self.content_text(msg.get("content")),
                })
                continue
            item: Dict[str, Any] = {"role": role or "user", "content": self.content_text(msg.get("content"))}
            if role == "assistant":
                thinking = msg.get("thinking")
                if thinking:
                    item["thinking"] = self.content_text(thinking)
                tool_calls = self.ollama_tool_calls_from_openai(msg.get("tool_calls") or [])
                if tool_calls:
                    item["tool_calls"] = tool_calls
            out.append(item)
        return out

    @classmethod
    def looks_like_extra_body_rejection(cls, exc: BaseException) -> bool:
        text = repr(exc).lower()
        return any(marker in text for marker in cls.EXTRA_BODY_REJECTION_MARKERS)

    @staticmethod
    def llm_error_status_code(exc: Exception) -> Optional[int]:
        status = getattr(exc, "status_code", None)
        if status is not None:
            try:
                return int(status)
            except Exception:
                pass
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        if status is not None:
            try:
                return int(status)
            except Exception:
                pass
        return None

    @staticmethod
    def llm_error_text(exc: Exception) -> str:
        parts = [repr(exc)]
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                parts.append(str(response.text))
            except Exception:
                pass
        return "\n".join(part for part in parts if part)

    def should_retry_without_native_tools(self, exc: Exception, provider_label: str, include_tools: bool) -> bool:
        if not include_tools or self.agent._is_context_length_error(exc):
            return False
        label = str(provider_label or "").lower()
        if self.api_provider != "ollama" or "native" not in label:
            return False
        status = self.llm_error_status_code(exc)
        error_text = self.llm_error_text(exc).lower()
        if status in {400, 422}:
            return True
        return any(token in error_text for token in ("tool", "function", "template", "tool_choice"))

    async def disable_native_tooling_for_backend(self, provider_label: str, exc: Exception, attempted_tool_choice: Any = None) -> None:
        if not self.agent.native_tooling_disabled:
            self.agent.native_tooling_disabled = True
            self.agent.native_tooling_disabled_reason = self.llm_error_text(exc)[:1200]
        await self.agent.emit_llm("native_tooling_disabled", {
            "provider": provider_label,
            "model": self.profile("main").model,
            "status_code": self.llm_error_status_code(exc),
            "attempted_tool_choice": attempted_tool_choice,
            "error": self.llm_error_text(exc)[:2000],
            "action": "Retrying without backend-native tools. TALK will ask the model to emit inline <|tool_call> blocks and recover them from streamed text.",
        })

    async def _reenable_native_tooling_if_fallback_disallowed(self, provider_label: str) -> None:
        if not self.agent.native_tooling_disabled:
            return
        label = str(provider_label or "").lower()
        if self.api_provider == "ollama" and "native" in label:
            return
        old_reason = self.agent.native_tooling_disabled_reason
        self.agent.native_tooling_disabled = False
        self.agent.native_tooling_disabled_reason = ""
        await self.agent.emit_llm("native_tooling_reenabled", {
            "provider": provider_label,
            "model": self.profile("main").model,
            "reason": "text_tool_fallback_is_not_allowed_for_openai_compatible_provider",
            "previous_disabled_reason": old_reason[:1200],
        })

    async def open_stream(self, request_messages: List[Dict[str, Any]]) -> Any:
        profile = self.profile("main")
        if profile.api_provider == "ollama":
            if self.ollama_base_url_is_openai_compat("main"):
                await self.agent.emit_llm("ollama_openai_compat_mode", {
                    "base_url": profile.base_url,
                    "openai_base_url": self.ollama_openai_base_url("main"),
                    "reason": "Configured Ollama base_url already points at /v1, so TALK is using Ollama's OpenAI-compatible endpoint instead of native /api/chat.",
                })
                return await self.open_ollama_openai_compat_stream(request_messages, reason="base_url_points_to_v1")
            return self.open_ollama_stream(request_messages)
        return await self.open_openai_stream(request_messages)

    async def open_openai_stream(self, request_messages: List[Dict[str, Any]]) -> Any:
        profile = self.profile("main")
        return await self.open_openai_compatible_stream(
            request_messages,
            base_url=profile.base_url,
            api_key=profile.api_key or "EMPTY",
            extra_body=self.openai_extra_body("main"),
            include_tools=not self.agent._use_flm_inline_tools(),
            tool_choice=self.cfg.tool_choice,
            provider_label="openai",
        )

    async def open_openai_compatible_stream(
        self,
        request_messages: List[Dict[str, Any]],
        *,
        client: Optional[AsyncOpenAI] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        include_tools: bool = True,
        tool_choice: Optional[str] = None,
        provider_label: str = "openai",
        inline_tool_prompt: bool = False,
    ) -> Any:
        profile = self.profile("main")
        chat_client = client or AsyncOpenAI(base_url=base_url, api_key=api_key or "EMPTY")
        await self._reenable_native_tooling_if_fallback_disallowed(provider_label)
        effective_include_tools = bool(include_tools and not self.agent.native_tooling_disabled)
        if self.agent.native_tooling_disabled:
            inline_tool_prompt = True
        kwargs: Dict[str, Any] = {
            "model": profile.model,
            "messages": self.openai_compatible_inline_tool_messages(request_messages) if inline_tool_prompt and not effective_include_tools else self.openai_compatible_request_messages(request_messages),
            "temperature": self.cfg.temperature,
            "stream": True,
        }
        if effective_include_tools:
            kwargs["tools"] = TOOLS
        if extra_body:
            kwargs["extra_body"] = extra_body
        if effective_include_tools and (tool_choice or "auto") != "omit":
            kwargs["tool_choice"] = tool_choice or "auto"
        try:
            return await chat_client.chat.completions.create(**kwargs)
        except Exception as exc:
            if self.agent._is_context_length_error(exc):
                raise
            if kwargs.get("tool_choice") == "required":
                await self.agent.emit_llm("tool_choice_retry", {
                    "provider": provider_label,
                    "reason": "backend rejected tool_choice=required",
                    "error": repr(exc),
                })
                kwargs["tool_choice"] = "auto"
                try:
                    return await chat_client.chat.completions.create(**kwargs)
                except Exception as retry_exc:
                    if self.should_retry_without_native_tools(retry_exc, provider_label, effective_include_tools):
                        await self.disable_native_tooling_for_backend(provider_label, retry_exc, attempted_tool_choice="auto")
                        fallback_kwargs = {
                            "model": profile.model,
                            "messages": self.openai_compatible_inline_tool_messages(request_messages),
                            "temperature": self.cfg.temperature,
                            "stream": True,
                        }
                        return await chat_client.chat.completions.create(**fallback_kwargs)
                    raise
            if self.should_retry_without_native_tools(exc, provider_label, effective_include_tools):
                await self.disable_native_tooling_for_backend(provider_label, exc, attempted_tool_choice=kwargs.get("tool_choice"))
                fallback_kwargs = {
                    "model": profile.model,
                    "messages": self.openai_compatible_inline_tool_messages(request_messages),
                    "temperature": self.cfg.temperature,
                    "stream": True,
                }
                return await chat_client.chat.completions.create(**fallback_kwargs)
            raise

    async def open_ollama_openai_compat_stream(self, request_messages: List[Dict[str, Any]], reason: str) -> Any:
        profile = self.profile("main")
        base_url = self.ollama_openai_base_url("main")
        await self.agent.emit_llm("ollama_openai_compat_fallback", {
            "reason": reason,
            "native_url": self.ollama_chat_url("main"),
            "openai_base_url": base_url,
            "hint": "If this also fails with 404, the service at base_url is probably not Ollama or does not expose Ollama's OpenAI-compatible /v1 API.",
        })
        return await self.open_openai_compatible_stream(
            request_messages,
            base_url=base_url,
            api_key=profile.api_key or "ollama",
            extra_body={},
            include_tools=True,
            tool_choice=self.cfg.tool_choice,
            provider_label="ollama-openai-compat",
        )

    def open_ollama_stream(self, request_messages: List[Dict[str, Any]]) -> Any:
        profile = self.profile("main")
        url = self.ollama_chat_url("main")
        use_native_tools = not self.agent.native_tooling_disabled
        payload_messages = request_messages if use_native_tools else self.openai_compatible_inline_tool_messages(request_messages)
        payload: Dict[str, Any] = {
            "model": profile.model,
            "messages": self.ollama_request_messages(payload_messages),
            "stream": True,
            "think": self.ollama_think_value("main"),
            "options": {"temperature": self.cfg.temperature},
        }
        if use_native_tools:
            payload["tools"] = TOOLS
        headers = {"Content-Type": "application/json"}
        if profile.api_key:
            headers["Authorization"] = f"Bearer {profile.api_key}"

        async def generator():
            final_usage: Dict[str, Any] = {}
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", url, headers=headers, json=payload) as response:
                    try:
                        response.raise_for_status()
                    except httpx.HTTPStatusError as exc:
                        if exc.response is not None and exc.response.status_code == 404:
                            await self.agent.emit_llm("ollama_native_api_not_found", {
                                "native_url": url,
                                "status_code": 404,
                                "error": repr(exc),
                                "action": "Retrying through Ollama/OpenAI-compatible /v1/chat/completions.",
                                "likely_causes": [
                                    "base_url points to an OpenAI-compatible server, not native Ollama",
                                    "Ollama is behind a proxy that exposes /v1 but not /api/chat",
                                    "the host/port is not the Ollama service",
                                ],
                            })
                            fallback_stream = await self.open_ollama_openai_compat_stream(request_messages, reason="native_api_chat_404")
                            async for fallback_chunk in fallback_stream:
                                yield fallback_chunk
                            return
                        if self.should_retry_without_native_tools(exc, "ollama-native", use_native_tools):
                            await self.disable_native_tooling_for_backend("ollama-native", exc, attempted_tool_choice="native-tools")
                            fallback_stream = self.open_ollama_stream(request_messages)
                            async for fallback_chunk in fallback_stream:
                                yield fallback_chunk
                            return
                        raise
                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        data = json.loads(line)
                        message = data.get("message") or {}
                        delta: Dict[str, Any] = {}
                        if message.get("content"):
                            delta["content"] = message.get("content")
                        if message.get("thinking"):
                            delta["thinking"] = message.get("thinking")
                        tool_deltas = self.openai_tool_calls_from_ollama(message.get("tool_calls") or [])
                        if tool_deltas:
                            delta["tool_calls"] = tool_deltas
                        usage_keys = (
                            "total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
                            "eval_count", "eval_duration", "done_reason",
                        )
                        for key in usage_keys:
                            if key in data:
                                final_usage[key] = data.get(key)
                        finish_reason = data.get("done_reason") if data.get("done") else None
                        if data.get("done") and not finish_reason:
                            finish_reason = "stop"
                        yield {
                            "id": f"ollama-{data.get('created_at', '')}",
                            "object": "chat.completion.chunk",
                            "created": int(time.time()),
                            "model": data.get("model") or profile.model,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                            "usage": final_usage if data.get("done") and final_usage else None,
                        }
        return generator()

    def normalize_stream_chunk(self, chunk: Any) -> LLMStreamChunk:
        raw = to_jsonable(chunk)
        content_parts: List[str] = []
        thinking_parts: List[str] = []
        tool_call_deltas: List[Dict[str, Any]] = []
        finish_reason: Optional[str] = None
        usage = raw.get("usage") if isinstance(raw, dict) else None
        for choice in raw.get("choices", []) or []:
            if choice.get("finish_reason"):
                finish_reason = choice.get("finish_reason")
            delta = choice.get("delta") or {}
            content_delta = self.delta_text(delta.get("content"))
            thinking_delta = self.extract_thinking_delta(delta)
            if content_delta:
                content_parts.append(content_delta)
            if thinking_delta:
                thinking_parts.append(thinking_delta)
            for tcd in delta.get("tool_calls") or []:
                if isinstance(tcd, dict):
                    tool_call_deltas.append(tcd)
        return LLMStreamChunk(
            raw=raw,
            content_delta="".join(content_parts),
            thinking_delta="".join(thinking_parts),
            tool_call_deltas=tool_call_deltas,
            finish_reason=finish_reason,
            usage=usage,
        )

    async def _check_repetition_detector(
        self,
        detector: LLMRepetitionDetector,
        options: LLMRequestOptions,
        *,
        chunks_seen: int,
        stream_started_at: float,
        tool_delta_count: int = 0,
    ) -> None:
        info = detector.check(
            elapsed_s=time.time() - stream_started_at,
            chunks_seen=chunks_seen,
            tool_delta_count=tool_delta_count,
        )
        if not info:
            return
        profile = self.profile(options.purpose)
        payload = {
            "purpose": options.purpose,
            "stream_id": options.stream_id,
            "model": profile.model,
            "reasoning_effort": profile.reasoning_effort,
            "chunks_seen": chunks_seen,
            **info,
        }
        await self.agent.emit_llm("llm_stream_repetition_detected", payload)
        if not info.get("abort"):
            return
        await self.agent.emit_llm("llm_stream_repetition_aborted", payload)
        if options.stream_id:
            await self.agent._emit_stream_delta(
                options.stream_id,
                "status",
                f"Runtime stopped this LLM stream because generated text repeated the same suffix/pattern ({info.get('source_channel')}).\n",
            )
        raise LLMRepetitiveGenerationError(payload)

    async def complete(self, messages: List[Dict[str, Any]], options: Optional[LLMRequestOptions] = None) -> str:
        opts = options or LLMRequestOptions()
        profile = self.profile(opts.purpose)
        if profile.api_provider == "ollama" and not self.ollama_base_url_is_openai_compat(opts.purpose):
            return await self._complete_ollama_native(messages, opts)
        base_url = self.ollama_openai_base_url(opts.purpose) if profile.api_provider == "ollama" else profile.base_url
        api_key = (profile.api_key or "ollama") if profile.api_provider == "ollama" else (profile.api_key or "EMPTY")
        return await self._complete_openai_compatible(messages, opts, base_url=base_url, api_key=api_key)

    async def _complete_ollama_native(self, messages: List[Dict[str, Any]], options: LLMRequestOptions) -> str:
        profile = self.profile(options.purpose)
        payload = {
            "model": profile.model,
            "messages": self.ollama_request_messages(messages),
            "stream": bool(options.stream or options.stream_id),
            "think": self.ollama_think_value(options.purpose),
            "options": {"temperature": 0 if options.temperature is None else options.temperature},
        }
        headers = {"Content-Type": "application/json"}
        if profile.api_key:
            headers["Authorization"] = f"Bearer {profile.api_key}"
        async with httpx.AsyncClient(timeout=options.timeout) as client:
            if options.stream or options.stream_id:
                parts: List[str] = []
                detector = LLMRepetitionDetector()
                chunks_seen = 0
                stream_started_at = time.time()
                async with client.stream("POST", self.ollama_chat_url(options.purpose), headers=headers, json=payload) as response:
                    if response.status_code == 404:
                        return await self._complete_openai_compatible(messages, options, base_url=self.ollama_openai_base_url(options.purpose), api_key=profile.api_key or "ollama")
                    response.raise_for_status()
                    if options.stream_id and options.stream_status:
                        await self.agent._emit_stream_delta(options.stream_id, "status", options.stream_status)
                    async for line in response.aiter_lines():
                        if options.stream_id and self.agent._skip_requested_for_stream(options.stream_id):
                            raise asyncio.CancelledError()
                        value = str(line or "").strip()
                        if not value:
                            continue
                        try:
                            data = json.loads(value)
                        except Exception:
                            continue
                        message = data.get("message") or {}
                        thinking_delta = str(message.get("thinking") or data.get("thinking") or "")
                        content_delta = str(message.get("content") or data.get("response") or "")
                        if thinking_delta or content_delta:
                            chunks_seen += 1
                        if options.stream_id and thinking_delta:
                            await self.agent._emit_stream_delta(options.stream_id, "thinking", thinking_delta)
                        if thinking_delta:
                            detector.add("thinking", thinking_delta)
                        if content_delta:
                            parts.append(content_delta)
                            detector.add("content", content_delta)
                            if options.stream_id:
                                await self.agent._emit_stream_delta(options.stream_id, "content", content_delta)
                        if thinking_delta or content_delta:
                            await self._check_repetition_detector(detector, options, chunks_seen=chunks_seen, stream_started_at=stream_started_at)
                        if data.get("done"):
                            break
                return "".join(parts)
            response = await client.post(self.ollama_chat_url(options.purpose), headers=headers, json=payload)
            if response.status_code == 404:
                return await self._complete_openai_compatible(messages, options, base_url=self.ollama_openai_base_url(options.purpose), api_key=profile.api_key or "ollama")
            response.raise_for_status()
            data = response.json()
            message = data.get("message") or {}
            return str(message.get("content") or data.get("response") or "")

    async def _complete_openai_compatible(self, messages: List[Dict[str, Any]], options: LLMRequestOptions, *, base_url: str, api_key: str) -> str:
        profile = self.profile(options.purpose)
        client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=options.timeout)
        kwargs: Dict[str, Any] = {
            "model": profile.model,
            "messages": self.openai_compatible_request_messages(messages),
            "temperature": 0 if options.temperature is None else options.temperature,
            "stream": bool(options.stream or options.stream_id),
        }
        extra_body = self.openai_extra_body(options.purpose)
        if extra_body:
            kwargs["extra_body"] = extra_body
        if options.stream or options.stream_id:
            parts: List[str] = []
            detector = LLMRepetitionDetector()
            chunks_seen = 0
            stream_started_at = time.time()
            try:
                stream = await client.chat.completions.create(**kwargs)
            except Exception as exc:
                if not self.looks_like_extra_body_rejection(exc):
                    raise
                await self.agent.emit_llm("llm_reasoning_control_fallback", {
                    "purpose": options.purpose,
                    "error": repr(exc),
                    "action": "Retrying request without extra reasoning-control fields.",
                })
                kwargs.pop("extra_body", None)
                stream = await client.chat.completions.create(**kwargs)
            if options.stream_id and options.stream_status:
                await self.agent._emit_stream_delta(options.stream_id, "status", options.stream_status)
            async for chunk in stream:
                if options.stream_id and self.agent._skip_requested_for_stream(options.stream_id):
                    await self.agent._close_stream_quietly(stream)
                    raise asyncio.CancelledError()
                chunk_json = to_jsonable(chunk)
                for choice in chunk_json.get("choices", []) or []:
                    delta = choice.get("delta") or {}
                    thinking_delta = self.agent._extract_thinking_delta(delta)
                    content_delta = self.agent._delta_text(delta.get("content"))
                    if thinking_delta or content_delta:
                        chunks_seen += 1
                    if options.stream_id and thinking_delta:
                        await self.agent._emit_stream_delta(options.stream_id, "thinking", thinking_delta)
                    if thinking_delta:
                        detector.add("thinking", thinking_delta)
                    if content_delta:
                        parts.append(content_delta)
                        detector.add("content", content_delta)
                        if options.stream_id:
                            await self.agent._emit_stream_delta(options.stream_id, "content", content_delta)
                    if thinking_delta or content_delta:
                        await self._check_repetition_detector(detector, options, chunks_seen=chunks_seen, stream_started_at=stream_started_at)
            return "".join(parts)
        try:
            response = await client.chat.completions.create(**kwargs)
        except Exception as exc:
            if not self.looks_like_extra_body_rejection(exc):
                raise
            await self.agent.emit_llm("llm_reasoning_control_fallback", {
                "purpose": options.purpose,
                "error": repr(exc),
                "action": "Retrying request without extra reasoning-control fields.",
            })
            kwargs.pop("extra_body", None)
            response = await client.chat.completions.create(**kwargs)
        return self.agent._chat_completion_content(response)


class SupervisorManager:
    """Passive LLM reviewer that emits short control directives, never tools."""

    VALID_DECISIONS = {"no_action", "add_directive", "replace_directive", "mark_consumed", "keep_directive"}

    def __init__(self, enabled: bool = True, interval_steps: int = 5, timeout_seconds: float = 0.0, timeout_cooldown_steps: int = 10) -> None:
        self.enabled = bool(enabled)
        self.interval_steps = max(1, int(interval_steps or 5))
        self.timeout_seconds = max(0.0, float(timeout_seconds or 0.0))
        self.timeout_cooldown_steps = max(0, int(timeout_cooldown_steps or 0))
        self.last_review_step = 0
        self.last_decision: Dict[str, Any] = {}
        self.last_failure_at: Optional[float] = None
        self.last_timeout_step = 0
        self.timeout_count = 0

    def has_timeout(self) -> bool:
        return self.timeout_seconds > 0

    def should_review_periodic(self, step: int, interval_steps: Optional[int] = None) -> bool:
        if not self.enabled or step <= 1:
            return False
        interval = max(1, int(interval_steps or self.interval_steps or 1))
        completed_steps = int(step) - 1
        return completed_steps > 0 and completed_steps % interval == 0 and self.last_review_step < completed_steps

    def timeout_cooldown_remaining(self, step: int) -> int:
        if not self.last_timeout_step or self.timeout_cooldown_steps <= 0:
            return 0
        elapsed = max(0, int(step or 0) - int(self.last_timeout_step))
        return max(0, int(self.timeout_cooldown_steps) - elapsed)

    def record_timeout(self, step: int) -> None:
        self.last_failure_at = time.time()
        self.last_timeout_step = int(step or 0)
        self.timeout_count += 1

    @staticmethod
    def _extract_json_object(text: str) -> Dict[str, Any]:
        value = str(text or "").strip()
        value = re.sub(r"(?is)<think>.*?</think>", "", value).strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", value, flags=re.DOTALL | re.IGNORECASE)
        if fence:
            value = fence.group(1).strip()
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            pass
        obj = ToolArgParser._extract_first_object(value)
        if obj:
            parsed = json.loads(obj)
            return parsed if isinstance(parsed, dict) else {}
        return {}

    def _normalize_decision(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        decision = str(raw.get("decision") or "no_action").strip().lower()
        if decision not in self.VALID_DECISIONS:
            decision = "no_action"
        directive = ControlDirectiveManager._clean_text(str(raw.get("directive") or ""), limit=700)
        reason = ControlDirectiveManager._clean_text(str(raw.get("reason") or ""), limit=500)
        candidates: List[Dict[str, Any]] = []
        raw_candidates = raw.get("memory_candidates") or []
        if isinstance(raw_candidates, dict):
            raw_candidates = [raw_candidates]
        if isinstance(raw_candidates, list):
            for candidate in raw_candidates[:8]:
                if isinstance(candidate, dict):
                    candidates.append({
                        "key": str(candidate.get("key") or "").strip(),
                        "value": str(candidate.get("value") or "").strip(),
                        "kind": str(candidate.get("kind") or "fact").strip(),
                        "importance": candidate.get("importance", 3),
                        "confidence": candidate.get("confidence", 0.0),
                        "tags": candidate.get("tags", []),
                        "reason": str(candidate.get("reason") or "").strip(),
                    })
        return {
            "decision": decision,
            "source_directive_id": str(raw.get("source_directive_id") or "").strip(),
            "directive": directive,
            "reason": reason,
            "memory_candidates": candidates,
        }

    def _review_messages(self, agent: Any, step: int, trigger: str) -> List[Dict[str, Any]]:
        control_mode = str(getattr(agent, "control_mode", "balanced") or "balanced").lower()
        if control_mode == "strict":
            history_limit = 24
            action_limit = 30
            event_chars = 1400
        elif control_mode == "fast":
            history_limit = 8
            action_limit = 10
            event_chars = 800
        else:
            history_limit = 14
            action_limit = 18
            event_chars = 1000
        history: List[Any] = []
        for item in list(agent.hub.llm_history)[-history_limit:]:
            trimmed, _ = agent._trim_large_strings(to_jsonable(item), event_chars)
            history.append(trimmed)
        recent_actions = list(agent.recent_action_signatures)[-action_limit:]
        action_counts: Dict[str, Dict[str, Any]] = {}
        for action in recent_actions:
            signature = str(action.get("signature") or "")
            if not signature:
                continue
            summary = action_counts.setdefault(signature, {
                "signature": signature[:900],
                "tool_name": action.get("tool_name"),
                "count": 0,
                "steps": [],
                "semantic_signature": action.get("semantic_signature"),
            })
            summary["count"] = int(summary.get("count") or 0) + 1
            summary.setdefault("steps", []).append(action.get("step"))
        repeated_actions = [
            value for value in sorted(action_counts.values(), key=lambda item: int(item.get("count") or 0), reverse=True)
            if int(value.get("count") or 0) >= 2
        ][:8]
        sessions: List[Any] = []
        for sid, session in agent.sessions.items():
            info = agent._session_info_with_work(session, current=(sid == agent.current_session_id))
            trimmed, _ = agent._trim_large_strings(to_jsonable(info), 1000)
            sessions.append(trimmed)
        failures = [
            {"signature": key[:700], "count": value}
            for key, value in sorted(agent.tool_failure_counts.items(), key=lambda kv: int(kv[1]), reverse=True)[:10]
        ]
        session_memory_context = ""
        memory_variable_count = 0
        if getattr(agent, "memory", None):
            try:
                variable_limit, variable_kinds, strict_memory = agent._memory_variable_context_settings()
                memory_variable_count = int(agent.memory.variable_count())
                session_memory_context = agent.memory.unified_context_block(
                    agent._memory_query_text(),
                    max_items=max(4, int(getattr(agent.cfg, "memory_context_items", 5) or 5)),
                    variable_max_items=min(20, max(8, variable_limit)),
                    variable_kinds=variable_kinds,
                    strict=strict_memory,
                )
            except Exception:
                session_memory_context = ""
        state = {
            "step": step,
            "trigger": trigger,
            "stop_review": {
                "enabled": "agent_stop_without_tools" in str(trigger or ""),
                "instruction": (
                    "The main agent produced finish=stop with no executable tool_calls. "
                    "Check the root goal and latest assistant event. Return no_action only if the whole root goal is truly complete. "
                    "If this was only a phase/stage or the assistant described a next action without executing it, return add_directive or replace_directive with a concrete continuation instruction."
                ),
            },
            "root_goal": agent.root_goal.payload(include_summary=True),
            "task_strategy": agent.task_strategy.payload(include_summary=True),
            "control_mode": agent.control_mode,
            "active_control_directives": agent.control_directives.active_directives(current_step=step),
            "recent_events": history,
            "recent_action_signatures": recent_actions,
            "repeated_action_summary": repeated_actions,
            "terminal_sessions": sessions,
            "parallel_work_state": to_jsonable(agent.terminal_work.active_items()),
            "tool_failures": failures,
            "session_memory": session_memory_context,
            "memory_variable_count": memory_variable_count,
            "pending_terminal_verifications": to_jsonable(agent.pending_terminal_verifications),
            "tool_runtime": {
                "flm_tools_mode": getattr(agent.cfg, "flm_tools_mode", "auto"),
                "flm_inline_tools_active": bool(agent._use_flm_inline_tools()),
                "native_tooling_disabled": bool(agent.native_tooling_disabled),
                "effective_inline_tool_prompt_active": bool(agent._use_flm_inline_tools() or agent.native_tooling_disabled),
            },
        }
        return [
            {
                "role": "system",
                "content": PromptRegistry.supervisor_system_prompt(),
            },
            {
                "role": "user",
                "content": "[supervisor_state]\n" + json.dumps(state, ensure_ascii=False, default=str) + "\n[/supervisor_state]",
            },
        ]

    async def _call_model(self, agent: Any, messages: List[Dict[str, Any]], stream_id: str = "") -> str:
        return await agent.llm.complete(messages, LLMRequestOptions(
            purpose="supervisor",
            stream=bool(stream_id),
            temperature=0,
            timeout=self.timeout_seconds if self.has_timeout() else None,
            stream_id=stream_id,
            stream_status="Supervisor model stream opened; waiting for review tokens...\n",
        ))

    @staticmethod
    def _supervisor_extra_body() -> Dict[str, Any]:
        return {}

    @staticmethod
    def _looks_like_extra_body_rejection(exc: BaseException) -> bool:
        return LLMRuntime.looks_like_extra_body_rejection(exc)

    async def _call_openai_compatible_model(self, agent: Any, messages: List[Dict[str, Any]], stream_id: str = "", base_url: str = "", api_key: str = "") -> str:
        return await agent.llm.complete(messages, LLMRequestOptions(
            purpose="supervisor",
            stream=bool(stream_id),
            temperature=0,
            timeout=self.timeout_seconds if self.has_timeout() else None,
            stream_id=stream_id,
            stream_status="Supervisor model stream opened; waiting for review tokens...\n",
        ))

    async def review(self, agent: Any, step: int, trigger: str) -> Dict[str, Any]:
        if not self.enabled:
            return {"decision": "no_action", "reason": "supervisor_disabled"}
        self.last_review_step = max(self.last_review_step, int(step or 0))
        messages = self._review_messages(agent, step, trigger)
        stream_id = await agent._start_supervisor_review_stream(step, trigger, messages)
        await agent.emit_llm("supervisor_review_started", {"step": step, "trigger": trigger, "stream_id": stream_id})
        try:
            raw_text = await self._call_model(agent, messages, stream_id=stream_id)
            raw_json = self._extract_json_object(raw_text)
            decision = self._normalize_decision(raw_json)
            decision["step"] = step
            decision["trigger"] = trigger
            decision["raw_response_preview"] = raw_text[:1000]
            self.last_decision = dict(decision)
            await agent.emit_llm("supervisor_review_done", decision)
            await agent._finish_supervisor_review_stream(stream_id, step, trigger, decision, ok=True)
            return decision
        except LLMRepetitiveGenerationError as exc:
            decision = {
                "decision": "no_action",
                "reason": "supervisor_repetitive_generation_aborted",
                "step": step,
                "trigger": trigger,
                "repetition": to_jsonable(exc.info),
            }
            self.last_decision = dict(decision)
            await agent.emit_llm("supervisor_review_done", decision)
            await agent._finish_supervisor_review_stream(stream_id, step, trigger, decision, ok=False, finish_reason="skipped")
            return decision
        except Exception as exc:
            await agent._finish_supervisor_review_stream(stream_id, step, trigger, {"error": repr(exc)}, ok=False)
            raise

    def to_snapshot(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "interval_steps": int(self.interval_steps),
            "timeout_seconds": float(self.timeout_seconds),
            "timeout_cooldown_steps": int(self.timeout_cooldown_steps),
            "last_review_step": int(self.last_review_step),
            "last_decision": to_jsonable(self.last_decision),
            "last_failure_at": self.last_failure_at,
            "last_timeout_step": int(self.last_timeout_step),
            "timeout_count": int(self.timeout_count),
        }

    def load_snapshot(self, data: Dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        self.last_review_step = int(data.get("last_review_step") or 0)
        self.last_decision = dict(data.get("last_decision") or {})
        self.last_failure_at = data.get("last_failure_at")
        self.last_timeout_step = int(data.get("last_timeout_step") or 0)
        self.timeout_count = int(data.get("timeout_count") or 0)


class PromptRegistry:
    """Single prompt/template registry for agent, supervisor, and helper calls."""

    @staticmethod
    def system_prompt() -> str:
        return SYSTEM_PROMPT

    @staticmethod
    def flm_inline_tool_prompt() -> str:
        return FLM_INLINE_TOOL_MODE_PROMPT

    @staticmethod
    def root_goal_summary_messages(text: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "system",
                "content": (
                    "You compress the user's initial task into a durable mission capsule for an autonomous terminal agent. "
                    "Do not add new requirements, tools, targets, permissions, or assumptions. Preserve explicit targets, constraints, deliverables, safety boundaries, and success criteria. "
                    "Write one concise paragraph or compact bullet sentence, 800-1200 characters maximum. Return only the summary text."
                ),
            },
            {"role": "user", "content": "[original_user_task]\n" + text.strip() + "\n[/original_user_task]"},
        ]

    @staticmethod
    def task_strategy_messages(text: str, root_summary: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "system",
                "content": (
                    "You create a neutral strategy sketch for an autonomous terminal agent from the user's root task. "
                    "Do not add requirements, tools, targets, permissions, or domain assumptions that are not present in the task. "
                    "Describe a general working approach: phases, evidence/progress signals, when to pivot, and how to avoid repeating actions that do not produce new value. "
                    "If the task itself names concrete methods or tools, you may preserve them. Return only the strategy sketch text, 800-1500 characters maximum."
                ),
            },
            {
                "role": "user",
                "content": (
                    "[root_goal_summary]\n"
                    f"{root_summary}\n"
                    "[/root_goal_summary]\n"
                    "[original_user_task]\n"
                    f"{text.strip()}\n"
                    "[/original_user_task]"
                ),
            },
        ]

    @staticmethod
    def supervisor_system_prompt() -> str:
        return (
            "You are a passive supervisor for an autonomous terminal agent. You cannot use tools, cannot run terminal commands, "
            "and must not invent facts. Decide whether the agent is progressing toward the root goal, whether a human directive "
            "has been satisfied, or whether a short pivot instruction is needed. Use control_mode as the strictness level: "
            "fast means intervene rarely, balanced means intervene on clear drift, strict means intervene sooner when actions repeat without new evidence. "
            "When trigger is agent_stop_without_tools, audit whether the whole root goal is complete. Return no_action only when the full root goal is verified complete; if the agent only ended a stage, wrote a next action without tool_calls, or still has unresolved task work, return add_directive or replace_directive with a concrete continuation instruction. "
            "If repeated_action_summary shows the same action class more than once, especially in strict mode, prefer a concise pivot directive unless the latest result clearly proves new progress. "
            "Keep all guidance task-neutral unless the root goal or strategy explicitly supplies domain details. "
            "The session_memory field is the same unified memory context injected into the main agent. "
            "The parallel_work_state field lists terminal work that is still running; if reads repeat with no new signal, prefer a task-neutral pivot toward independent work in idle/new sessions rather than more polling. "
            "You may also propose concise memory_candidates as state variables for that same memory store. "
            "Memory candidates must be atomic key/value facts, not paragraphs, must not duplicate existing memory, and must not contain raw secrets. "
            "Do not include chain-of-thought, prose, Markdown, or analysis outside JSON. Return ONLY one compact JSON object with keys: decision, source_directive_id, directive, reason, memory_candidates. "
            "Valid decision values: no_action, add_directive, replace_directive, mark_consumed, keep_directive. "
            "Keep reason under 220 characters and directive under 500 characters. memory_candidates item schema: key, value, kind, importance, confidence, tags, reason."
        )


class EventEmitter:
    """Single outbound event/log path for agent, LLM, and stream diagnostics."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    async def agent_event(self, level: str, data: str, payload: Optional[Any] = None) -> None:
        message: Dict[str, Any] = {"type": "agent", "level": level, "data": data}
        if payload is not None:
            message["payload"] = to_jsonable(payload)
        await self.agent.hub.broadcast(message)

    async def llm_event(self, event: str, data: Any) -> None:
        self.agent.convo_log.write(event, data)
        await self.agent.hub.emit_llm(event, data)


class AgentState:
    """Serializable agent state boundary used by snapshots and reset/load flows."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    def to_snapshot(self) -> Dict[str, Any]:
        agent = self.agent
        return {
            "messages": to_jsonable(agent.messages),
            "finished": bool(agent.finished),
            "paused": bool(agent.paused),
            "generation": int(agent.generation),
            "root_goal": agent.root_goal.to_snapshot(),
            "task_strategy": agent.task_strategy.to_snapshot(),
            "control_mode": agent.control_mode,
            "tasks": to_jsonable(agent.tasks),
            "active_task_id": agent.active_task_id,
            "pending_terminal_verifications": to_jsonable(agent.pending_terminal_verifications),
            "tool_call_names": to_jsonable(agent.tool_call_names),
            "tool_call_recovery_meta": to_jsonable(agent.tool_call_recovery_meta),
            "tool_failure_counts": to_jsonable(agent.tool_failure_counts),
            "recent_action_signatures": to_jsonable(list(agent.recent_action_signatures)),
            "terminal_work": agent.terminal_work.to_snapshot(),
            "native_tooling_disabled": bool(agent.native_tooling_disabled),
            "native_tooling_disabled_reason": agent.native_tooling_disabled_reason,
            "control_directives": agent.control_directives.to_snapshot(),
            "supervisor": agent.supervisor.to_snapshot(),
        }

    def load_snapshot(self, data: Dict[str, Any]) -> None:
        agent = self.agent
        agent.generation += 1
        agent.finished = bool(data.get("finished", False))
        agent.paused = bool(data.get("paused", True))
        agent.pause_requested = agent.paused
        agent.messages = [dict(msg) for msg in data.get("messages", []) if isinstance(msg, dict)] or [{"role": "system", "content": PromptRegistry.system_prompt()}]
        agent.tasks = dict(data.get("tasks") or {})
        agent.active_task_id = data.get("active_task_id")
        agent.pending_terminal_verifications = dict(data.get("pending_terminal_verifications") or {})
        agent.tool_call_names = dict(data.get("tool_call_names") or {})
        agent.tool_call_recovery_meta = dict(data.get("tool_call_recovery_meta") or {})
        agent.tool_failure_counts = dict(data.get("tool_failure_counts") or {})
        agent.recent_action_signatures.clear()
        for item in data.get("recent_action_signatures") or []:
            if isinstance(item, dict):
                agent.recent_action_signatures.append(to_jsonable(item))
        agent.terminal_work.load_snapshot(data.get("terminal_work") or {})
        agent.native_tooling_disabled = bool(data.get("native_tooling_disabled", False))
        agent.native_tooling_disabled_reason = str(data.get("native_tooling_disabled_reason") or "")
        agent.root_goal.load_snapshot(data.get("root_goal") or {})
        agent.task_strategy.load_snapshot(data.get("task_strategy") or {})
        agent.control_mode = agent._normalize_control_mode(data.get("control_mode") or agent.control_mode)
        agent.control_directives.load_snapshot(data.get("control_directives") or {})
        agent.supervisor.load_snapshot(data.get("supervisor") or {})
        agent.supervisor_pending_reasons = []
        agent.pending_supervisor_decisions.clear()

    def reset_conversation_state(self) -> None:
        agent = self.agent
        agent.generation += 1
        agent.finished = False
        agent.paused = False
        agent.pause_requested = False
        agent.pending_terminal_verifications.clear()
        agent.tool_call_recovery_meta.clear()
        agent.tool_call_names.clear()
        agent.tool_failure_counts.clear()
        agent.tasks.clear()
        agent.active_task_id = None
        agent.root_goal.reset()
        agent.task_strategy.reset()
        agent.control_directives.reset()
        agent.supervisor_pending_reasons.clear()
        agent.pending_supervisor_decisions.clear()
        agent.recent_action_signatures.clear()
        agent.terminal_work = TerminalWorkLedger()
        agent.messages = [{"role": "system", "content": PromptRegistry.system_prompt()}]


class TerminalSessionManager:
    """Internal terminal/session boundary; delegates legacy methods during v3 migration."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    def to_snapshot(self) -> Dict[str, Any]:
        agent = self.agent
        return {
            "current_session_id": agent.current_session_id,
            "next_session_index": agent.next_session_index,
            "sessions": [
                session.to_snapshot(current=(sid == agent.current_session_id))
                for sid, session in agent.sessions.items()
            ],
        }

    async def load_snapshot(self, terminals: Dict[str, Any], runtime: Dict[str, Any]) -> None:
        await self.agent._replace_terminal_sessions_from_snapshot(terminals, runtime)

    def list_sessions(self) -> Dict[str, Any]:
        return self.agent._sessions_payload()

    async def list_sessions_for_tool(self) -> Dict[str, Any]:
        agent = self.agent
        agent._refresh_session_states()
        await agent._refresh_terminal_work_ledger()
        return {
            "ok": True,
            "current_session_id": agent.current_session_id,
            "idle_sessions_available": agent.terminal_work.idle_session_ids(agent.sessions),
            "parallel_work": agent.terminal_work.active_items(),
            "sessions": [
                agent._session_info_with_work(session, current=(sid == agent.current_session_id))
                for sid, session in agent.sessions.items()
            ],
        }

    def target_session(self, args: Dict[str, Any], auto_create_if_busy: bool = False) -> Tuple[Optional[TerminalSession], Dict[str, Any]]:
        return self.agent._target_session_for_tool(args, auto_create_if_busy=auto_create_if_busy)


class ToolRuntime:
    """Internal tool execution boundary; delegates legacy implementation during v3 migration."""

    def __init__(self, agent: Any) -> None:
        self.agent = agent

    async def execute_tool_call(self, tc: Dict[str, Any], step: int) -> List[Dict[str, Any]]:
        return await self.agent._execute_tool_call(tc, step)

    async def append_tool_discipline_feedback(self, step: int, events: List[Dict[str, Any]]) -> None:
        await self.agent._append_tool_discipline_feedback(step, events)


class SessionSnapshotManager:
    SCHEMA_VERSION = 1

    @classmethod
    def export_snapshot(cls, agent: Any) -> Dict[str, Any]:
        return {
            "schema_version": cls.SCHEMA_VERSION,
            "created_at": time.time(),
            "app_name": APP_NAME,
            "app_version": "1.2",
            "runtime": {
                "terminal_backend": getattr(agent, "terminal_backend", "pty"),
                "terminal_run_id": getattr(agent, "terminal_run_id", ""),
                "host": getattr(agent.cfg, "host", ""),
                "cwd": os.getcwd(),
                "model": agent.cfg.model,
                "api_provider": agent.cfg.api_provider,
                "base_url": agent.cfg.base_url,
                "llm_config": agent._redacted_llm_config(),
            },
            "agent": agent.agent_state.to_snapshot(),
            "memory": agent.memory.to_snapshot() if agent.memory else None,
            "terminals": agent.terminal_manager.to_snapshot(),
            "ui": {
                "llm_history": list(agent.hub.llm_history),
            },
        }

    @classmethod
    def validate_snapshot(cls, snapshot: Any) -> Dict[str, Any]:
        if not isinstance(snapshot, dict):
            raise ValueError("snapshot must be a JSON object")
        version = int(snapshot.get("schema_version") or 0)
        if version != cls.SCHEMA_VERSION:
            raise ValueError(f"unsupported snapshot schema_version: {version}")
        agent_data = snapshot.get("agent")
        if not isinstance(agent_data, dict):
            raise ValueError("snapshot.agent must be an object")
        if not isinstance(agent_data.get("messages"), list):
            raise ValueError("snapshot.agent.messages must be a list")
        terminals = snapshot.get("terminals")
        if not isinstance(terminals, dict) or not isinstance(terminals.get("sessions"), list):
            raise ValueError("snapshot.terminals.sessions must be a list")
        return snapshot

    @classmethod
    async def import_snapshot(cls, agent: Any, snapshot: Any) -> Dict[str, Any]:
        snapshot = cls.validate_snapshot(snapshot)
        agent_data = snapshot["agent"]
        terminals = snapshot.get("terminals") or {}
        runtime = snapshot.get("runtime") or {}

        agent.agent_state.load_snapshot(agent_data)

        if agent.memory and snapshot.get("memory"):
            agent.memory.load_snapshot(snapshot.get("memory") or {})

        await agent.terminal_manager.load_snapshot(terminals, runtime)

        ui = snapshot.get("ui") or {}
        history = ui.get("llm_history") or []
        if isinstance(history, list):
            agent.hub.llm_history.clear()
            for item in history[-agent.hub.llm_history.maxlen:]:
                if isinstance(item, dict):
                    agent.hub.llm_history.append(to_jsonable(item))
            await agent.hub.broadcast({"type": "llm_history", "events": list(agent.hub.llm_history)})

        await agent._broadcast_sessions()
        await agent.hub.broadcast(agent._status_payload())
        return {
            "ok": True,
            "schema_version": cls.SCHEMA_VERSION,
            "messages": len(agent.messages),
            "memory_items": len(agent.memory.items) if agent.memory else 0,
            "terminal_sessions": len(agent.sessions),
            "paused": agent.paused,
            "terminal_backend": agent.terminal_backend,
        }


@dataclass
class LLMProfile:
    api_provider: str
    base_url: str
    api_key: str
    model: str
    reasoning_effort: str

    def copy(self) -> "LLMProfile":
        return LLMProfile(
            api_provider=self.api_provider,
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
        )

    def redacted(self) -> Dict[str, Any]:
        return {
            "api_provider": self.api_provider,
            "base_url": self.base_url,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "api_key_configured": bool(self.api_key),
        }


@dataclass
class AgentConfig:
    agent_profile: LLMProfile
    supervisor_profile_mode: str
    supervisor_profile: LLMProfile
    temperature: float
    max_steps: int
    tool_choice: str
    empty_retries: int
    llm_error_retries: int
    terminal_context_chars: int
    terminal_tool_delay_ms: int
    memory_enabled: bool
    memory_max_items: int
    memory_context_items: int
    max_request_tokens: int
    max_request_chars: int
    compact_keep_recent_messages: int
    compact_tool_result_chars: int
    flm_tools_mode: str
    terminal_backend: str
    terminal_run_id: str
    supervisor_enabled: bool
    supervisor_execution_mode: str
    supervisor_interval_steps: int
    supervisor_timeout_seconds: float
    supervisor_timeout_cooldown_steps: int
    control_directive_ttl_steps: int
    control_mode: str

    @property
    def api_provider(self) -> str:
        return self.agent_profile.api_provider

    @api_provider.setter
    def api_provider(self, value: str) -> None:
        self.agent_profile.api_provider = value

    @property
    def base_url(self) -> str:
        return self.agent_profile.base_url

    @base_url.setter
    def base_url(self, value: str) -> None:
        self.agent_profile.base_url = value

    @property
    def api_key(self) -> str:
        return self.agent_profile.api_key

    @api_key.setter
    def api_key(self, value: str) -> None:
        self.agent_profile.api_key = value

    @property
    def model(self) -> str:
        return self.agent_profile.model

    @model.setter
    def model(self, value: str) -> None:
        self.agent_profile.model = value

    @property
    def reasoning_effort(self) -> str:
        return self.agent_profile.reasoning_effort

    @reasoning_effort.setter
    def reasoning_effort(self, value: str) -> None:
        self.agent_profile.reasoning_effort = value


class TerminalAgent:
    def __init__(self, cfg: AgentConfig, terminal: PtyTerminal, hub: WebHub, convo_log: JsonlLogger, memory: Optional[SessionMemory] = None) -> None:
        self.cfg = cfg
        self.terminal = terminal
        self.terminal.session_id = "session_1"
        self.hub = hub
        self.convo_log = convo_log
        self.memory = memory
        self.sessions: Dict[str, TerminalSession] = {
            "session_1": TerminalSession(id="session_1", terminal=terminal, busy=False, created_at=time.time())
        }
        self.session_locks: Dict[str, asyncio.Lock] = {"session_1": asyncio.Lock()}
        self.current_session_id = "session_1"
        self.next_session_index = 2
        self.terminal_backend = str(cfg.terminal_backend or terminal.runtime_backend or "pty")
        self.terminal_run_id = str(cfg.terminal_run_id or f"talk_{uuid.uuid4().hex[:10]}")
        self.api_provider = (cfg.api_provider or "openai").strip().lower()
        self.client: Optional[AsyncOpenAI] = None
        self.llm = LLMRuntime(self)
        self.events = EventEmitter(self)
        self.agent_state = AgentState(self)
        self.terminal_manager = TerminalSessionManager(self)
        self.tool_runtime = ToolRuntime(self)
        self.tool_call_names: Dict[str, str] = {}
        self.tool_call_recovery_meta: Dict[str, Dict[str, Any]] = {}
        self.tool_failure_counts: Dict[str, int] = {}
        self.root_goal = RootGoalManager()
        self.task_strategy = TaskStrategyManager()
        self.control_mode = self._normalize_control_mode(cfg.control_mode)
        self.recent_action_signatures: Deque[Dict[str, Any]] = deque(maxlen=40)
        self.terminal_work = TerminalWorkLedger()
        self.control_directives = ControlDirectiveManager(default_ttl_steps=cfg.control_directive_ttl_steps)
        self.supervisor = SupervisorManager(
            enabled=bool(cfg.supervisor_enabled),
            interval_steps=max(1, int(cfg.supervisor_interval_steps or 5)),
            timeout_seconds=max(0.0, float(cfg.supervisor_timeout_seconds or 0.0)),
            timeout_cooldown_steps=max(0, int(cfg.supervisor_timeout_cooldown_steps or 10)),
        )
        self.supervisor_pending_reasons: List[str] = []
        self.pending_supervisor_decisions: Deque[Dict[str, Any]] = deque(maxlen=20)
        self.supervisor_task: Optional[asyncio.Task[Any]] = None
        self.supervisor_active_trigger = ""
        self.native_tooling_disabled = False
        self.native_tooling_disabled_reason = ""
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": PromptRegistry.system_prompt()}]
        self.lock = asyncio.Lock()
        self.running = False
        self.finished = False
        self.paused = False
        self.pause_requested = False
        self.generation = 0
        self.tasks: Dict[str, Dict[str, Any]] = {}
        self.active_task_id: Optional[str] = None
        self.pending_terminal_verifications: Dict[str, Dict[str, Any]] = {}
        self.current_llm_stream_id: Optional[str] = None
        self.current_llm_stream_step: Optional[int] = None
        self.current_llm_stream_task: Optional[asyncio.Task[Any]] = None
        self.current_supervisor_stream_id: Optional[str] = None
        self.current_supervisor_stream_step: Optional[int] = None
        self.current_agent_step: int = 0
        self.skip_generation_requested = False
        self.skip_generation_source: Optional[str] = None
        self.skip_generation_requested_at: Optional[float] = None
        self.skip_supervisor_requested = False

    @staticmethod
    def _normalize_control_mode(mode: Any) -> str:
        value = str(mode or DEFAULT_CONTROL_MODE).strip().lower()
        return value if value in CONTROL_MODES else DEFAULT_CONTROL_MODE

    @staticmethod
    def _normalize_reasoning_effort(effort: Any) -> str:
        value = str(effort or "").strip().lower()
        if not value:
            return DEFAULT_REASONING_EFFORT
        return value if value in REASONING_EFFORTS else DEFAULT_REASONING_EFFORT

    @staticmethod
    def _normalize_api_provider(provider: Any) -> str:
        value = str(provider or "openai").strip().lower()
        return value if value in {"openai", "ollama"} else "openai"

    @staticmethod
    def _normalize_supervisor_profile_mode(mode: Any) -> str:
        value = str(mode or "inherit").strip().lower()
        return value if value in {"inherit", "override"} else "inherit"

    @staticmethod
    def _normalize_supervisor_execution_mode(mode: Any) -> str:
        value = str(mode or "inline").strip().lower()
        return value if value in {"inline", "parallel"} else "inline"

    @staticmethod
    def _profile_separation_key(profile: LLMProfile) -> Tuple[str, str, str]:
        return (
            TerminalAgent._normalize_api_provider(profile.api_provider),
            str(profile.base_url or "").strip().rstrip("/").lower(),
            str(profile.model or "").strip().lower(),
        )

    def _supervisor_profile_separation(self) -> Tuple[bool, str]:
        supervisor_mode = self._normalize_supervisor_profile_mode(self.cfg.supervisor_profile_mode)
        if supervisor_mode != "override":
            return False, "supervisor_profile_inherit"
        agent_key = self._profile_separation_key(self.cfg.agent_profile)
        supervisor_key = self._profile_separation_key(self.cfg.supervisor_profile)
        if supervisor_key == agent_key:
            return False, "supervisor_profile_matches_agent"
        return True, ""

    def _supervisor_execution_status(self) -> Dict[str, str]:
        configured = self._normalize_supervisor_execution_mode(getattr(self.cfg, "supervisor_execution_mode", "inline"))
        if configured != "parallel":
            return {
                "configured": configured,
                "effective": "inline",
                "fallback_reason": "",
            }
        if not bool(getattr(self, "supervisor", None) and self.supervisor.enabled):
            return {
                "configured": configured,
                "effective": "inline",
                "fallback_reason": "supervisor_disabled",
            }
        separate, reason = self._supervisor_profile_separation()
        if not separate:
            return {
                "configured": configured,
                "effective": "inline",
                "fallback_reason": reason or "supervisor_profile_not_separate",
            }
        return {
            "configured": configured,
            "effective": "parallel",
            "fallback_reason": "",
        }

    def _supervisor_runs_parallel(self) -> bool:
        return self._supervisor_execution_status().get("effective") == "parallel"

    def _parallel_supervisor_start_delay_seconds(self) -> float:
        # Let the main agent request open first. Some local LLM servers serialize
        # requests even for different models, so a supervisor that grabs the first
        # slot can make the agent appear frozen.
        return 2.0

    def _parallel_supervisor_timeout_seconds(self) -> float:
        if self.supervisor.has_timeout():
            return max(1.0, float(self.supervisor.timeout_seconds))
        return 60.0

    def llm_profile_for_purpose(self, purpose: str = "main") -> LLMProfile:
        if str(purpose or "").strip().lower() == "supervisor" and self._normalize_supervisor_profile_mode(self.cfg.supervisor_profile_mode) == "override":
            return self.cfg.supervisor_profile
        return self.cfg.agent_profile

    def _redacted_llm_config(self) -> Dict[str, Any]:
        supervisor_mode = self._normalize_supervisor_profile_mode(self.cfg.supervisor_profile_mode)
        execution_status = self._supervisor_execution_status()
        return {
            "agent": self.cfg.agent_profile.redacted(),
            "supervisor_mode": supervisor_mode,
            "supervisor": self.cfg.supervisor_profile.redacted(),
            "supervisor_effective": self.llm_profile_for_purpose("supervisor").redacted(),
            "supervisor_execution_mode": execution_status["configured"],
            "supervisor_effective_execution_mode": execution_status["effective"],
            "supervisor_execution_fallback_reason": execution_status["fallback_reason"],
        }

    def _effective_supervisor_interval_steps(self) -> int:
        base = max(1, int(self.supervisor.interval_steps or 1))
        if self.control_mode == "fast":
            return max(base + 2, base * 2)
        if self.control_mode == "strict":
            return max(2, min(base, max(2, base // 2)))
        return base

    def _repeat_action_threshold(self) -> int:
        if self.control_mode == "fast":
            return 4
        if self.control_mode == "strict":
            return 2
        return 3

    def _profile_with_updates(self, current: LLMProfile, updates: Any) -> Tuple[Optional[LLMProfile], List[str]]:
        data = updates if isinstance(updates, dict) else {}
        profile = current.copy()
        errors: List[str] = []
        if "api_provider" in data:
            profile.api_provider = self._normalize_api_provider(data.get("api_provider"))
        if "base_url" in data:
            value = str(data.get("base_url") or "").strip()
            if not value:
                errors.append("base_url cannot be empty")
            else:
                profile.base_url = value
        if "model" in data:
            value = str(data.get("model") or "").strip()
            if not value:
                errors.append("model name cannot be empty")
            else:
                profile.model = value
        if "reasoning_effort" in data:
            profile.reasoning_effort = self._normalize_reasoning_effort(data.get("reasoning_effort"))
        if bool(data.get("clear_api_key")):
            profile.api_key = ""
        elif "api_key" in data:
            value = str(data.get("api_key") or "")
            if value:
                profile.api_key = value
        if not str(profile.model or "").strip():
            errors.append("model name cannot be empty")
        if not str(profile.base_url or "").strip():
            errors.append("base_url cannot be empty")
        return (None if errors else profile), errors

    async def set_llm_config(self, config: Any, source: str = "web") -> Dict[str, Any]:
        data = config if isinstance(config, dict) else {}
        old_redacted = self._redacted_llm_config()
        old_agent_profile = self.cfg.agent_profile.copy()
        old_supervisor_mode = self._normalize_supervisor_profile_mode(self.cfg.supervisor_profile_mode)
        old_execution_mode = self._normalize_supervisor_execution_mode(getattr(self.cfg, "supervisor_execution_mode", "inline"))
        agent_profile, agent_errors = self._profile_with_updates(self.cfg.agent_profile, data.get("agent") or {})
        new_supervisor_mode = self._normalize_supervisor_profile_mode(data.get("supervisor_mode", old_supervisor_mode))
        new_execution_mode = self._normalize_supervisor_execution_mode(data.get("supervisor_execution_mode", old_execution_mode))
        if old_supervisor_mode == "inherit" and new_supervisor_mode == "override":
            supervisor_base = (agent_profile or self.cfg.agent_profile).copy()
        else:
            supervisor_base = self.cfg.supervisor_profile.copy()
        supervisor_profile, supervisor_errors = self._profile_with_updates(supervisor_base, data.get("supervisor") or {})
        errors = [f"agent: {item}" for item in agent_errors] + [f"supervisor: {item}" for item in supervisor_errors]
        if errors or agent_profile is None or supervisor_profile is None:
            result = {
                "ok": False,
                "source": source,
                "error": "; ".join(errors) or "invalid LLM configuration",
                "llm_config": old_redacted,
            }
            await self.emit_llm("llm_config_change_rejected", result)
            return result
        self.cfg.agent_profile = agent_profile
        self.cfg.supervisor_profile_mode = new_supervisor_mode
        self.cfg.supervisor_profile = supervisor_profile
        self.cfg.supervisor_execution_mode = new_execution_mode
        self.api_provider = self.cfg.api_provider
        if data.get("control_mode") is not None:
            self.control_mode = self._normalize_control_mode(data.get("control_mode"))
        agent_changed = self.cfg.agent_profile.redacted() != old_agent_profile.redacted()
        if agent_changed:
            self.native_tooling_disabled = False
            self.native_tooling_disabled_reason = ""
        payload = {
            "ok": True,
            "source": source,
            "old_llm_config": old_redacted,
            "llm_config": self._redacted_llm_config(),
            "control_mode": self.control_mode,
            "agent_changed": agent_changed,
            "supervisor_mode_changed": new_supervisor_mode != old_supervisor_mode,
            "supervisor_execution_mode_changed": new_execution_mode != old_execution_mode,
            "native_tooling_reset": bool(agent_changed),
            "applies": "next_llm_request",
            "active_stream_id": self.current_llm_stream_id,
            "active_supervisor_stream_id": self.current_supervisor_stream_id,
        }
        await self.emit_llm("llm_config_changed", payload)
        await self.hub.broadcast(self._status_payload())
        return payload

    async def set_control_mode(self, mode: Any, source: str = "web") -> Dict[str, Any]:
        old_mode = self.control_mode
        new_mode = self._normalize_control_mode(mode)
        self.control_mode = new_mode
        payload = {
            "ok": True,
            "source": source,
            "old_mode": old_mode,
            "mode": new_mode,
            "changed": old_mode != new_mode,
            "applies": "next_safe_decision_point",
        }
        await self.emit_llm("control_mode_changed", payload)
        await self.hub.broadcast(self._status_payload())
        return payload

    async def set_model_settings(self, model: Any = None, reasoning_effort: Any = None, source: str = "web") -> Dict[str, Any]:
        old_model = str(self.cfg.model or "")
        old_reasoning = self._normalize_reasoning_effort(self.cfg.reasoning_effort)
        new_model = str(model if model is not None else old_model).strip()
        new_reasoning = old_reasoning if reasoning_effort is None else self._normalize_reasoning_effort(reasoning_effort)
        if not new_model:
            result = {
                "ok": False,
                "source": source,
                "error": "model name cannot be empty",
                "model": old_model,
                "reasoning_effort": old_reasoning,
            }
            await self.emit_llm("model_settings_change_rejected", result)
            return result
        model_changed = new_model != old_model
        reasoning_changed = new_reasoning != old_reasoning
        self.cfg.model = new_model
        self.cfg.reasoning_effort = new_reasoning
        if model_changed:
            self.native_tooling_disabled = False
            self.native_tooling_disabled_reason = ""
        payload = {
            "ok": True,
            "source": source,
            "old_model": old_model,
            "model": new_model,
            "old_reasoning_effort": old_reasoning,
            "reasoning_effort": new_reasoning,
            "model_changed": model_changed,
            "reasoning_changed": reasoning_changed,
            "native_tooling_reset": bool(model_changed),
            "applies": "next_llm_request",
            "active_stream_id": self.current_llm_stream_id,
        }
        await self.emit_llm("model_settings_changed", payload)
        await self.hub.broadcast(self._status_payload())
        return payload


    def _status_payload(self) -> Dict[str, Any]:
        directive_status = self.control_directives.status(self._current_control_step())
        supervisor_execution = self._supervisor_execution_status()
        return {
            "type": "status",
            "model": self.cfg.model,
            "model_family": self.llm.model_family(),
            "api_provider": self.cfg.api_provider,
            "base_url": self.cfg.base_url,
            "api_key_configured": bool(self.cfg.api_key),
            "reasoning_effort": self.cfg.reasoning_effort,
            "llm_config": self._redacted_llm_config(),
            "flm_tools_mode": self.cfg.flm_tools_mode,
            "flm_inline_tools_active": bool(self._use_flm_inline_tools()),
            "native_tooling_disabled": bool(self.native_tooling_disabled),
            "effective_inline_tool_prompt_active": bool(self._use_flm_inline_tools() or self.native_tooling_disabled),
            "agent_running": bool(self.running),
            "agent_paused": bool(self.paused),
            "pause_requested": bool(self.pause_requested),
            "active_llm_stream_id": self.current_llm_stream_id,
            "active_llm_stream_step": self.current_llm_stream_step,
            "active_supervisor_stream_id": self.current_supervisor_stream_id,
            "active_supervisor_stream_step": self.current_supervisor_stream_step,
            "skip_generation_requested": bool(self.skip_generation_requested),
            "skip_supervisor_requested": bool(self.skip_supervisor_requested),
            "snapshot_available": True,
            "terminal_backend": self.terminal_backend,
            "active_control_directive_source": directive_status.get("active_source"),
            "active_control_directive_age_steps": directive_status.get("active_age_steps"),
            "control_mode": self.control_mode,
            "task_strategy_status": self.task_strategy.status,
            "task_strategy_summary_chars": len(self.task_strategy.strategy_summary),
            "memory_variable_count": self.memory.variable_count() if self.memory else 0,
            "parallel_work_count": len(self.terminal_work.active_items()),
            "supervisor_memory_curator_enabled": bool(self.cfg.memory_enabled and self.memory and self.supervisor.enabled),
            "supervisor_enabled": bool(self.supervisor.enabled),
            "supervisor_running": bool(self.supervisor_task and not self.supervisor_task.done()),
            "supervisor_execution_mode": supervisor_execution["configured"],
            "supervisor_effective_execution_mode": supervisor_execution["effective"],
            "supervisor_execution_fallback_reason": supervisor_execution["fallback_reason"],
            "pending_supervisor_decisions_count": len(self.pending_supervisor_decisions),
            "supervisor_interval_steps": self._effective_supervisor_interval_steps(),
            "supervisor_timeout_cooldown_remaining_steps": self.supervisor.timeout_cooldown_remaining(self._current_control_step()),
        }

    def _skip_requested_for_stream(self, stream_id: str) -> bool:
        return bool(self.skip_generation_requested and self.current_llm_stream_id == stream_id)

    @staticmethod
    def _uncancel_current_task() -> None:
        task = asyncio.current_task()
        uncancel = getattr(task, "uncancel", None) if task else None
        if not callable(uncancel):
            return
        try:
            while task and task.cancelling():
                uncancel()
        except Exception:
            pass

    async def request_skip_generation(self, source: str = "web") -> Dict[str, Any]:
        stream_id = self.current_llm_stream_id
        task = self.current_llm_stream_task
        if not stream_id or task is None or task.done():
            supervisor_stream_id = self.current_supervisor_stream_id
            supervisor_task = self.supervisor_task
            if supervisor_stream_id and supervisor_task is not None and not supervisor_task.done():
                if self.skip_supervisor_requested:
                    payload = {
                        "ok": True,
                        "source": source,
                        "stream_id": supervisor_stream_id,
                        "step": self.current_supervisor_stream_step,
                        "reason": "supervisor_skip_already_requested",
                    }
                    await self.emit_llm("generation_skip_ignored", payload)
                    await self.hub.broadcast(self._status_payload())
                    return payload
                self.skip_supervisor_requested = True
                if supervisor_task is not asyncio.current_task():
                    supervisor_task.cancel("skip_supervisor_requested")
                payload = {
                    "ok": True,
                    "source": source,
                    "stream_id": supervisor_stream_id,
                    "step": self.current_supervisor_stream_step,
                    "stream_type": "supervisor_review",
                    "action": "The active supervisor stream will be skipped; the agent run will continue on the next step.",
                }
                await self.emit_llm("generation_skip_requested", payload)
                await self.hub.broadcast(self._status_payload())
                return payload
            payload = {
                "ok": False,
                "source": source,
                "reason": "no_active_llm_stream",
                "agent_running": bool(self.running),
            }
            await self.emit_llm("generation_skip_ignored", payload)
            await self.hub.broadcast(self._status_payload())
            return payload
        if self.skip_generation_requested:
            payload = {
                "ok": True,
                "source": source,
                "stream_id": stream_id,
                "step": self.current_llm_stream_step,
                "reason": "skip_already_requested",
            }
            await self.emit_llm("generation_skip_ignored", payload)
            await self.hub.broadcast(self._status_payload())
            return payload
        self.skip_generation_requested = True
        self.skip_generation_source = source
        self.skip_generation_requested_at = time.time()
        if task is not asyncio.current_task():
            task.cancel("skip_generation_requested")
        payload = {
            "ok": True,
            "source": source,
            "stream_id": stream_id,
            "step": self.current_llm_stream_step,
            "action": "The active LLM stream will be skipped; the agent run will continue on the next step.",
        }
        await self.emit_llm("generation_skip_requested", payload)
        await self.hub.broadcast(self._status_payload())
        return payload

    async def request_pause(self, source: str = "web") -> Dict[str, Any]:
        self.pause_requested = True
        payload = {
            "ok": True,
            "source": source,
            "running": bool(self.running),
            "active_llm_stream_id": self.current_llm_stream_id,
            "active_supervisor_stream_id": self.current_supervisor_stream_id,
            "action": "The agent will pause immediately for LLM streams and before the next LLM step after tools finish.",
        }
        await self.emit_llm("agent_pause_requested", payload)
        if self.current_llm_stream_id and self.current_llm_stream_task and not self.current_llm_stream_task.done():
            self.skip_generation_requested = True
            self.skip_generation_source = "pause"
            self.skip_generation_requested_at = time.time()
            if self.current_llm_stream_task is not asyncio.current_task():
                self.current_llm_stream_task.cancel("pause_requested")
        if self.supervisor_task and not self.supervisor_task.done():
            self.skip_supervisor_requested = True
            if self.supervisor_task is not asyncio.current_task():
                self.supervisor_task.cancel("pause_requested")
        cleared_pending = len(self.pending_supervisor_decisions)
        if cleared_pending:
            self.pending_supervisor_decisions.clear()
            await self.emit_llm("supervisor_pending_decisions_cleared", {
                "source": source,
                "reason": "pause_requested",
                "count": cleared_pending,
            })
        if not self.running:
            self.paused = True
            await self.emit_llm("agent_paused", {"source": source, "reason": "pause_requested_while_idle"})
        await self.hub.broadcast(self._status_payload())
        return payload

    async def resume_agent(self, source: str = "web") -> Dict[str, Any]:
        self.pause_requested = False
        self.paused = False
        payload = {"ok": True, "source": source, "action": "Agent run resumed from saved in-memory state."}
        await self.emit_llm("agent_resumed", payload)
        await self.hub.broadcast(self._status_payload())
        if not self.lock.locked():
            asyncio.create_task(self.run_loop(source="resume"))
        return payload

    async def save_session_snapshot(self, source: str = "web") -> Dict[str, Any]:
        await self.emit_llm("session_snapshot_save_started", {"source": source, "running": bool(self.running)})
        if self.running:
            await self.request_pause(source="snapshot_save")
            for _ in range(300):
                if not self.running:
                    break
                await asyncio.sleep(0.1)
        snapshot = SessionSnapshotManager.export_snapshot(self)
        payload = {
            "ok": True,
            "source": source,
            "snapshot": snapshot,
            "suggested_filename": f"talk-session-{time.strftime('%Y%m%d-%H%M%S')}.talk-session.json",
            "warning": "Snapshot RAW may contain terminal output, pentest results, tokens, paths, and private data.",
        }
        await self.emit_llm("session_snapshot_save_ready", {
            "source": source,
            "messages": len(self.messages),
            "terminal_sessions": len(self.sessions),
            "memory_items": len(self.memory.items) if self.memory else 0,
            "suggested_filename": payload["suggested_filename"],
        })
        await self.hub.broadcast(self._status_payload())
        return payload

    async def load_session_snapshot(self, snapshot: Any, source: str = "web") -> Dict[str, Any]:
        await self.emit_llm("session_snapshot_load_started", {"source": source})
        if self.running:
            result = {"ok": False, "error": "Cannot load snapshot while agent is still running. Pause first and wait until status is paused.", "source": source}
            await self.emit_llm("session_snapshot_load_failed", result)
            return result
        try:
            result = await SessionSnapshotManager.import_snapshot(self, snapshot)
            result["source"] = source
            await self.emit_llm("session_snapshot_loaded", result)
            return result
        except Exception as exc:
            result = {"ok": False, "source": source, "error": repr(exc)}
            await self.emit_llm("session_snapshot_load_failed", result)
            return result

    def get_session(self, session_id: Optional[str] = None) -> Optional[TerminalSession]:
        """Return a managed terminal session by id or the current session."""
        sid = str(session_id or self.current_session_id or "").strip()
        if not sid:
            return None
        return self.sessions.get(sid)

    def _set_current_session(self, session_id: str) -> Optional[TerminalSession]:
        """Switch current session and keep legacy self.terminal aligned."""
        session = self.sessions.get(str(session_id))
        if not session:
            return None
        session.refresh_status()
        self.current_session_id = session.id
        self.terminal = session.terminal
        return session

    def _refresh_session_states(self) -> bool:
        """Refresh working/idle status for all sessions. Returns True if anything changed."""
        changed = False
        for session in self.sessions.values():
            try:
                session_changed = session.refresh_status()
                if session_changed:
                    state = "Working" if session.busy else "idle"
                    self._maybe_memory_save_session_state(session, state, "status_refresh")
                changed = session_changed or changed
            except Exception:
                logging.exception("Could not refresh terminal session status for %s", session.id)
        return changed

    def _create_terminal_session(self, switch_current: bool = False) -> TerminalSession:
        """Create and start a new PTY terminal session."""
        # Allocate a stable session_N id even if older sessions were closed.
        while f"session_{self.next_session_index}" in self.sessions:
            self.next_session_index += 1
        session_id = f"session_{self.next_session_index}"
        self.next_session_index += 1

        base_session = self.get_session() or next(iter(self.sessions.values()))
        base_cwd = str(base_session.terminal.current_working_directory())
        terminal = PtyTerminal(
            shell=base_session.terminal.shell,
            cwd=base_cwd,
            rows=base_session.terminal.rows,
            cols=base_session.terminal.cols,
            runtime_backend=self.terminal_backend,
            tmux_name=self._tmux_name_for_session(session_id) if self.terminal_backend == "tmux" else None,
        )
        terminal.session_id = session_id
        terminal.start(self.hub)
        session = TerminalSession(id=session_id, terminal=terminal, busy=False, created_at=time.time())
        self.sessions[session_id] = session
        self.session_locks[session_id] = asyncio.Lock()
        if switch_current:
            self._set_current_session(session_id)
        return session

    async def _close_terminal_session(self, session_id: str, received_args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        sid = str(session_id or "").strip()
        error_extra = {"received_args": received_args} if received_args is not None else {}
        if not sid:
            return {"ok": False, "error": "missing required argument: session_id", **error_extra}
        if sid not in self.sessions:
            return {"ok": False, "error": f"invalid session_id: {sid}", **error_extra}
        if len(self.sessions) <= 1:
            return {"ok": False, "error": "cannot close the only remaining terminal session", **error_extra}
        session = self.sessions.pop(sid)
        self.session_locks.pop(sid, None)
        self.pending_terminal_verifications.pop(sid, None)
        work_id = self.terminal_work.session_work_ids.pop(sid, None)
        if work_id and work_id in self.terminal_work.items:
            self.terminal_work.items[work_id]["status"] = "completed"
            self.terminal_work.items[work_id]["completed_step"] = self._current_control_step()
            self.terminal_work.items[work_id]["next_check_hint"] = "session closed"
        try:
            session.terminal.stop()
        except Exception:
            logging.exception("Could not stop terminal session %s", sid)
        if self.current_session_id == sid:
            self._set_current_session(next(iter(self.sessions)))
        await self._broadcast_sessions()
        await self._broadcast_current_terminal_snapshot()
        return {
            "ok": True,
            "closed_session_id": sid,
            "current_session_id": self.current_session_id,
            "sessions": [
                self._session_info_with_work(session, current=(existing_sid == self.current_session_id))
                for existing_sid, session in self.sessions.items()
            ],
        }

    def _tmux_name_for_session(self, session_id: str) -> str:
        return f"{self.terminal_run_id}_{re.sub(r'[^A-Za-z0-9_]+', '_', session_id)}"

    async def _replace_terminal_sessions_from_snapshot(self, terminals: Dict[str, Any], runtime: Dict[str, Any]) -> None:
        existing = list(self.sessions.values())
        snapshot_sessions = terminals.get("sessions") if isinstance(terminals, dict) else []
        if not isinstance(snapshot_sessions, list) or not snapshot_sessions:
            raise ValueError("snapshot contains no terminal sessions")
        for session in existing:
            try:
                session.terminal.stop()
            except Exception:
                pass
        self.sessions = {}
        self.session_locks = {}
        backend = str(runtime.get("terminal_backend") or self.terminal_backend or "pty")
        if backend == "tmux" and not PtyTerminal.tmux_available():
            backend = "pty"
            await self.emit_llm("terminal_runtime_missing", {
                "reason": "tmux_not_available",
                "action": "Falling back to fresh PTY terminals; live tmux runtime cannot be reattached.",
            })
        self.terminal_backend = backend
        self.terminal_run_id = str(runtime.get("terminal_run_id") or self.terminal_run_id or f"talk_{uuid.uuid4().hex[:10]}")
        max_index = 1
        for item in snapshot_sessions:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("session_id") or f"session_{len(self.sessions) + 1}")
            match = re.search(r"(\d+)$", sid)
            if match:
                max_index = max(max_index, int(match.group(1)))
            shell = str(item.get("shell") or self.cfg.__dict__.get("shell") or os.getenv("SHELL", "/bin/bash"))
            cwd = str(item.get("cwd") or os.getcwd())
            rows = int(item.get("rows") or 28)
            cols = int(item.get("cols") or 100)
            tmux_name = str(item.get("tmux_name") or self._tmux_name_for_session(sid)) if backend == "tmux" else None
            runtime_missing = False
            if backend == "tmux" and tmux_name and not PtyTerminal.tmux_has_session(tmux_name):
                created = PtyTerminal.ensure_tmux_session(tmux_name, shell, cwd)
                runtime_missing = True
                await self.emit_llm("terminal_runtime_missing", {
                    "session_id": sid,
                    "tmux_name": tmux_name,
                    "created_fallback_session": bool(created),
                    "action": "Original tmux runtime was missing; attached to a fresh replacement shell.",
                })
            terminal = PtyTerminal(
                shell=shell,
                cwd=cwd,
                rows=rows,
                cols=cols,
                runtime_backend=backend,
                tmux_name=tmux_name,
            )
            terminal.session_id = sid
            terminal.start(self.hub)
            session = TerminalSession(id=sid, terminal=terminal, busy=False, created_at=float(item.get("created_at") or time.time()))
            session.load_snapshot_metadata(item)
            self.sessions[sid] = session
            self.session_locks[sid] = asyncio.Lock()
            if backend == "tmux" and not runtime_missing:
                await self.emit_llm("terminal_runtime_reattached", {"session_id": sid, "tmux_name": tmux_name})
        self.next_session_index = max(int(terminals.get("next_session_index") or (max_index + 1)), max_index + 1)
        current = str(terminals.get("current_session_id") or "")
        if current not in self.sessions:
            current = next(iter(self.sessions.keys()))
        self._set_current_session(current)

    def _best_idle_session(self) -> Optional[TerminalSession]:
        """Return an idle session, preferring the current one if it's idle."""
        self._refresh_session_states()
        current = self.get_session()
        if current and not current.busy:
            return current
        for session in self.sessions.values():
            try:
                session.refresh_status()
            except Exception:
                continue
            if not session.busy:
                return session
        return current

    async def _try_acquire_session_lock(self, session_id: str) -> Tuple[asyncio.Lock, bool]:
        lock = self.session_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self.session_locks[session_id] = lock
        if lock.locked():
            return lock, False
        await lock.acquire()
        return lock, True

    def _session_working_result(self, session: TerminalSession, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "ok": False,
            **(meta or {}),
            "error": f"Sesja {session.id} jest w stanie Working; użyj jawnego session_id do sterowania uruchomioną aplikacją albo wybierz sesję idle dla nowych poleceń.",
            "error_code": "session_working",
            "busy": True,
            "working": True,
            "state": "working",
            "prompt_idle": bool(session.last_prompt_idle),
            "active_app": session.active_app,
            "active_command": session.active_command,
            "retryable": True,
            "recovery_hint": "Call terminal_list_sessions. Use this session_id only to interact with its active app, or choose/create an idle session for unrelated shell commands.",
        }

    @staticmethod
    def _shell_quote_recovery_hint() -> str:
        return "Cancel any shell continuation in the affected session with terminal_send_keys {\"session_id\":\"<session_id>\",\"keys\":[\"CTRL_C\"]}, verify with terminal_read, then retry using a quoted heredoc such as cat <<'EOF' ... EOF or a simple printf command. Do not repeat echo -e with complex quoted text."

    @staticmethod
    def _strip_heredoc_bodies_for_safety(text: str) -> Tuple[str, List[str]]:
        heredoc_re = re.compile(
            r"(?<!<)(?P<op><<-?)\s*(?:'(?P<sq>[^'\r\n]+)'|\"(?P<dq>[^\"\r\n]+)\"|(?P<bare>[A-Za-z0-9_./:-]+))"
        )
        kept: List[str] = []
        pending: List[Tuple[str, bool]] = []
        for line in str(text or "").splitlines(keepends=True):
            if pending:
                delimiter, strip_tabs = pending[0]
                comparable = line.rstrip("\r\n")
                if strip_tabs:
                    comparable = comparable.lstrip("\t")
                if comparable == delimiter:
                    pending.pop(0)
                continue
            kept.append(line)
            for match in heredoc_re.finditer(line):
                delimiter = match.group("sq") or match.group("dq") or match.group("bare") or ""
                if delimiter:
                    pending.append((delimiter, str(match.group("op") or "").endswith("-")))
        return "".join(kept), [delimiter for delimiter, _strip_tabs in pending]

    def _analyze_shell_text_safety(self, text: str) -> Dict[str, Any]:
        raw = str(text or "")
        if not raw.strip():
            return {"ok": False, "reason": "empty shell command", "quote_state": "empty"}
        scan_text, missing_heredocs = self._strip_heredoc_bodies_for_safety(raw)
        if missing_heredocs:
            return {
                "ok": False,
                "reason": f"missing heredoc delimiter: {missing_heredocs[0]}",
                "quote_state": "heredoc",
                "missing_delimiters": missing_heredocs,
            }
        single_quote = False
        double_quote = False
        backtick = False
        escaped = False
        for ch in scan_text:
            if escaped:
                escaped = False
                continue
            if ch == "\\" and not single_quote:
                escaped = True
                continue
            if ch == "'" and not double_quote and not backtick:
                single_quote = not single_quote
                continue
            if ch == '"' and not single_quote and not backtick:
                double_quote = not double_quote
                continue
            if ch == "`" and not single_quote:
                backtick = not backtick
                continue
        if escaped:
            return {"ok": False, "reason": "command ends with an escaping backslash", "quote_state": "backslash"}
        if single_quote:
            return {"ok": False, "reason": "unclosed single quote", "quote_state": "single_quote"}
        if double_quote:
            return {"ok": False, "reason": "unclosed double quote", "quote_state": "double_quote"}
        if backtick:
            return {"ok": False, "reason": "unclosed backtick command substitution", "quote_state": "backtick"}
        return {"ok": True, "quote_state": "balanced"}

    def _shell_command_incomplete_result(
        self,
        session: TerminalSession,
        meta: Optional[Dict[str, Any]],
        analysis: Dict[str, Any],
        text: str,
    ) -> Dict[str, Any]:
        preview = str(text or "").strip().replace("\n", "\\n")[:240]
        return {
            "ok": False,
            **(meta or {}),
            "error": f"Komenda shell wygląda na niepełną: {analysis.get('reason') or 'unbalanced shell syntax'}. Nie wysłano jej do terminala.",
            "error_code": "shell_command_incomplete",
            "retryable": True,
            "quote_state": analysis.get("quote_state"),
            "analysis": analysis,
            "text_preview": preview,
            "busy": bool(session.busy),
            "working": bool(session.busy),
            "state": "working" if session.busy else "idle",
            "prompt_idle": bool(session.last_prompt_idle),
            "active_app": session.active_app,
            "active_command": session.active_command,
            "recovery_hint": self._shell_quote_recovery_hint(),
        }

    def _shell_continuation_result(
        self,
        session: TerminalSession,
        meta: Optional[Dict[str, Any]] = None,
        continuation_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        prompt = continuation_prompt or session.last_continuation_prompt or session.terminal.shell_continuation_prompt() or "continuation>"
        return {
            "ok": False,
            **(meta or {}),
            "error": f"Sesja {session.id} oczekuje na domknięcie składni shella ({prompt}).",
            "error_code": "shell_continuation_prompt",
            "retryable": True,
            "busy": True,
            "working": True,
            "state": "working",
            "prompt_idle": False,
            "shell_continuation_prompt": True,
            "continuation_prompt": prompt,
            "active_app": session.active_app,
            "active_command": session.active_command,
            "recovery_hint": self._shell_quote_recovery_hint(),
        }

    async def _acquire_available_session(
        self,
        session: TerminalSession,
        *,
        allow_busy_interrupt: bool = False,
        allow_working_interaction: bool = False,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[asyncio.Lock], Optional[Dict[str, Any]]]:
        lock, acquired = await self._try_acquire_session_lock(session.id)
        if not acquired:
            session.refresh_status()
            return None, self._session_working_result(session, meta)
        try:
            session.refresh_status()
            if session.busy and not (allow_busy_interrupt or allow_working_interaction):
                return_error = self._session_working_result(session, meta)
                lock.release()
                return None, return_error
            return lock, None
        except Exception:
            lock.release()
            raise

    def _maybe_memory_save_session_state(self, session: TerminalSession, state: str, action: str) -> None:
        if not self.cfg.memory_enabled or not self.memory:
            return
        app = session.active_app or "unknown"
        command = session.active_command or app
        text = f"Sesja {session.id} jest teraz {state} po wykonaniu akcji {action}. Aktywna aplikacja: {app}. Komenda/proces: {command}."
        try:
            self.memory.save(text, tags=["session_state", session.id, app], importance=3, source="session_state")
        except Exception:
            logging.exception("Could not save session state memory for %s", session.id)

    def _mark_terminal_verification_required(self, session: TerminalSession, action: str, detail: str = "") -> None:
        self.pending_terminal_verifications[session.id] = {
            "session_id": session.id,
            "action": action,
            "detail": detail,
            "active_app": session.active_app,
            "active_command": session.active_command,
            "created_at": time.time(),
        }

    def _mark_terminal_verified(self, session_id: Optional[str], verifier: str) -> None:
        sid = str(session_id or "").strip()
        if not sid:
            return
        item = self.pending_terminal_verifications.pop(sid, None)
        if item and self.cfg.memory_enabled and self.memory:
            try:
                self.memory.save(
                    f"Sesja {sid}: wynik akcji {item.get('action')} został sprawdzony przez {verifier}.",
                    tags=["session_state", sid, "verified"],
                    importance=3,
                    source="session_state",
                )
            except Exception:
                logging.exception("Could not save terminal verification memory for %s", sid)

    def _control_key_only(self, detail: Any) -> bool:
        keys = [part.strip().upper() for part in re.split(r"[,;\s]+", str(detail or "")) if part.strip()]
        return bool(keys) and all(key in {"CTRL_C", "CTRL_D", "ESC"} for key in keys)

    async def _auto_resolve_terminal_verifications(self, reason: str = "auto") -> List[Dict[str, Any]]:
        """Clear verification blockers that are no longer useful.

        `terminal_read` remains the preferred explicit verification path. This
        cleanup prevents long runs from being blocked forever by old control-key
        interruptions or stale actions whose terminal has visibly returned to a
        prompt in every later auto snapshot.
        """
        resolved: List[Dict[str, Any]] = []
        now = time.time()
        for sid, item in list(self.pending_terminal_verifications.items()):
            session = self.sessions.get(sid)
            if not session:
                resolved.append({**item, "resolved_by": "session_missing"})
                self.pending_terminal_verifications.pop(sid, None)
                continue
            try:
                session.refresh_status()
            except Exception:
                continue
            if session.last_continuation_prompt:
                continue
            age = now - float(item.get("created_at", now))
            action = str(item.get("action") or "")
            detail = str(item.get("detail") or "")
            should_resolve = False
            resolver = ""
            if action == "terminal_send_keys" and self._control_key_only(detail) and session.last_prompt_idle:
                should_resolve = True
                resolver = "control_key_returned_to_prompt"
            elif age >= 60.0 and session.last_prompt_idle:
                should_resolve = True
                resolver = "stale_idle_prompt_after_60s"
            if should_resolve:
                self._mark_terminal_verified(sid, f"{reason}:{resolver}")
                resolved.append({**item, "resolved_by": resolver, "age_seconds": round(age, 3)})
        if resolved:
            await self.emit_llm("terminal_verification_auto_resolved", {
                "reason": reason,
                "resolved": resolved,
                "remaining": list(self.pending_terminal_verifications.values()),
            })
        return resolved

    def _finish_blocked_by_unverified_terminal(self) -> Optional[Dict[str, Any]]:
        continuations: List[Dict[str, Any]] = []
        for sid, session in self.sessions.items():
            try:
                session.refresh_status()
            except Exception:
                continue
            if session.last_continuation_prompt:
                continuations.append({
                    "session_id": sid,
                    "continuation_prompt": session.last_continuation_prompt,
                    "active_app": session.active_app,
                    "active_command": session.active_command,
                    "prompt_idle": bool(session.last_prompt_idle),
                })
        if not self.pending_terminal_verifications and not continuations:
            return None
        pending = sorted(self.pending_terminal_verifications.values(), key=lambda item: float(item.get("created_at", 0)))
        if continuations:
            return {
                "ok": False,
                "error": "Nie można zakończyć zadania, bo terminal oczekuje na domknięcie składni shella.",
                "error_code": "shell_continuation_prompt",
                "retryable": True,
                "pending_verifications": pending,
                "shell_continuations": continuations,
                "recovery_hint": self._shell_quote_recovery_hint(),
            }
        return {
            "ok": False,
            "error": "Nie można zakończyć zadania od razu po akcji terminalowej bez sprawdzenia jej wyniku.",
            "error_code": "verification_required",
            "retryable": True,
            "pending_verifications": pending,
            "recovery_hint": "Najpierw wywołaj terminal_read dla wskazanej sesji i oceń wynik. Jeśli proces nadal działa, użyj sleep i terminal_read ponownie albo terminal_list_sessions, zanim użyjesz finish_task.",
        }

    def _finish_blocked_by_incomplete_tasks(self) -> Optional[Dict[str, Any]]:
        unfinished = [
            {
                "task_id": str(task.get("task_id") or task_id),
                "depends_on": list(task.get("depends_on") or []),
                "note": str(task.get("note") or ""),
            }
            for task_id, task in sorted(self.tasks.items())
            if isinstance(task, dict) and not bool(task.get("done"))
        ]
        if not unfinished:
            return None
        return {
            "ok": False,
            "error": "Nie można zakończyć zadania, bo istnieją niezakończone zadania robocze.",
            "error_code": "incomplete_declared_tasks",
            "retryable": True,
            "unfinished_tasks": unfinished,
            "recovery_hint": "Wywołaj task_status, wykonaj lub świadomie zamknij niezakończone zadania przez task_mark_done dopiero po realnej weryfikacji, a następnie wróć do głównego celu.",
        }

    @staticmethod
    def _finish_blocked_by_partial_summary(summary: str) -> Optional[Dict[str, Any]]:
        raw_summary = str(summary or "").strip()
        normalized = re.sub(r"\s+", " ", raw_summary.lower())
        if not normalized:
            return {
                "ok": False,
                "error": "Nie można zakończyć zadania pustym podsumowaniem.",
                "error_code": "partial_completion",
                "retryable": True,
                "summary": raw_summary,
                "recovery_hint": "Kontynuuj pracę albo podaj zweryfikowane końcowe podsumowanie całego zadania.",
            }
        negated_done_markers = (
            "no further analysis required",
            "no further work required",
            "no further action required",
            "no remaining work",
            "no next steps remain",
        )
        if any(marker in normalized for marker in negated_done_markers):
            return None
        partial_patterns = (
            r"\bfurther (?:analysis|work|investigation|enumeration|testing|validation|review)\b.*\b(?:required|needed|necessary)\b",
            r"\b(?:requires?|needs?) further (?:analysis|work|investigation|enumeration|testing|validation|review)\b",
            r"\b(?:more|additional) (?:analysis|work|investigation|enumeration|testing|validation|review) (?:is )?(?:required|needed|necessary)\b",
            r"\bnext steps?\b",
            r"\bremaining (?:work|steps?|tasks?|analysis)\b",
            r"\bstill (?:need|needs|requires?|required|to do|todo)\b",
            r"\bnot (?:complete|completed|finished|done)\b",
            r"\b(?:incomplete|partial|partially)\b",
            r"\bcompleted phase\s+\d+\b",
            r"\bphase\s+\d+\s+(?:completed|done|finished)\b",
            r"\bonly (?:completed|finished|done)\b",
        )
        for pattern in partial_patterns:
            if re.search(pattern, normalized):
                return {
                    "ok": False,
                    "error": "Nie można zakończyć całego zadania podsumowaniem, które opisuje tylko etap pośredni albo mówi, że potrzebna jest dalsza praca.",
                    "error_code": "partial_completion",
                    "retryable": True,
                    "summary": raw_summary,
                    "matched_pattern": pattern,
                    "recovery_hint": "Nie używaj finish_task po pojedynczej fazie. Kontynuuj od następnego logicznego kroku głównego celu: przeczytaj wyniki, wyciągnij wnioski, wykonaj kolejną akcję lub poproś człowieka o brakujący kontekst.",
                }
        return None

    def _task_blocked_by(self, task_id: Any) -> Optional[List[str]]:
        tid = str(task_id or "").strip()
        if not tid:
            return None
        task = self.tasks.get(tid)
        if not task or task.get("done"):
            return None
        deps = list(task.get("depends_on") or [])
        missing = [d for d in deps if not bool(self.tasks.get(d, {}).get("done"))]
        return missing or None

    def _target_session_for_tool(self, args: Dict[str, Any], auto_create_if_busy: bool = False) -> Tuple[Optional[TerminalSession], Dict[str, Any]]:
        """Resolve target session for a terminal/file tool.

        If no explicit session_id is provided and the current session is Working,
        auto_create_if_busy can create a new session for the operation. This
        is used for terminal_send_text / terminal_send_keys so the agent can
        launch unrelated shell commands without disturbing an active app.
        """
        explicit_sid = str(args.get("session_id") or "").strip()
        if explicit_sid:
            session = self.sessions.get(explicit_sid)
            if not session:
                return None, {"ok": False, "error": f"invalid session_id: {explicit_sid}", "received_args": args}
            # Refresh from the terminal prompt before trusting the working flag.
            session.refresh_status()
            # Explicit session_id means the model intentionally targets that PTY.
            # This is allowed even if the session is Working, because interactive
            # programs may need input or CTRL_C/CTRL_D while active. Automatic
            # session creation is only applied when session_id is omitted.
            return session, {"session_id": explicit_sid, "explicit_session_id": True, "auto_created_session": False}

        session = self._best_idle_session()
        if session is None:
            return None, {"ok": False, "error": "no terminal sessions available", "received_args": args}
        # Refresh from the terminal prompt before deciding whether auto-create is needed.
        session.refresh_status()
        if auto_create_if_busy and session.busy:
            session = self._create_terminal_session(switch_current=True)
            return session, {"session_id": session.id, "explicit_session_id": False, "auto_created_session": True}
        return session, {"session_id": session.id, "explicit_session_id": False, "auto_created_session": False}

    def _sessions_context_block(self, max_chars_per_session: int = 1200) -> str:
        """Return a compact summary of all terminal sessions for model context."""
        self._refresh_session_states()
        lines = [
            "[terminal_sessions]",
            "Managed terminal sessions. Use session_id on terminal/file tools to target one session. "
            "Working means an app/command is active and can still receive app-specific input via its session_id. "
            "Prefer an idle/new session for unrelated shell commands. A session is idle when TALK sees a trailing $ or # shell prompt.",
        ]
        for sid, session in self.sessions.items():
            info = self._session_info_with_work(session, current=(sid == self.current_session_id))
            work_hint = info.get("running_work") or {}
            work_suffix = ""
            if work_hint:
                work_suffix = f" | work_status={work_hint.get('status')} | next_check_step={work_hint.get('next_check_step', 0)}"
            lines.append(
                f"- {sid} | current={info['current']} | state={info['state']} | working={info['working']} | active_app={info.get('active_app')} | active_command={info.get('active_command')} | prompt_idle={info.get('prompt_idle')} | continuation_prompt={info.get('continuation_prompt') or '-'} | pid={info['pid']} | cwd={info['cwd']}{work_suffix}"
            )
            tail = session.terminal.read(max(200, min(max_chars_per_session, self.cfg.terminal_context_chars)))
            if tail:
                tail = self._trim_text_middle(tail, max_chars_per_session).replace("\n", "\n    ")
                lines.append(f"  tail:\n    {tail}")
            else:
                lines.append("  tail: <empty>")
        lines.append("[/terminal_sessions]")
        return "\n".join(lines)

    def _session_info_with_work(self, session: TerminalSession, current: bool = False) -> Dict[str, Any]:
        info = session.info(current=current)
        work_hint = self.terminal_work.hint_for_session(session.id)
        if work_hint:
            info["running_work"] = work_hint
            info["next_check_hint"] = work_hint.get("next_check_hint") or ""
            info["next_check_step"] = work_hint.get("next_check_step", 0)
        return info

    def _sessions_payload(self) -> Dict[str, Any]:
        """Return a websocket payload describing all terminal sessions."""
        self._refresh_session_states()
        return {
            "type": "terminal_sessions",
            "current_session_id": self.current_session_id,
            "idle_sessions_available": self.terminal_work.idle_session_ids(self.sessions),
            "parallel_work": self.terminal_work.active_items(),
            "sessions": [
                self._session_info_with_work(session, current=(sid == self.current_session_id))
                for sid, session in self.sessions.items()
            ],
        }

    async def _broadcast_sessions(self) -> None:
        """Broadcast the current terminal session list to every connected browser."""
        await self.hub.broadcast(self._sessions_payload())

    async def _send_terminal_snapshot(self, ws: WebSocket, session_id: Optional[str] = None, max_chars: int = 20_000) -> None:
        """Send one terminal session snapshot to a browser websocket."""
        session = self.get_session(session_id)
        if not session:
            await ws.send_json({"type": "terminal_error", "error": f"invalid session_id: {session_id}"})
            return
        await ws.send_json({
            "type": "terminal_snapshot",
            "session_id": session.id,
            "data": session.terminal.read(max_chars),
        })

    async def _broadcast_current_terminal_snapshot(self, max_chars: int = 20_000) -> None:
        """Broadcast a snapshot of the current terminal session to all clients."""
        session = self.get_session()
        if not session:
            return
        await self.hub.broadcast({
            "type": "terminal_snapshot",
            "session_id": session.id,
            "data": session.terminal.read(max_chars),
        })


    def _use_flm_inline_tools(self) -> bool:
        mode = (self.cfg.flm_tools_mode or "auto").strip().lower()
        if mode in {"inline", "text", "raw"}:
            return self.api_provider == "openai"
        if mode in {"native", "openai", "api", "off"}:
            return False
        # Auto-detect the common local FastFlowLM server. This avoids FLM's
        # OpenAI-compatible streaming tool parser swallowing tool calls before
        # the client can execute them.
        base = (self.cfg.base_url or "").lower()
        model = (self.cfg.model or "").lower()
        return self.api_provider == "openai" and ("52625" in base or "fastflow" in base or "flm" in base or "gemma4-it" in model)

    def _base_url_looks_like_ollama(self) -> bool:
        return self.llm.base_url_looks_like_ollama()

    async def emit_agent(self, level: str, data: str, payload: Optional[Any] = None) -> None:
        await self.events.agent_event(level, data, payload)

    async def emit_llm(self, event: str, data: Any) -> None:
        await self.events.llm_event(event, data)

    def _system_prompt_with_root_goal(self) -> str:
        blocks = []
        if getattr(self, "root_goal", None):
            root_block = self.root_goal.system_block()
            if root_block:
                blocks.append(root_block)
        if getattr(self, "task_strategy", None):
            strategy_block = self.task_strategy.system_block()
            if strategy_block:
                blocks.append(strategy_block)
        if not blocks:
            return PromptRegistry.system_prompt()
        return PromptRegistry.system_prompt().rstrip() + "\n\n" + "\n\n".join(blocks)

    def _current_control_step(self, fallback: int = 0) -> int:
        if self.current_llm_stream_step is not None:
            return int(self.current_llm_stream_step)
        if getattr(self, "current_agent_step", 0):
            return int(self.current_agent_step)
        return int(fallback or 0)

    async def _register_control_directive(self, source: str, text: str, step: int, reason: str = "") -> Optional[Dict[str, Any]]:
        try:
            directive = self.control_directives.register(source, text, step, reason=reason)
        except Exception as exc:
            await self.emit_llm("control_directive_failed", {"source": source, "error": repr(exc)})
            return None
        await self.emit_llm("control_directive_registered", directive)
        await self.hub.broadcast(self._status_payload())
        return directive

    async def _expire_control_directives(self, step: int) -> None:
        expired = self.control_directives.expire_old(step)
        for directive in expired:
            await self.emit_llm("control_directive_expired", directive)
        if expired:
            await self.hub.broadcast(self._status_payload())

    async def _consume_control_directive(self, directive_id: str, step: int, reason: str = "") -> Optional[Dict[str, Any]]:
        directive = self.control_directives.mark_consumed(directive_id, step, reason=reason)
        if directive:
            await self.emit_llm("control_directive_consumed", directive)
            await self.hub.broadcast(self._status_payload())
        return directive

    def _supervisor_memory_limits(self) -> Tuple[int, float]:
        if self.control_mode == "fast":
            return 1, 0.85
        if self.control_mode == "strict":
            return 5, 0.65
        return 3, 0.75

    def _control_directive_message(self, step: int) -> Optional[Dict[str, str]]:
        block = self.control_directives.prompt_block(step)
        if not block:
            return None
        return {
            "role": "user",
            "content": (
                "This is not a new human chat message; it is a high-priority runtime control directive. "
                "Follow human directives over your previous plan, and treat supervisor directives as advisory pivots.\n"
                f"{block}"
            ),
        }

    def _parallel_work_context_message(self, step: int) -> Optional[Dict[str, str]]:
        self.terminal_work.refresh_from_sessions(self.sessions, step)
        block = self.terminal_work.prompt_block(self.sessions, step, self.control_mode)
        if not block:
            return None
        return {
            "role": "user",
            "content": (
                "This is not a new human command; it is runtime scheduling guidance for multi-terminal work. "
                "Use it to avoid wasting steps on repeated polling and to keep independent work moving in idle/new sessions.\n"
                f"{block}"
            ),
        }

    async def _apply_supervisor_decision(self, decision: Dict[str, Any], step: int) -> None:
        await self._apply_supervisor_memory_candidates(decision.get("memory_candidates") or [], step)
        action = str(decision.get("decision") or "no_action")
        reason = str(decision.get("reason") or f"supervisor_{action}")
        directive_text = str(decision.get("directive") or "").strip()
        directive_id = str(decision.get("source_directive_id") or "").strip()
        if action == "mark_consumed":
            if not directive_id:
                active = self.control_directives.active_directives(current_step=step)
                directive_id = str(active[0].get("id") or "") if len(active) == 1 else ""
            if directive_id:
                await self._consume_control_directive(directive_id, step, reason=reason)
            return
        if action in {"add_directive", "replace_directive"} and directive_text:
            await self._register_control_directive("supervisor", directive_text, step, reason=reason)

    async def _defer_supervisor_decision(self, decision: Dict[str, Any], step: int, trigger: str, generation: int) -> None:
        queued = {
            "step": step,
            "trigger": trigger,
            "generation": generation,
            "created_at": time.time(),
            "decision": to_jsonable(decision),
        }
        self.pending_supervisor_decisions.append(queued)
        await self.emit_llm("supervisor_decision_deferred", {
            "step": step,
            "trigger": trigger,
            "decision": str(decision.get("decision") or "no_action"),
            "reason": str(decision.get("reason") or ""),
            "pending_count": len(self.pending_supervisor_decisions),
            "applies": "next_agent_step",
        })

    async def _apply_pending_supervisor_decisions(self, step: int) -> None:
        if not self.pending_supervisor_decisions:
            return
        queued_items: List[Dict[str, Any]] = []
        while self.pending_supervisor_decisions:
            queued_items.append(self.pending_supervisor_decisions.popleft())
        applied = 0
        discarded = 0
        for item in queued_items:
            if int(item.get("generation") or -1) != self.generation:
                discarded += 1
                await self.emit_llm("supervisor_review_discarded", {
                    "step": item.get("step"),
                    "trigger": item.get("trigger"),
                    "reason": "conversation_generation_changed_before_deferred_apply",
                })
                continue
            decision = item.get("decision") if isinstance(item.get("decision"), dict) else {}
            await self.emit_llm("supervisor_decision_applied", {
                "step": step,
                "review_step": item.get("step"),
                "trigger": item.get("trigger"),
                "decision": str(decision.get("decision") or "no_action"),
                "reason": str(decision.get("reason") or ""),
            })
            await self._apply_supervisor_decision(decision, step)
            applied += 1
        if applied or discarded:
            await self.hub.broadcast(self._status_payload())

    async def _review_agent_stop_without_tools(self, step: int, content: str, thinking: str = "") -> bool:
        if not self.supervisor.enabled:
            nudge = self._build_generic_continuation_nudge(content, thinking)
            self.messages.append({"role": "user", "content": nudge})
            await self.emit_llm("agent_stop_without_tools_continued", {
                "step": step,
                "reason": "supervisor_disabled",
                "nudge": nudge,
            })
            return True
        cooldown_remaining = self.supervisor.timeout_cooldown_remaining(step)
        if cooldown_remaining > 0:
            nudge = self._build_generic_continuation_nudge(content, thinking)
            self.messages.append({"role": "user", "content": nudge})
            await self.emit_llm("agent_stop_without_tools_continued", {
                "step": step,
                "reason": "supervisor_timeout_cooldown_active",
                "cooldown_remaining_steps": cooldown_remaining,
                "nudge": nudge,
            })
            return True
        if self.supervisor_task and not self.supervisor_task.done() and self.supervisor_task is not asyncio.current_task():
            self.supervisor_task.cancel("agent_stop_review_superseded")
            try:
                await asyncio.wait_for(self.supervisor_task, timeout=2.0)
            except BaseException:
                pass
            self.supervisor_task = None
            self.supervisor_active_trigger = ""
        trigger = "agent_stop_without_tools"
        self.supervisor_task = asyncio.current_task()
        self.supervisor_active_trigger = trigger
        timeout_seconds = self._parallel_supervisor_timeout_seconds()
        await self.emit_llm("supervisor_stop_review_started", {
            "step": step,
            "trigger": trigger,
            "timeout_seconds": timeout_seconds,
            "content_preview": content[:1200],
            "thinking_preview": thinking[:1200],
        })
        try:
            decision = await asyncio.wait_for(self.supervisor.review(self, step, trigger), timeout=timeout_seconds)
            await self._apply_supervisor_decision(decision, step)
            action = str(decision.get("decision") or "no_action")
            directive = str(decision.get("directive") or "").strip()
            should_continue = action in {"add_directive", "replace_directive", "keep_directive"} or bool(directive)
            await self.emit_llm("supervisor_stop_review_done", {
                "step": step,
                "decision": action,
                "reason": decision.get("reason") or "",
                "directive": directive,
                "will_continue": bool(should_continue),
            })
            await self.hub.broadcast(self._status_payload())
            return bool(should_continue)
        except Exception as exc:
            if isinstance(exc, TimeoutError):
                self.supervisor.record_timeout(step)
            stream_id = self.current_supervisor_stream_id
            if stream_id:
                await self._finish_supervisor_review_stream(
                    stream_id,
                    step,
                    trigger,
                    {
                        "decision": "no_action",
                        "reason": "supervisor_stop_review_failed",
                        "error": repr(exc),
                    },
                    ok=False,
                    finish_reason="timeout" if isinstance(exc, TimeoutError) else "error",
                )
            nudge = self._build_generic_continuation_nudge(content, thinking)
            self.messages.append({"role": "user", "content": nudge})
            await self.emit_llm("supervisor_stop_review_failed", {
                "step": step,
                "error": repr(exc),
                "action": "Continuing with generic no-tool continuation nudge instead of stopping.",
                "nudge": nudge,
            })
            return True
        finally:
            current = asyncio.current_task()
            if self.supervisor_task is current:
                self.supervisor_task = None
                self.supervisor_active_trigger = ""

    async def _apply_supervisor_memory_candidates(self, candidates: Any, step: int) -> None:
        if not self.cfg.memory_enabled or not self.memory:
            return
        if isinstance(candidates, dict):
            candidates = [candidates]
        if not isinstance(candidates, list):
            return
        limit, min_confidence = self._supervisor_memory_limits()
        accepted = 0
        for index, candidate in enumerate(candidates):
            if accepted >= limit:
                break
            if not isinstance(candidate, dict):
                await self.emit_llm("supervisor_memory_candidate_rejected", {
                    "step": step,
                    "index": index,
                    "reason": "candidate_not_object",
                    "candidate": to_jsonable(candidate),
                })
                continue
            key = self.memory._normalize_key(candidate.get("key"))
            value = self.memory._clean_text(candidate.get("value") or "", limit=1000)
            confidence = self.memory._clamp_confidence(candidate.get("confidence", 0.0))
            if confidence < min_confidence:
                await self.emit_llm("supervisor_memory_candidate_rejected", {
                    "step": step,
                    "key": key,
                    "reason": "confidence_below_threshold",
                    "confidence": confidence,
                    "min_confidence": min_confidence,
                })
                continue
            if not key or not value:
                await self.emit_llm("supervisor_memory_candidate_rejected", {
                    "step": step,
                    "key": key,
                    "reason": "missing_key_or_value",
                })
                continue
            result = self.memory.save_variable(
                key=key,
                value=value,
                kind=candidate.get("kind", "fact"),
                tags=candidate.get("tags", []),
                importance=candidate.get("importance", 3),
                confidence=confidence,
                source="supervisor",
            )
            event = "supervisor_memory_candidate_deduped" if result.get("ok") and result.get("deduped") else "supervisor_memory_candidate_saved"
            if not result.get("ok"):
                event = "supervisor_memory_candidate_rejected"
            await self.emit_llm(event, {
                "step": step,
                "key": key,
                "kind": self.memory._normalize_kind(candidate.get("kind", "fact")),
                "confidence": confidence,
                "reason": candidate.get("reason", ""),
                "result": to_jsonable(result),
            })
            if result.get("ok"):
                accepted += 1
        if accepted:
            await self.hub.broadcast(self._status_payload())

    async def _maybe_run_supervisor(self, step: int, trigger: str = "periodic", force: bool = False, background: bool = True) -> None:
        if not self.supervisor.enabled:
            self.supervisor_pending_reasons.clear()
            return
        should_run = bool(
            force
            or self.supervisor_pending_reasons
            or self.supervisor.should_review_periodic(step, interval_steps=self._effective_supervisor_interval_steps())
        )
        if not should_run:
            return
        cooldown_remaining = self.supervisor.timeout_cooldown_remaining(step)
        if cooldown_remaining > 0:
            pending_reasons = list(self.supervisor_pending_reasons)
            self.supervisor_pending_reasons.clear()
            if force or pending_reasons:
                await self.emit_llm("supervisor_review_skipped", {
                    "step": step,
                    "trigger": trigger,
                    "pending_reasons": pending_reasons,
                    "reason": "timeout_cooldown_active",
                    "cooldown_remaining_steps": cooldown_remaining,
                })
            return
        reasons = [trigger] + list(self.supervisor_pending_reasons)
        self.supervisor_pending_reasons.clear()
        joined_trigger = ",".join(dict.fromkeys(str(r) for r in reasons if r))[:500]
        if self.supervisor_task and not self.supervisor_task.done():
            if joined_trigger:
                self.supervisor_pending_reasons.append(joined_trigger)
            await self.emit_llm("supervisor_review_deferred", {
                "step": step,
                "trigger": joined_trigger or trigger,
                "active_trigger": self.supervisor_active_trigger,
                "reason": "supervisor_review_already_running",
            })
            return
        self.supervisor_active_trigger = joined_trigger or trigger
        if background:
            delay_seconds = self._parallel_supervisor_start_delay_seconds()
            timeout_seconds = self._parallel_supervisor_timeout_seconds()
            self.supervisor_task = asyncio.create_task(
                self._run_supervisor_review_delayed(step, self.supervisor_active_trigger, self.generation, delay_seconds=delay_seconds)
            )
            await self.emit_llm("supervisor_parallel_review_scheduled", {
                "step": step,
                "trigger": self.supervisor_active_trigger,
                "delay_seconds": delay_seconds,
                "timeout_seconds": timeout_seconds,
                "reason": "letting_main_agent_stream_open_first",
            })
        else:
            # Do not open the main assistant stream while an auxiliary supervisor
            # generation is using the same local backend. Running it inline keeps
            # the UI honest: the panel shows the supervisor stream first, then the
            # assistant stream starts only when the review is finished.
            self.supervisor_task = asyncio.current_task()
            await self.emit_llm("supervisor_review_inline", {
                "step": step,
                "trigger": self.supervisor_active_trigger,
                "reason": "running_before_main_stream_to_avoid_hidden_parallel_generation",
            })
            await self._run_supervisor_review_background(step, self.supervisor_active_trigger, self.generation, defer_decision=False)
        await self.hub.broadcast(self._status_payload())

    async def _run_supervisor_review_delayed(self, step: int, trigger: str, generation: int, delay_seconds: float = 0.0) -> None:
        try:
            delay = max(0.0, float(delay_seconds or 0.0))
            if delay > 0:
                await asyncio.sleep(delay)
            if generation != self.generation:
                await self.emit_llm("supervisor_review_discarded", {
                    "step": step,
                    "trigger": trigger,
                    "reason": "conversation_generation_changed_before_parallel_start",
                })
                return
            if self.finished or self.pause_requested:
                await self.emit_llm("supervisor_review_skipped", {
                    "step": step,
                    "trigger": trigger,
                    "reason": "agent_not_active_before_parallel_start",
                })
                return
            await self.emit_llm("supervisor_parallel_review_starting", {
                "step": step,
                "trigger": trigger,
                "timeout_seconds": self._parallel_supervisor_timeout_seconds(),
            })
            await self._run_supervisor_review_background(step, trigger, generation, defer_decision=True)
        except asyncio.CancelledError:
            self._uncancel_current_task()
            await self.emit_llm("supervisor_review_skipped", {
                "step": step,
                "trigger": trigger,
                "reason": "parallel_review_cancelled_before_start",
            })
        finally:
            current = asyncio.current_task()
            if self.supervisor_task is current:
                self.supervisor_task = None
                self.supervisor_active_trigger = ""
            await self.hub.broadcast(self._status_payload())

    async def _run_supervisor_review_background(self, step: int, trigger: str, generation: int, defer_decision: bool = False) -> None:
        try:
            if defer_decision:
                decision = await asyncio.wait_for(
                    self.supervisor.review(self, step, trigger or "periodic"),
                    timeout=self._parallel_supervisor_timeout_seconds(),
                )
            else:
                decision = await self.supervisor.review(self, step, trigger or "periodic")
            if generation != self.generation:
                await self.emit_llm("supervisor_review_discarded", {
                    "step": step,
                    "trigger": trigger,
                    "reason": "conversation_generation_changed",
                })
                return
            if defer_decision:
                if self.finished:
                    await self.emit_llm("supervisor_review_discarded", {
                        "step": step,
                        "trigger": trigger,
                        "reason": "agent_finished_before_deferred_apply",
                    })
                    return
                await self._defer_supervisor_decision(decision, step, trigger, generation)
                return
            await self._apply_supervisor_decision(decision, step)
        except asyncio.CancelledError:
            self._uncancel_current_task()
            reason = "pause_requested" if self.pause_requested else "skip_requested" if self.skip_supervisor_requested else "cancelled"
            stream_id = self.current_supervisor_stream_id
            payload = {
                "step": step,
                "trigger": trigger,
                "reason": reason,
                "skipped_by_user": bool(reason in {"pause_requested", "skip_requested"}),
                "partial_stream_discarded_from_history": True,
            }
            await self.emit_llm("supervisor_review_skipped", payload)
            if stream_id:
                await self._finish_supervisor_review_stream(
                    stream_id,
                    step,
                    trigger,
                    {"decision": "no_action", "reason": reason, "skipped_by_user": payload["skipped_by_user"]},
                    ok=True,
                    finish_reason="skipped" if payload["skipped_by_user"] else "cancelled",
                )
            if self.pause_requested:
                self.paused = True
                await self.emit_llm("agent_paused", {"source": "supervisor_cancel", "reason": reason})
            return
        except TimeoutError as exc:
            self.supervisor.record_timeout(step)
            await self.emit_llm("supervisor_timeout", {
                "step": step,
                "trigger": trigger,
                "error": repr(exc),
                "timeout_seconds": self.supervisor.timeout_seconds,
                "cooldown_steps": self.supervisor.timeout_cooldown_steps,
                "next_review_after_step": step + self.supervisor.timeout_cooldown_steps,
                "action": "Supervisor review timed out and was ignored; the main agent continues without waiting.",
            })
            stream_id = self.current_supervisor_stream_id
            if stream_id:
                await self._finish_supervisor_review_stream(
                    stream_id,
                    step,
                    trigger,
                    {"decision": "no_action", "reason": "supervisor_timeout", "timeout_seconds": self._parallel_supervisor_timeout_seconds() if defer_decision else self.supervisor.timeout_seconds},
                    ok=False,
                    finish_reason="timeout",
                )
        except Exception as exc:
            self.supervisor.last_failure_at = time.time()
            await self.emit_llm("supervisor_failed", {
                "step": step,
                "trigger": trigger,
                "error": repr(exc),
                "traceback": traceback.format_exc()[-2000:],
            })
        finally:
            current = asyncio.current_task()
            if self.supervisor_task is current:
                self.supervisor_task = None
                self.supervisor_active_trigger = ""
            await self.hub.broadcast(self._status_payload())

    def _root_goal_history_stub(self) -> str:
        payload = self.root_goal.payload(include_summary=True)
        status = payload.get("status") or "empty"
        chars = payload.get("goal_summary_chars") or 0
        return (
            "[root_user_task_registered]\n"
            "The full initial user task is stored outside normal chat history and is represented in the system root_user_goal capsule. "
            f"Root goal status: {status}; summary chars: {chars}.\n"
            "[/root_user_task_registered]"
        )

    async def _define_root_goal_from_start_task(self, text: str, source: str) -> None:
        payload = self.root_goal.start(text, source)
        await self.emit_llm("root_goal_generation_started", payload)
        generation_id = self.root_goal.generation_id
        asyncio.create_task(self._generate_root_goal_summary_task(text, source, generation_id))
        strategy_payload = self.task_strategy.start(text, source, generation_id)
        await self.emit_llm("task_strategy_generation_started", strategy_payload)
        await self.emit_llm("task_strategy_generation_delta", {
            "source": source,
            "root_goal_generation_id": generation_id,
            "text": "Generating neutral task strategy sketch from the root goal...",
        })
        asyncio.create_task(self._generate_task_strategy_task(text, source, generation_id))

    async def _generate_root_goal_summary_task(self, text: str, source: str, generation_id: int) -> None:
        try:
            summary = await self._generate_root_goal_summary(text)
            if self.root_goal.mark_ready(summary, generation_id):
                await self.emit_llm("root_goal_generation_done", self.root_goal.payload(include_summary=True))
            else:
                await self.emit_llm("root_goal_generation_failed", {
                    "source": source,
                    "generation_id": generation_id,
                    "error": "Root goal generation result was stale or empty.",
                })
        except Exception as exc:
            logging.exception("Root goal summary generation failed")
            if self.root_goal.mark_fallback(repr(exc), generation_id):
                await self.emit_llm("root_goal_generation_failed", {
                    "source": source,
                    "generation_id": generation_id,
                    "error": repr(exc),
                })
                await self.emit_llm("root_goal_fallback_used", self.root_goal.payload(include_summary=True))

    async def _generate_task_strategy_task(self, text: str, source: str, root_goal_generation_id: int) -> None:
        try:
            summary = await self._generate_task_strategy(text)
            if self.task_strategy.mark_ready(summary, root_goal_generation_id):
                await self.emit_llm("task_strategy_generation_done", self.task_strategy.payload(include_summary=True))
            else:
                await self.emit_llm("task_strategy_generation_failed", {
                    "source": source,
                    "root_goal_generation_id": root_goal_generation_id,
                    "error": "Task strategy generation result was stale or empty.",
                })
        except Exception as exc:
            logging.exception("Task strategy generation failed")
            if self.task_strategy.mark_fallback(repr(exc), root_goal_generation_id):
                await self.emit_llm("task_strategy_generation_failed", {
                    "source": source,
                    "root_goal_generation_id": root_goal_generation_id,
                    "error": repr(exc),
                })
                await self.emit_llm("task_strategy_fallback_used", self.task_strategy.payload(include_summary=True))
        finally:
            await self.hub.broadcast(self._status_payload())

    def _root_goal_summary_messages(self, text: str) -> List[Dict[str, Any]]:
        return PromptRegistry.root_goal_summary_messages(text)

    def _task_strategy_messages(self, text: str) -> List[Dict[str, Any]]:
        root_summary = self.root_goal.goal_summary or self.root_goal.fallback_summary(text)
        return PromptRegistry.task_strategy_messages(text, root_summary)

    @staticmethod
    def _chat_completion_content(response: Any) -> str:
        return LLMRuntime.chat_completion_content(response)

    async def _generate_root_goal_summary(self, text: str) -> str:
        messages = self._root_goal_summary_messages(text)
        raw_summary = await self.llm.complete(messages, LLMRequestOptions(
            purpose="root_goal",
            stream=False,
            temperature=0,
            timeout=None,
        ))
        summary = RootGoalManager.clean_summary(raw_summary, self.root_goal.max_summary_chars)
        if not summary:
            raise RuntimeError("root goal summarizer returned empty content")
        return summary

    async def _generate_root_goal_summary_ollama_native(self, messages: List[Dict[str, Any]]) -> str:
        summary = await self.llm.complete(messages, LLMRequestOptions(purpose="root_goal", stream=False, temperature=0, timeout=None))
        cleaned = RootGoalManager.clean_summary(summary, self.root_goal.max_summary_chars)
        if not cleaned:
            raise RuntimeError("root goal summarizer returned empty content")
        return cleaned

    async def _generate_task_strategy(self, text: str) -> str:
        messages = self._task_strategy_messages(text)
        raw_summary = await self.llm.complete(messages, LLMRequestOptions(
            purpose="task_strategy",
            stream=False,
            temperature=0,
            timeout=None,
        ))
        summary = RootGoalManager.clean_summary(raw_summary, self.task_strategy.max_summary_chars)
        if not summary:
            raise RuntimeError("task strategy generator returned empty content")
        return summary

    async def _generate_task_strategy_ollama_native(self, messages: List[Dict[str, Any]]) -> str:
        summary = await self.llm.complete(messages, LLMRequestOptions(purpose="task_strategy", stream=False, temperature=0, timeout=None))
        cleaned = RootGoalManager.clean_summary(summary, self.task_strategy.max_summary_chars)
        if not cleaned:
            raise RuntimeError("task strategy generator returned empty content")
        return cleaned

    async def reset_conversation(self) -> None:
        self.agent_state.reset_conversation_state()
        if self.supervisor_task and not self.supervisor_task.done():
            self.supervisor_task.cancel("conversation_reset")
        self.supervisor_task = None
        self.supervisor_active_trigger = ""
        self.pending_supervisor_decisions.clear()
        self.supervisor.last_review_step = 0
        self.supervisor.last_decision = {}
        self.supervisor.last_failure_at = None
        memory_count = self.memory.list_recent(1).get("total_memories", 0) if self.memory else 0
        payload = {"generation": self.generation, "message": "The LLM context has been cleared. The terminal and session memory remain unchanged.", "session_memory_items": memory_count}
        self.convo_log.write("conversation_cleared", payload)
        await self.hub.clear_llm_history()
        await self.hub.emit_llm("conversation_cleared", payload)

    def _terminal_context_block(self, max_chars: Optional[int] = None) -> str:
        limit = self.cfg.terminal_context_chars if max_chars is None else max(100, int(max_chars))
        # Include all managed sessions so the model is aware of parallel terminal state.
        if getattr(self, "sessions", None):
            self.terminal_work.refresh_from_sessions(self.sessions, self._current_control_step())
            return self._sessions_context_block(max_chars_per_session=max(300, min(limit, 2000)))
        text = self.terminal.read(limit)
        if not text:
            return "[terminal_snapshot]\nThe terminal does not have visible output yet.\n[/terminal_snapshot]"
        return f"[terminal_snapshot: last {min(len(text), limit)} characters of the visible terminal]\n{text}\n[/terminal_snapshot]"

    def _terminal_context_message(self, emergency: bool = False) -> Dict[str, str]:
        # In emergency mode keep only a small terminal tail; large terminal snapshots are
        # a common cause of context-length failures after verbose commands.
        max_chars = min(self.cfg.terminal_context_chars, 1500) if emergency else self.cfg.terminal_context_chars
        return {
            "role": "user",
            "content": (
                "[auto_terminal_snapshot]\n"
                "This is not a new command from the human; it is the current managed terminal context across all sessions. "
                "You can also see manual keystrokes/commands entered by the human and terminal outputs. "
                "If the state may be incomplete or the task concerns the terminal, use terminal_read with the relevant session_id. Use terminal_list_sessions when choosing where to run work and to see each session's state, active_app, active_command, and any running_work/next_check_hint. A Working session can still be used to interact with its active app; use idle/new sessions for unrelated shell commands and do not repeatedly poll Working sessions that have no new signal. If you need to locate files or references, use file_search. If you need file contents, use file_read with an optional line range.\n"
                f"{self._terminal_context_block(max_chars=max_chars)}\n"
                "[/auto_terminal_snapshot]"
            ),
        }

    def _memory_query_text(self) -> str:
        parts: List[str] = []
        for msg in reversed(self.messages[-10:]):
            role = msg.get("role")
            content = msg.get("content")
            if role in {"user", "assistant", "tool"} and isinstance(content, str) and content.strip():
                parts.append(content.strip())
            if sum(len(p) for p in parts) > 3000:
                break
        terminal_tail = self.terminal.read(min(1000, self.cfg.terminal_context_chars))
        if terminal_tail:
            parts.append(terminal_tail)
        return "\n".join(reversed(parts))[-4000:]

    def _memory_variable_context_settings(self) -> Tuple[int, Set[str], bool]:
        if self.control_mode == "fast":
            return max(4, min(self.cfg.memory_context_items, 8)), {"fact", "state", "decision", "progress"}, False
        if self.control_mode == "strict":
            return max(12, self.cfg.memory_context_items * 3), {"fact", "state", "action", "decision", "failure", "blocker", "progress"}, True
        return max(8, self.cfg.memory_context_items * 2), {"fact", "state", "decision", "failure", "blocker", "progress"}, False

    def _memory_context_message(self) -> Optional[Dict[str, str]]:
        if not self.cfg.memory_enabled or not self.memory:
            return None
        variable_limit, variable_kinds, strict_memory = self._memory_variable_context_settings()
        block = self.memory.unified_context_block(
            self._memory_query_text(),
            max_items=self.cfg.memory_context_items,
            variable_max_items=variable_limit,
            variable_kinds=variable_kinds,
            strict=strict_memory,
        )
        if not block:
            return None
        return {
            "role": "user",
            "content": (
                "[auto_session_memory]\n"
                "This is not a new command from the human; it is the unified retrieved session memory. "
                "State variables and RAG notes are one shared memory store for the main agent and supervisor.\n"
                + block + "\n"
                "[/auto_session_memory]"
            ),
        }

    def _build_request_messages(self, emergency: bool = False) -> List[Dict[str, Any]]:
        out = self._compacted_history_for_request(emergency=emergency)
        system_prompt = self._system_prompt_with_root_goal()
        if out and out[0].get("role") == "system":
            out[0] = {**out[0], "content": system_prompt}
        else:
            out.insert(0, {"role": "system", "content": system_prompt})
        if self._use_flm_inline_tools():
            # Keep the original system prompt intact, but add a provider-specific
            # transport instruction so FLM does not swallow tool calls internally.
            out.insert(1 if out and out[0].get("role") == "system" else 0, {"role": "system", "content": PromptRegistry.flm_inline_tool_prompt()})
        memory_message = self._memory_context_message()
        if memory_message:
            out.append(memory_message)
        directive_message = self._control_directive_message(step=self._current_control_step())
        if directive_message:
            out.append(directive_message)
        parallel_work_message = self._parallel_work_context_message(step=self._current_control_step())
        if parallel_work_message:
            out.append(parallel_work_message)
        out.append(self._terminal_context_message(emergency=emergency))
        fitted = self._fit_request_messages(out, emergency=emergency)
        return self._sanitize_tool_call_sequence_for_request(fitted, emergency=emergency)

    @staticmethod
    def _message_chars(message: Dict[str, Any]) -> int:
        try:
            return len(json.dumps(message, ensure_ascii=False, default=str))
        except Exception:
            return len(str(message))

    @classmethod
    def _messages_chars(cls, messages: List[Dict[str, Any]]) -> int:
        return sum(cls._message_chars(m) for m in messages)

    @staticmethod
    def _estimate_tokens_from_chars(chars: int) -> int:
        return max(1, int(round(max(0, int(chars)) / 4))) if chars > 0 else 0

    @staticmethod
    def _trim_text_middle(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        max_chars = max(200, int(max_chars))
        head = max_chars // 3
        tail = max_chars - head - 80
        omitted = len(text) - head - max(0, tail)
        return text[:head] + f"\n...[truncated {omitted} chars for request budget]...\n" + text[-max(0, tail):]

    def _trim_large_strings(self, value: Any, max_chars: int) -> Tuple[Any, int]:
        if isinstance(value, str):
            if len(value) > max_chars:
                return self._trim_text_middle(value, max_chars), 1
            return value, 0
        if isinstance(value, list):
            changed = 0
            out = []
            for item in value:
                trimmed, n = self._trim_large_strings(item, max_chars)
                changed += n
                out.append(trimmed)
            return out, changed
        if isinstance(value, dict):
            changed = 0
            out: Dict[str, Any] = {}
            for key, item in value.items():
                # Tool outputs and terminal snapshots are useful mostly near the tail,
                # but keep a small head too for command/error context.
                per_key_limit = max_chars
                if str(key) in {"text", "terminal_output_after_delay", "terminal_snapshot_after_delay", "stdout", "stderr"}:
                    per_key_limit = max(800, max_chars)
                trimmed, n = self._trim_large_strings(item, per_key_limit)
                changed += n
                out[key] = trimmed
            if changed:
                out.setdefault("_request_truncated", True)
                out.setdefault("_request_truncated_note", "Large strings were shortened only in the copy sent to the model; full logs remain on disk/UI.")
            return out, changed
        return value, 0

    def _copy_message_for_request(self, message: Dict[str, Any], emergency: bool = False) -> Dict[str, Any]:
        out = dict(message)
        content = out.get("content")
        if not isinstance(content, str):
            return out
        role = str(out.get("role") or "")
        tool_limit = min(self.cfg.compact_tool_result_chars, 1000) if emergency else self.cfg.compact_tool_result_chars
        generic_limit = 2500 if emergency else max(4000, min(12000, self.cfg.max_request_chars // 6))
        if role == "tool":
            try:
                parsed = json.loads(content)
                trimmed, changed = self._trim_large_strings(parsed, max(500, tool_limit))
                if changed:
                    out["content"] = json.dumps(trimmed, ensure_ascii=False)
                elif len(content) > tool_limit * 2:
                    out["content"] = json.dumps({
                        "ok": True,
                        "_request_truncated": True,
                        "text_tail": self._trim_text_middle(content, tool_limit),
                    }, ensure_ascii=False)
            except Exception:
                if len(content) > tool_limit:
                    out["content"] = self._trim_text_middle(content, tool_limit)
            return out
        if role != "system" and len(content) > generic_limit:
            out["content"] = self._trim_text_middle(content, generic_limit)
        return out

    @staticmethod
    def _tool_call_id(tc: Dict[str, Any], fallback: str = "") -> str:
        return str((tc or {}).get("id") or fallback or "")

    @staticmethod
    def _tool_call_name(tc: Dict[str, Any]) -> str:
        fn = (tc or {}).get("function") or {}
        return str(fn.get("name") or "unknown_tool")

    def _ensure_tool_call_ids(self, tool_calls: List[Dict[str, Any]], step: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls or []):
            item = to_jsonable(tc)
            if not isinstance(item, dict):
                continue
            item = dict(item)
            if not item.get("id"):
                item["id"] = f"call_repaired_{step}_{int(time.time() * 1000)}_{idx}"
                self.convo_log.write("tool_call_id_repaired", {
                    "step": step,
                    "index": idx,
                    "generated_tool_call_id": item["id"],
                    "tool_name": self._tool_call_name(item),
                })
            item.setdefault("type", "function")
            fn = item.get("function")
            if not isinstance(fn, dict):
                fn = {}
            else:
                fn = dict(fn)
            if "arguments" in fn and not isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.dumps(to_jsonable(fn.get("arguments") or {}), ensure_ascii=False, default=str)
            item["function"] = fn
            out.append(item)
        return out

    @staticmethod
    def _synthetic_tool_result_content(reason: str, tool_name: str) -> str:
        return json.dumps({
            "ok": False,
            "error_code": "tool_call_not_executed",
            "error": f"Runtime did not execute this queued tool call: {reason}",
            "tool_name": tool_name,
            "retryable": True,
            "synthetic_tool_result": True,
        }, ensure_ascii=False)

    def _sanitize_tool_call_sequence_for_request(self, messages: List[Dict[str, Any]], emergency: bool = False) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        repairs: List[Dict[str, Any]] = []
        i = 0
        while i < len(messages):
            msg = dict(messages[i])
            role = str(msg.get("role") or "")
            if role == "tool":
                repairs.append({
                    "kind": "orphan_tool_message_converted",
                    "tool_call_id": msg.get("tool_call_id"),
                })
                content = self._trim_text_middle(self._ollama_content_text(msg.get("content")), 1200 if not emergency else 500)
                out.append({
                    "role": "user",
                    "content": f"[orphan_tool_result]\nA tool result was found without a directly preceding assistant tool_call, so it was converted to text for request compatibility.\n{content}\n[/orphan_tool_result]",
                })
                i += 1
                continue

            if role == "assistant" and msg.get("tool_calls"):
                normalized_calls = self._ensure_tool_call_ids(to_jsonable(msg.get("tool_calls") or []), step=0)
                msg["tool_calls"] = normalized_calls
                if msg.get("content") is None:
                    msg["content"] = None
                out.append(msg)
                expected = [self._tool_call_id(tc) for tc in normalized_calls if self._tool_call_id(tc)]
                seen: Set[str] = set()
                j = i + 1
                while j < len(messages) and str(messages[j].get("role") or "") == "tool":
                    tool_msg = dict(messages[j])
                    tid = str(tool_msg.get("tool_call_id") or "")
                    if tid in expected and tid not in seen:
                        seen.add(tid)
                        out.append(tool_msg)
                    else:
                        repairs.append({
                            "kind": "unmatched_tool_message_omitted",
                            "tool_call_id": tid,
                            "after_assistant_index": i,
                        })
                    j += 1
                for tc in normalized_calls:
                    call_id = self._tool_call_id(tc)
                    if call_id and call_id not in seen:
                        repairs.append({
                            "kind": "missing_tool_result_synthesized",
                            "tool_call_id": call_id,
                            "tool_name": self._tool_call_name(tc),
                            "after_assistant_index": i,
                        })
                        out.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": self._synthetic_tool_result_content("request history had an assistant tool_call without a matching tool response", self._tool_call_name(tc)),
                        })
                i = j
                continue

            out.append(msg)
            i += 1

        if repairs:
            self.convo_log.write("tool_history_sequence_repaired", {
                "repairs": repairs,
                "message_count_before": len(messages),
                "message_count_after": len(out),
                "emergency": emergency,
            })
        return out

    def _safe_recent_suffix(self, history: List[Dict[str, Any]], keep_count: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        if keep_count <= 0 or len(history) <= keep_count:
            return [], history
        start = max(0, len(history) - keep_count)
        # Do not start a retained suffix with orphaned tool results.
        while start < len(history) and history[start].get("role") == "tool":
            start += 1
        return history[:start], history[start:]

    def _compaction_summary_message(self, omitted: List[Dict[str, Any]], emergency: bool = False) -> Optional[Dict[str, str]]:
        if not omitted:
            return None
        role_counts: Dict[str, int] = {}
        last_user: List[str] = []
        tools: List[str] = []
        for msg in omitted:
            role = str(msg.get("role") or "unknown")
            role_counts[role] = role_counts.get(role, 0) + 1
            content = msg.get("content")
            if role == "user" and isinstance(content, str) and content.strip():
                last_user.append(content.strip())
            if role == "assistant":
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = fn.get("name")
                    if name:
                        tools.append(str(name))
        recent_user_lines = []
        for text in last_user[-3:]:
            recent_user_lines.append("- " + self._trim_text_middle(text, 500).replace("\n", " "))
        tool_lines = ", ".join(tools[-12:]) if tools else "none recorded"
        max_summary = 1800 if emergency else 3500
        content = (
            "[conversation_compacted]\n"
            "Older conversation messages were omitted to stay within the model context window. "
            "Do not assume omitted terminal output or file contents are still visible; use terminal_read, file_search, file_read, or memory_search if needed.\n"
            f"Omitted messages: {len(omitted)}; role counts: {role_counts}.\n"
            f"Recent omitted user requests:\n" + ("\n".join(recent_user_lines) if recent_user_lines else "- none") + "\n"
            f"Recent omitted tool calls: {tool_lines}.\n"
            "[/conversation_compacted]"
        )
        return {"role": "user", "content": self._trim_text_middle(content, max_summary)}

    def _compacted_history_for_request(self, emergency: bool = False) -> List[Dict[str, Any]]:
        if not self.messages:
            return []
        system = self._copy_message_for_request(self.messages[0], emergency=emergency)
        history = self.messages[1:]
        keep = 8 if emergency else max(4, self.cfg.compact_keep_recent_messages)
        base_chars = self._messages_chars(self.messages)
        should_compact = emergency or len(history) > keep or base_chars > int(self.cfg.max_request_chars * 0.75)
        if not should_compact:
            return [self._copy_message_for_request(m, emergency=emergency) for m in self.messages]
        omitted, recent = self._safe_recent_suffix(history, keep)
        out: List[Dict[str, Any]] = [system]
        summary = self._compaction_summary_message(omitted, emergency=emergency)
        if summary:
            out.append(summary)
        out.extend(self._copy_message_for_request(m, emergency=emergency) for m in recent)
        return out

    def _fit_request_messages(self, messages: List[Dict[str, Any]], emergency: bool = False) -> List[Dict[str, Any]]:
        budget = max(8000, self.cfg.max_request_chars // 2) if emergency else max(8000, self.cfg.max_request_chars)
        if self._messages_chars(messages) <= budget:
            return messages
        # Second-pass shrinking: this is still only the outgoing request copy.
        out: List[Dict[str, Any]] = []
        per_message = 1200 if emergency else 2400
        for msg in messages:
            m = dict(msg)
            content = m.get("content")
            if isinstance(content, str) and m.get("role") != "system" and len(content) > per_message:
                m["content"] = self._trim_text_middle(content, per_message)
            out.append(m)
        if self._messages_chars(out) <= budget:
            return out
        # Last resort: keep system, compaction summary, and the newest non-auto messages.
        system = out[0:1]
        autos: List[Dict[str, Any]] = []
        non_auto: List[Dict[str, Any]] = []
        for m in out[1:]:
            content = m.get("content")
            if isinstance(content, str) and content.startswith("[auto_"):
                autos.append(m)
            else:
                non_auto.append(m)
        recent = non_auto[-6:]
        while recent and recent[0].get("role") == "tool":
            recent = recent[1:]
        kept: List[Dict[str, Any]] = system + recent + autos[-2:]
        while len(kept) > 2 and self._messages_chars(kept) > budget:
            del kept[1]
            while len(kept) > 1 and kept[1].get("role") == "tool":
                del kept[1]
        return kept

    @staticmethod
    def _is_context_length_error(exc: BaseException) -> bool:
        text = repr(exc).lower()
        return any(marker in text for marker in (
            "max length reached",
            "maximum context",
            "context length",
            "maximum length",
            "too many tokens",
        ))

    @classmethod
    def _is_transient_llm_error(cls, exc: BaseException) -> bool:
        """Return True for temporary transport/backend failures that should not stop the agent.

        The OpenAI/httpx/httpcore exception classes vary across versions, so this
        deliberately checks the exception chain and class names instead of relying
        on optional imports. Context-length errors are excluded because they need
        emergency compaction, not ordinary retry.
        """
        if cls._is_context_length_error(exc):
            return False
        seen: Set[int] = set()
        cur: Optional[BaseException] = exc
        markers = (
            "readtimeout",
            "writetimeout",
            "connecttimeout",
            "pooltimeout",
            "timeout",
            "timed out",
            "api connection",
            "apiconnectionerror",
            "apitimeouterror",
            "connection reset",
            "connection aborted",
            "connection refused",
            "server disconnected",
            "remote protocol",
            "broken pipe",
            "temporarily unavailable",
            "bad gateway",
            "service unavailable",
            "gateway timeout",
            " 502",
            " 503",
            " 504",
        )
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            name = type(cur).__name__.lower()
            text = f"{name}: {cur!r}".lower()
            if any(marker in text for marker in markers):
                return True
            cur = cur.__cause__ or cur.__context__
        return False

    @staticmethod
    def _is_tool_call_argument_request_error(exc: BaseException) -> bool:
        text = LLMRuntime.llm_error_text(exc if isinstance(exc, Exception) else Exception(repr(exc))).lower()
        if not text:
            text = repr(exc).lower()
        markers = (
            "invalid tool call arguments",
            "invalid tool calls arguments",
            "invalid function call arguments",
            "tool call arguments",
            "function call arguments",
        )
        return any(marker in text for marker in markers)

    def _repair_historical_tool_call_arguments(self) -> int:
        repaired = 0
        for msg in self.messages:
            if not isinstance(msg, dict) or not msg.get("tool_calls"):
                continue
            before = json.dumps(to_jsonable(msg.get("tool_calls")), ensure_ascii=False, sort_keys=True, default=str)
            sanitized = LLMRuntime._sanitize_openai_tool_calls_for_request(msg.get("tool_calls"))
            if not sanitized:
                continue
            after = json.dumps(to_jsonable(sanitized), ensure_ascii=False, sort_keys=True, default=str)
            if after != before:
                msg["tool_calls"] = sanitized
                repaired += 1
        return repaired

    def _flatten_historical_tool_messages_for_backend_retry(self) -> int:
        flattened = 0
        new_messages: List[Dict[str, Any]] = []
        for msg in self.messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            if role == "assistant" and msg.get("tool_calls"):
                sanitized = LLMRuntime._sanitize_openai_tool_calls_for_request(msg.get("tool_calls"))
                content_parts: List[str] = []
                if msg.get("content"):
                    content_parts.append(str(msg.get("content")))
                content_parts.append(
                    "[assistant_tool_calls_recovered_as_text]\n"
                    + json.dumps(sanitized or to_jsonable(msg.get("tool_calls")), ensure_ascii=False, default=str)
                    + "\n[/assistant_tool_calls_recovered_as_text]"
                )
                replacement = {k: v for k, v in msg.items() if k not in {"tool_calls", "function_call"}}
                replacement["role"] = "assistant"
                replacement["content"] = "\n".join(part for part in content_parts if part)
                new_messages.append(replacement)
                flattened += 1
                continue
            if role == "tool":
                tool_name = str(msg.get("name") or msg.get("tool_name") or self.tool_call_names.get(str(msg.get("tool_call_id") or ""), "tool"))
                tool_call_id = str(msg.get("tool_call_id") or "")
                content = str(msg.get("content") or "")
                new_messages.append({
                    "role": "user",
                    "content": (
                        f"[tool_result name={tool_name} tool_call_id={tool_call_id}]\n"
                        f"{content}\n"
                        "[/tool_result]"
                    ),
                })
                flattened += 1
                continue
            new_messages.append(msg)
        if flattened:
            self.messages = new_messages
        return flattened

    def _build_tool_call_argument_error_nudge(self, exc: BaseException, repaired_messages: int, flattened_messages: int, remaining: int) -> str:
        mode_line = (
            "Use API-native tool_calls and keep assistant content empty/null for tool calls."
            if not (self._use_flm_inline_tools() or self.native_tooling_disabled)
            else "Use the active FLM inline tool syntax exactly, with one complete JSON argument object."
        )
        repair_line = f"The runtime normalized historical assistant tool_call arguments in {repaired_messages} message(s) to valid JSON before retrying."
        if flattened_messages:
            repair_line += f" It also converted {flattened_messages} older tool-call/tool-result message(s) into plain text context because the backend still rejected the structured history."
        return (
            "[RUNTIME TOOL ARGUMENT REPAIR - DO NOT STOP]\n"
            f"The previous LLM request was rejected before generation because a tool call had invalid arguments: {type(exc).__name__}: {exc!r}\n"
            f"{repair_line} "
            "This is not task completion and not a reason to stop.\n"
            f"{mode_line}\n"
            "Correct tool examples:\n"
            "- terminal_send_text: {\"session_id\":\"session_1\",\"text\":\"ls -la\",\"newline\":true}\n"
            "- terminal_read: {\"session_id\":\"session_1\",\"max_chars\":6000}\n"
            "- file_read: {\"path\":\"src/app.py\",\"start_line\":1,\"end_line\":120}\n"
            "Rules: arguments must be exactly one valid JSON object; quote all keys and strings; use JSON true/false/null; do not include comments, trailing commas, XML tags, bracket headers, or prose inside arguments. "
            "For quote-heavy shell commands, keep the whole command inside the JSON text string and escape inner double quotes. "
            "Continue the same task now with the next useful executable tool call.\n"
            f"Remaining tool-argument repair retries after this notice: {remaining}.\n"
            "[/RUNTIME TOOL ARGUMENT REPAIR]"
        )

    def _build_transient_llm_error_nudge(self, exc: BaseException, remaining: int) -> str:
        error_name = type(exc).__name__
        return (
            "[RUNTIME TRANSPORT ERROR — DO NOT STOP]\n"
            f"The previous LLM streaming request failed with a transient transport/backend error ({error_name}: {exc!r}). "
            "No assistant action from that failed stream was committed to conversation history. "
            "This is not task completion and not a reason to call finish_task.\n"
            "Continue the same task from the latest terminal snapshot and session memory. "
            "Use the active tool-calling mode for the next concrete action: terminal_read when state may be incomplete, "
            "file_search/file_read when inspecting code, file_write for precise edits, sleep for commands still running, "
            "or finish_task only when the user's task is actually complete.\n"
            f"Remaining transient LLM error retries after this notice: {remaining}."
        )

    async def _emit_request_log(self, step: int, source: str, request_messages: List[Dict[str, Any]], compacted_retry: bool = False, emergency: bool = False) -> None:
        request_chars_estimate = self._messages_chars(request_messages)
        estimated_context_tokens = self._estimate_tokens_from_chars(request_chars_estimate)
        context_budget_tokens = int(self.cfg.max_request_tokens or self._estimate_tokens_from_chars(self.cfg.max_request_chars))
        await self.emit_llm("request", {
            "step": step,
            "source": source,
            "api_provider": self.api_provider,
            "base_url": self.cfg.base_url,
            "model": self.cfg.model,
            "stream": True,
            "tool_choice": self.cfg.tool_choice,
            "reasoning_effort": self.cfg.reasoning_effort,
            "control_mode": self.control_mode,
            "task_strategy_status": self.task_strategy.status,
            "extra_body": self._extra_body(),
            "llm_runtime": self.llm.routing_status("main"),
            "flm_tools_mode": self.cfg.flm_tools_mode,
            "flm_inline_tools_active": self._use_flm_inline_tools(),
            "native_tooling_disabled": self.native_tooling_disabled,
            "effective_inline_tool_prompt_active": bool(self._use_flm_inline_tools() or self.native_tooling_disabled),
            "request_chars_estimate": request_chars_estimate,
            "request_message_count": len(request_messages),
            "estimated_context_tokens": estimated_context_tokens,
            "context_budget_tokens": context_budget_tokens,
            "context_budget_chars": self.cfg.max_request_chars,
            "context_usage_ratio": round(estimated_context_tokens / context_budget_tokens, 4) if context_budget_tokens > 0 else None,
            "compacted_retry": compacted_retry,
            "emergency_compaction": emergency,
            "messages_tail": request_messages[-20:],
        })

    def _extra_body(self) -> Dict[str, Any]:
        return self.llm.openai_extra_body("main")

    async def add_user_message(self, content: str, source: str = "user", step_limit: Optional[int] = None) -> None:
        display_content = content.strip()
        if not display_content:
            return
        snapshot = self._terminal_context_block()
        if self.root_goal.is_start_source(source):
            await self._define_root_goal_from_start_task(display_content, source)
            self.messages.append({"role": "user", "content": self._root_goal_history_stub()})
        else:
            self.messages.append({"role": "user", "content": display_content})
            if source == "chat" and (self.running or self.paused):
                await self._register_control_directive(
                    "human",
                    display_content,
                    self._current_control_step(),
                    reason="human_chat_during_agent_run",
                )
        await self.emit_llm("user_message", {"source": source, "content": display_content, "terminal_snapshot_at_receive": snapshot})
        asyncio.create_task(self.run_loop(max_steps=step_limit, source=source))

    async def step_once(self) -> None:
        # Do not silently downgrade the configured step budget to 1.
        # The UI "Step" button now resumes the normal agent loop instead of
        # changing max_steps for this run and causing an early MAX STEPS stop.
        await self.run_loop(source="manual_step")

    async def run_loop(self, max_steps: Optional[int] = None, source: str = "auto") -> None:
        if self.lock.locked():
            await self.emit_agent("info", "The agent is already running; the message was added to the conversation.")
            return
        if self.paused and source != "resume":
            await self.emit_llm("agent_paused", {"source": source, "reason": "run_loop_start_blocked_by_pause"})
            await self.hub.broadcast(self._status_payload())
            return
        async with self.lock:
            run_generation = self.generation
            self.running = True
            self.finished = False
            if source == "resume":
                self.paused = False
                self.pause_requested = False
            steps_limit = max(1, int(self.cfg.max_steps))
            if max_steps is not None and int(max_steps) != steps_limit:
                await self.emit_llm("step_limit_override_ignored", {
                    "source": source,
                    "requested_max_steps": int(max_steps),
                    "configured_max_steps": steps_limit,
                    "reason": "Runtime step overrides are ignored so the agent cannot accidentally change max_steps and stop early.",
                })
            empty_retries_left = max(0, self.cfg.empty_retries)
            thinking_only_retries_left = max(1, self.cfg.empty_retries)
            malformed_tool_call_retries_left = max(1, self.cfg.empty_retries)
            described_action_retries_left = max(12, self.cfg.empty_retries * 4)
            non_tool_continuation_retries_left = max(8, self.cfg.empty_retries * 3)
            await self.hub.broadcast(self._status_payload())
            try:
                for step in range(1, steps_limit + 1):
                    self.current_agent_step = step
                    if self.pause_requested:
                        self.paused = True
                        await self.emit_llm("agent_paused", {"source": source, "step": step, "reason": "pause_requested_before_llm_step"})
                        break
                    if run_generation != self.generation:
                        await self.emit_agent("info", "The previous agent run was interrupted because the conversation context was cleared.")
                        break
                    await self._expire_control_directives(step)
                    await self._apply_pending_supervisor_decisions(step)
                    supervisor_background = self._supervisor_runs_parallel()
                    await self._maybe_run_supervisor(step, trigger="periodic", background=supervisor_background)
                    if self.pause_requested:
                        self.paused = True
                        await self.emit_llm("agent_paused", {"source": source, "step": step, "reason": "pause_requested_after_supervisor"})
                        break
                    logging.info("LLM step %s/%s source=%s", step, steps_limit, source)
                    assistant_dict: Optional[Dict[str, Any]] = None
                    stream_payload: Optional[Dict[str, Any]] = None
                    context_retry_done = False
                    stream_attempt = 0
                    llm_error_retry_budget = max(0, int(self.cfg.llm_error_retries))
                    tool_argument_retry_budget = max(3, int(self.cfg.llm_error_retries))
                    tool_argument_repair_attempts = 0

                    while run_generation == self.generation:
                        stream_attempt += 1
                        request_messages = self._build_request_messages(emergency=context_retry_done)
                        await self._emit_request_log(
                            step,
                            source,
                            request_messages,
                            compacted_retry=(stream_attempt > 1 or context_retry_done),
                            emergency=context_retry_done,
                        )
                        try:
                            assistant_dict, stream_payload = await self._stream_chat_completion(request_messages, step, source)
                            break
                        except Exception as exc:
                            if self._is_context_length_error(exc) and not context_retry_done:
                                context_retry_done = True
                                await self.emit_llm("context_compaction_retry", {
                                    "step": step,
                                    "source": source,
                                    "error": repr(exc),
                                    "action": "Retrying once with emergency context compaction.",
                                })
                                continue
                            if self._is_tool_call_argument_request_error(exc) and tool_argument_retry_budget > 0:
                                tool_argument_retry_budget -= 1
                                tool_argument_repair_attempts += 1
                                repaired_messages = self._repair_historical_tool_call_arguments()
                                flattened_messages = 0
                                if tool_argument_repair_attempts >= 2:
                                    flattened_messages = self._flatten_historical_tool_messages_for_backend_retry()
                                nudge = self._build_tool_call_argument_error_nudge(
                                    exc,
                                    repaired_messages=repaired_messages,
                                    flattened_messages=flattened_messages,
                                    remaining=tool_argument_retry_budget,
                                )
                                self.messages.append({"role": "user", "content": nudge})
                                await self.emit_llm("llm_tool_argument_error_retry", {
                                    "step": step,
                                    "source": source,
                                    "attempt": stream_attempt,
                                    "repair_attempt": tool_argument_repair_attempts,
                                    "remaining": tool_argument_retry_budget,
                                    "repaired_messages": repaired_messages,
                                    "flattened_messages": flattened_messages,
                                    "error": repr(exc),
                                    "nudge": nudge,
                                    "action": "Repaired malformed historical tool-call arguments and retrying the same step.",
                                })
                                continue
                            if self._is_transient_llm_error(exc) and llm_error_retry_budget > 0:
                                llm_error_retry_budget -= 1
                                backoff_seconds = min(5.0, 0.5 * max(1, int(self.cfg.llm_error_retries) - llm_error_retry_budget))
                                nudge = self._build_transient_llm_error_nudge(exc, llm_error_retry_budget)
                                self.messages.append({"role": "user", "content": nudge})
                                await self.emit_llm("llm_transient_error_retry", {
                                    "step": step,
                                    "source": source,
                                    "attempt": stream_attempt,
                                    "remaining": llm_error_retry_budget,
                                    "backoff_seconds": backoff_seconds,
                                    "error": repr(exc),
                                    "nudge": nudge,
                                })
                                await asyncio.sleep(backoff_seconds)
                                continue
                            if self._is_transient_llm_error(exc):
                                nudge = self._build_transient_llm_error_nudge(exc, 0)
                                self.messages.append({"role": "user", "content": nudge})
                                await self.emit_llm("llm_transient_error_exhausted", {
                                    "step": step,
                                    "source": source,
                                    "attempt": stream_attempt,
                                    "error": repr(exc),
                                    "action": "Transient LLM error retry budget exhausted; stopping this run without marking the task complete.",
                                    "nudge": nudge,
                                })
                                break
                            raise

                    if assistant_dict is None or stream_payload is None:
                        break
                    if run_generation != self.generation:
                        await self.emit_agent("info", "Discarding a response from the old context after the conversation was cleared.")
                        break

                    if bool(stream_payload.get("paused_by_user")):
                        self.paused = True
                        await self.emit_llm("agent_paused", {
                            "source": source,
                            "step": step,
                            "stream_id": stream_payload.get("stream_id"),
                            "reason": stream_payload.get("skip_reason") or "pause_requested",
                        })
                        break

                    if bool(stream_payload.get("skipped_by_user")):
                        nudge = (
                            "The human skipped the previous generation because it appeared to be looping, repetitive, or unproductive. "
                            "Do not continue or restate that partial text. Inspect the latest terminal/tool/session state and choose the next useful action in the active tool-calling mode. "
                            "If the previous approach was stuck, pivot to a different approach instead of repeating it."
                        )
                        self.messages.append({"role": "user", "content": nudge})
                        await self.emit_llm("generation_skip_nudge_added", {
                            "step": step,
                            "stream_id": stream_payload.get("stream_id"),
                            "nudge": nudge,
                            "partial_content_chars": len(str(stream_payload.get("content") or "")),
                            "partial_thinking_chars": len(str(stream_payload.get("thinking") or "")),
                        })
                        await self._maybe_run_supervisor(step, trigger="generation_skipped", force=True, background=self._supervisor_runs_parallel())
                        continue

                    if bool(stream_payload.get("skipped_by_runtime")):
                        nudge = (
                            "The runtime stopped the previous generation because the newest generated text contained a repeating suffix/pattern. "
                            "Do not continue or restate that looped text. Briefly change approach: inspect current state, choose a concrete tool/action, or pivot to a different reasoning path. "
                            "If you need to think, keep it short and immediately execute the next useful tool call."
                        )
                        self.messages.append({"role": "user", "content": nudge})
                        await self.emit_llm("generation_skip_nudge_added", {
                            "step": step,
                            "stream_id": stream_payload.get("stream_id"),
                            "nudge": nudge,
                            "skip_reason": stream_payload.get("skip_reason"),
                            "skip_source": stream_payload.get("skip_source"),
                            "partial_content_chars": len(str(stream_payload.get("content") or "")),
                            "partial_thinking_chars": len(str(stream_payload.get("thinking") or "")),
                        })
                        await self._maybe_run_supervisor(step, trigger="generation_repetition_aborted", force=True, background=self._supervisor_runs_parallel())
                        continue

                    native_tool_calls = assistant_dict.get("tool_calls") or []
                    content = str(assistant_dict.get("content") or "")
                    thinking = str(stream_payload.get("thinking") or "")
                    tool_calls = native_tool_calls
                    recovery_meta: Dict[str, Any] = {}
                    discipline_events: List[Dict[str, Any]] = []

                    if not tool_calls:
                        recovery_source_text = content
                        if thinking:
                            recovery_source_text = (content + "\n" + thinking).strip()
                        recovered_tool_calls, recovery_meta = self._extract_tool_calls_from_content(recovery_source_text)
                        if recovered_tool_calls:
                            tool_calls = recovered_tool_calls
                            assistant_dict["tool_calls"] = recovered_tool_calls
                            stream_payload["recovered_tool_calls"] = recovered_tool_calls
                            stream_payload["recovered_tool_calls_count"] = len(recovered_tool_calls)
                            stream_payload["tool_calls_count"] = len(recovered_tool_calls)
                            stream_payload["native_tool_calls_count"] = 0
                            stream_payload["tool_call_recovery"] = recovery_meta
                            stream_payload["content_replaced_in_history_after_recovery"] = True
                            self._remember_recovered_tool_call_meta(recovered_tool_calls, recovery_meta)
                            # Keep the raw streamed content in the UI/log payload, but
                            # do not feed the textual fake tool_call back to the model
                            # as assistant content. The history should contain one
                            # assistant tool_calls message followed by tool results.
                            assistant_dict["content"] = None
                            warning_payload = {
                                "step": step,
                                "warning": "Recovered tool_calls from assistant content/thinking via fallback parser.",
                                "native_tool_calls_count": 0,
                                "recovered_tool_calls_count": len(recovered_tool_calls),
                                "recovered_tool_calls": recovered_tool_calls,
                                "recovery_meta": recovery_meta,
                            }
                            await self.emit_llm("fake_tool_calls_recovered", warning_payload)
                            if recovery_meta.get("flm_inline_tool_calls_count") and any("missing closing tag" in str(note) for note in recovery_meta.get("notes", [])):
                                discipline_events.append(self._tool_discipline_event(
                                    kind="malformed_inline_tool_call_recovered",
                                    tool_name=str((recovered_tool_calls[0].get("function") or {}).get("name") or "unknown_tool") if recovered_tool_calls else "unknown_tool",
                                    violation="You emitted an inline tool call without the closing <tool_call|> marker. The runtime recovered and executed it, but the format was malformed.",
                                    correction="On the next inline tool action, use the exact FLM inline format from the active FLM INLINE TOOL MODE system message and stop generating immediately after it.",
                                    details={"recovered_count": len(recovered_tool_calls), "recovery_meta": recovery_meta},
                                ))
                            elif not recovery_meta.get("flm_inline_tool_calls_count"):
                                correction = "On the next action, use API-native tool_calls in normal mode. Only use inline text format when the active request includes FLM INLINE TOOL MODE."
                                if self._use_flm_inline_tools() or self.native_tooling_disabled:
                                    correction = "On the next action, use the exact FLM inline format from the active FLM INLINE TOOL MODE system message and stop generating immediately after it."
                                discipline_events.append(self._tool_discipline_event(
                                    kind="fake_tool_call_recovered",
                                    tool_name=str((recovered_tool_calls[0].get("function") or {}).get("name") or "unknown_tool") if recovered_tool_calls else "unknown_tool",
                                    violation="You returned a textual pseudo tool call in assistant content instead of the active executable tool-call format. The runtime recovered it, but this is still a tool-call contract violation.",
                                    correction=correction,
                                    details={"recovered_count": len(recovered_tool_calls), "recovery_meta": recovery_meta},
                                ))

                    if tool_calls:
                        tool_calls = self._ensure_tool_call_ids(tool_calls, step)
                        assistant_dict["tool_calls"] = tool_calls
                        stream_payload["tool_calls"] = tool_calls
                        stream_payload["tool_calls_count"] = len(tool_calls)

                    history_msg = {k: v for k, v in assistant_dict.items() if k != "thinking"}
                    if not tool_calls and history_msg.get("content") is None:
                        history_msg["content"] = ""
                    self.messages.append(history_msg)
                    await self.emit_llm("assistant", stream_payload)

                    self._remember_recovered_tool_call_meta(tool_calls, stream_payload.get("inline_tool_call_recovery") or {})
                    self._remember_recovered_tool_call_meta(tool_calls, stream_payload.get("tool_call_recovery") or {})

                    if not tool_calls:
                        no_visible_content = not content.strip()
                        has_private_thinking = bool(thinking.strip())

                        if self._looks_like_fake_tool_call_content(content) and malformed_tool_call_retries_left > 0:
                            malformed_tool_call_retries_left -= 1
                            correction = "Do not stop. Re-issue the same intended action now using API-native tool_calls; keep assistant content empty/null for tool calls."
                            if self._use_flm_inline_tools() or self.native_tooling_disabled:
                                correction = "Do not stop. Re-issue the same intended action now using the active FLM inline tool mode."
                            event = self._tool_discipline_event(
                                kind="malformed_fake_tool_call",
                                tool_name="unknown_tool",
                                violation="You wrote JSON-like textual tool_calls, but the runtime could not recover executable tool_calls from it.",
                                correction=correction,
                                details={"content_preview": content[:1000], "recovery_meta": recovery_meta},
                            )
                            nudge = self._build_tool_discipline_feedback([event])
                            self.messages.append({"role": "user", "content": nudge})
                            await self.emit_llm("malformed_fake_tool_call_retry", {
                                "step": step,
                                "remaining": malformed_tool_call_retries_left,
                                "content_preview": content[:1000],
                                "recovery_meta": recovery_meta,
                                "nudge": nudge,
                            })
                            continue

                        if no_visible_content and has_private_thinking and thinking_only_retries_left > 0:
                            thinking_only_retries_left -= 1
                            nudge = (
                                "Your previous response contained private thinking/reasoning but no visible answer and no tool_calls. "
                                "Do not stop after analysis. Inspect the latest terminal/tool state and convert your analysis into the next valid tool call for the active mode. "
                                "Call terminal_list_sessions before selecting a terminal session, terminal_read if terminal state may be incomplete, file_search/file_read for files, memory_search for saved context, sleep if a command may still be running, or finish_task only when the task is complete."
                            )
                            self.messages.append({"role": "user", "content": nudge})
                            await self.emit_llm("thinking_only_retry", {
                                "step": step,
                                "remaining": thinking_only_retries_left,
                                "thinking_chars": len(thinking),
                                "nudge": nudge,
                            })
                            continue

                        if no_visible_content and not has_private_thinking and empty_retries_left > 0:
                            empty_retries_left -= 1
                            nudge = (
                                "Your previous response was empty and did not contain tool_calls. "
                                "Use the active tool-calling mode. If you do not know what to do, call terminal_list_sessions or terminal_read; if you need files, call file_search/file_read; if you are editing code, use file_write with start_line/end_line for precise replacements when possible. "
                                "If the task is finished, call finish_task."
                            )
                            self.messages.append({"role": "user", "content": nudge})
                            await self.emit_llm("empty_retry", {"step": step, "remaining": empty_retries_left, "nudge": nudge})
                            continue

                        if self._looks_like_described_next_tool_action(content, thinking) and described_action_retries_left > 0:
                            described_action_retries_left -= 1
                            nudge = self._build_described_action_nudge(content, thinking)
                            self.messages.append({"role": "user", "content": nudge})
                            await self.emit_llm("described_action_without_tool_retry", {
                                "step": step,
                                "remaining": described_action_retries_left,
                                "content_preview": content[:1200],
                                "thinking_preview": thinking[:1200],
                                "nudge": nudge,
                            })
                            continue

                        if not self._looks_like_task_completion_content(content):
                            # Prefer continuing until max_steps rather than stopping on prose.
                            # The outer for-loop is the safety budget; assistant prose without
                            # tool_calls is treated as a recoverable stalled step.
                            if non_tool_continuation_retries_left > 0:
                                non_tool_continuation_retries_left -= 1
                            nudge = self._build_generic_continuation_nudge(content, thinking)
                            self.messages.append({"role": "user", "content": nudge})
                            await self.emit_llm("non_tool_continuation_retry", {
                                "step": step,
                                "remaining": non_tool_continuation_retries_left,
                                "content_preview": content[:1200],
                                "thinking_preview": thinking[:1200],
                                "nudge": nudge,
                                "policy": "continue_until_max_steps_unless_task_completion_is_explicit",
                            })
                            continue

                        logging.info("LLM produced no tool calls but content looks like task completion; asking supervisor before stopping")
                        should_continue_after_stop_review = await self._review_agent_stop_without_tools(step, content, thinking)
                        if should_continue_after_stop_review:
                            continue
                        break

                    executed_tool_call_ids: Set[str] = set()
                    tool_loop_stop_reason = ""
                    for tc in tool_calls:
                        call_id = self._tool_call_id(tc)
                        discipline_events.extend(await self.tool_runtime.execute_tool_call(tc, step))
                        if call_id:
                            executed_tool_call_ids.add(call_id)
                        if self.finished or run_generation != self.generation:
                            tool_loop_stop_reason = "finish_task completed" if self.finished else "conversation generation changed"
                            break
                    if tool_loop_stop_reason and run_generation == self.generation:
                        await self._append_unexecuted_tool_results(tool_calls, executed_tool_call_ids, step, tool_loop_stop_reason)
                    if discipline_events and run_generation == self.generation and not self.finished:
                        await self.tool_runtime.append_tool_discipline_feedback(step, discipline_events)
                    if run_generation == self.generation and not self.finished and self.supervisor_pending_reasons:
                        await self._maybe_run_supervisor(step, trigger="post_tool", force=True, background=self._supervisor_runs_parallel())
                    if self.pause_requested and run_generation == self.generation and not self.finished:
                        self.paused = True
                        await self.emit_llm("agent_paused", {"source": source, "step": step, "reason": "pause_requested_after_tool_step"})
                        break
                    if self.finished or run_generation != self.generation:
                        break
                else:
                    await self.emit_llm("max_steps", {"max_steps": steps_limit})
            except Exception as exc:
                logging.exception("Agent loop crashed")
                err = {"error": repr(exc), "traceback": traceback.format_exc()}
                self.convo_log.write("error", err)
                await self.hub.emit_llm("error", err)
            finally:
                self.running = False
                self.current_agent_step = 0
                await self.hub.broadcast(self._status_payload())

    async def _stream_chat_completion(self, request_messages: List[Dict[str, Any]], step: int, source: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        stream_id = f"s{int(time.time() * 1000)}_{step}"
        request_chars_estimate = self._messages_chars(request_messages)
        context_budget_chars = int(self.cfg.max_request_chars or 0)
        estimated_context_tokens = self._estimate_tokens_from_chars(request_chars_estimate)
        context_budget_tokens = int(self.cfg.max_request_tokens or self._estimate_tokens_from_chars(context_budget_chars))
        start_payload = {
            "stream_id": stream_id,
            "step": step,
            "source": source,
            "model": self.cfg.model,
            "reasoning_effort": self.cfg.reasoning_effort,
            "skippable": True,
            "request_chars_estimate": request_chars_estimate,
            "request_message_count": len(request_messages),
            "context_budget_chars": context_budget_chars,
            "context_budget_tokens": context_budget_tokens,
            "context_usage_ratio": round(estimated_context_tokens / context_budget_tokens, 4) if context_budget_tokens > 0 else None,
            "estimated_context_tokens": estimated_context_tokens,
        }
        self.convo_log.write("stream_start", start_payload)

        content_parts: List[str] = []
        thinking_parts: List[str] = []
        tool_acc: Dict[int, Dict[str, Any]] = {}
        inline_tool_calls: List[Dict[str, Any]] = []
        inline_tool_meta: Dict[str, Any] = {}
        stop_stream_for_inline_tool = False
        finish_reason: Optional[str] = None
        chunks_seen = 0
        usage: Any = None
        stream: Any = None
        stream_started_at = time.time()
        stream_opened_at: Optional[float] = None
        last_chunk_at: Optional[float] = None
        content_chars = 0
        thinking_chars = 0
        tool_delta_count = 0
        last_repetition_report_at = 0.0
        repetition_detector = LLMRepetitionDetector()
        stream_phase = "initializing"
        stream_phase_changed_at = stream_started_at
        watchdog_task: Optional[asyncio.Task[Any]] = None

        self.current_llm_stream_id = stream_id
        self.current_llm_stream_step = step
        self.current_llm_stream_task = asyncio.current_task()
        self.skip_generation_requested = False
        self.skip_generation_source = None
        self.skip_generation_requested_at = None
        await self.hub.broadcast({"type": "llm_stream_start", "data": start_payload})
        await self.hub.broadcast(self._status_payload())

        def set_stream_phase(phase: str) -> None:
            nonlocal stream_phase, stream_phase_changed_at
            if stream_phase == phase:
                return
            stream_phase = phase
            stream_phase_changed_at = time.time()

        async def emit_stream_diagnostic(event: str, extra: Optional[Dict[str, Any]] = None) -> None:
            now = time.time()
            payload = {
                "stream_id": stream_id,
                "step": step,
                "source": source,
                "model": self.cfg.model,
                "reasoning_effort": self.cfg.reasoning_effort,
                "phase": stream_phase,
                "phase_age_s": round(max(0.0, now - stream_phase_changed_at), 2),
                "elapsed_s": round(max(0.0, now - stream_started_at), 2),
                "opened_after_s": round(max(0.0, (stream_opened_at or now) - stream_started_at), 2) if stream_opened_at else None,
                "last_chunk_age_s": round(max(0.0, now - last_chunk_at), 2) if last_chunk_at else None,
                "chunks_seen": chunks_seen,
                "content_chars": content_chars,
                "thinking_chars": thinking_chars,
                "tool_delta_count": tool_delta_count,
                "websocket_clients": len(self.hub.clients),
            }
            if extra:
                payload.update(extra)
            self.convo_log.write(event, payload)
            try:
                await self.hub.emit_llm(event, payload)
            except Exception:
                logging.debug("Could not emit LLM stream diagnostic", exc_info=True)

        async def maybe_abort_repetitive_generation() -> Optional[str]:
            nonlocal last_repetition_report_at
            info = repetition_detector.check(
                elapsed_s=time.time() - stream_started_at,
                chunks_seen=chunks_seen,
                tool_delta_count=tool_delta_count,
            )
            if not info:
                return None

            now = time.time()
            if now - last_repetition_report_at >= 20:
                last_repetition_report_at = now
                await emit_stream_diagnostic("llm_stream_repetition_detected", info)

            if info.get("abort"):
                source_name = str(info.get("source_channel") or "stream")
                await emit_stream_diagnostic("llm_stream_repetition_aborted", info)
                self.supervisor_pending_reasons.append(f"llm_repetitive_{source_name}_stream")
                return f"runtime_repetitive_{source_name}_loop"
            return None

        async def stream_watchdog() -> None:
            last_heartbeat_at = 0.0
            last_stall_report_at = 0.0
            last_broadcast_stall_report_at = 0.0
            try:
                while self.current_llm_stream_id == stream_id:
                    await asyncio.sleep(10)
                    now = time.time()
                    if self.current_llm_stream_id != stream_id:
                        break
                    elapsed = now - stream_started_at
                    last_chunk_age = now - (last_chunk_at or stream_started_at)
                    phase_age = now - stream_phase_changed_at
                    if elapsed >= 20 and now - last_heartbeat_at >= 20:
                        last_heartbeat_at = now
                        await emit_stream_diagnostic("llm_stream_watchdog", {"reason": "long_running_stream"})
                    if last_chunk_age >= 30 and now - last_stall_report_at >= 30:
                        last_stall_report_at = now
                        await emit_stream_diagnostic("llm_stream_stalled", {"reason": "no_chunks_recently"})
                    if stream_phase.startswith("broadcasting_") and phase_age >= 5 and now - last_broadcast_stall_report_at >= 10:
                        last_broadcast_stall_report_at = now
                        await emit_stream_diagnostic("llm_stream_broadcast_stalled", {"reason": "ui_broadcast_not_returning"})
            except asyncio.CancelledError:
                return
            except Exception:
                logging.debug("LLM stream watchdog failed", exc_info=True)

        async def broadcast_stream_delta(kind: str, text: str) -> None:
            set_stream_phase(f"broadcasting_{kind}_delta")
            started = time.time()
            await self.hub.broadcast({"type": "llm_stream_delta", "stream_id": stream_id, "kind": kind, "text": text})
            elapsed = time.time() - started
            if elapsed >= 2.0:
                await emit_stream_diagnostic("llm_stream_broadcast_slow", {
                    "kind": kind,
                    "broadcast_elapsed_s": round(elapsed, 2),
                    "text_chars": len(text or ""),
                })
            set_stream_phase("processing_chunk")

        def clear_stream_state() -> None:
            nonlocal watchdog_task
            if self.current_llm_stream_id != stream_id:
                return
            if watchdog_task is not None and not watchdog_task.done():
                watchdog_task.cancel()
            self.current_llm_stream_id = None
            self.current_llm_stream_step = None
            self.current_llm_stream_task = None
            self.skip_generation_requested = False
            self.skip_generation_source = None
            self.skip_generation_requested_at = None

        async def finish_skipped(reason: str, skipped_by_runtime: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            nonlocal stream
            set_stream_phase("skipping")
            if stream is not None:
                await self._close_stream_quietly(stream)
            content = "".join(content_parts)
            thinking = "".join(thinking_parts)
            partial_tool_calls = inline_tool_calls or self._finalize_tool_calls(tool_acc)
            paused_by_user = bool(self.pause_requested or self.skip_generation_source == "pause")
            done_payload = {
                "stream_id": stream_id,
                "step": step,
                "finish_reason": "paused" if paused_by_user else "skipped",
                "chunks_seen": chunks_seen,
                "content": content,
                "thinking": thinking,
                "tool_calls": [],
                "tool_calls_count": 0,
                "native_tool_calls_count": 0,
                "inline_tool_calls_count": 0,
                "inline_tool_call_recovery": {},
                "stream_interrupted_for_inline_tool_call": False,
                "usage": usage,
                "skipped_by_user": bool(not paused_by_user and not skipped_by_runtime),
                "skipped_by_runtime": bool(skipped_by_runtime),
                "paused_by_user": paused_by_user,
                "skip_reason": reason,
                "skip_source": self.skip_generation_source or ("runtime" if skipped_by_runtime else None),
                "skip_requested_at": self.skip_generation_requested_at,
                "partial_stream_discarded_from_history": True,
                "partial_tool_calls_discarded": len(partial_tool_calls),
            }
            self.convo_log.write("stream_done", done_payload)
            await self.hub.broadcast({"type": "llm_stream_done", "stream_id": stream_id, "data": done_payload})
            await self.emit_llm("generation_skipped", {
                "stream_id": stream_id,
                "step": step,
                "reason": reason,
                "source": self.skip_generation_source or ("runtime" if skipped_by_runtime else None),
                "skipped_by_runtime": bool(skipped_by_runtime),
                "chunks_seen": chunks_seen,
                "partial_content_chars": len(content),
                "partial_thinking_chars": len(thinking),
                "partial_tool_calls_discarded": len(partial_tool_calls),
            })
            clear_stream_state()
            await self.hub.broadcast(self._status_payload())
            return {"role": "assistant", "content": None}, done_payload

        try:
            watchdog_task = asyncio.create_task(stream_watchdog())
            if self._skip_requested_for_stream(stream_id):
                return await finish_skipped("requested_before_stream_opened")
            set_stream_phase("opening_provider_stream")
            stream = await self._open_stream(request_messages)
            stream_opened_at = time.time()
            set_stream_phase("waiting_for_provider_chunk")
            if self._skip_requested_for_stream(stream_id):
                return await finish_skipped("requested_after_stream_opened")
        except asyncio.CancelledError:
            if self._skip_requested_for_stream(stream_id):
                self._uncancel_current_task()
                return await finish_skipped("cancelled_by_skip_request_before_first_chunk")
            clear_stream_state()
            await self.hub.broadcast(self._status_payload())
            raise
        except Exception as exc:
            error_payload = {
                "stream_id": stream_id,
                "step": step,
                "finish_reason": "error",
                "chunks_seen": chunks_seen,
                "content": "",
                "thinking": "",
                "tool_calls": [],
                "tool_calls_count": 0,
                "native_tool_calls_count": 0,
                "usage": usage,
                "error": repr(exc),
            }
            self.convo_log.write("stream_error", error_payload)
            await broadcast_stream_delta("content", f"[stream error before first chunk] {exc!r}")
            await self.hub.broadcast({"type": "llm_stream_done", "stream_id": stream_id, "data": error_payload})
            clear_stream_state()
            await self.hub.broadcast(self._status_payload())
            raise
        try:
            async for chunk in stream:
                last_chunk_at = time.time()
                set_stream_phase("processing_chunk")
                if self._skip_requested_for_stream(stream_id):
                    return await finish_skipped("requested_during_stream")
                chunks_seen += 1
                normalized_chunk = self.llm.normalize_stream_chunk(chunk)
                chunk_json = normalized_chunk.raw
                self.convo_log.write("stream_chunk", {"stream_id": stream_id, "step": step, "chunk": chunk_json})
                if normalized_chunk.usage:
                    usage = normalized_chunk.usage
                if normalized_chunk.finish_reason:
                    finish_reason = normalized_chunk.finish_reason
                if normalized_chunk.thinking_delta:
                    thinking_parts.append(normalized_chunk.thinking_delta)
                    thinking_chars += len(normalized_chunk.thinking_delta)
                    repetition_detector.add("thinking", normalized_chunk.thinking_delta)
                    await broadcast_stream_delta("thinking", normalized_chunk.thinking_delta)
                if normalized_chunk.content_delta:
                    content_parts.append(normalized_chunk.content_delta)
                    content_chars += len(normalized_chunk.content_delta)
                    repetition_detector.add("content", normalized_chunk.content_delta)
                    await broadcast_stream_delta("content", normalized_chunk.content_delta)
                for tcd in normalized_chunk.tool_call_deltas:
                    tool_delta_count += 1
                    self._accumulate_tool_delta(tool_acc, tcd)
                    # Do not render raw assistant tool-call deltas in the panel.
                    # The following tool execution stream renders the same call once, together with its result.
                if not tool_acc and not inline_tool_calls:
                    # FastFlowLM/Gemma-style tool templates may stream calls inside
                    # the thought/content channel as e.g.
                    # <|tool_call>call:terminal_read{max_chars:6000}<tool_call|>.
                    # Catch the first complete inline call immediately instead of
                    # waiting for the model to continue hallucinating tool responses.
                    combined_stream_text = "\n".join(["".join(content_parts), "".join(thinking_parts)])
                    recovered_inline, recovered_meta = self._extract_tool_calls_from_content(combined_stream_text)
                    if recovered_inline and recovered_meta.get("flm_inline_tool_calls_count"):
                        inline_tool_calls = recovered_inline[:1]
                        inline_tool_meta = recovered_meta
                        finish_reason = "tool_calls"
                        stop_stream_for_inline_tool = True
                        await self.emit_llm("inline_tool_call_recovered_during_stream", {
                            "stream_id": stream_id,
                            "step": step,
                            "tool_call": inline_tool_calls[0],
                            "recovery_meta": inline_tool_meta,
                            "action": "Stopping this assistant stream now; executing the recovered tool and feeding its real result into the next LLM request.",
                        })
                        await self._close_stream_quietly(stream)
                        break
                if stop_stream_for_inline_tool:
                    break
                if self._skip_requested_for_stream(stream_id):
                    return await finish_skipped("requested_after_chunk")
                repetitive_skip_reason = await maybe_abort_repetitive_generation()
                if repetitive_skip_reason:
                    return await finish_skipped(repetitive_skip_reason, skipped_by_runtime=True)
                set_stream_phase("waiting_for_provider_chunk")
        except asyncio.CancelledError:
            if self._skip_requested_for_stream(stream_id):
                self._uncancel_current_task()
                return await finish_skipped("cancelled_by_skip_request")
            clear_stream_state()
            await self.hub.broadcast(self._status_payload())
            raise
        except Exception as exc:
            if self._skip_requested_for_stream(stream_id):
                return await finish_skipped(f"interrupted_after_skip_request: {exc!r}")
            partial_content = "".join(content_parts)
            partial_thinking = "".join(thinking_parts)
            partial_tool_calls = inline_tool_calls or self._finalize_tool_calls(tool_acc)
            error_payload = {
                "stream_id": stream_id,
                "step": step,
                "finish_reason": "error",
                "chunks_seen": chunks_seen,
                "content": partial_content,
                "thinking": partial_thinking,
                "tool_calls": partial_tool_calls,
                "tool_calls_count": len(partial_tool_calls),
                "native_tool_calls_count": len(partial_tool_calls),
                "usage": usage,
                "error": repr(exc),
                "partial_stream_discarded_from_history": True,
            }
            self.convo_log.write("stream_error", error_payload)
            await broadcast_stream_delta("content", f"[stream interrupted; retrying if transient] {exc!r}")
            await self.hub.broadcast({"type": "llm_stream_done", "stream_id": stream_id, "data": error_payload})
            clear_stream_state()
            await self.hub.broadcast(self._status_payload())
            raise

        set_stream_phase("finalizing")
        content = "".join(content_parts)
        thinking = "".join(thinking_parts)
        tool_calls = inline_tool_calls or self._finalize_tool_calls(tool_acc)
        assistant_dict: Dict[str, Any] = {"role": "assistant", "content": None if inline_tool_calls else (content if content else None)}
        if thinking and self.api_provider == "ollama":
            assistant_dict["thinking"] = thinking
        if tool_calls:
            assistant_dict["tool_calls"] = tool_calls
        done_payload = {
            "stream_id": stream_id,
            "step": step,
            "finish_reason": finish_reason,
            "chunks_seen": chunks_seen,
            "content": content,
            "thinking": thinking,
            "tool_calls": tool_calls,
            "tool_calls_count": len(tool_calls),
            "native_tool_calls_count": 0 if inline_tool_calls else len(tool_calls),
            "inline_tool_calls_count": len(inline_tool_calls),
            "inline_tool_call_recovery": inline_tool_meta if inline_tool_calls else {},
            "stream_interrupted_for_inline_tool_call": bool(inline_tool_calls),
            "usage": usage,
        }
        self.convo_log.write("stream_done", done_payload)
        await self.hub.broadcast({"type": "llm_stream_done", "stream_id": stream_id, "data": done_payload})
        clear_stream_state()
        await self.hub.broadcast(self._status_payload())
        return assistant_dict, done_payload

    @staticmethod
    async def _close_stream_quietly(stream: Any) -> None:
        close = getattr(stream, "aclose", None) or getattr(stream, "close", None)
        if close is None:
            return
        try:
            result = close()
            if hasattr(result, "__await__"):
                await result
        except Exception:
            pass

    async def _open_stream(self, request_messages: List[Dict[str, Any]]) -> Any:
        return await self.llm.open_stream(request_messages)

    async def _open_openai_stream(self, request_messages: List[Dict[str, Any]]) -> Any:
        return await self.llm.open_openai_stream(request_messages)

    @staticmethod
    def _openai_compatible_request_messages(request_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return messages containing only OpenAI-compatible chat fields."""
        return LLMRuntime.openai_compatible_request_messages(request_messages)

    def _openai_compatible_inline_tool_messages(self, request_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return text-only messages that instruct weaker backends to emit inline tool calls."""
        return self.llm.openai_compatible_inline_tool_messages(request_messages)

    @staticmethod
    def _llm_error_status_code(exc: Exception) -> Optional[int]:
        return LLMRuntime.llm_error_status_code(exc)

    @staticmethod
    def _llm_error_text(exc: Exception) -> str:
        return LLMRuntime.llm_error_text(exc)

    def _should_retry_without_native_tools(self, exc: Exception, provider_label: str, include_tools: bool) -> bool:
        return self.llm.should_retry_without_native_tools(exc, provider_label, include_tools)

    async def _disable_native_tooling_for_backend(self, provider_label: str, exc: Exception, attempted_tool_choice: Any = None) -> None:
        await self.llm.disable_native_tooling_for_backend(provider_label, exc, attempted_tool_choice=attempted_tool_choice)

    async def _open_openai_compatible_stream(
        self,
        request_messages: List[Dict[str, Any]],
        *,
        client: Optional[AsyncOpenAI] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
        include_tools: bool = True,
        tool_choice: Optional[str] = None,
        provider_label: str = "openai",
        inline_tool_prompt: bool = False,
    ) -> Any:
        return await self.llm.open_openai_compatible_stream(
            request_messages,
            client=client,
            base_url=base_url,
            api_key=api_key,
            extra_body=extra_body,
            include_tools=include_tools,
            tool_choice=tool_choice,
            provider_label=provider_label,
            inline_tool_prompt=inline_tool_prompt,
        )

    def _ollama_chat_url(self) -> str:
        return self.llm.ollama_chat_url()

    def _ollama_base_url_is_openai_compat(self) -> bool:
        return self.llm.ollama_base_url_is_openai_compat()

    def _ollama_openai_base_url(self) -> str:
        return self.llm.ollama_openai_base_url()

    async def _open_ollama_openai_compat_stream(self, request_messages: List[Dict[str, Any]], reason: str) -> Any:
        return await self.llm.open_ollama_openai_compat_stream(request_messages, reason=reason)

    def _ollama_think_value(self) -> Any:
        return self.llm.ollama_think_value("main")

    def _ollama_request_messages(self, request_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return self.llm.ollama_request_messages(request_messages)

    @staticmethod
    def _ollama_content_text(value: Any) -> str:
        return LLMRuntime.content_text(value)

    @staticmethod
    def _ollama_tool_calls_from_openai(tool_calls: Any) -> List[Dict[str, Any]]:
        return LLMRuntime.ollama_tool_calls_from_openai(tool_calls)

    @staticmethod
    def _openai_tool_calls_from_ollama(tool_calls: Any) -> List[Dict[str, Any]]:
        return LLMRuntime.openai_tool_calls_from_ollama(tool_calls)

    def _open_ollama_stream(self, request_messages: List[Dict[str, Any]]) -> Any:
        return self.llm.open_ollama_stream(request_messages)

    @staticmethod
    def _delta_text(value: Any) -> str:
        return LLMRuntime.delta_text(value)

    @classmethod
    def _extract_thinking_delta(cls, delta: Dict[str, Any]) -> str:
        return LLMRuntime.extract_thinking_delta(delta)

    @staticmethod
    def _accumulate_tool_delta(acc: Dict[int, Dict[str, Any]], tcd: Dict[str, Any]) -> None:
        idx = int(tcd.get("index") or 0)
        item = acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}, "index": idx})
        if tcd.get("id"):
            item["id"] = tcd["id"]
        if tcd.get("type"):
            item["type"] = tcd["type"]
        fn = tcd.get("function") or {}
        if fn.get("name"):
            item["function"]["name"] += str(fn["name"])
        if fn.get("arguments"):
            item["function"]["arguments"] += str(fn["arguments"])

    @staticmethod
    def _tool_delta_preview(tcd: Dict[str, Any]) -> str:
        fn = tcd.get("function") or {}
        if fn.get("name"):
            return str(fn["name"])
        if fn.get("arguments"):
            return str(fn["arguments"])
        return ""

    @staticmethod
    def _finalize_tool_calls(acc: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx in sorted(acc):
            item = acc[idx]
            if not item.get("id"):
                item["id"] = f"call_{int(time.time())}_{idx}"
            item.pop("index", None)
            fn = item.get("function") or {}
            if fn.get("name"):
                out.append(item)
        return out

    @classmethod
    def _extract_tool_calls_from_content(cls, content: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        meta: Dict[str, Any] = {"source": "assistant.content", "notes": [], "content_preview": (content or "")[:1000]}
        text = (content or "").strip()
        if not text:
            meta["notes"].append("empty content")
            return [], meta
        candidates: List[Tuple[Any, str]] = []
        seen: Set[str] = set()
        def add_candidate(value: Any, note: str) -> None:
            key = json.dumps(to_jsonable(value), ensure_ascii=False, sort_keys=True, default=str) if not isinstance(value, str) else value
            if key not in seen:
                seen.add(key)
                candidates.append((value, note))

        xml_style_calls, xml_style_meta = cls._extract_xml_style_tool_calls(text)
        if xml_style_calls:
            add_candidate({"tool_calls": xml_style_calls}, "parsed XML-style <tool_call> block")
            meta["xml_style_tool_calls_count"] = len(xml_style_calls)
            meta["xml_style_tool_calls"] = xml_style_calls
            meta["notes"].extend(xml_style_meta.get("notes", []))

        bracket_style_calls, bracket_style_meta = cls._extract_bracket_style_tool_calls(text)
        if bracket_style_calls:
            add_candidate({"tool_calls": bracket_style_calls}, "parsed bracket-style [tool_name] block")
            meta["bracket_style_tool_calls_count"] = len(bracket_style_calls)
            meta["bracket_style_tool_calls"] = bracket_style_calls
            meta["notes"].extend(bracket_style_meta.get("notes", []))

        flm_inline_calls, flm_inline_meta = cls._extract_flm_inline_tool_calls(text)
        if flm_inline_calls:
            add_candidate({"tool_calls": flm_inline_calls}, "parsed FastFlowLM/Gemma inline <|tool_call> block")
            meta["flm_inline_tool_calls_count"] = len(flm_inline_calls)
            meta["flm_inline_tool_calls"] = flm_inline_calls
            meta["notes"].extend(flm_inline_meta.get("notes", []))
        elif re.search(r"<\|tool_call\|?>", text):
            meta["flm_inline_tool_calls_count"] = 0
            meta["notes"].extend(flm_inline_meta.get("notes", []))
        parse_meta: Dict[str, Any] = {"parse_notes": [], "ignored_args": {}}
        parsed = ToolArgParser._parse_any(text, parse_meta)
        if parsed:
            add_candidate(parsed, "parsed whole content")
        meta["notes"].extend(parse_meta.get("parse_notes", []))
        for block in re.findall(r"```(?:json|javascript|js|python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
            pm: Dict[str, Any] = {"parse_notes": [], "ignored_args": {}}
            val = ToolArgParser._parse_any(block, pm)
            if val:
                add_candidate(val, "parsed fenced block")
                meta["notes"].extend(pm.get("parse_notes", []))
        for obj_text in cls._extract_json_objects_from_text(text, limit=25):
            pm = {"parse_notes": [], "ignored_args": {}}
            val = ToolArgParser._parse_any(obj_text, pm)
            if val:
                add_candidate(val, "parsed embedded object")
                meta["notes"].extend(pm.get("parse_notes", []))

        recovered: List[Dict[str, Any]] = []
        for candidate, note in candidates:
            calls = cls._candidate_to_tool_call_items(candidate)
            if not calls:
                continue
            for call in calls:
                normalized = cls._normalize_recovered_tool_call(call, len(recovered))
                if normalized:
                    recovered.append(normalized)
                    meta["notes"].append(f"{note}: recovered {normalized['function']['name']}")
        unique: List[Dict[str, Any]] = []
        signatures: Set[str] = set()
        for call in recovered:
            fn = call.get("function") or {}
            sig = json.dumps({"name": fn.get("name"), "arguments": fn.get("arguments")}, ensure_ascii=False, sort_keys=True, default=str)
            if sig not in signatures:
                signatures.add(sig)
                unique.append(call)
        if not unique:
            meta["notes"].append("no recoverable fake tool_calls found")
        meta["recovered_count"] = len(unique)
        return unique, meta

    @classmethod
    def _extract_bracket_style_tool_calls(cls, text: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        meta: Dict[str, Any] = {"source": "bracket_style_tool_call", "notes": [], "source_text": text[:2000], "call_recovery": {}}
        calls: List[Dict[str, Any]] = []
        if not text or "[" not in text or "]" not in text:
            return calls, meta

        pattern = re.compile(r"(?im)(?:^|\n)\s*\[([A-Za-z_][A-Za-z0-9_]*)\]\s*")
        for idx, match in enumerate(pattern.finditer(text)):
            name = str(match.group(1) or "").strip()
            if name not in TOOL_ALLOWED_ARGS:
                meta["notes"].append(f"ignored bracket-style tool with unknown name: {name or '<empty>'}")
                continue
            suffix = text[match.end():]
            objects = cls._extract_tool_argument_objects_from_text(suffix, name, limit=1)
            if not objects:
                meta["notes"].append(f"bracket-style tool {name}: no recoverable JSON argument object")
                continue
            raw_args = objects[0]
            parse_meta: Dict[str, Any] = {"parse_notes": [], "ignored_args": {}}
            parsed_args = ToolArgParser._parse_any(raw_args, parse_meta)
            if not isinstance(parsed_args, dict):
                meta["notes"].append(f"bracket-style tool {name}: arguments were not recoverable")
                continue
            normalized_args, normalize_meta = ToolArgParser.parse_and_normalize(name, parsed_args)
            raw_arguments = json.dumps(normalized_args, ensure_ascii=False, default=str)
            call_id = f"bracket_style_call_{int(time.time() * 1000)}_{idx}"
            calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": raw_arguments},
            })
            notes = parse_meta.get("parse_notes", []) + normalize_meta.get("parse_notes", [])
            meta["notes"].append(f"recovered bracket-style tool {name}" + (": " + "; ".join(str(n) for n in notes) if notes else ""))
            meta.setdefault("call_recovery", {})[call_id] = {
                "source": "bracket_style_tool_call",
                "source_text": text[match.start():match.end() + len(raw_args)][:2000],
                "tool_name": name,
                "raw_arguments": raw_args[:4000],
                "normalized_args": normalized_args,
                "recovery_notes": notes,
            }
        return calls, meta

    @classmethod
    def _extract_xml_style_tool_calls(cls, text: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        meta: Dict[str, Any] = {"source": "xml_style_tool_call", "notes": [], "source_text": text[:2000], "call_recovery": {}}
        calls: List[Dict[str, Any]] = []
        if not text or "<tool_call" not in text.lower():
            return calls, meta

        def attr_value(segment: str, key: str, greedy: bool = False) -> str:
            match = re.search(rf"\b{re.escape(key)}\s*=\s*([\"'])", segment, flags=re.IGNORECASE)
            if not match:
                return ""
            quote = match.group(1)
            start = match.end()
            if greedy:
                close_idx = segment.lower().rfind("</tool_call>")
                if close_idx < 0:
                    close_idx = len(segment)
                end = segment.rfind(quote, start, close_idx)
            else:
                end = segment.find(quote, start)
            if end < 0:
                return ""
            return segment[start:end]

        for idx, match in enumerate(re.finditer(r"<tool_call\b.*?</tool_call>", text, flags=re.DOTALL | re.IGNORECASE)):
            segment = match.group(0)
            name = attr_value(segment, "name") or attr_value(segment, "tool") or attr_value(segment, "function")
            name = str(name or "").strip()
            if name not in TOOL_ALLOWED_ARGS:
                meta["notes"].append(f"ignored XML-style tool with unknown/missing name: {name or '<empty>'}")
                continue
            raw_args = attr_value(segment, "arguments", greedy=True) or attr_value(segment, "args", greedy=True) or attr_value(segment, "parameters", greedy=True)
            if not raw_args:
                body = re.sub(r"(?is)^<tool_call\b[^>]*>|</tool_call>\s*$", "", segment).strip()
                raw_args = body
            parse_meta: Dict[str, Any] = {"parse_notes": [], "ignored_args": {}}
            parsed_args = ToolArgParser._parse_any(raw_args, parse_meta)
            if not isinstance(parsed_args, dict):
                meta["notes"].append(f"XML-style tool {name}: arguments were not recoverable")
                continue
            normalized_args, normalize_meta = ToolArgParser.parse_and_normalize(name, parsed_args)
            raw_arguments = json.dumps(normalized_args, ensure_ascii=False, default=str)
            call_id = f"xml_style_call_{int(time.time() * 1000)}_{idx}"
            calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": raw_arguments},
            })
            notes = parse_meta.get("parse_notes", []) + normalize_meta.get("parse_notes", [])
            meta["notes"].append(f"recovered XML-style tool {name}" + (": " + "; ".join(str(n) for n in notes) if notes else ""))
            meta.setdefault("call_recovery", {})[call_id] = {
                "source": "xml_style_tool_call",
                "source_text": segment[:2000],
                "tool_name": name,
                "raw_arguments": raw_args[:4000],
                "normalized_args": normalized_args,
                "recovery_notes": notes,
            }
        return calls, meta

    @classmethod
    def _extract_flm_inline_tool_calls(cls, text: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        meta: Dict[str, Any] = {"source": "fastflowlm_inline_tool_call", "notes": [], "source_text": text, "call_recovery": {}}
        calls: List[Dict[str, Any]] = []
        if not text or not re.search(r"<\|tool_call\|?>", text):
            return calls, meta

        def append_call(name: str, raw_args_text: str, idx: int, recovered_from: str) -> None:
            if name not in TOOL_ALLOWED_ARGS:
                meta["notes"].append(f"ignored unknown inline tool: {name}")
                return
            repaired_args_text = cls._repair_flm_inline_arg_text(raw_args_text)
            parse_meta: Dict[str, Any] = {"parse_notes": [], "ignored_args": {}}
            parsed_args = ToolArgParser._parse_any(repaired_args_text, parse_meta)
            if not isinstance(parsed_args, dict):
                meta["notes"].append(f"inline tool {name}: arguments were not an object; using empty arguments")
                parsed_args = {}
            normalized_args, normalize_meta = ToolArgParser.parse_and_normalize(name, parsed_args)
            if (
                name == "terminal_send_text"
                and str(normalized_args.get("text") or "").strip()
                and "newline" not in parsed_args
                and recovered_from != "closed tag"
            ):
                normalized_args["newline"] = True
                normalize_meta.setdefault("parse_notes", []).append("inferred newline=true for recovered shell command")
            raw_arguments = json.dumps(normalized_args, ensure_ascii=False, default=str)
            call_id = f"flm_inline_call_{int(time.time() * 1000)}_{idx}"
            calls.append({
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": raw_arguments},
            })
            notes = parse_meta.get("parse_notes", []) + normalize_meta.get("parse_notes", [])
            if notes:
                meta["notes"].append(f"inline tool {name} ({recovered_from}): " + "; ".join(str(n) for n in notes))
            else:
                meta["notes"].append(f"recovered inline tool {name} ({recovered_from})")
            meta.setdefault("call_recovery", {})[call_id] = {
                "source": "fastflowlm_inline_tool_call",
                "source_text": text,
                "tool_name": name,
                "raw_inline_args": raw_args_text,
                "normalized_args": normalized_args,
                "recovered_from": recovered_from,
                "recovery_notes": notes,
            }

        pattern = re.compile(
            r"<\|tool_call\|?\>\s*call:([A-Za-z_][A-Za-z0-9_]*)\s*(\{.*?\})\s*<tool_call\|>",
            flags=re.DOTALL,
        )
        for idx, match in enumerate(pattern.finditer(text)):
            name = match.group(1).strip()
            raw_args_text = match.group(2).strip()
            append_call(name, raw_args_text, idx, "closed tag")
        closed_count = len(calls)
        open_pattern = re.compile(r"<\|tool_call\|?\>\s*call:([A-Za-z_][A-Za-z0-9_]*)", flags=re.DOTALL)
        for match in open_pattern.finditer(text):
            name = match.group(1).strip()
            if name not in TOOL_ALLOWED_ARGS:
                meta["notes"].append(f"open inline tool {name}: waiting for complete/known tool name")
                continue
            suffix = text[match.end():]
            next_open_match = re.search(r"<\|tool_call\|?>", suffix)
            next_open_idx = next_open_match.start() if next_open_match else -1
            close_idx = suffix.find("<tool_call|>")
            if close_idx >= 0 and (next_open_idx < 0 or close_idx < next_open_idx):
                continue
            objects = cls._extract_tool_argument_objects_from_text(suffix, name, limit=1)
            if not objects:
                if name == "terminal_send_text":
                    probe_meta = {"source_text": text, "raw_inline_args": suffix.strip()}
                    candidates = cls._recover_terminal_send_text_candidates(probe_meta, suffix)
                    if candidates:
                        append_call(name, suffix.strip(), closed_count + len(calls), "missing argument object")
                    else:
                        meta["notes"].append("open inline terminal_send_text: missing JSON arguments and no unambiguous command text; not executed")
                    continue
                meta["notes"].append(f"open inline tool {name}: no recoverable JSON object")
                continue
            append_call(name, objects[0], closed_count + len(calls), "missing closing tag")
        meta["count"] = len(calls)
        return calls, meta

    @staticmethod
    def _repair_flm_inline_arg_text(text: str) -> str:
        # Gemma/FLM templates encode string quotes in tool args as <|"|>-like
        # tokens; the most common literal in raw output is <|"|>. Convert these
        # back before the tolerant JSON/Python argument parser runs.
        repaired = (text or "").replace('<|"|>', '"')
        repaired = repaired.replace("<|'|>", "'")
        repaired = repaired.replace("<|\"|>", '"')
        return repaired

    @staticmethod
    def _extract_json_objects_from_text(text: str, limit: int = 20) -> List[str]:
        objects: List[str] = []
        for start, ch0 in enumerate(text):
            if ch0 not in "[{":
                continue
            stack: List[str] = []
            quote: Optional[str] = None
            escape = False
            for i in range(start, len(text)):
                ch = text[i]
                if quote:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == quote:
                        quote = None
                    continue
                if ch in {'"', "'"}:
                    quote = ch
                    continue
                if ch in "[{":
                    stack.append("}" if ch == "{" else "]")
                    continue
                if ch in "}]":
                    if not stack or ch != stack[-1]:
                        break
                    stack.pop()
                    if not stack:
                        objects.append(text[start:i+1])
                        break
            if len(objects) >= limit:
                break
        return sorted(set(objects), key=len, reverse=True)[:limit]

    @classmethod
    def _extract_tool_argument_objects_from_text(cls, text: str, tool_name: str, limit: int = 20) -> List[str]:
        objects = cls._extract_json_objects_from_text(text, limit=max(limit, 10))
        allowed = TOOL_ALLOWED_ARGS.get(tool_name) or set()
        prefix = cls._extract_partial_object_prefix(text, allowed)
        if prefix and prefix not in objects:
            objects.append(prefix)
        scored: List[Tuple[int, int, str]] = []
        for obj in objects:
            parse_meta: Dict[str, Any] = {"parse_notes": [], "ignored_args": {}}
            parsed = ToolArgParser._parse_any(obj, parse_meta)
            key_score = 0
            if isinstance(parsed, dict):
                key_score = sum(1 for key in parsed if key in allowed)
            scored.append((key_score, len(obj), obj))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [obj for key_score, _length, obj in scored if key_score > 0][:limit] or [obj for _key_score, _length, obj in scored[:limit]]

    @staticmethod
    def _extract_partial_object_prefix(text: str, allowed_keys: Optional[Set[str]] = None) -> Optional[str]:
        start = text.find("{")
        if start < 0:
            return None
        quote: Optional[str] = None
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if quote:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == quote:
                    quote = None
                continue
            if ch in {'"', "'"}:
                quote = ch
                continue
            if ch == ",":
                candidate = text[start:i].rstrip() + "}"
                parse_meta: Dict[str, Any] = {"parse_notes": [], "ignored_args": {}}
                parsed = ToolArgParser._parse_any(candidate, parse_meta)
                if isinstance(parsed, dict):
                    keys = set(parsed.keys())
                    if not allowed_keys or keys.intersection(allowed_keys):
                        return candidate
        return None

    @staticmethod
    def _looks_like_fake_tool_call_content(content: str) -> bool:
        raw = content or ""
        text = raw.lower()
        if not text.strip():
            return False
        bracket_names = {
            str(name).lower()
            for name in re.findall(r"(?im)^\s*\[([A-Za-z_][A-Za-z0-9_]*)\]\s*(?:$|\{)", raw)
        }
        if bracket_names.intersection({str(name).lower() for name in TOOL_ALLOWED_ARGS}):
            return True
        if "tool_calls" in text or "function_calls" in text or "toolcalls" in text or re.search(r"<\|tool_call\|?>", text):
            return True
        return any(f'"{name.lower()}"' in text or f"'{name.lower()}'" in text for name in TOOL_ALLOWED_ARGS)

    @staticmethod
    def _looks_like_task_completion_content(content: str) -> bool:
        """Return True only when visible content clearly says the task is complete."""
        text = (content or "").strip().lower()
        if not text:
            return False
        completion_markers = (
            "task complete", "completed the task", "all done", "done.", "finished.",
            "zadanie zakończone", "zadanie zakonczone", "ukończone", "ukonczone",
            "przegląd zakończony", "przeglad zakonczony", "raport końcowy", "raport koncowy",
            "final report", "finish_task",
        )
        return any(marker in text for marker in completion_markers)

    @staticmethod
    def _extract_described_command(content: str) -> Optional[str]:
        """Extract a COMMAND block from model prose, if present."""
        text = content or ""
        patterns = (
            r"(?ims)^\s*(?:COMMAND|KOMENDA)\s*:\s*\[([^\]]{1,1000})\]",
            r"(?ims)^\s*(?:COMMAND|KOMENDA)\s*:\s*`([^`]{1,1000})`",
            r"(?ims)^\s*(?:COMMAND|KOMENDA)\s*:\s*([^\n]{1,1000})",
        )
        for pattern in patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            command = re.sub(r"\s+", " ", match.group(1)).strip()
            command = command.strip("[]` ")
            if command:
                return command[:1000]
        return None

    @classmethod
    def _looks_like_described_next_tool_action(cls, content: str, thinking: str = "") -> bool:
        """Detect responses that describe a next action instead of executing a tool.

        This catches natural language like "I will now run ..." and structured
        ACTION/COMMAND templates. Such responses are not task completion; they
        are a stalled tool step and should be converted into a native tool call.
        """
        visible = content or ""
        combined = f"{content or ''}\n{thinking or ''}".strip()
        text = combined.lower()
        if not text:
            return False
        if re.search(r"<\|tool_call\|?>", text) or "tool_calls" in text:
            return False
        if cls._looks_like_task_completion_content(visible):
            return False

        # Structured action plans from some models, e.g.:
        # ACTION: ... COMMAND: [cd directory]
        if cls._extract_described_command(visible):
            return True
        if re.search(r"(?im)^\s*(action|akcja)\s*:", visible) and re.search(r"(?im)^\s*(command|komenda)\s*:", visible):
            return True

        future_action_patterns = (
            r"\bi will now\b", r"\bi will use\b", r"\bi will read\b", r"\bi will search\b",
            r"\bi will inspect\b", r"\bi will check\b", r"\bi will run\b", r"\bi will execute\b",
            r"\bi should now\b", r"\bnext step\b", r"\bnext logical step\b",
            r"\bi need to read\b", r"\bi need to search\b", r"\bi need to inspect\b", r"\bi need to run\b",
            r"\bi'll now\b", r"\bi’ll now\b", r"\bi am going to\b", r"\bi'm going to\b", r"\bi’m going to\b",
            r"\bteraz przeczytam\b", r"\bteraz sprawdzę\b", r"\bteraz sprawdze\b", r"\bteraz uruchomię\b", r"\bteraz uruchomie\b",
            r"\bnastępny krok\b", r"\bnastepny krok\b", r"\bmuszę przeczytać\b", r"\bmusze przeczytac\b", r"\bmuszę uruchomić\b", r"\bmusze uruchomic\b",
        )
        action_words = (
            "read", "search", "inspect", "check", "run", "execute", "list", "grep", "command",
            "file_read", "file_search", "terminal_read", "terminal_send_text", "terminal_send_keys",
            "przeczyt", "sprawdz", "wyszuk", "uruchom", "komend", "polecen",
        )
        command_line_hint = bool(re.search(r"(?m)^\s*(?:cd|ls|pwd|cat|sed|grep|find|python|python3|pytest|npm|nmap|curl|git|mkdir|touch)\b", combined))
        path_hint = bool(re.search(r'[`\'\"]?[\w./-]+\.(?:php|py|js|ts|json|yml|yaml|md|txt|sh|ini|env|lock|xml|html|css)[`\'\"]?', text))
        has_future_action = any(re.search(p, text) for p in future_action_patterns)
        has_action_word = any(word in text for word in action_words)
        return has_future_action and (has_action_word or path_hint or command_line_hint)

    def _build_described_action_nudge(self, content: str, thinking: str = "") -> str:
        preview = self._trim_text_middle((content or thinking or "").strip(), 1400)
        command = self._extract_described_command(content or "")
        command_hint = ""
        if command:
            command_hint = (
                "\nYou included this COMMAND block but did not execute it:\n"
                f"{command}\n"
                "Execute that exact command now with terminal_send_text in the correct session.\n"
            )
        if self._use_flm_inline_tools():
            example_command = command or "ls -lia"
            return (
                "[runtime_continuation_required]\n"
                "Your previous response described the next step but did not execute it. This is not task completion. "
                "In FLM inline tool mode, do not write ACTION/COMMAND prose and stop. Emit exactly ONE inline tool call now, then stop generating.\n"
                f"{command_hint}"
                "Use the action you just described. Examples:\n"
                f"<|tool_call>call:terminal_send_text{{\"text\":\"{example_command}\",\"newline\":true}}<tool_call|>\n"
                "<|tool_call>call:file_read{\"path\":\"src/app.py\",\"start_line\":1,\"end_line\":200}<tool_call|>\n"
                "<|tool_call>call:terminal_read{\"max_chars\":6000}<tool_call|>\n"
                "Call finish_task only after the user's task is actually complete, not after a plan.\n"
                f"Previous non-executed response preview:\n{preview}\n"
                "[/runtime_continuation_required]"
            )
        return (
            "Your previous response described the next step but did not execute it. This is not task completion. "
            "Do not output ACTION/COMMAND prose without tool_calls. Use the active tool-calling mode now for the action you described, "
            "or call finish_task only if the user's task is actually complete."
            f"{command_hint}\nPrevious non-executed response preview:\n{preview}"
        )

    def _build_generic_continuation_nudge(self, content: str, thinking: str = "") -> str:
        preview = self._trim_text_middle((content or thinking or "").strip(), 1200)
        if self._use_flm_inline_tools():
            return (
                "[runtime_continue_long_running_task]\n"
                "Your previous assistant message had no executable tool_calls and did not clearly finish the task. "
                "Continue working. Emit exactly ONE inline tool call now. Prefer terminal_read, terminal_list_sessions, "
                "terminal_send_text, file_search, file_read, sleep, or finish_task only when actually complete.\n"
                f"Previous message preview:\n{preview}\n"
                "[/runtime_continue_long_running_task]"
            )
        return (
            "Your previous assistant message had no executable tool_calls and did not clearly finish the task. "
            "Continue working with the active tool-calling mode now. Prefer terminal_list_sessions, terminal_read, terminal_send_text, "
            "file_search, file_read, sleep, or finish_task only when the task is actually complete.\n"
            f"Previous message preview:\n{preview}"
        )

    @staticmethod
    def _candidate_to_tool_call_items(candidate: Any) -> List[Any]:
        if isinstance(candidate, dict):
            for key in ("tool_calls", "toolCalls", "tools", "function_calls", "functionCalls"):
                value = candidate.get(key)
                if isinstance(value, list):
                    return value
                if isinstance(value, dict):
                    return [value]
            if any(k in candidate for k in ("function", "name", "tool", "tool_name", "function_name")):
                return [candidate]
        if isinstance(candidate, list):
            return candidate
        return []

    @staticmethod
    def _normalize_recovered_tool_call(item: Any, idx: int) -> Optional[Dict[str, Any]]:
        if not isinstance(item, dict):
            return None
        fn = item.get("function") if isinstance(item.get("function"), dict) else {}
        name = fn.get("name") or item.get("name") or item.get("tool") or item.get("tool_name") or item.get("function_name")
        if not name:
            return None
        name = str(name).strip()
        if name not in TOOL_ALLOWED_ARGS:
            return None
        args = fn.get("arguments") if "arguments" in fn else item.get("arguments", item.get("args", item.get("parameters", item.get("input", {}))))
        if args is None:
            args = {}
        raw_arguments = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        return {"id": str(item.get("id") or f"recovered_call_{int(time.time())}_{idx}"), "type": "function", "function": {"name": name, "arguments": raw_arguments}}

    @staticmethod
    def _tool_schema_hint(tool_name: str) -> str:
        examples = {
            "terminal_read": '{"session_id":"session_2","max_chars":6000}',
            "terminal_send_text": '{"session_id":"session_2","text":"ls -la","newline":true}',
            "terminal_send_keys": '{"session_id":"session_2","keys":["CTRL_C"]}',
            "terminal_resize": '{"session_id":"session_2","cols":120,"rows":30}',
            "terminal_create_session": '{}',
            "terminal_list_sessions": '{}',
            "terminal_switch_session": '{"session_id":"session_2"}',
            "terminal_close_session": '{"session_id":"session_2"}',
            "sleep": '{"seconds":1}',
            "file_search": '{"query":"TODO","path":".","search_filenames":true,"search_contents":true,"max_results":50}',
            "file_read": '{"path":"src/app.py","start_line":1,"end_line":80}',
            "file_write": '{"path":"src/app.py","start_line":42,"end_line":47,"content":"replacement\\n"}',
            "memory_save": '{"text":"Concise task-relevant fact.","tags":["repo"],"importance":4}',
            "memory_search": '{"query":"repository root","max_items":5}',
            "memory_list": '{"max_items":10}',
            "memory_forget": '{"memory_id":"mem_0001"}',
            "finish_task": '{"summary":"I completed the task."}',
        }
        allowed = sorted(TOOL_ALLOWED_ARGS.get(tool_name, []))
        allowed_text = ", ".join(allowed) if allowed else "no known arguments"
        example = examples.get(tool_name, "one JSON object with only schema-valid keys")
        return f"Allowed keys for {tool_name or 'the selected tool'}: {allowed_text}. Correct argument example: {example}."

    @staticmethod
    def _tool_discipline_event(kind: str, tool_name: str, violation: str, correction: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "kind": kind,
            "tool_name": tool_name or "unknown_tool",
            "violation": violation,
            "correction": correction,
            "details": to_jsonable(details or {}),
        }

    def _build_tool_discipline_feedback(self, events: List[Dict[str, Any]]) -> str:
        inline_mode = bool(self._use_flm_inline_tools() or self.native_tooling_disabled)
        lines = [
            "[tool_discipline]",
            "CORRECTIVE TOOL-CALL FEEDBACK.",
            "The runtime may repair and execute recoverable tool-call mistakes, but the next tool call should use the correct format.",
            "Use the active tool mode now.",
            "For the next action, correct the behavior immediately while continuing the task.",
        ]
        if inline_mode:
            lines.append("FLM inline tool mode is active: emit exactly one inline tool call and stop.")
        else:
            lines.append("Normal tool mode is active: use API-native tool_calls only. Do not write textual pseudo tool-call markers in assistant content.")
        for idx, event in enumerate(events, start=1):
            tool_name = str(event.get("tool_name") or "unknown_tool")
            lines.append(f"Violation {idx}: {event.get('violation')}")
            lines.append(f"Correction {idx}: {event.get('correction')}")
            lines.append(f"Schema {idx}: {self._tool_schema_hint(tool_name)}")
            details = event.get("details") or {}
            if details:
                lines.append(f"Details {idx}: {json.dumps(to_jsonable(details), ensure_ascii=False, default=str)[:1200]}")
        lines.extend([
            "Hard rules now:",
            "- Use API-native tool_calls and keep assistant content empty/null for tool calls." if not inline_mode else "- Emit exactly one FLM inline tool call and stop.",
            "- Tool arguments must be exactly one valid JSON object, with quoted keys, JSON booleans/null, and no comments or debug/truncation artifacts.",
            "- Do not use XML/HTML parameter tags such as <param_value>, <text_value>, <newline_param_value>, or closing tag fragments.",
            "- terminal_send_text requires a non-empty text argument; put the command inside the JSON text value.",
            "- For multiline or quote-heavy shell text, avoid echo -e \"...\". Use a quoted heredoc: cat <<'EOF' ... EOF.",
            "- If you see dquote>, quote>, bquote>, heredoc>, pipe>, cmdsubst>, or math>, send CTRL_C to that session_id, verify with terminal_read, then retry safely.",
            "- If the same action failed twice, do not repeat it. Pivot: change the hypothesis, tool, session, command family, or ask for missing context.",
            "- A bare tool name or partial textual tool-call marker is incomplete; use terminal_list_sessions/terminal_read until you have a complete command.",
            "- Do not include unknown keys. Do not include request-truncation notes or parser artifacts.",
            "- Required arguments must be present and non-empty.",
            "- Do not call finish_task after terminal actions until terminal_read verifies the resulting output.",
            "- If unsure, call terminal_list_sessions, terminal_read, or file_search using the active tool mode; if complete, call finish_task.",
            "[/tool_discipline]",
        ])
        return "\n".join(lines)

    async def _append_tool_discipline_feedback(self, step: int, events: List[Dict[str, Any]]) -> None:
        if not events:
            return
        # Deduplicate very similar events so the model gets one strong correction
        # instead of many noisy copies after multi-tool responses.
        unique: List[Dict[str, Any]] = []
        seen: Set[str] = set()
        for event in events:
            key = json.dumps({
                "kind": event.get("kind"),
                "tool_name": event.get("tool_name"),
                "violation": event.get("violation"),
            }, ensure_ascii=False, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            unique.append(event)
        feedback = self._build_tool_discipline_feedback(unique)
        self.messages.append({"role": "user", "content": feedback})
        await self.emit_llm("tool_discipline_feedback", {
            "step": step,
            "count": len(unique),
            "events": unique,
            "feedback": feedback,
        })

    def _tool_failure_signature(self, name: str, args: Dict[str, Any], result: Dict[str, Any]) -> str:
        stable_args = to_jsonable(args)
        if isinstance(stable_args, dict):
            stable_args = {key: stable_args.get(key) for key in sorted(stable_args)}
        return json.dumps({
            "name": name,
            "args": stable_args,
            "error_code": result.get("error_code"),
            "error": str(result.get("error") or "")[:300],
        }, ensure_ascii=False, sort_keys=True, default=str)

    def _record_tool_failure(self, name: str, args: Dict[str, Any], result: Dict[str, Any]) -> int:
        if not hasattr(self, "tool_failure_counts"):
            self.tool_failure_counts = {}
        signature = self._tool_failure_signature(name, args, result)
        count = int(self.tool_failure_counts.get(signature, 0)) + 1
        self.tool_failure_counts[signature] = count
        return count

    @staticmethod
    def _shell_semantic_signature(text: Any) -> Dict[str, Any]:
        raw_text = str(text or "").strip()
        try:
            parts = shlex.split(raw_text)
        except Exception:
            parts = raw_text.split()
        command = Path(parts[0]).name.lower() if parts else ""
        option_value_prefixes = {"-p", "--port", "--ports", "-u", "--user", "--username", "--host", "--target", "--url", "--threads", "-t"}
        options: List[str] = []
        entities: List[str] = []
        index = 1
        while index < len(parts):
            token = str(parts[index] or "").strip()
            lower_token = token.lower()
            if not token:
                index += 1
                continue
            if token.startswith("-"):
                if "=" in token:
                    option_name, option_value = token.split("=", 1)
                    option_name_lower = option_name.lower()
                    if option_name_lower in option_value_prefixes:
                        options.append(f"{option_name_lower}={option_value[:80]}")
                    else:
                        options.append(option_name_lower)
                elif lower_token in option_value_prefixes and index + 1 < len(parts):
                    options.append(f"{lower_token}={str(parts[index + 1])[:80]}")
                    index += 1
                else:
                    options.append(lower_token)
                index += 1
                continue
            if re.search(r"(?:\d{1,3}\.){3}\d{1,3}", token) or re.match(r"https?://", token, re.IGNORECASE):
                entities.append(token[:120])
            elif re.match(r"^[A-Za-z0-9_.-]+\.[A-Za-z]{2,}(:\d+)?(/.*)?$", token):
                entities.append(token[:120])
            elif "/" in token and not token.startswith((".", "/tmp/", "tmp/")):
                entities.append(token[:120])
            elif not entities:
                entities.append(token[:120])
            index += 1
        signature = {
            "command": command,
            "options": sorted(dict.fromkeys(options))[:20],
            "entities": sorted(dict.fromkeys(entities))[:8],
        }
        if not command and raw_text:
            signature["raw"] = re.sub(r"\s+", " ", raw_text)[:180]
        return signature

    def _action_signature(self, name: str, args: Dict[str, Any]) -> str:
        safe_args = args if isinstance(args, dict) else {}
        if name == "terminal_send_text":
            semantic = self._shell_semantic_signature(safe_args.get("text"))
            return f"{name}:semantic={json.dumps(semantic, ensure_ascii=False, sort_keys=True, default=str)}"
        if name == "terminal_send_keys":
            keys = ",".join(str(k) for k in safe_args.get("keys") or [])[:120]
            return f"{name}:keys={keys}"
        if name in {"file_read", "file_write"}:
            return f"{name}:path={str(safe_args.get('path') or '')[:180]}"
        if name == "file_search":
            return f"{name}:query={str(safe_args.get('query') or '')[:180]}"
        stable_args = to_jsonable(safe_args)
        if isinstance(stable_args, dict):
            stable_args = {key: stable_args.get(key) for key in sorted(stable_args)}
        return f"{name}:{json.dumps(stable_args, ensure_ascii=False, sort_keys=True, default=str)[:240]}"

    def _repeat_action_window(self) -> int:
        if self.control_mode == "fast":
            return 10
        if self.control_mode == "strict":
            return 30
        return 16

    @staticmethod
    def _has_meaningful_output(text: Any) -> bool:
        cleaned = PtyTerminal._strip_terminal_control_sequences(str(text or "")).strip()
        return bool(cleaned)

    def _tool_result_status(self, name: str, result: Dict[str, Any], repeated_without_signal: bool) -> str:
        ok = bool(result.get("ok", True))
        if not ok:
            status = str(result.get("error_code") or "failed")
            if status in {"session_busy", "session_working", "verification_required", "polling_too_early"}:
                return "blocked"
            return status or "failed"
        status = "success"
        try:
            result_count = int(result.get("count") or 0)
        except Exception:
            result_count = 0
        if name in {"file_search", "memory_search"} and result_count <= 0:
            status = "no_new_signal"
        elif name == "terminal_read" and not self._has_meaningful_output(result.get("new_output") or result.get("output") or ""):
            status = "no_new_signal"
        elif name in {"terminal_send_text", "terminal_send_keys"}:
            delayed = result.get("terminal_output_after_delay") if isinstance(result.get("terminal_output_after_delay"), dict) else {}
            if delayed.get("error_code"):
                status = str(delayed.get("error_code") or "failed")
            elif not self._has_meaningful_output(delayed.get("new_output") or ""):
                status = "no_new_signal"
        if repeated_without_signal and name not in {"terminal_read", "sleep", "terminal_resize", "terminal_list_sessions"}:
            return "repeated_no_new_signal"
        return status

    async def _record_tool_action(self, step: int, name: str, args: Dict[str, Any], result: Dict[str, Any]) -> int:
        signature = self._action_signature(name, args)
        semantic_signature = self._shell_semantic_signature(args.get("text")) if name == "terminal_send_text" and isinstance(args, dict) else {}
        item = {
            "step": int(step or 0),
            "tool_name": name,
            "signature": signature,
            "semantic_signature": semantic_signature,
            "ok": bool(result.get("ok", True)),
            "error_code": result.get("error_code"),
            "control_mode": self.control_mode,
            "created_at": time.time(),
        }
        self.recent_action_signatures.append(item)
        recent = list(self.recent_action_signatures)[-self._repeat_action_window():]
        count = sum(1 for action in recent if action.get("signature") == signature)
        threshold = self._repeat_action_threshold()
        repeated_without_signal = count >= threshold
        if self.cfg.memory_enabled and self.memory and self.control_mode in {"balanced", "strict"} and name not in {"memory_save", "memory_search", "memory_list", "memory_forget"}:
            signature_hash = hashlib.sha1(signature.encode("utf-8", errors="replace")).hexdigest()[:8]
            ok = bool(result.get("ok", True))
            status = self._tool_result_status(name, result, repeated_without_signal)
            self.memory.save_variable("last_action.tool", name, kind="action", tags=["runtime", "action"], importance=2, confidence=1.0, source="runtime")
            self.memory.save_variable("last_action.result", status, kind="action", tags=["runtime", "action"], importance=2, confidence=1.0, source="runtime")
            self.memory.save_variable(
                f"action.{signature_hash}.status",
                status,
                kind="failure" if status in {"failed", "blocked", "no_new_signal", "repeated_no_new_signal"} or not ok else "action",
                tags=["runtime", "action", name],
                importance=4 if status == "repeated_no_new_signal" else 3,
                confidence=1.0,
                source="runtime",
            )
        if (
            self.control_mode in {"balanced", "strict"}
            and name not in {"terminal_read", "sleep", "terminal_resize", "terminal_list_sessions", "memory_save", "memory_search", "memory_list"}
            and count == threshold
        ):
            await self.emit_llm("repeated_action_pivot", {
                "step": step,
                "tool_name": name,
                "signature": signature,
                "semantic_signature": semantic_signature,
                "count": count,
                "control_mode": self.control_mode,
                "instruction": "The same class of action is repeating. If it has not produced new evidence or progress, pivot: change the information source, assumption, tool, target, sequence, or ask for missing context.",
            })
            self.supervisor_pending_reasons.append(f"repeated_action:{name}")
            if self.control_mode == "strict":
                await self._register_control_directive(
                    "supervisor",
                    "The same class of action just repeated. Do not run that same command/action signature again unless you changed a meaningful variable or found new evidence. Pivot to a different information source, assumption, tool, target, sequence, or ask for missing context.",
                    int(step or 0),
                    reason=f"strict_repeated_action:{name}",
                )
        return count

    def _remember_recovered_tool_call_meta(self, tool_calls: List[Dict[str, Any]], recovery_meta: Dict[str, Any]) -> None:
        call_recovery = recovery_meta.get("call_recovery") if isinstance(recovery_meta, dict) else None
        if not isinstance(call_recovery, dict):
            return
        for tc in tool_calls or []:
            call_id = str(tc.get("id") or "")
            if call_id and isinstance(call_recovery.get(call_id), dict):
                self.tool_call_recovery_meta[call_id] = dict(call_recovery[call_id])

    @staticmethod
    def _looks_like_shell_command_text(text: str) -> bool:
        stripped = str(text or "").strip()
        if not stripped:
            return False
        if re.match(r"(?i)^(terminal session|the terminal|i need|i will|let me|next i|now i|assistant|thinking)\b", stripped):
            return False
        if "\n" in stripped:
            return True
        first = stripped.split(None, 1)[0]
        if first[:1].isupper() and not any(ch in first for ch in "./:-_"):
            return False
        return bool(re.fullmatch(r"[A-Za-z0-9_./:-]+", first)) and not stripped.startswith(("{", "[", "<|"))

    @classmethod
    def _extract_bare_terminal_command_from_inline_tail(cls, text: str) -> Optional[str]:
        value = str(text or "")
        if not value.strip():
            return None
        match = re.search(r"<\|tool_call\|?\>\s*call:terminal_send_text", value, flags=re.DOTALL)
        if match:
            value = value[match.end():]
        for marker in ("<tool_call|>", "<|tool_call|>", "<|tool_call>"):
            marker_idx = value.find(marker)
            if marker_idx >= 0:
                value = value[:marker_idx]
        value = value.strip()
        if not value or value.startswith(("{", "[", '"', "'")):
            return None
        line = next((line.strip() for line in value.splitlines() if line.strip()), "")
        return line if cls._looks_like_shell_command_text(line) else None

    @classmethod
    def _recover_terminal_send_text_candidates(cls, recovery_meta: Dict[str, Any], raw_args: Any) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []

        def add(text: Any, source: str, newline: Optional[bool] = None) -> None:
            value = str(text or "").strip()
            if not value:
                return
            for existing in candidates:
                if existing.get("text") == value:
                    existing["source"] = f"{existing.get('source')},{source}"
                    if newline is not None and "newline" not in existing:
                        existing["newline"] = bool(newline)
                    return
            item = {"text": value, "source": source}
            if newline is not None:
                item["newline"] = bool(newline)
            if item not in candidates:
                candidates.append(item)

        for source_name, source_value in (
            ("raw_arguments", raw_args),
            ("raw_inline_args", recovery_meta.get("raw_inline_args")),
        ):
            if source_value is None:
                continue
            parsed, _candidate_meta = ToolArgParser.parse_and_normalize("terminal_send_text", source_value)
            if isinstance(parsed, dict) and str(parsed.get("text") or "").strip():
                add(parsed.get("text"), source_name, parsed.get("newline") if "newline" in parsed else None)

        for source_name, source_value in (
            ("source_text", recovery_meta.get("source_text")),
            ("raw_inline_args", recovery_meta.get("raw_inline_args")),
            ("raw_arguments", raw_args),
        ):
            text = str(source_value or "")
            if not text:
                continue
            for obj in cls._extract_tool_argument_objects_from_text(text, "terminal_send_text", limit=5):
                parsed, _candidate_meta = ToolArgParser.parse_and_normalize("terminal_send_text", obj)
                if isinstance(parsed, dict) and str(parsed.get("text") or "").strip():
                    add(parsed.get("text"), f"{source_name}:object", parsed.get("newline") if "newline" in parsed else None)
            for block in re.findall(r"```(?:bash|sh|shell|console)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE):
                add(block, f"{source_name}:fenced", True)
            for match in re.finditer(r"(?im)^\s*(?:COMMAND|cmd|run|execute)\s*[:=]\s*(.+)$", text):
                add(match.group(1), f"{source_name}:command_line", True)
            bare_command = cls._extract_bare_terminal_command_from_inline_tail(text)
            if bare_command:
                add(bare_command, f"{source_name}:inline_tail", True)

        return [item for item in candidates if cls._looks_like_shell_command_text(str(item.get("text") or ""))]

    async def _repair_tool_args_before_execution(
        self,
        name: str,
        args: Dict[str, Any],
        raw_args: Any,
        tc: Dict[str, Any],
        parse_meta: Dict[str, Any],
        step: int,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if name != "terminal_send_text" or str(args.get("text") or "").strip():
            return args, parse_meta
        call_id = str(tc.get("id") or "")
        recovery_meta = self.tool_call_recovery_meta.get(call_id, {})
        candidates = self._recover_terminal_send_text_candidates(recovery_meta, raw_args)
        if len(candidates) != 1:
            if candidates:
                parse_meta.setdefault("parse_notes", []).append(f"terminal_send_text text recovery ambiguous: {len(candidates)} candidates")
            return args, parse_meta
        repaired = dict(args)
        candidate = candidates[0]
        repaired["text"] = str(candidate["text"])
        newline_sources = str(
            recovery_meta.get("raw_inline_args")
            if isinstance(recovery_meta, dict) and recovery_meta.get("raw_inline_args") is not None
            else raw_args
        )
        explicit_newline = bool(re.search(r"\b(newline|enter|press_enter|submit|return)\b", newline_sources))
        if "newline" in candidate and (not explicit_newline or "newline" not in repaired):
            repaired["newline"] = bool(candidate["newline"])
        if not explicit_newline and recovery_meta.get("recovered_from") in {"missing closing tag", "missing argument object"}:
            repaired["newline"] = True
        parse_meta.setdefault("parse_notes", []).append(f"recovered missing terminal_send_text.text from {candidate.get('source')}")
        await self.emit_llm("tool_call_repaired", {
            "step": step,
            "tool_name": name,
            "repair": "missing_text_recovered",
            "tool_call_id": call_id,
            "source": candidate.get("source"),
            "text_preview": repaired["text"][:300],
            "newline": repaired.get("newline"),
            "recovery_meta": recovery_meta,
        })
        return repaired, parse_meta

    async def _execute_tool_call(self, tc: Dict[str, Any], step: int) -> List[Dict[str, Any]]:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments") or "{}"
        args, parse_meta = ToolArgParser.parse_and_normalize(name, raw_args)
        args, parse_meta = await self._repair_tool_args_before_execution(name, args, raw_args, tc, parse_meta, step)
        discipline_events: List[Dict[str, Any]] = []
        if name not in TOOL_ALLOWED_ARGS:
            discipline_events.append(self._tool_discipline_event(
                kind="unknown_tool",
                tool_name=name or "unknown_tool",
                violation=f"You attempted to call an unknown tool: {name or '<empty>'}.",
                correction="Use only one of the declared tools from the system tool list, with a valid JSON argument object.",
                details={"raw_arguments": raw_args},
            ))
        # FLM/Gemma tool templates sometimes arrive through the OpenAI-compatible
        # stream as repairable argument text, e.g. {{...}} or <|"|>quoted<|"|>
        # values. If the tolerant parser produced a valid schema-only argument
        # object, accept it silently. Penalizing benign repairs here can deadlock
        # the loop after finish_task: the task is actually finished, but the model
        # receives corrective feedback and tries to continue.
        ignored_args = parse_meta.get("ignored_args") or {}
        if ignored_args:
            discipline_events.append(self._tool_discipline_event(
                kind="malformed_tool_arguments",
                tool_name=name,
                violation="Your tool arguments contained unknown/ignored keys.",
                correction="Emit exactly one clean JSON object using only the tool schema keys. Do not include aliases, comments, debug fields, or truncation artifacts.",
                details={"parse_meta": parse_meta, "raw_arguments": raw_args, "parsed_arguments": args},
            ))
        elif parse_meta.get("parse_notes"):
            await self.emit_llm("tool_argument_repair_accepted", {
                "step": step,
                "tool_name": name,
                "parse_notes": parse_meta.get("parse_notes"),
                "raw_arguments": raw_args,
                "parsed_arguments": args,
                "reason": "Arguments were repaired into a valid schema-only object, so no negative tool-discipline feedback was sent.",
            })
        tool_stream_id = await self._start_tool_execution_stream(step, tc.get("id"), name)
        capture_terminal_after = self._should_auto_capture_terminal_after_tool(name, args)
        terminal_cursor_before = None
        if capture_terminal_after and name not in {"terminal_send_text", "terminal_send_keys"}:
            target_session, _target_meta = self.terminal_manager.target_session(args, auto_create_if_busy=False) if name.startswith("terminal_") else (self.get_session(), {})
            terminal_cursor_before = target_session.terminal.cursor() if target_session else self.terminal.cursor()
        tool_call_payload = {
            "step": step,
            "id": tc.get("id"),
            "name": name,
            "raw_arguments": raw_args,
            "parsed_arguments": args,
            "parse_meta": parse_meta,
            # The live GUI already renders this through the tool execution stream.
            # Keep the structured event in JSONL/history for debugging, but hide the duplicate card in the panel.
            "ui_hidden": True,
        }
        await self._emit_stream_delta(tool_stream_id, "tool", self._format_tool_call_for_stream(tool_call_payload))
        await self.emit_llm("tool_call", tool_call_payload)
        result: Dict[str, Any] = {}
        try:
            result = await self._call_tool(name, args)
            if capture_terminal_after:
                delay_ms = max(0, min(int(self.cfg.terminal_tool_delay_ms), 10_000))
                if delay_ms:
                    await self._emit_stream_delta(tool_stream_id, "tool", f"\nwaiting {delay_ms} ms for terminal output...\n")
                terminal_cursor_for_capture = result.get("_terminal_cursor_before", terminal_cursor_before)
                session_id_for_capture = result.get("session_id") or args.get("session_id")
                await self._attach_delayed_terminal_output(result, name, terminal_cursor_for_capture, session_id=session_id_for_capture)
                if name in {"terminal_send_text", "terminal_send_keys"}:
                    detail = str(args.get("text") if name == "terminal_send_text" else ",".join(str(k) for k in (args.get("keys") or [])))
                    await self._update_terminal_work_after_action(self.get_session(session_id_for_capture), name, detail, result)
                terminal_after = result.get("terminal_output_after_delay") or {}
                new_output = str(terminal_after.get("new_output") or "")
                if new_output:
                    await self._emit_stream_delta(tool_stream_id, "result", "\n[terminal output after delay]\n")
                    await self._emit_stream_text(tool_stream_id, "result", new_output)
            if parse_meta.get("ignored_args"):
                result["ignored_args"] = parse_meta["ignored_args"]
            if parse_meta.get("parse_notes"):
                result["arg_parse_notes"] = parse_meta["parse_notes"]
            repeated_action_count = await self._record_tool_action(step, name, args, result)
            if repeated_action_count > 1:
                result["repeated_action_count"] = repeated_action_count
            repeated_failure_count = 0
            if not bool(result.get("ok", True)) and result.get("error_code") not in {"polling_too_early"}:
                repeated_failure_count = self._record_tool_failure(name, args, result)
                result["repeated_failure_count"] = repeated_failure_count
                if repeated_failure_count >= 2:
                    await self.emit_llm("repeated_tool_failure_pivot", {
                        "step": step,
                        "tool_name": name,
                        "count": repeated_failure_count,
                        "args": args,
                        "error": result.get("error"),
                        "error_code": result.get("error_code"),
                        "instruction": "Do not repeat the same failed action again. Change the approach: use a different tool, simpler diagnostic command, different session, different hypothesis, or ask for missing context.",
                    })
                    if repeated_failure_count == 2:
                        self.supervisor_pending_reasons.append(f"repeated_tool_failure:{name}")
            if not bool(result.get("ok", True)) and result.get("error_code") == "polling_too_early":
                if self.control_mode in {"balanced", "strict"}:
                    self.supervisor_pending_reasons.append(f"parallel_work_poll_deferred:{result.get('session_id') or args.get('session_id')}")
                await self.emit_llm("parallel_work_poll_deferred", {
                    "step": step,
                    "tool_name": name,
                    "session_id": result.get("session_id") or args.get("session_id"),
                    "work_id": result.get("work_id"),
                    "next_check_step": result.get("next_check_step"),
                    "recovery_hint": result.get("recovery_hint"),
                })
            elif not bool(result.get("ok", True)) and result.get("error_code") in {"session_busy", "session_working"}:
                await self.emit_llm("tool_resource_working", {
                    "step": step,
                    "tool_name": name,
                    "error": result.get("error"),
                    "session_id": result.get("session_id") or args.get("session_id"),
                    "busy": result.get("busy"),
                    "working": result.get("working"),
                    "active_app": result.get("active_app"),
                    "active_command": result.get("active_command"),
                    "prompt_idle": result.get("prompt_idle"),
                    "retryable": result.get("retryable"),
                    "recovery_hint": result.get("recovery_hint"),
                })
            elif name != "finish_task" and not bool(result.get("ok", True)) and result.get("error_code") in {"shell_command_incomplete", "shell_continuation_prompt"}:
                await self.emit_llm("terminal_shell_safety_blocked", {
                    "step": step,
                    "tool_name": name,
                    "error": result.get("error"),
                    "error_code": result.get("error_code"),
                    "session_id": result.get("session_id") or args.get("session_id"),
                    "quote_state": result.get("quote_state"),
                    "continuation_prompt": result.get("continuation_prompt"),
                    "retryable": result.get("retryable"),
                    "recovery_hint": result.get("recovery_hint"),
                })
                discipline_events.append(self._tool_discipline_event(
                    kind="shell_command_safety",
                    tool_name=name,
                    violation="The shell command is incomplete or left the terminal at a shell continuation prompt.",
                    correction="Do not repeat the same command. If a continuation prompt is visible, send CTRL_C, verify with terminal_read, then retry using a quoted heredoc or a simpler printf command.",
                    details={
                        "error": result.get("error"),
                        "error_code": result.get("error_code"),
                        "quote_state": result.get("quote_state"),
                        "continuation_prompt": result.get("continuation_prompt"),
                        "recovery_hint": result.get("recovery_hint"),
                        "repeated_failure_count": repeated_failure_count,
                    },
                ))
            elif not bool(result.get("ok", True)) and result.get("error_code") in {"verification_required", "shell_continuation_prompt"}:
                self.supervisor_pending_reasons.append(f"verification_required:{name}")
                await self.emit_llm("finish_verification_required", {
                    "step": step,
                    "tool_name": name,
                    "error": result.get("error"),
                    "pending_verifications": result.get("pending_verifications"),
                    "shell_continuations": result.get("shell_continuations"),
                    "recovery_hint": result.get("recovery_hint"),
                })
                discipline_events.append(self._tool_discipline_event(
                    kind="premature_finish_task",
                    tool_name=name,
                    violation="You tried to finish immediately after terminal action(s) without verifying their output.",
                    correction="Call terminal_read for each pending session. If a shell continuation prompt is visible, send CTRL_C, verify the shell prompt returned, and only then call finish_task with the verified outcome.",
                    details={
                        "error": result.get("error"),
                        "pending_verifications": result.get("pending_verifications"),
                        "shell_continuations": result.get("shell_continuations"),
                        "recovery_hint": result.get("recovery_hint"),
                        "repeated_failure_count": repeated_failure_count,
                    },
                ))
            elif name == "finish_task" and not bool(result.get("ok", True)) and result.get("error_code") in {"partial_completion", "incomplete_declared_tasks"}:
                self.supervisor_pending_reasons.append(f"incomplete_finish:{result.get('error_code')}")
                await self.emit_llm("finish_task_rejected_incomplete", {
                    "step": step,
                    "tool_name": name,
                    "error": result.get("error"),
                    "error_code": result.get("error_code"),
                    "summary": result.get("summary"),
                    "unfinished_tasks": result.get("unfinished_tasks"),
                    "matched_pattern": result.get("matched_pattern"),
                    "recovery_hint": result.get("recovery_hint"),
                })
                discipline_events.append(self._tool_discipline_event(
                    kind="incomplete_finish_task",
                    tool_name=name,
                    violation="You tried to finish the whole user task with a partial-stage summary or unfinished declared tasks.",
                    correction="Do not call finish_task after completing only one phase. Continue from the next unresolved step: inspect outputs, derive findings, run the next useful action, or ask the human if the remaining goal is ambiguous.",
                    details={
                        "error": result.get("error"),
                        "error_code": result.get("error_code"),
                        "summary": result.get("summary"),
                        "unfinished_tasks": result.get("unfinished_tasks"),
                        "matched_pattern": result.get("matched_pattern"),
                        "recovery_hint": result.get("recovery_hint"),
                        "repeated_failure_count": repeated_failure_count,
                    },
                ))
            elif not bool(result.get("ok", True)) and result.get("error_code") == "missing_required_argument":
                await self.emit_llm("tool_call_incomplete", {
                    "step": step,
                    "tool_name": name,
                    "error": result.get("error"),
                    "argument": result.get("argument"),
                    "received_args": result.get("received_args"),
                    "retryable": result.get("retryable"),
                    "recovery_hint": result.get("recovery_hint"),
                })
                discipline_events.append(self._tool_discipline_event(
                    kind="missing_required_argument",
                    tool_name=name,
                    violation=f"Required argument {result.get('argument') or '<unknown>'} was missing, so the tool could not execute the intended action.",
                    correction="Re-issue the intended action once with a complete JSON argument object in the active tool mode. If this same argument failure repeats, stop retrying and choose a different route such as terminal_list_sessions or terminal_read.",
                    details={
                        "error": result.get("error"),
                        "args": args,
                        "received_args": result.get("received_args"),
                        "recovery_hint": result.get("recovery_hint"),
                        "repeated_failure_count": repeated_failure_count,
                    },
                ))
            elif not bool(result.get("ok", True)):
                correction = "Read the tool error, fix the arguments or choose the correct next tool. Verify paths and required fields before retrying."
                if repeated_failure_count >= 2:
                    correction = "This same action has failed repeatedly. Do not retry it again. Pivot now: change the hypothesis, use a different tool or session, simplify the diagnostic step, or ask for missing context."
                discipline_events.append(self._tool_discipline_event(
                    kind="tool_result_error",
                    tool_name=name,
                    violation="The tool call returned ok=false, so the previous tool invocation was not successful.",
                    correction=correction,
                    details={"error": result.get("error"), "args": args, "received_args": result.get("received_args"), "repeated_failure_count": repeated_failure_count},
                ))
            result_payload = {
                "step": step,
                "tool_call_id": tc.get("id"),
                "name": name,
                "args": args,
                "result": result,
                # The live GUI already renders this through the tool execution stream.
                # Keep the structured event in JSONL/history for debugging, but hide the duplicate card in the panel.
                "ui_hidden": True,
            }
            await self._emit_stream_delta(tool_stream_id, "result", "\n[tool result JSON]\n")
            await self._emit_stream_json(tool_stream_id, "result", result_payload)
            await self.emit_llm("tool_result", result_payload)
            if tc.get("id"):
                self.tool_call_names[str(tc.get("id"))] = name
            self.messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": json.dumps(result, ensure_ascii=False)})
            await self._finish_tool_execution_stream(tool_stream_id, step, name, ok=bool(result.get("ok", True)), result=result)
        except Exception as exc:
            logging.exception("Tool execution stream failed for %s", name)
            result = {"ok": False, "error": repr(exc)}
            discipline_events.append(self._tool_discipline_event(
                kind="tool_execution_exception",
                tool_name=name,
                violation="The tool execution raised an exception.",
                correction="Do not repeat the same malformed call. Inspect the error and call the correct tool with valid JSON arguments.",
                details={"error": repr(exc), "args": args},
            ))
            result_payload = {
                "step": step,
                "tool_call_id": tc.get("id"),
                "name": name,
                "args": args,
                "result": result,
                # The live GUI already renders this through the tool execution stream.
                # Keep the structured event in JSONL/history for debugging, but hide the duplicate card in the panel.
                "ui_hidden": True,
            }
            await self._emit_stream_delta(tool_stream_id, "result", "\n[tool execution error]\n")
            await self._emit_stream_json(tool_stream_id, "result", result_payload)
            await self.emit_llm("tool_result", result_payload)
            if tc.get("id"):
                self.tool_call_names[str(tc.get("id"))] = name
            self.messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": json.dumps(result, ensure_ascii=False)})
            await self._finish_tool_execution_stream(tool_stream_id, step, name, ok=False, result=result)
        if name == "finish_task" and bool(result.get("ok", False)):
            self.finished = True
        elif name == "finish_task":
            self.finished = False
            await self.emit_llm("finish_task_rejected_not_finished", {
                "step": step,
                "error": result.get("error"),
                "error_code": result.get("error_code"),
                "recovery_hint": result.get("recovery_hint"),
                "pending_verifications": result.get("pending_verifications"),
            })
        return discipline_events

    async def _append_unexecuted_tool_result(self, tc: Dict[str, Any], step: int, reason: str) -> None:
        call_id = self._tool_call_id(tc)
        if not call_id:
            return
        name = self._tool_call_name(tc)
        result = json.loads(self._synthetic_tool_result_content(reason, name))
        result_payload = {
            "step": step,
            "tool_call_id": call_id,
            "name": name,
            "args": {},
            "result": result,
            "ui_hidden": True,
            "synthetic": True,
        }
        await self.emit_llm("tool_result", result_payload)
        self.tool_call_names[call_id] = name
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(result, ensure_ascii=False)})

    async def _append_unexecuted_tool_results(self, tool_calls: List[Dict[str, Any]], executed_ids: Set[str], step: int, reason: str) -> None:
        missing = [tc for tc in tool_calls or [] if self._tool_call_id(tc) and self._tool_call_id(tc) not in executed_ids]
        if not missing:
            return
        await self.emit_llm("unexecuted_tool_results_synthesized", {
            "step": step,
            "reason": reason,
            "count": len(missing),
            "tool_call_ids": [self._tool_call_id(tc) for tc in missing],
            "tool_names": [self._tool_call_name(tc) for tc in missing],
        })
        for tc in missing:
            await self._append_unexecuted_tool_result(tc, step, reason)

    async def _start_tool_execution_stream(self, step: int, tool_call_id: Any, name: str) -> str:
        safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", name or "tool")[:40]
        stream_id = f"tool_{int(time.time() * 1000)}_{step}_{safe_name}"
        payload = {
            "stream_id": stream_id,
            "stream_type": "tool_execution",
            "step": step,
            "tool_call_id": tool_call_id,
            "tool_name": name,
        }
        self.convo_log.write("tool_stream_start", payload)
        await self.hub.broadcast({"type": "llm_stream_start", "data": payload})
        return stream_id

    async def _finish_tool_execution_stream(self, stream_id: str, step: int, name: str, ok: bool, result: Dict[str, Any]) -> None:
        payload = {
            "stream_id": stream_id,
            "stream_type": "tool_execution",
            "step": step,
            "tool_name": name,
            "finish_reason": "tool_result",
            "ok": ok,
            "result_preview": self._compact_json(result, max_chars=4000),
        }
        self.convo_log.write("tool_stream_done", payload)
        await self.hub.broadcast({"type": "llm_stream_done", "stream_id": stream_id, "data": payload})

    async def _start_supervisor_review_stream(self, step: int, trigger: str, request_messages: Optional[List[Dict[str, Any]]] = None) -> str:
        stream_id = f"supervisor_{int(time.time() * 1000)}_{step}"
        self.current_supervisor_stream_id = stream_id
        self.current_supervisor_stream_step = int(step or 0)
        self.skip_supervisor_requested = False
        request_messages = request_messages or []
        request_chars_estimate = self._messages_chars(request_messages) if request_messages else 0
        context_budget_chars = int(self.cfg.max_request_chars or 0)
        estimated_context_tokens = self._estimate_tokens_from_chars(request_chars_estimate)
        context_budget_tokens = int(self.cfg.max_request_tokens or self._estimate_tokens_from_chars(context_budget_chars))
        profile = self.llm_profile_for_purpose("supervisor")
        payload = {
            "stream_id": stream_id,
            "stream_type": "supervisor_review",
            "step": step,
            "trigger": trigger,
            "model": profile.model,
            "reasoning_effort": profile.reasoning_effort,
            "llm_profile_mode": self._normalize_supervisor_profile_mode(self.cfg.supervisor_profile_mode),
            "control_mode": self.control_mode,
            "skippable": True,
            "request_chars_estimate": request_chars_estimate,
            "request_message_count": len(request_messages),
            "context_budget_chars": context_budget_chars,
            "context_budget_tokens": context_budget_tokens,
            "context_usage_ratio": round(estimated_context_tokens / context_budget_tokens, 4) if context_budget_tokens > 0 else None,
            "estimated_context_tokens": estimated_context_tokens,
        }
        self.convo_log.write("supervisor_stream_start", payload)
        await self.hub.broadcast({"type": "llm_stream_start", "data": payload})
        await self._emit_stream_delta(stream_id, "status", "Supervisor review queued; waiting for model response...\n")
        await self.hub.broadcast(self._status_payload())
        return stream_id

    async def _finish_supervisor_review_stream(self, stream_id: str, step: int, trigger: str, decision: Dict[str, Any], ok: bool = True, finish_reason: Optional[str] = None) -> None:
        payload = {
            "stream_id": stream_id,
            "stream_type": "supervisor_review",
            "step": step,
            "trigger": trigger,
            "finish_reason": finish_reason or ("supervisor_review_done" if ok else "supervisor_review_error"),
            "ok": bool(ok),
            "decision": decision.get("decision") if isinstance(decision, dict) else None,
            "reason": decision.get("reason") if isinstance(decision, dict) else "",
            "skipped_by_user": bool(isinstance(decision, dict) and decision.get("skipped_by_user")),
            "partial_stream_discarded_from_history": bool(finish_reason in {"skipped", "cancelled"}),
            "result_preview": self._compact_json(decision, max_chars=4000),
        }
        self.convo_log.write("supervisor_stream_done", payload)
        await self.hub.broadcast({"type": "llm_stream_done", "stream_id": stream_id, "data": payload})
        if self.current_supervisor_stream_id == stream_id:
            self.current_supervisor_stream_id = None
            self.current_supervisor_stream_step = None
            self.skip_supervisor_requested = False
            await self.hub.broadcast(self._status_payload())

    async def _emit_stream_delta(self, stream_id: str, kind: str, text: str) -> None:
        if text:
            await self.hub.broadcast({"type": "llm_stream_delta", "stream_id": stream_id, "kind": kind, "text": text})

    async def _emit_stream_text(self, stream_id: str, kind: str, text: str, chunk_size: int = 4000) -> None:
        if not text:
            return
        for start in range(0, len(text), chunk_size):
            await self._emit_stream_delta(stream_id, kind, text[start:start + chunk_size])

    async def _emit_stream_json(self, stream_id: str, kind: str, value: Any, chunk_size: int = 4000) -> None:
        await self._emit_stream_text(stream_id, kind, json.dumps(to_jsonable(value), ensure_ascii=False, indent=2, default=str), chunk_size=chunk_size)

    @staticmethod
    def _compact_json(value: Any, max_chars: int = 1200) -> str:
        text = json.dumps(to_jsonable(value), ensure_ascii=False, default=str)
        if len(text) > max_chars:
            return text[:max_chars] + "…"
        return text

    @staticmethod
    def _format_tool_call_for_stream(payload: Dict[str, Any]) -> str:
        name = payload.get("name") or "unknown_tool"
        raw_args = payload.get("raw_arguments") or "{}"
        parsed = payload.get("parsed_arguments") or {}
        parse_meta = payload.get("parse_meta") or {}
        notes = parse_meta.get("parse_notes") or []
        ignored = parse_meta.get("ignored_args") or {}
        out = [f"CALL {name}", "", "raw arguments:", str(raw_args), "", "parsed arguments:", json.dumps(to_jsonable(parsed), ensure_ascii=False, indent=2, default=str)]
        if notes:
            out.extend(["", "argument parser notes:", json.dumps(to_jsonable(notes), ensure_ascii=False, indent=2, default=str)])
        if ignored:
            out.extend(["", "ignored/invalid arguments:", json.dumps(to_jsonable(ignored), ensure_ascii=False, indent=2, default=str)])
        return "\n".join(out) + "\n"

    def _should_auto_capture_terminal_after_tool(self, name: str, args: Dict[str, Any]) -> bool:
        # These tools can change or advance the terminal state. terminal_read already returns
        # terminal text, and finish_task should not delay completion.
        if name == "terminal_send_text":
            return bool(str(args.get("text") or "").strip())
        if name in {"terminal_send_text", "terminal_send_keys", "terminal_resize", "sleep"}:
            return True
        return False

    async def _emit_parallel_work_update(self, update: Optional[Dict[str, Any]], step: Optional[int] = None) -> None:
        if not update:
            return
        event = str(update.get("event") or "").strip()
        work = update.get("work") if isinstance(update.get("work"), dict) else {}
        if not event or not work:
            return
        payload = {
            "step": int(step if step is not None else self._current_control_step()),
            "work": to_jsonable(work),
            "session_id": work.get("session_id"),
            "work_id": work.get("work_id"),
            "status": work.get("status"),
            "next_check_step": work.get("next_check_step", 0),
            "next_check_hint": work.get("next_check_hint") or "",
            "command_preview": work.get("command_preview") or "",
            "read_count": work.get("read_count", 0),
            "no_new_signal_count": work.get("no_new_signal_count", 0),
        }
        await self.emit_llm(event, payload)
        if event == "parallel_work_no_new_signal":
            if self.control_mode in {"balanced", "strict"}:
                self.supervisor_pending_reasons.append(f"parallel_work_no_new_signal:{payload['session_id']}")
            if self.cfg.memory_enabled and self.memory and self.control_mode in {"balanced", "strict"}:
                self.memory.save_variable(
                    f"terminal_work.{payload['session_id']}.status",
                    str(payload.get("status") or "no_new_signal"),
                    kind="failure",
                    tags=["runtime", "terminal_work", str(payload.get("session_id") or "")],
                    importance=4 if self.control_mode == "strict" else 3,
                    confidence=1.0,
                    source="runtime",
                )
        elif event in {"parallel_work_started", "parallel_work_still_running", "parallel_work_completed"}:
            if self.cfg.memory_enabled and self.memory and self.control_mode in {"balanced", "strict"}:
                self.memory.save_variable(
                    f"terminal_work.{payload['session_id']}.status",
                    str(payload.get("status") or event),
                    kind="state" if event != "parallel_work_completed" else "progress",
                    tags=["runtime", "terminal_work", str(payload.get("session_id") or "")],
                    importance=3,
                    confidence=1.0,
                    source="runtime",
                )

    async def _update_terminal_work_after_action(self, session: Optional[TerminalSession], tool_name: str, detail: str, result: Dict[str, Any]) -> None:
        if not session or tool_name not in {"terminal_send_text", "terminal_send_keys"}:
            return
        if not bool(result.get("ok", True)):
            return
        update = self.terminal_work.observe_after_action(
            session=session,
            action=tool_name,
            detail=detail,
            step=self._current_control_step(),
            terminal_after=result.get("terminal_output_after_delay") if isinstance(result.get("terminal_output_after_delay"), dict) else {},
            control_mode=self.control_mode,
        )
        await self._emit_parallel_work_update(update)

    async def _observe_terminal_work_after_read(self, session: TerminalSession, text: str) -> None:
        update = self.terminal_work.observe_after_read(
            session=session,
            text=text,
            step=self._current_control_step(),
            control_mode=self.control_mode,
        )
        await self._emit_parallel_work_update(update)

    async def _refresh_terminal_work_ledger(self) -> None:
        for update in self.terminal_work.refresh_from_sessions(self.sessions, self._current_control_step()):
            await self._emit_parallel_work_update(update)

    async def _attach_delayed_terminal_output(self, result: Dict[str, Any], tool_name: str, terminal_cursor_before: Optional[int], session_id: Optional[str] = None) -> None:
        delay_ms = max(0, min(int(self.cfg.terminal_tool_delay_ms), 10_000))
        if delay_ms:
            await asyncio.sleep(delay_ms / 1000.0)
        session = self.get_session(session_id) if session_id else self.get_session()
        terminal = session.terminal if session else self.terminal
        cursor = terminal_cursor_before if terminal_cursor_before is not None else terminal.cursor()
        new_output = terminal.read_since(cursor, self.cfg.terminal_context_chars)
        snapshot = terminal.read(self.cfg.terminal_context_chars)
        prompt_idle = False
        busy = None
        continuation_prompt = ""
        if session:
            session.refresh_status()
            prompt_idle = bool(session.last_prompt_idle)
            busy = bool(session.busy)
            continuation_prompt = session.last_continuation_prompt
            state = "Working" if busy else "idle"
            self._maybe_memory_save_session_state(session, state, f"{tool_name}_after_delay")
        result["terminal_output_after_delay"] = {
            "ok": True,
            "delay_ms": delay_ms,
            "tool_name": tool_name,
            "session_id": session.id if session else session_id,
            "new_output": new_output,
            "snapshot": snapshot,
            "prompt_idle": prompt_idle,
            "shell_continuation_prompt": bool(continuation_prompt),
            "continuation_prompt": continuation_prompt,
            "busy": busy,
            "working": bool(busy),
            "state": "working" if busy else "idle",
            "active_app": session.active_app if session else None,
            "active_command": session.active_command if session else None,
        }
        if session and continuation_prompt and tool_name == "terminal_send_text":
            result["ok"] = False
            result.setdefault("error", f"Terminal entered shell continuation prompt ({continuation_prompt}) after terminal_send_text.")
            result["error_code"] = "shell_continuation_prompt"
            result["retryable"] = True
            result["shell_continuation_prompt"] = True
            result["continuation_prompt"] = continuation_prompt
            result["recovery_hint"] = self._shell_quote_recovery_hint()
            pending = self.pending_terminal_verifications.get(session.id)
            if pending is not None:
                pending["blocked_by"] = "shell_continuation_prompt"
                pending["continuation_prompt"] = continuation_prompt
            await self.emit_llm("shell_continuation_detected", {
                "tool_name": tool_name,
                "session_id": session.id,
                "continuation_prompt": continuation_prompt,
                "recovery_hint": result["recovery_hint"],
            })
        if session and tool_name == "terminal_send_keys":
            pending = self.pending_terminal_verifications.get(session.id) or {}
            if pending.get("action") == "terminal_send_keys" and self._control_key_only(pending.get("detail")) and prompt_idle:
                self._mark_terminal_verified(session.id, f"{tool_name}_after_delay_prompt_idle")
                result["terminal_output_after_delay"]["verification_auto_resolved"] = True
        await self._broadcast_sessions()

    def _resolve_tool_file_path(self, path_value: Any, session_id: Optional[str] = None) -> Tuple[Optional[Path], Dict[str, Any]]:
        raw_path = str(path_value or "").strip()
        if not raw_path:
            return None, {"ok": False, "error": "missing required argument: path"}
        session = self.get_session(session_id) if session_id else self.get_session()
        if session is None:
            return None, {"ok": False, "error": f"invalid session_id: {session_id}"}
        base_cwd = session.terminal.current_working_directory()
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = base_cwd / path
        resolved = path.resolve(strict=False)
        return resolved, {
            "raw_path": raw_path,
            "session_id": session.id,
            "base_cwd": str(base_cwd),
            "path": str(resolved),
        }

    @staticmethod
    def _number_text_lines_for_tool(text: str, start_line: int = 1) -> str:
        """Return text with stable line-number prefixes for model inspection.

        This is intentionally a separate field from raw text so models can use the
        numbers to choose edit ranges without accidentally writing the prefixes back
        into source files.
        """
        if not text:
            return ""
        lines = text.splitlines(keepends=True)
        if not lines:
            return ""
        last_line = start_line + len(lines) - 1
        width = max(4, len(str(last_line)))
        return "".join(f"{line_no:>{width}} | {line}" for line_no, line in enumerate(lines, start=start_line))

    @staticmethod
    def _tool_search_is_hidden_path(path: Path) -> bool:
        return any(part.startswith(".") for part in path.parts if part not in {".", ".."})

    @staticmethod
    def _tool_search_is_binary(data: bytes) -> bool:
        if not data:
            return False
        if b"\x00" in data[:4096]:
            return True
        return False

    @staticmethod
    def _tool_search_compile_matcher(query: str, regex: bool, case_sensitive: bool) -> Tuple[Optional[Any], Optional[str]]:
        if regex:
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                pattern = re.compile(query, flags)
            except re.error as exc:
                return None, f"invalid regex: {exc}"

            def match_regex(haystack: str) -> Optional[str]:
                m = pattern.search(haystack)
                if not m:
                    return None
                try:
                    return m.group(0)
                except Exception:
                    return haystack[m.start():m.end()]

            return match_regex, None

        needle = query if case_sensitive else query.casefold()

        def match_literal(haystack: str) -> Optional[str]:
            target = haystack if case_sensitive else haystack.casefold()
            idx = target.find(needle)
            if idx < 0:
                return None
            return haystack[idx:idx + len(query)]

        return match_literal, None

    @staticmethod
    def _tool_search_short_line(line: str, max_chars: int = 2000) -> str:
        clean = line.rstrip("\r\n")
        if len(clean) <= max_chars:
            return clean
        head = max_chars // 2
        tail = max_chars - head - 32
        return clean[:head] + " ...[line truncated]... " + clean[-tail:]

    def _search_files_for_tool(self, args: Dict[str, Any]) -> Dict[str, Any]:
        raw_query = args.get("query")
        query = str(raw_query or "")
        if not query:
            return {"ok": False, "error": "missing required argument: query", "received_args": args}

        session_id = args.get("session_id")
        if session_id and self.get_session(session_id) is None:
            return {"ok": False, "error": f"invalid session_id: {session_id}", "received_args": args}
        path_value = args.get("path", ".")
        root, meta = self._resolve_tool_file_path(path_value, session_id=session_id)
        if root is None:
            return {"ok": False, **meta, "received_args": args}
        if not root.exists():
            return {"ok": False, **meta, "error": "search path does not exist"}
        if not (root.is_dir() or root.is_file()):
            return {"ok": False, **meta, "error": "search path is neither a directory nor a regular file"}

        regex = bool(args.get("regex", False))
        case_sensitive = bool(args.get("case_sensitive", False))
        search_filenames = bool(args.get("search_filenames", True))
        search_contents = bool(args.get("search_contents", True))
        include_hidden = bool(args.get("include_hidden", False))
        max_results = max(1, min(int(args.get("max_results", 100)), 1000))
        max_files = max(1, min(int(args.get("max_files", 2000)), 20_000))
        max_file_bytes = max(1, min(int(args.get("max_file_bytes", 1_000_000)), 10_000_000))

        if not search_filenames and not search_contents:
            return {"ok": False, **meta, "error": "at least one of search_filenames or search_contents must be true"}

        matcher, matcher_error = self._tool_search_compile_matcher(query, regex=regex, case_sensitive=case_sensitive)
        if matcher_error:
            return {"ok": False, **meta, "error": matcher_error, "query": query, "regex": regex}
        assert matcher is not None

        skip_dirs = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", "venv", "env", "dist", "build", "target"}
        results: List[Dict[str, Any]] = []
        searched_files = 0
        path_matches = 0
        content_matches = 0
        skipped_hidden = 0
        skipped_dirs_count = 0
        skipped_large = 0
        skipped_binary = 0
        skipped_errors = 0
        truncated = False

        search_root = root if root.is_dir() else root.parent

        def rel_for(file_path: Path) -> str:
            try:
                return file_path.relative_to(search_root).as_posix()
            except Exception:
                return file_path.as_posix()

        def add_result(item: Dict[str, Any]) -> bool:
            nonlocal truncated
            if len(results) >= max_results:
                truncated = True
                return False
            results.append(item)
            return len(results) < max_results

        def iter_files() -> Iterable[Path]:
            nonlocal skipped_hidden, skipped_dirs_count
            if root.is_file():
                yield root
                return
            for dirpath, dirnames, filenames in os.walk(root):
                current = Path(dirpath)
                kept_dirs = []
                for dirname in dirnames:
                    child = current / dirname
                    if dirname in skip_dirs:
                        skipped_dirs_count += 1
                        continue
                    try:
                        rel_child = child.relative_to(search_root)
                    except Exception:
                        rel_child = Path(dirname)
                    if not include_hidden and self._tool_search_is_hidden_path(rel_child):
                        skipped_hidden += 1
                        continue
                    kept_dirs.append(dirname)
                dirnames[:] = kept_dirs
                for filename in filenames:
                    file_path = current / filename
                    try:
                        rel_path = file_path.relative_to(search_root)
                    except Exception:
                        rel_path = Path(filename)
                    if not include_hidden and self._tool_search_is_hidden_path(rel_path):
                        skipped_hidden += 1
                        continue
                    yield file_path

        for file_path in iter_files():
            if searched_files >= max_files or len(results) >= max_results:
                truncated = True
                break
            searched_files += 1
            rel_path = rel_for(file_path)

            if search_filenames:
                matched = matcher(rel_path)
                if matched is not None:
                    path_matches += 1
                    if not add_result({
                        "match_type": "path",
                        "path": str(file_path),
                        "relative_path": rel_path,
                        "name": file_path.name,
                        "matched_text": matched,
                        "line_number": None,
                        "line": None,
                    }):
                        break

            if not search_contents:
                continue
            try:
                stat = file_path.stat()
                if stat.st_size > max_file_bytes:
                    skipped_large += 1
                    continue
                data = file_path.read_bytes()
                if self._tool_search_is_binary(data):
                    skipped_binary += 1
                    continue
                text = data.decode("utf-8", errors="replace")
            except Exception:
                skipped_errors += 1
                continue

            for line_number, line in enumerate(text.splitlines(keepends=False), start=1):
                matched = matcher(line)
                if matched is None:
                    continue
                content_matches += 1
                if not add_result({
                    "match_type": "content",
                    "path": str(file_path),
                    "relative_path": rel_path,
                    "name": file_path.name,
                    "line_number": line_number,
                    "line": self._tool_search_short_line(line),
                    "matched_text": matched,
                }):
                    break

        return {
            "ok": True,
            **meta,
            "query": query,
            "regex": regex,
            "case_sensitive": case_sensitive,
            "search_filenames": search_filenames,
            "search_contents": search_contents,
            "include_hidden": include_hidden,
            "max_results": max_results,
            "max_files": max_files,
            "max_file_bytes": max_file_bytes,
            "searched_files": searched_files,
            "path_matches": path_matches,
            "content_matches": content_matches,
            "matches_returned": len(results),
            "truncated": truncated,
            "skipped_hidden": skipped_hidden,
            "skipped_dirs": skipped_dirs_count,
            "skipped_large": skipped_large,
            "skipped_binary": skipped_binary,
            "skipped_errors": skipped_errors,
            "results": results,
            "result_note": "For match_type='content', use relative_path plus line_number to choose a focused file_read range before file_write edits. For match_type='path', the match is in the file path/name.",
        }

    def _read_text_file_for_tool(self, args: Dict[str, Any]) -> Dict[str, Any]:
        session_id = args.get("session_id")
        if session_id and self.get_session(session_id) is None:
            return {"ok": False, "error": f"invalid session_id: {session_id}", "received_args": args}
        path, meta = self._resolve_tool_file_path(args.get("path"), session_id=session_id)
        if path is None:
            return {"ok": False, **meta, "received_args": args}
        if not path.exists():
            return {"ok": False, **meta, "error": "file does not exist"}
        if not path.is_file():
            return {"ok": False, **meta, "error": "path is not a regular file"}
        max_chars = max(1, min(int(args.get("max_chars", 50_000)), 200_000))
        start_line = args.get("start_line")
        end_line = args.get("end_line")
        if start_line is not None:
            start_line = max(1, int(start_line))
        if end_line is not None:
            end_line = max(1, int(end_line))
        if start_line is not None and end_line is not None and start_line > end_line:
            return {"ok": False, **meta, "error": "start_line must be <= end_line"}

        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        total_lines = len(lines)

        if start_line is not None or end_line is not None:
            first = start_line or 1
            last = end_line or total_lines
            start_index = max(0, first - 1)
            end_index = min(total_lines, last)
            selected = "".join(lines[start_index:end_index])
            returned_start_line = first
            returned_end_line = min(last, total_lines)
            if total_lines == 0 or start_index >= total_lines:
                returned_end_line = 0
        else:
            selected = text
            returned_start_line = 1 if total_lines else 0
            returned_end_line = total_lines

        truncated = len(selected) > max_chars
        if truncated:
            selected = selected[:max_chars]
        numbered_start = returned_start_line if returned_start_line > 0 else 1
        numbered_line_count = len(selected.splitlines(keepends=True)) if selected else 0
        numbered_end = numbered_start + numbered_line_count - 1 if numbered_line_count else 0
        numbered_text = self._number_text_lines_for_tool(selected, start_line=numbered_start)
        return {
            "ok": True,
            **meta,
            "text": selected,
            "numbered_text": numbered_text,
            "numbered_text_note": "Use numbered_text to choose start_line/end_line. Do not include the line-number prefixes in file_write content.",
            "numbered_start_line": numbered_start if numbered_line_count else 0,
            "numbered_end_line": numbered_end,
            "encoding": "utf-8",
            "total_lines": total_lines,
            "returned_start_line": returned_start_line,
            "returned_end_line": returned_end_line,
            "chars_returned": len(selected),
            "truncated": truncated,
            "max_chars": max_chars,
        }

    def _write_text_file_for_tool(self, args: Dict[str, Any]) -> Dict[str, Any]:
        session_id = args.get("session_id")
        if session_id and self.get_session(session_id) is None:
            return {"ok": False, "error": f"invalid session_id: {session_id}", "received_args": args}
        path, meta = self._resolve_tool_file_path(args.get("path"), session_id=session_id)
        if path is None:
            return {"ok": False, **meta, "received_args": args}
        if "content" not in args or args.get("content") is None:
            return {"ok": False, **meta, "error": "missing required argument: content", "received_args": args}
        content = str(args.get("content"))
        append = bool(args.get("append", False))
        create_dirs = bool(args.get("create_dirs", False))
        start_line = args.get("start_line")
        end_line = args.get("end_line")
        line_range_mode = start_line is not None or end_line is not None

        if append and line_range_mode:
            return {"ok": False, **meta, "error": "append=true cannot be combined with start_line/end_line"}

        parent = path.parent
        if not parent.exists():
            if create_dirs and not line_range_mode:
                parent.mkdir(parents=True, exist_ok=True)
            else:
                return {"ok": False, **meta, "error": "parent directory does not exist", "parent": str(parent)}
        if path.exists() and path.is_dir():
            return {"ok": False, **meta, "error": "path is a directory"}

        if line_range_mode:
            if not path.exists():
                return {"ok": False, **meta, "error": "cannot replace lines because file does not exist"}
            if not path.is_file():
                return {"ok": False, **meta, "error": "path is not a regular file"}
            existing = path.read_text(encoding="utf-8", errors="replace")
            lines = existing.splitlines(keepends=True)
            total_lines_before = len(lines)
            first = max(1, int(start_line)) if start_line is not None else 1
            last = max(1, int(end_line)) if end_line is not None else first
            if first > last:
                return {"ok": False, **meta, "error": "start_line must be <= end_line", "start_line": first, "end_line": last}
            if total_lines_before == 0:
                return {"ok": False, **meta, "error": "cannot replace lines in an empty file; omit start_line/end_line to write whole-file content"}
            if first > total_lines_before:
                return {"ok": False, **meta, "error": "start_line exceeds total_lines", "start_line": first, "total_lines": total_lines_before}
            if last > total_lines_before:
                return {"ok": False, **meta, "error": "end_line exceeds total_lines", "end_line": last, "total_lines": total_lines_before}

            start_index = first - 1
            end_index = last
            old_segment = "".join(lines[start_index:end_index])
            new_text = "".join(lines[:start_index]) + content + "".join(lines[end_index:])
            with path.open("w", encoding="utf-8", newline="") as f:
                written = f.write(new_text)
            total_lines_after = len(new_text.splitlines(keepends=True))
            replacement_line_count = len(content.splitlines(keepends=True))
            warning = None
            if content and not content.endswith(("\n", "\r")) and last < total_lines_before:
                warning = "replacement content does not end with a newline and may join with the following line"
            return {
                "ok": True,
                **meta,
                "operation": "replace_lines",
                "start_line": first,
                "end_line": last,
                "replaced_line_count": last - first + 1,
                "replacement_line_count": replacement_line_count,
                "total_lines_before": total_lines_before,
                "total_lines_after": total_lines_after,
                "old_chars_replaced": len(old_segment),
                "new_chars_inserted": len(content),
                "chars_written": written,
                "bytes_written_utf8": len(new_text.encode("utf-8")),
                "warning": warning,
            }

        mode = "a" if append else "w"
        with path.open(mode, encoding="utf-8", newline="") as f:
            written = f.write(content)
        return {
            "ok": True,
            **meta,
            "operation": "append" if append else "write_file",
            "append": append,
            "create_dirs": create_dirs,
            "chars_written": written,
            "bytes_written_utf8": len(content.encode("utf-8")),
        }

    async def _call_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            # Multi-session terminal management.
            if name == "terminal_create_session":
                session = self._create_terminal_session(switch_current=False)
                await self._broadcast_sessions()
                return {
                    "ok": True,
                    "session_id": session.id,
                    "current_session_id": self.current_session_id,
                    "session": self._session_info_with_work(session, current=False),
                }

            if name == "terminal_list_sessions":
                return await self.terminal_manager.list_sessions_for_tool()

            if name == "terminal_switch_session":
                sid = str(args.get("session_id") or "").strip()
                if not sid:
                    return {"ok": False, "error": "missing required argument: session_id", "received_args": args}
                session = self._set_current_session(sid)
                if not session:
                    return {"ok": False, "error": f"invalid session_id: {sid}", "received_args": args}
                await self._broadcast_sessions()
                await self._broadcast_current_terminal_snapshot()
                return {"ok": True, "current_session_id": sid, "session": self._session_info_with_work(session, current=True)}

            if name == "terminal_close_session":
                sid = str(args.get("session_id") or "").strip()
                return await self._close_terminal_session(sid, received_args=args)

            # Terminal tools.
            if name == "terminal_read":
                session, meta = self.terminal_manager.target_session(args, auto_create_if_busy=False)
                if not session:
                    return meta
                deferred = self.terminal_work.should_defer_read(
                    session=session,
                    step=self._current_control_step(),
                    control_mode=self.control_mode,
                )
                if deferred:
                    return {**meta, **deferred}
                lock, acquired = await self._try_acquire_session_lock(session.id)
                if not acquired:
                    session.refresh_status()
                    return self._session_working_result(session, meta)
                try:
                    text = session.terminal.read(args.get("max_chars", 6000))
                    session.refresh_status()
                    state = "Working" if session.busy else "idle"
                    self._maybe_memory_save_session_state(session, state, "terminal_read")
                    if not session.last_continuation_prompt:
                        self._mark_terminal_verified(session.id, "terminal_read")
                    else:
                        pending = self.pending_terminal_verifications.get(session.id)
                        if pending is not None:
                            pending["blocked_by"] = "shell_continuation_prompt"
                            pending["continuation_prompt"] = session.last_continuation_prompt
                    await self._observe_terminal_work_after_read(session, text)
                    await self._broadcast_sessions()
                    return {"ok": True, **meta, "text": text, "busy": bool(session.busy), "working": bool(session.busy), "state": "working" if session.busy else "idle", "prompt_idle": bool(session.last_prompt_idle), "shell_continuation_prompt": bool(session.last_continuation_prompt), "continuation_prompt": session.last_continuation_prompt, "active_app": session.active_app, "active_command": session.active_command, "recovery_hint": self._shell_quote_recovery_hint() if session.last_continuation_prompt else None}
                finally:
                    lock.release()

            if name == "terminal_send_text":
                if "text" not in args or args.get("text") is None or str(args.get("text")) == "":
                    return {
                        "ok": False,
                        "error": "missing required argument: text",
                        "error_code": "missing_required_argument",
                        "tool_name": name,
                        "argument": "text",
                        "received_args": args,
                        "retryable": True,
                        "recovery_hint": "terminal_send_text requires a complete JSON argument object with non-empty text, for example {\"session_id\":\"session_1\",\"text\":\"nmap -sV 192.168.0.32\",\"newline\":true}. If the command is not ready, call terminal_list_sessions or terminal_read instead.",
                    }
                session, meta = self.terminal_manager.target_session(args, auto_create_if_busy=True)
                if not session:
                    return meta
                missing = self._task_blocked_by(self.active_task_id)
                if missing:
                    return {"ok": False, **meta, "error": f"Task {self.active_task_id} is blocked by: {missing}"}
                lock, busy_error = await self._acquire_available_session(
                    session,
                    allow_working_interaction=bool(meta.get("explicit_session_id")),
                    meta=meta,
                )
                if busy_error:
                    return busy_error
                try:
                    cursor_before = session.terminal.cursor()
                    text_value = str(args["text"])
                    newline = bool(args.get("newline", False))
                    session.refresh_status()
                    if session.last_continuation_prompt:
                        return self._shell_continuation_result(session, meta)
                    if newline and (session.last_prompt_idle or (not session.busy and session.active_is_shell)):
                        shell_safety = self._analyze_shell_text_safety(text_value)
                        if not bool(shell_safety.get("ok")):
                            return self._shell_command_incomplete_result(session, meta, shell_safety, text_value)
                    result = session.terminal.send_text(text_value, newline)
                    session.busy = True
                    session.last_prompt_idle = False
                    session.last_continuation_prompt = ""
                    preview = text_value.strip().replace("\n", "\\n")[:160]
                    self._maybe_memory_save_session_state(session, "Working", f"terminal_send_text({preview})")
                    if newline:
                        self._mark_terminal_verification_required(session, "terminal_send_text", preview)
                    await self._broadcast_sessions()
                    return {**result, **meta, "busy": session.busy, "working": True, "state": "working", "prompt_idle": False, "active_app": session.active_app, "active_command": session.active_command, "_terminal_cursor_before": cursor_before}
                finally:
                    lock.release()

            if name == "terminal_send_keys":
                keys = args.get("keys", [])
                if not isinstance(keys, list):
                    keys = [str(keys)]
                session, meta = self.terminal_manager.target_session(args, auto_create_if_busy=True)
                if not session:
                    return meta
                missing = self._task_blocked_by(self.active_task_id)
                if missing:
                    return {"ok": False, **meta, "error": f"Task {self.active_task_id} is blocked by: {missing}"}
                key_list = [str(k) for k in keys]
                interruption = any(k in {"CTRL_C", "CTRL_D"} for k in key_list)
                lock, busy_error = await self._acquire_available_session(
                    session,
                    allow_busy_interrupt=interruption,
                    allow_working_interaction=bool(meta.get("explicit_session_id")),
                    meta=meta,
                )
                if busy_error:
                    return busy_error
                try:
                    cursor_before = session.terminal.cursor()
                    result = session.terminal.send_keys(key_list)
                    session.busy = True
                    session.last_prompt_idle = False
                    self._maybe_memory_save_session_state(session, "Working", f"terminal_send_keys({','.join(key_list)})")
                    self._mark_terminal_verification_required(session, "terminal_send_keys", ",".join(key_list))
                    await self._broadcast_sessions()
                    return {**result, **meta, "busy": session.busy, "working": True, "state": "working", "prompt_idle": False, "active_app": session.active_app, "active_command": session.active_command, "_terminal_cursor_before": cursor_before}
                finally:
                    lock.release()

            if name == "terminal_resize":
                session, meta = self.terminal_manager.target_session(args, auto_create_if_busy=False)
                if not session:
                    return meta
                lock, busy_error = await self._acquire_available_session(session, allow_working_interaction=True, meta=meta)
                if busy_error:
                    return busy_error
                try:
                    result = session.terminal.resize(int(args.get("rows", 28)), int(args.get("cols", 100)))
                    state = "Working" if session.busy else "idle"
                    self._maybe_memory_save_session_state(session, state, "terminal_resize")
                    await self._broadcast_sessions()
                    return {**result, **meta}
                finally:
                    lock.release()

            if name == "sleep":
                seconds = max(0.1, min(float(args.get("seconds", 1)), 10.0))
                await asyncio.sleep(seconds)
                self._refresh_session_states()
                await self._refresh_terminal_work_ledger()
                await self._broadcast_sessions()
                return {"ok": True, "slept": seconds, "sessions": [self._session_info_with_work(session, current=(sid == self.current_session_id)) for sid, session in self.sessions.items()]}

            if name == "file_search":
                return self._search_files_for_tool(args)
            if name == "file_read":
                return self._read_text_file_for_tool(args)
            if name == "file_write":
                return self._write_text_file_for_tool(args)

            if name == "task_declare":
                tid = str(args.get("task_id", "")).strip()
                depends_on = args.get("depends_on") or []
                if isinstance(depends_on, str):
                    depends_on = [p.strip() for p in re.split(r"[,;]", depends_on) if p.strip()]
                if not isinstance(depends_on, list):
                    depends_on = []
                depends_on = [str(d).strip() for d in depends_on if str(d).strip()]
                note = str(args.get("note", "") or "")
                self.tasks[tid] = {"task_id": tid, "depends_on": depends_on, "note": note, "done": False, "updated_at": time.time()}
                self.active_task_id = tid
                if self.cfg.memory_enabled and self.memory:
                    self.memory.save(f"Task {tid} declared with deps={depends_on}. {note}".strip(), tags=["task", tid], importance=2, source="task_coord")
                return {"ok": True, "task": dict(self.tasks[tid]), "active_task_id": self.active_task_id, "tasks_count": len(self.tasks)}

            if name == "task_mark_done":
                tid = str(args.get("task_id", "")).strip()
                task = self.tasks.get(tid)
                if not task:
                    self.tasks[tid] = {"task_id": tid, "depends_on": [], "note": "", "done": True, "updated_at": time.time()}
                else:
                    task["done"] = True
                    task["updated_at"] = time.time()
                if self.cfg.memory_enabled and self.memory:
                    self.memory.save(f"Task {tid} marked done.", tags=["task", tid, "done"], importance=2, source="task_coord")
                if self.active_task_id == tid:
                    self.active_task_id = None
                return {"ok": True, "task": dict(self.tasks[tid]), "active_task_id": self.active_task_id, "tasks_count": len(self.tasks)}

            if name == "task_status":
                tasks = [dict(v) for v in self.tasks.values()]
                tasks.sort(key=lambda t: (bool(t.get("done")), str(t.get("task_id"))))
                return {"ok": True, "active_task_id": self.active_task_id, "tasks": tasks, "tasks_count": len(tasks)}

            if name in {"memory_save", "memory_search", "memory_list", "memory_forget"}:
                if not self.cfg.memory_enabled or not self.memory:
                    return {"ok": False, "error": "session memory is disabled"}
                if name == "memory_save":
                    if "text" not in args or not str(args.get("text", "")).strip():
                        return {"ok": False, "error": "missing required argument: text", "received_args": args}
                    return self.memory.save(str(args["text"]), tags=args.get("tags", []), importance=int(args.get("importance", 3)))
                if name == "memory_search":
                    return self.memory.search(str(args.get("query", "")), max_items=int(args.get("max_items", 5)))
                if name == "memory_list":
                    return self.memory.list_recent(max_items=int(args.get("max_items", 10)))
                if name == "memory_forget":
                    return self.memory.forget(str(args.get("memory_id", "")))

            if name == "finish_task":
                await self._auto_resolve_terminal_verifications("before_finish_task")
                blocked = self._finish_blocked_by_unverified_terminal()
                if blocked:
                    return blocked
                blocked = self._finish_blocked_by_incomplete_tasks()
                if blocked:
                    return blocked
                summary = str(args.get("summary", "Task finished."))
                blocked = self._finish_blocked_by_partial_summary(summary)
                if blocked:
                    return blocked
                await self.emit_agent("done", summary)
                return {"ok": True, "summary": summary}

            return {"ok": False, "error": f"unknown tool: {name}"}
        except Exception as exc:
            logging.exception("Tool %s failed", name)
            return {"ok": False, "error": repr(exc)}


HTML = r"""
<!doctype html>
<html lang="pl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TALK — Terminal Agent Linux Kit</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/xterm@5.3.0/css/xterm.css" />
  <style>
    :root { color-scheme: dark; --right-panel-width: 480px; }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body { margin: 0; height: 100dvh; background: #111827; color: #e5e7eb; font-family: system-ui, sans-serif; overflow: hidden; }
    header { height: 54px; padding: 12px 16px; border-bottom: 1px solid #374151; display:flex; gap:12px; align-items:center; flex: 0 0 auto; }
    header strong { font-size: 16px; letter-spacing: .04em; }
    .header-spacer { flex: 1 1 auto; }
    .icon-button { width:36px; height:36px; display:inline-flex; align-items:center; justify-content:center; padding:0; border:1px solid #475569; background:#1f2937; color:#e5e7eb; border-radius:8px; font-size:18px; line-height:1; }
    .icon-button:hover { background:#263244; border-color:#60a5fa; }
    .pill { padding: 2px 8px; border-radius: 999px; background:#374151; font-size:12px; }
    main { display: grid; grid-template-columns: minmax(320px, 1fr) 8px var(--right-panel-width); height: calc(100dvh - 54px); min-height: 0; overflow: hidden; }
    .left { min-width: 0; display:flex; flex-direction:column; min-height:0; overflow: hidden; }
    #splitHandle { width:8px; min-width:8px; cursor:col-resize; background:#111827; border-left:1px solid #374151; border-right:1px solid #374151; position:relative; touch-action:none; }
    #splitHandle::before { content:""; position:absolute; top:50%; left:50%; transform:translate(-50%, -50%); width:2px; height:44px; border-radius:999px; background:#475569; box-shadow:3px 0 0 #334155, -3px 0 0 #334155; }
    #splitHandle:hover, body.resizing-layout #splitHandle { background:#1e293b; border-color:#60a5fa; }
    body.resizing-layout { cursor:col-resize; user-select:none; }
    body.resizing-layout #terminal { pointer-events:none; }
    #terminalTabs { height: 38px; flex: 0 0 auto; display:flex; align-items:flex-end; gap:4px; padding:6px 8px 0 8px; overflow-x:auto; overflow-y:hidden; background:#0b1220; border-bottom:1px solid #374151; }
    .terminal-tab { max-width: 240px; min-width: 126px; height:32px; padding:0 7px 0 10px; display:flex; align-items:center; gap:7px; border:1px solid #374151; border-bottom-color:#374151; border-radius:10px 10px 0 0; background:#1f2937; color:#cbd5e1; font-size:12px; cursor:pointer; user-select:none; }
    .terminal-tab:hover { background:#263244; color:#fff; }
    .terminal-tab:focus-visible { outline:2px solid #60a5fa; outline-offset:-2px; }
    .terminal-tab.active { background:#111827; color:#fff; border-bottom-color:#111827; }
    .terminal-tab .name { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .terminal-tab .status { margin-left:auto; font-size:10px; opacity:.75; }
    .terminal-tab .dot { width:8px; height:8px; border-radius:999px; background:#64748b; flex:0 0 auto; }
    .terminal-tab.idle .dot { background:#22c55e; box-shadow:0 0 6px rgba(34,197,94,.55); }
    .terminal-tab.working .dot, .terminal-tab.busy .dot { background:#f59e0b; box-shadow:0 0 8px rgba(245,158,11,.85); }
    .terminal-tab.current .name::after { content:" •"; color:#60a5fa; }
    .terminal-tab-close { width:20px; height:20px; display:inline-flex; align-items:center; justify-content:center; flex:0 0 auto; margin-left:1px; padding:0; border:0; border-radius:5px; background:transparent; color:#94a3b8; font-size:16px; line-height:1; }
    .terminal-tab-close:hover { background:#7f1d1d; color:#fecaca; }
    .terminal-tab-close:disabled, .terminal-tab-close.disabled { opacity:.35; cursor:not-allowed; }
    .terminal-tab-new { min-width:34px; width:34px; max-width:34px; justify-content:center; padding:0; font-size:18px; font-weight:700; }
    #terminal { flex: 1 1 auto; min-height: 0; padding: 8px; overflow: hidden; }
    .right { display:flex; flex-direction:column; min-width: 0; min-height: 0; overflow: hidden; background:#0f172a; }
    .panel { padding: 10px; border-bottom: 1px solid #374151; flex: 0 0 auto; }
    textarea, input, select { width: 100%; background:#0b1220; color:#e5e7eb; border:1px solid #4b5563; border-radius:8px; padding:9px; outline: none; }
    textarea:focus, input:focus, select:focus { border-color:#60a5fa; }
    textarea { height: 68px; min-height: 68px; max-height: 120px; resize: vertical; }
    button { background:#2563eb; color:white; border:0; border-radius:8px; padding:9px 12px; cursor:pointer; white-space:nowrap; }
    button:disabled { opacity: 0.6; cursor:not-allowed; }
    #llmLog { flex: 1 1 auto; min-height: 0; overflow-y: auto; overflow-x: hidden; padding: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.45; scroll-behavior: smooth; }
    #activityBubble { margin: 0 10px 8px 10px; padding: 8px 10px; border: 1px solid #334155; border-left: 3px solid #38bdf8; border-radius: 10px; background: rgba(15,23,42,.96); color:#cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; line-height:1.35; min-height: 42px; max-height: 86px; overflow:hidden; flex:0 0 auto; box-shadow:0 -8px 24px rgba(2,6,23,.35); }
    #activityBubble .activity-title { color:#7dd3fc; font-weight:700; margin-right:6px; }
    #activityBubble .activity-main { display:block; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    #activityBubble .activity-stats { display:block; margin-top:3px; color:#94a3b8; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
    #activityBubble.pulse .activity-title::after { content:""; display:inline-block; width:8px; height:8px; margin-left:6px; border:2px solid #64748b; border-top-color:#38bdf8; border-radius:999px; animation: talkSpin .8s linear infinite; vertical-align:-1px; }
    .entry { padding: 7px 8px; margin-bottom: 7px; border-radius: 8px; background:#1f2937; white-space: pre-wrap; word-break: break-word; border-left: 3px solid #64748b; }
    .entry .meta { color:#9ca3af; font-size:11px; margin-bottom: 3px; display:flex; justify-content:space-between; gap:8px; }
    .summary { white-space: pre-wrap; }
    .event-user_message { border-left-color: #a78bfa; }
    .event-request { border-left-color: #60a5fa; }
    .event-assistant, .stream-entry { border-left-color: #22c55e; }
    .event-empty_retry, .event-assistant_empty, .event-fake_tool_calls_recovered, .event-tool_discipline_feedback, .event-malformed_fake_tool_call_retry { border-left-color: #f97316; color:#fed7aa; }
    .event-tool_call { border-left-color: #eab308; color:#fde68a; }
    .event-tool_result { border-left-color: #84cc16; color:#d9f99d; }
    .event-error { border-left-color: #ef4444; color:#fecaca; }
    .event-conversation_cleared { border-left-color: #38bdf8; color:#bae6fd; }
    .thinking-block { margin: 6px 0; padding: 6px; border: 1px dashed #475569; border-radius: 6px; color: #c4b5fd; background:#111827; max-height: 220px; overflow:auto; }
    .content-block { margin: 6px 0; color:#dcfce7; }
    .tool-stream { margin: 6px 0; color:#fde68a; }
    .result-block { margin: 6px 0; color:#d9f99d; white-space: pre-wrap; }
    .stream-entry.running .summary::after { content:""; display:inline-block; width:10px; height:10px; margin-left:8px; border:2px solid #64748b; border-top-color:#38bdf8; border-radius:999px; animation: talkSpin .8s linear infinite; vertical-align:-1px; }
    @keyframes talkSpin { to { transform: rotate(360deg); } }
    .stream-supervisor_review { border-left-color:#a78bfa; }
    .label { display:block; color:#94a3b8; font-size:11px; margin-bottom: 2px; }
    details { margin-top:6px; }
    summary { cursor:pointer; color:#93c5fd; }
    pre { white-space: pre-wrap; word-break: break-word; max-height: 280px; overflow:auto; background:#020617; padding:8px; border-radius:8px; border:1px solid #1f2937; }
    small { color:#9ca3af; }
    .hint { padding: 0 10px 8px 10px; color:#9ca3af; font-size:12px; flex: 0 0 auto; }
    #chatForm { display:flex; gap:8px; padding: 10px; border-top:1px solid #374151; flex: 0 0 auto; background:#0f172a; }
    #chatInput { flex: 1; min-width:0; }
    .modal-backdrop { position:fixed; inset:0; display:none; align-items:center; justify-content:center; padding:18px; background:rgba(2,6,23,.72); z-index:50; }
    .modal-backdrop.open { display:flex; }
    .modal-dialog { width:min(780px, 100%); max-height:calc(100dvh - 36px); overflow:auto; border:1px solid #334155; border-radius:8px; background:#0f172a; box-shadow:0 24px 80px rgba(0,0,0,.45); }
    .modal-header, .modal-footer { display:flex; align-items:center; justify-content:space-between; gap:12px; padding:14px 16px; border-bottom:1px solid #334155; }
    .modal-footer { border-top:1px solid #334155; border-bottom:0; justify-content:flex-end; }
    .modal-body { padding:16px; display:grid; gap:16px; }
    .config-section { border:1px solid #334155; border-radius:8px; padding:12px; background:#111827; }
    .config-section h2 { margin:0 0 10px 0; font-size:14px; font-weight:700; }
    .config-grid { display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap:10px; }
    .config-grid label, .config-check { display:flex; flex-direction:column; gap:5px; color:#cbd5e1; font-size:12px; }
    .config-grid .wide { grid-column:1 / -1; }
    .config-check { flex-direction:row; align-items:center; }
    .config-check input { width:auto; }
    .hidden { display:none !important; }
  </style>
</head>
<body>
  <header>
    <strong>TALK</strong>
    <span class="pill">Terminal Agent Linux Kit</span>
    <span class="pill" id="wsStatus">connecting...</span>
    <span class="pill" id="agentStatus">agent idle</span>
    <span class="header-spacer"></span>
    <button id="settingsBtn" class="icon-button" type="button" title="Configuration" aria-label="Configuration">&#9881;</button>
  </header>
  <main>
    <section class="left"><div id="terminalTabs" aria-label="Terminal sessions"></div><div id="terminal"></div></section>
    <div id="splitHandle" role="separator" aria-label="Resize terminal and LLM panel" aria-orientation="vertical"></div>
    <aside class="right">
      <div class="panel">
        <small>Startup prompt for the agent</small>
        <textarea id="prompt" placeholder="Example: Find files with the SUID bit set."></textarea>
        <div style="display:flex; gap:8px; margin-top:8px; flex-wrap:wrap;">
          <button id="agentActionBtn">Start agent</button>
          <button id="saveBtn" style="background:#0284c7;">Save session</button>
          <button id="loadBtn" style="background:#0d9488;">Load session</button>
          <button id="skipBtn" style="background:#d97706;" disabled>Skip generation</button>
          <button id="clearBtn" style="background:#4b5563;">Clear conversation</button>
          <input id="loadFile" type="file" accept=".json,.talk-session.json,application/json" style="display:none;" />
        </div>
      </div>
      <div id="llmLog" aria-label="LLM conversation"></div>
      <div id="activityBubble" class="pulse">
        <span class="activity-main"><span class="activity-title">Activity</span><span id="activityText">Waiting for agent activity...</span></span>
        <span id="activityStats" class="activity-stats">LLM: idle · context: n/a</span>
      </div>
      <div class="hint">This field always writes to the LLM. Use the terminal directly in the window on the left.</div>
      <form id="chatForm">
        <input id="chatInput" autocomplete="off" placeholder="Message to the model, no slash command..." />
        <button type="submit">Send to LLM</button>
      </form>
    </aside>
  </main>

  <div id="configModal" class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="configTitle">
    <div class="modal-dialog">
      <div class="modal-header">
        <strong id="configTitle">Configuration</strong>
        <button id="configCloseBtn" class="icon-button" type="button" aria-label="Close configuration">&times;</button>
      </div>
      <div class="modal-body">
        <section class="config-section">
          <h2>Agent LLM</h2>
          <div class="config-grid">
            <label>Provider
              <select id="agentProvider">
                <option value="openai">OpenAI-compatible</option>
                <option value="ollama">Ollama native</option>
              </select>
            </label>
            <label>Thinking
              <select id="agentReasoning">
                <option value="none">None</option>
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high" selected>High</option>
              </select>
            </label>
            <label class="wide">Base URL
              <input id="agentBaseUrl" placeholder="http://127.0.0.1:52625/v1" />
            </label>
            <label>Model
              <input id="agentModel" placeholder="model name" />
            </label>
            <label>API key
              <input id="agentApiKey" type="password" autocomplete="off" placeholder="leave empty to keep current key" />
            </label>
            <label class="config-check wide"><input id="agentClearKey" type="checkbox" /> Clear current agent API key</label>
          </div>
        </section>
        <section class="config-section">
          <h2>Supervisor LLM</h2>
          <label class="config-check"><input id="supervisorInherit" type="checkbox" checked /> Use same as agent</label>
          <div id="supervisorFields" class="config-grid hidden" style="margin-top:10px;">
            <label>Provider
              <select id="supervisorProvider">
                <option value="openai">OpenAI-compatible</option>
                <option value="ollama">Ollama native</option>
              </select>
            </label>
            <label>Thinking
              <select id="supervisorReasoning">
                <option value="none">None</option>
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high" selected>High</option>
              </select>
            </label>
            <label class="wide">Base URL
              <input id="supervisorBaseUrl" placeholder="optional supervisor base URL" />
            </label>
            <label>Model
              <input id="supervisorModel" placeholder="supervisor model" />
            </label>
            <label>API key
              <input id="supervisorApiKey" type="password" autocomplete="off" placeholder="leave empty to keep current key" />
            </label>
            <label class="config-check wide"><input id="supervisorClearKey" type="checkbox" /> Clear current supervisor API key</label>
          </div>
        </section>
        <section class="config-section">
          <h2>Runtime</h2>
          <div class="config-grid">
            <label>Control mode
              <select id="configControlMode">
                <option value="fast">Fast</option>
                <option value="balanced" selected>Balanced</option>
                <option value="strict">Strict</option>
              </select>
            </label>
            <label>Supervisor execution
              <select id="supervisorExecutionMode">
                <option value="inline" selected>Inline</option>
                <option value="parallel">Parallel</option>
              </select>
            </label>
          </div>
        </section>
      </div>
      <div class="modal-footer">
        <button id="configCancelBtn" type="button" style="background:#4b5563;">Cancel</button>
        <button id="configSaveBtn" type="button">Save configuration</button>
      </div>
    </div>
  </div>

  <script src="https://cdn.jsdelivr.net/npm/xterm@5.3.0/lib/xterm.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/xterm-addon-fit@0.8.0/lib/xterm-addon-fit.js"></script>
  <script>
    const term = new Terminal({ cursorBlink: true, scrollback: 10000, fontSize: 14, convertEol: true });
    const fitAddon = new FitAddon.FitAddon();
    term.loadAddon(fitAddon);
    term.open(document.getElementById('terminal'));
    fitAddon.fit();

    const wsStatus = document.getElementById('wsStatus');
    const agentStatus = document.getElementById('agentStatus');
    const llmLog = document.getElementById('llmLog');
    const activityBubble = document.getElementById('activityBubble');
    const activityText = document.getElementById('activityText');
    const activityStats = document.getElementById('activityStats');
    const terminalTabs = document.getElementById('terminalTabs');
    const mainEl = document.querySelector('main');
    const splitHandle = document.getElementById('splitHandle');
    const skipBtn = document.getElementById('skipBtn');
    const agentActionBtn = document.getElementById('agentActionBtn');
    const saveBtn = document.getElementById('saveBtn');
    const loadBtn = document.getElementById('loadBtn');
    const loadFile = document.getElementById('loadFile');
    const settingsBtn = document.getElementById('settingsBtn');
    const configModal = document.getElementById('configModal');
    const configCloseBtn = document.getElementById('configCloseBtn');
    const configCancelBtn = document.getElementById('configCancelBtn');
    const configSaveBtn = document.getElementById('configSaveBtn');
    const configControlModeSelect = document.getElementById('configControlMode');
    const supervisorExecutionModeSelect = document.getElementById('supervisorExecutionMode');
    const supervisorInherit = document.getElementById('supervisorInherit');
    const supervisorFields = document.getElementById('supervisorFields');
    const agentProvider = document.getElementById('agentProvider');
    const agentBaseUrl = document.getElementById('agentBaseUrl');
    const agentApiKey = document.getElementById('agentApiKey');
    const agentClearKey = document.getElementById('agentClearKey');
    const agentModel = document.getElementById('agentModel');
    const agentReasoning = document.getElementById('agentReasoning');
    const supervisorProvider = document.getElementById('supervisorProvider');
    const supervisorBaseUrl = document.getElementById('supervisorBaseUrl');
    const supervisorApiKey = document.getElementById('supervisorApiKey');
    const supervisorClearKey = document.getElementById('supervisorClearKey');
    const supervisorModel = document.getElementById('supervisorModel');
    const supervisorReasoning = document.getElementById('supervisorReasoning');
    const RIGHT_PANEL_WIDTH_KEY = 'talk.rightPanelWidth';
    const MIN_LEFT_WIDTH = 320;
    const MIN_RIGHT_WIDTH = 320;
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    const streams = new Map();
    let autoScroll = true;
    let sessions = [];
    let activeSessionId = 'session_1';
    let activeSkippableStreamId = null;
    let skipRequestedForStreamId = null;
    let agentRunning = false;
    let agentPaused = false;
    let terminalReplayInProgress = false;
    let currentLlmConfig = null;

    function updateSkipButton() {
      const canSkip = !!activeSkippableStreamId && skipRequestedForStreamId !== activeSkippableStreamId;
      skipBtn.disabled = !canSkip;
      skipBtn.textContent = activeSkippableStreamId && skipRequestedForStreamId === activeSkippableStreamId ? 'Skip requested...' : 'Skip generation';
    }

    function updateAgentButtons() {
      agentActionBtn.disabled = false;
      if (agentPaused) {
        agentActionBtn.textContent = 'Resume';
        agentActionBtn.style.background = '#16a34a';
      } else if (agentRunning) {
        agentActionBtn.textContent = 'Pause';
        agentActionBtn.style.background = '#9333ea';
      } else {
        agentActionBtn.textContent = 'Start agent';
        agentActionBtn.style.background = '#2563eb';
      }
      saveBtn.disabled = false;
      loadBtn.disabled = agentRunning;
      updateSkipButton();
    }

    llmLog.addEventListener('scroll', () => {
      autoScroll = (llmLog.scrollTop + llmLog.clientHeight) >= (llmLog.scrollHeight - 40);
    });
    function scrollBottom(force=false) { if (force || autoScroll) llmLog.scrollTop = llmLog.scrollHeight; }
    function safeSend(obj) { if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj)); }
    function sendResize() { safeSend({type:'resize', session_id: activeSessionId, cols: term.cols, rows: term.rows}); }
    function clampRightPanelWidth(width) {
      const rect = mainEl.getBoundingClientRect();
      const handleWidth = splitHandle.getBoundingClientRect().width || 8;
      const maxRight = Math.max(MIN_RIGHT_WIDTH, rect.width - MIN_LEFT_WIDTH - handleWidth);
      return Math.min(Math.max(Number(width) || MIN_RIGHT_WIDTH, MIN_RIGHT_WIDTH), maxRight);
    }
    function currentRightPanelWidth() {
      const raw = getComputedStyle(document.documentElement).getPropertyValue('--right-panel-width');
      return parseFloat(raw) || 480;
    }
    function setRightPanelWidth(width, persist=false) {
      const clamped = clampRightPanelWidth(width);
      document.documentElement.style.setProperty('--right-panel-width', `${clamped}px`);
      if (persist) localStorage.setItem(RIGHT_PANEL_WIDTH_KEY, String(Math.round(clamped)));
      requestAnimationFrame(() => {
        fitAddon.fit();
        sendResize();
      });
    }
    function restoreRightPanelWidth() {
      const saved = Number(localStorage.getItem(RIGHT_PANEL_WIDTH_KEY));
      if (Number.isFinite(saved) && saved > 0) setRightPanelWidth(saved, false);
    }
    function resizeRightPanelFromPointer(clientX, persist=false) {
      const rect = mainEl.getBoundingClientRect();
      const handleWidth = splitHandle.getBoundingClientRect().width || 8;
      setRightPanelWidth(rect.right - clientX - (handleWidth / 2), persist);
    }
    function writeTerminalSnapshot(data) {
      terminalReplayInProgress = true;
      term.reset();
      try {
        term.write(data || '', () => {
          terminalReplayInProgress = false;
          sendResize();
        });
      } catch (err) {
        terminalReplayInProgress = false;
        throw err;
      }
    }
    function asTime(ts) { return new Date((ts || Date.now()/1000) * 1000).toLocaleTimeString(); }
    restoreRightPanelWidth();

    function setSelectValue(el, value, fallback) {
      const wanted = String(value || fallback || '');
      if ([...el.options].some(opt => opt.value === wanted)) el.value = wanted;
      else if (fallback) el.value = fallback;
    }

    function fillProfileFields(profile, fields) {
      const p = profile || {};
      setSelectValue(fields.provider, p.api_provider, 'openai');
      fields.baseUrl.value = p.base_url || '';
      fields.model.value = p.model || '';
      setSelectValue(fields.reasoning, p.reasoning_effort, 'high');
      fields.apiKey.value = '';
      fields.clearKey.checked = false;
    }

    function updateSupervisorFieldsVisibility() {
      supervisorFields.classList.toggle('hidden', supervisorInherit.checked);
    }

    function populateConfigModal() {
      const cfg = currentLlmConfig || {};
      fillProfileFields(cfg.agent || {}, {
        provider: agentProvider,
        baseUrl: agentBaseUrl,
        model: agentModel,
        reasoning: agentReasoning,
        apiKey: agentApiKey,
        clearKey: agentClearKey,
      });
      fillProfileFields(cfg.supervisor_effective || cfg.supervisor || cfg.agent || {}, {
        provider: supervisorProvider,
        baseUrl: supervisorBaseUrl,
        model: supervisorModel,
        reasoning: supervisorReasoning,
        apiKey: supervisorApiKey,
        clearKey: supervisorClearKey,
      });
      supervisorInherit.checked = (cfg.supervisor_mode || 'inherit') !== 'override';
      configControlModeSelect.value = cfg.control_mode || configControlModeSelect.value || 'balanced';
      setSelectValue(supervisorExecutionModeSelect, cfg.supervisor_execution_mode, 'inline');
      updateSupervisorFieldsVisibility();
    }

    function openConfigModal() {
      populateConfigModal();
      configModal.classList.add('open');
      agentModel.focus();
    }

    function closeConfigModal() {
      configModal.classList.remove('open');
    }

    function profilePayload(fields) {
      const payload = {
        api_provider: fields.provider.value,
        base_url: fields.baseUrl.value.trim(),
        model: fields.model.value.trim(),
        reasoning_effort: fields.reasoning.value,
      };
      const key = fields.apiKey.value;
      if (key) payload.api_key = key;
      if (fields.clearKey.checked) payload.clear_api_key = true;
      return payload;
    }

    function saveLlmConfig() {
      const agent = profilePayload({
        provider: agentProvider,
        baseUrl: agentBaseUrl,
        model: agentModel,
        reasoning: agentReasoning,
        apiKey: agentApiKey,
        clearKey: agentClearKey,
      });
      if (!agent.model) return addAgentLog('error', 'Agent model cannot be empty.');
      if (!agent.base_url) return addAgentLog('error', 'Agent base URL cannot be empty.');
      const config = {
        control_mode: configControlModeSelect.value,
        supervisor_execution_mode: supervisorExecutionModeSelect.value,
        supervisor_mode: supervisorInherit.checked ? 'inherit' : 'override',
        agent,
      };
      if (!supervisorInherit.checked) {
        const supervisor = profilePayload({
          provider: supervisorProvider,
          baseUrl: supervisorBaseUrl,
          model: supervisorModel,
          reasoning: supervisorReasoning,
          apiKey: supervisorApiKey,
          clearKey: supervisorClearKey,
        });
        if (!supervisor.model) return addAgentLog('error', 'Supervisor model cannot be empty.');
        if (!supervisor.base_url) return addAgentLog('error', 'Supervisor base URL cannot be empty.');
        config.supervisor = supervisor;
      }
      safeSend({type:'set_llm_config', config});
      closeConfigModal();
    }

    async function saveSnapshotToFile(result) {
      const snapshot = result && result.snapshot;
      if (!snapshot) return addAgentLog('error', 'Snapshot response did not include data.');
      const warning = result.warning || 'Snapshot RAW may contain private data.';
      if (!confirm(`${warning}\n\nChoose where to save the session file.`)) return;
      const filename = result.suggested_filename || `talk-session-${Date.now()}.talk-session.json`;
      const text = JSON.stringify(snapshot, null, 2);
      if (window.showSaveFilePicker) {
        const handle = await window.showSaveFilePicker({
          suggestedName: filename,
          types: [{ description: 'TALK session JSON', accept: { 'application/json': ['.json', '.talk-session.json'] } }],
        });
        const writable = await handle.createWritable();
        await writable.write(text);
        await writable.close();
        addAgentLog('info', `Session saved: ${handle.name || filename}`);
      } else {
        const blob = new Blob([text], {type:'application/json'});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        a.click();
        URL.revokeObjectURL(url);
        addAgentLog('info', `Session download started: ${filename}`);
      }
    }

    async function loadSnapshotFromFile(file) {
      if (!file) return;
      if (!confirm('Load this RAW session snapshot? It may contain private data and will replace the current LLM/session state.')) return;
      const text = await file.text();
      let snapshot;
      try {
        snapshot = JSON.parse(text);
      } catch (err) {
        return addAgentLog('error', `Could not parse session JSON: ${err}`);
      }
      safeSend({type:'load_session', snapshot});
    }

    function requestCloseTerminalSession(sess) {
      const sid = sess && sess.session_id;
      if (!sid) return;
      if ((sessions || []).length <= 1) return addAgentLog('error', 'Cannot close the only terminal session.');
      const isWorking = !!(sess.working ?? sess.busy);
      if (isWorking) {
        const label = sess.active_app || sess.active_command || 'an active process';
        const ok = confirm(`Close ${sid}?\n\nThis terminal is Working (${label}). Closing it will stop the running process/application in that session.`);
        if (!ok) return;
      }
      safeSend({type:'close_terminal_session', session_id:sid});
    }

    function renderTerminalTabs() {
      terminalTabs.innerHTML = '';
      const canClose = (sessions || []).length > 1;
      for (const sess of sessions) {
        const sid = sess.session_id;
        const tab = document.createElement('div');
        tab.setAttribute('role', 'button');
        tab.tabIndex = 0;
        const isWorking = !!(sess.working ?? sess.busy);
        const statusLabel = isWorking ? 'Working' : 'idle';
        const activeApp = sess.active_app ? `\napp: ${sess.active_app}` : '';
        const activeCommand = sess.active_command ? `\ncmd: ${sess.active_command}` : '';
        tab.className = `terminal-tab${sid === activeSessionId ? ' active' : ''}${isWorking ? ' working' : ' idle'}${sess.current ? ' current' : ''}`;
        tab.title = `${sid} — ${statusLabel}${sess.prompt_idle ? ' (prompt detected)' : ''}${activeApp}${activeCommand}\n${sess.cwd || ''}`;
        tab.innerHTML = `<span class="dot"></span><span class="name">${escapeHtml(sid)}</span><span class="status">${statusLabel}</span><span class="terminal-tab-close${canClose ? '' : ' disabled'}" role="button" tabindex="${canClose ? '0' : '-1'}" aria-label="Close ${escapeHtml(sid)}" title="Close ${escapeHtml(sid)}">\u00d7</span>`;
        const close = tab.querySelector('.terminal-tab-close');
        close.addEventListener('click', ev => {
          ev.preventDefault();
          ev.stopPropagation();
          if (!canClose) return addAgentLog('error', 'Cannot close the only terminal session.');
          requestCloseTerminalSession(sess);
        });
        close.addEventListener('keydown', ev => {
          if (ev.key !== 'Enter' && ev.key !== ' ') return;
          ev.preventDefault();
          ev.stopPropagation();
          if (!canClose) return addAgentLog('error', 'Cannot close the only terminal session.');
          requestCloseTerminalSession(sess);
        });
        tab.addEventListener('click', () => {
          if (sid === activeSessionId) return;
          activeSessionId = sid;
          renderTerminalTabs();
          term.reset();
          safeSend({type:'switch_session', session_id:sid});
        });
        tab.addEventListener('keydown', ev => {
          if (ev.target !== tab || (ev.key !== 'Enter' && ev.key !== ' ')) return;
          ev.preventDefault();
          if (sid === activeSessionId) return;
          activeSessionId = sid;
          renderTerminalTabs();
          term.reset();
          safeSend({type:'switch_session', session_id:sid});
        });
        terminalTabs.appendChild(tab);
      }
      const addTab = document.createElement('button');
      addTab.type = 'button';
      addTab.className = 'terminal-tab terminal-tab-new';
      addTab.title = 'New terminal session';
      addTab.setAttribute('aria-label', 'New terminal session');
      addTab.textContent = '+';
      addTab.addEventListener('click', () => safeSend({type:'create_terminal_session'}));
      terminalTabs.appendChild(addTab);
    }

    function updateTerminalSessions(payload) {
      sessions = payload.sessions || sessions || [];
      const knownActive = sessions.some(s => s.session_id === activeSessionId);
      const serverCurrent = payload.current_session_id || (sessions[0] && sessions[0].session_id);
      // Browser tab selection is user-owned. Do not forcibly jump back to the
      // agent's current session every time the server broadcasts statuses. Only
      // switch when the active tab disappeared or no tab has been selected yet.
      if (!knownActive) {
        activeSessionId = serverCurrent || (sessions[0] && sessions[0].session_id) || activeSessionId;
        term.reset();
        safeSend({type:'request_session_snapshot', session_id:activeSessionId});
      }
      renderTerminalTabs();
    }
    function escapeHtml(s) { return String(s).replace(/[&<>'"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c])); }

    function summarize(item) {
      const ev = item.event;
      const d = item.data || {};
      if (ev === 'user_message') return `USER [${d.source || 'user'}]: ${d.content || ''}`;
      if (ev === 'request') return `REQUEST step=${d.step} model=${d.model} stream=${d.stream} reasoning=${d.reasoning_effort} control=${d.control_mode || 'balanced'} tool_choice=${d.tool_choice}`;
      if (ev === 'assistant') {
        const content = (d.content || '').trim();
        const thinking = (d.thinking || '').trim();
        const text = content ? content : (thinking ? '(the response contained only thinking)' : '(empty content)');
        return `ASSISTANT step=${d.step} finish=${d.finish_reason || '?'} tool_calls=${d.tool_calls_count || 0}: ${text}`;
      }
      if (ev === 'tool_call') return `TOOL CALL step=${d.step}: ${d.name}(${d.raw_arguments || '{}'})`;
      if (ev === 'tool_result') return `TOOL RESULT step=${d.step}: ${d.name} → ${JSON.stringify(d.result || {})}`;
      if (ev === 'empty_retry') return `EMPTY RETRY step=${d.step}: the model returned an empty response without tool_calls`;
      if (ev === 'thinking_only_retry') return `THINKING-ONLY RETRY step=${d.step}: the model reasoned privately but returned no tool_calls`;
      if (ev === 'fake_tool_calls_recovered') return `WARNING step=${d.step}: Model returned fake tool_calls in content, recovered via fallback parser (${d.recovered_tool_calls_count || 0})`;
      if (ev === 'tool_discipline_feedback') return `TOOL FEEDBACK step=${d.step}: corrective feedback sent for ${d.count || 0} tool-call issue(s)`;
      if (ev === 'malformed_fake_tool_call_retry') return `TOOL RETRY step=${d.step}: malformed textual tool_calls; corrective feedback sent and retry requested`;
      if (ev === 'llm_transient_error_retry') return `LLM TRANSIENT ERROR RETRY step=${d.step}: ${d.error || ''} remaining=${d.remaining}`;
      if (ev === 'llm_transient_error_exhausted') return `LLM TRANSIENT ERROR EXHAUSTED step=${d.step}: ${d.error || ''}`;
      if (ev === 'llm_tool_argument_error_retry') return `LLM TOOL ARGUMENT REPAIR step=${d.step}: repaired=${d.repaired_messages || 0} flattened=${d.flattened_messages || 0} remaining=${d.remaining}`;
      if (ev === 'llm_stream_watchdog') return `LLM STREAM WATCHDOG step=${d.step}: phase=${d.phase || '?'} elapsed=${d.elapsed_s || 0}s chunks=${d.chunks_seen || 0} content=${d.content_chars || 0} thinking=${d.thinking_chars || 0}`;
      if (ev === 'llm_stream_stalled') return `LLM STREAM STALLED step=${d.step}: phase=${d.phase || '?'} no chunks for ${d.last_chunk_age_s || 0}s`;
      if (ev === 'llm_stream_broadcast_stalled') return `LLM STREAM BROADCAST STALLED step=${d.step}: phase=${d.phase || '?'} phase age=${d.phase_age_s || 0}s clients=${d.websocket_clients || 0}`;
      if (ev === 'llm_stream_broadcast_slow') return `LLM STREAM BROADCAST SLOW step=${d.step}: ${d.kind || 'delta'} took ${d.broadcast_elapsed_s || 0}s for ${d.text_chars || 0} chars`;
      if (ev === 'llm_stream_repetition_detected') return `LLM STREAM REPETITION DETECTED step=${d.step || '?'} channel=${d.source_channel || '?'} occurrences=${d.total_occurrences || '?'} suffix=${d.suffix_len || '?'} chars`;
      if (ev === 'llm_stream_repetition_aborted') return `LLM STREAM REPETITION ABORTED step=${d.step || '?'} channel=${d.source_channel || '?'} chars=${d.generated_chars || 0}`;
      if (ev === 'tool_choice_retry') return `TOOL_CHOICE RETRY: backend rejected required, retrying with auto`;
      if (ev === 'generation_skip_requested') return `SKIP REQUESTED step=${d.step}: current LLM stream will be skipped`;
      if (ev === 'generation_skipped') return `GENERATION SKIPPED step=${d.step}: discarded ${d.partial_content_chars || 0} content chars and ${d.partial_thinking_chars || 0} thinking chars`;
      if (ev === 'generation_skip_ignored') return `SKIP IGNORED: ${d.reason || 'no active assistant stream'}`;
      if (ev === 'generation_skip_nudge_added') return `SKIP NUDGE step=${d.step}: model instructed to pivot after skipped stream`;
      if (ev === 'agent_pause_requested') return `PAUSE REQUESTED: ${d.action || ''}`;
      if (ev === 'agent_paused') return `AGENT PAUSED: ${d.reason || ''}`;
      if (ev === 'agent_resumed') return `AGENT RESUMED`;
      if (ev === 'session_snapshot_save_started') return `SESSION SAVE STARTED`;
      if (ev === 'session_snapshot_save_ready') return `SESSION SAVE READY: ${d.suggested_filename || ''}`;
      if (ev === 'session_snapshot_loaded') return `SESSION LOADED: messages=${d.messages || 0}, terminals=${d.terminal_sessions || 0}`;
      if (ev === 'session_snapshot_load_failed') return `SESSION LOAD FAILED: ${d.error || ''}`;
      if (ev === 'terminal_runtime_reattached') return `TERMINAL RUNTIME REATTACHED: ${d.session_id || ''}`;
      if (ev === 'terminal_runtime_missing') return `TERMINAL RUNTIME MISSING: ${d.reason || d.session_id || ''}`;
      if (ev === 'control_directive_registered') return `CONTROL DIRECTIVE REGISTERED: ${d.source || ''} ${d.id || ''}`;
      if (ev === 'control_directive_consumed') return `CONTROL DIRECTIVE CONSUMED: ${d.source || ''} ${d.id || ''}`;
      if (ev === 'control_directive_expired') return `CONTROL DIRECTIVE EXPIRED: ${d.source || ''} ${d.id || ''}`;
      if (ev === 'control_mode_changed') return `CONTROL MODE CHANGED: ${d.old_mode || '?'} → ${d.mode || '?'} (${d.applies || 'next step'})`;
      if (ev === 'model_settings_changed') return `MODEL SETTINGS CHANGED: ${d.old_model || '?'} → ${d.model || '?'}; reasoning ${d.old_reasoning_effort || '?'} → ${d.reasoning_effort || '?'} (${d.applies || 'next request'})`;
      if (ev === 'model_settings_change_rejected') return `MODEL SETTINGS REJECTED: ${d.error || ''}`;
      if (ev === 'llm_config_changed') return `LLM CONFIG CHANGED: supervisor=${(d.llm_config && d.llm_config.supervisor_mode) || 'inherit'} execution=${(d.llm_config && d.llm_config.supervisor_effective_execution_mode) || 'inline'} (${d.applies || 'next request'})`;
      if (ev === 'llm_config_change_rejected') return `LLM CONFIG REJECTED: ${d.error || ''}`;
      if (ev === 'native_tooling_reenabled') return `NATIVE TOOLING RE-ENABLED: ${d.reason || ''}`;
      if (ev === 'task_strategy_generation_started') return `TASK STRATEGY STARTED: source=${d.source || ''}`;
      if (ev === 'task_strategy_generation_delta') return `TASK STRATEGY STREAMING: ${d.text || ''}`;
      if (ev === 'task_strategy_generation_done') return `TASK STRATEGY READY: ${d.strategy_summary_chars || 0} chars`;
      if (ev === 'task_strategy_generation_failed') return `TASK STRATEGY FAILED: ${d.error || ''}`;
      if (ev === 'task_strategy_fallback_used') return `TASK STRATEGY FALLBACK USED: ${d.strategy_summary_chars || 0} chars`;
      if (ev === 'repeated_action_pivot') return `REPEATED ACTION PIVOT step=${d.step}: ${d.tool_name || ''} repeated ${d.count || 0}x`;
      if (ev === 'supervisor_review_started') return `SUPERVISOR REVIEW STARTED step=${d.step}: ${d.trigger || ''}`;
      if (ev === 'supervisor_review_inline') return `SUPERVISOR REVIEW INLINE step=${d.step}: ${d.trigger || ''}`;
      if (ev === 'supervisor_parallel_review_scheduled') return `SUPERVISOR PARALLEL SCHEDULED step=${d.step}: starts after ${d.delay_seconds || 0}s`;
      if (ev === 'supervisor_parallel_review_starting') return `SUPERVISOR PARALLEL STARTING step=${d.step}: timeout=${d.timeout_seconds || 0}s`;
      if (ev === 'supervisor_stop_review_started') return `SUPERVISOR STOP REVIEW STARTED step=${d.step}: timeout=${d.timeout_seconds || 0}s`;
      if (ev === 'supervisor_stop_review_done') return `SUPERVISOR STOP REVIEW DONE step=${d.step}: ${d.decision || ''} continue=${d.will_continue ? 'yes' : 'no'}`;
      if (ev === 'supervisor_stop_review_failed') return `SUPERVISOR STOP REVIEW FAILED step=${d.step}: ${d.error || ''}`;
      if (ev === 'agent_stop_without_tools_continued') return `AGENT STOP CONTINUED step=${d.step}: ${d.reason || ''}`;
      if (ev === 'supervisor_review_done') return `SUPERVISOR REVIEW DONE step=${d.step}: ${d.decision || ''}`;
      if (ev === 'supervisor_decision_deferred') return `SUPERVISOR DECISION DEFERRED step=${d.step}: applies next agent step`;
      if (ev === 'supervisor_decision_applied') return `SUPERVISOR DECISION APPLIED step=${d.step}: ${d.decision || ''}`;
      if (ev === 'supervisor_memory_candidate_saved') return `SUPERVISOR MEMORY SAVED step=${d.step}: ${d.key || ''}`;
      if (ev === 'supervisor_memory_candidate_deduped') return `SUPERVISOR MEMORY DEDUPED step=${d.step}: ${d.key || ''}`;
      if (ev === 'supervisor_memory_candidate_rejected') return `SUPERVISOR MEMORY REJECTED step=${d.step}: ${d.key || ''} ${d.reason || ''}`;
      if (ev === 'parallel_work_started') return `PARALLEL WORK STARTED step=${d.step}: ${d.session_id || ''} ${d.command_preview || ''}`;
      if (ev === 'parallel_work_still_running') return `PARALLEL WORK STILL RUNNING step=${d.step}: ${d.session_id || ''}, next check step=${d.next_check_step || 0}`;
      if (ev === 'parallel_work_no_new_signal') return `PARALLEL WORK NO NEW SIGNAL step=${d.step}: ${d.session_id || ''}, use idle/new terminal before polling again`;
      if (ev === 'parallel_work_poll_deferred') return `PARALLEL WORK POLL DEFERRED step=${d.step}: ${d.session_id || ''}, next check step=${d.next_check_step || 0}`;
      if (ev === 'parallel_work_completed') return `PARALLEL WORK COMPLETED step=${d.step}: ${d.session_id || ''} ${d.command_preview || ''}`;
      if (ev === 'supervisor_review_deferred') return `SUPERVISOR REVIEW DEFERRED step=${d.step}: already running`;
      if (ev === 'supervisor_review_discarded') return `SUPERVISOR REVIEW DISCARDED step=${d.step}: ${d.reason || ''}`;
      if (ev === 'supervisor_review_skipped') return `SUPERVISOR REVIEW SKIPPED step=${d.step}: ${d.reason || ''}`;
      if (ev === 'supervisor_pending_decisions_cleared') return `SUPERVISOR PENDING DECISIONS CLEARED: ${d.count || 0}`;
      if (ev === 'supervisor_timeout') return `SUPERVISOR TIMEOUT step=${d.step}: cooldown=${d.cooldown_steps || 0} steps`;
      if (ev === 'supervisor_reasoning_control_fallback') return `SUPERVISOR REASONING CONTROL FALLBACK: ${d.action || ''}`;
      if (ev === 'supervisor_failed') return `SUPERVISOR FAILED step=${d.step}: ${d.error || ''}`;
      if (ev === 'finish_task_rejected_incomplete') return `FINISH REJECTED step=${d.step}: ${d.error_code || 'incomplete'} — continue working`;
      if (ev === 'conversation_cleared') return d.message || 'LLM context cleared.';
      if (ev === 'step_limit_override_ignored') return `STEP LIMIT OVERRIDE IGNORED: requested=${d.requested_max_steps}, configured=${d.configured_max_steps}`;
      if (ev === 'max_steps') return `MAX STEPS: ${d.max_steps}`;
      if (ev === 'error') return `ERROR: ${d.error || ''}`;
      if (ev === 'agent_log') return d.text || '';
      return `${ev}: ${JSON.stringify(d).slice(0, 500)}`;
    }

    function addLlmEvent(item) {
      // Tool calls/results are already shown as live tool execution streams.
      // Keep those events in backend logs/history, but do not render duplicate cards in the panel.
      if (item && item.data && item.data.ui_hidden === true) return;
      const lowPriorityEvents = new Set([
        'llm_stream_watchdog',
        'llm_stream_stalled',
        'llm_stream_broadcast_stalled',
        'llm_stream_broadcast_slow',
        'llm_stream_repetition_detected',
      ]);
      if (item && lowPriorityEvents.has(item.event)) {
        setActivity(summarize(item));
        return;
      }
      const div = document.createElement('div');
      div.className = `entry event-${item.event}`;
      const meta = document.createElement('div');
      meta.className = 'meta';
      meta.innerHTML = `<span>${escapeHtml(item.event)}</span><span>${asTime(item.ts)}</span>`;
      const summary = document.createElement('div');
      summary.className = 'summary';
      summary.textContent = summarize(item);
      const details = document.createElement('details');
      const detSummary = document.createElement('summary');
      detSummary.textContent = 'raw JSON';
      const pre = document.createElement('pre');
      pre.textContent = JSON.stringify(item.data, null, 2);
      details.appendChild(detSummary);
      details.appendChild(pre);
      div.appendChild(meta);
      div.appendChild(summary);
      div.appendChild(details);
      llmLog.appendChild(div);
      scrollBottom(true);
    }

    function formatCount(value) {
      const n = Number(value || 0);
      if (!Number.isFinite(n)) return '0';
      if (Math.abs(n) >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
      if (Math.abs(n) >= 1000) return `${(n / 1000).toFixed(1)}k`;
      return `${Math.round(n)}`;
    }

    function estimateTokensFromChars(chars) {
      return Math.max(0, Math.round(Number(chars || 0) / 4));
    }

    function formatRate(value) {
      const n = Number(value || 0);
      if (!Number.isFinite(n) || n <= 0) return '0.0';
      if (n >= 100) return n.toFixed(0);
      if (n >= 10) return n.toFixed(1);
      return n.toFixed(2);
    }

    function usageTokenStats(usage) {
      if (!usage || typeof usage !== 'object') return null;
      const evalCount = Number(usage.eval_count || 0);
      const evalDuration = Number(usage.eval_duration || 0);
      const promptCount = Number(usage.prompt_eval_count || usage.prompt_tokens || 0);
      const completionTokens = Number(usage.completion_tokens || usage.output_tokens || 0);
      const totalTokens = Number(usage.total_tokens || 0);
      let exactRate = null;
      if (evalCount > 0 && evalDuration > 0) exactRate = evalCount / (evalDuration / 1000000000);
      return {
        promptTokens: promptCount || null,
        completionTokens: completionTokens || evalCount || null,
        totalTokens: totalTokens || ((promptCount || 0) + (completionTokens || evalCount || 0)) || null,
        exactRate,
      };
    }

    function buildContextStatsText(s) {
      if (!s) return 'context: n/a';
      const chars = Number(s.contextChars || 0);
      const approxTokens = Number(s.contextTokens || estimateTokensFromChars(chars));
      const tokenBudget = Number(s.contextBudgetTokens || estimateTokensFromChars(s.contextBudgetChars || 0));
      if (!approxTokens) return 'context: n/a';
      const pct = tokenBudget > 0 ? ` (${Math.min(999, (approxTokens / tokenBudget) * 100).toFixed(1)}%)` : '';
      const budgetText = tokenBudget > 0 ? `/${formatCount(tokenBudget)} tok` : ' tok';
      return `ctx ~${formatCount(approxTokens)}${budgetText}${pct}`;
    }

    function buildStreamStatsText(s, finalData) {
      if (!s) return '';
      const now = Date.now();
      const elapsed = Math.max(0.1, ((s.finishedAtMs || now) - s.startedAtMs) / 1000);
      const generatedChars = Number((s.contentChars || 0) + (s.thinkingChars || 0) + (s.toolChars || 0));
      const approxGeneratedTokens = estimateTokensFromChars(generatedChars);
      const rateWindowMs = 5000;
      const samples = (s.rateSamples || []).filter(sample => now - sample.t <= rateWindowMs);
      s.rateSamples = samples;
      const windowChars = samples.reduce((sum, sample) => sum + sample.chars, 0);
      const windowElapsed = samples.length > 1
        ? Math.max(0.25, (samples[samples.length - 1].t - samples[0].t) / 1000)
        : Math.min(elapsed, rateWindowMs / 1000);
      const approxTokPerSec = estimateTokensFromChars(windowChars) / Math.max(0.25, windowElapsed);
      const usage = usageTokenStats(finalData && finalData.usage);
      const rateText = usage && usage.exactRate
        ? `${formatRate(usage.exactRate)} tok/s`
        : `~${formatRate(approxTokPerSec)} tok/s`;
      const generatedText = usage && usage.completionTokens
        ? `${formatCount(usage.completionTokens)} out tok`
        : `~${formatCount(approxGeneratedTokens)} gen tok`;
      const promptText = usage && usage.promptTokens ? `prompt ${formatCount(usage.promptTokens)} tok · ` : '';
      return `LLM ${rateText} · ${promptText}${generatedText} · ${buildContextStatsText(s)}`;
    }

    function updateActivityFromStream(s, label, finalData, force) {
      if (!s || s.isToolExecution) return;
      const now = Date.now();
      if (!force && s.lastActivityStatsAt && now - s.lastActivityStatsAt < 250) return;
      s.lastActivityStatsAt = now;
      setActivity(label || 'LLM stream running...', buildStreamStatsText(s, finalData));
    }

    function setActivity(text, statsText) {
      if (!activityText) return;
      activityText.textContent = text || 'Working...';
      if (activityStats && statsText !== undefined) activityStats.textContent = statsText || '';
      if (activityBubble) {
        activityBubble.classList.add('pulse');
        clearTimeout(activityBubble._idleTimer);
        activityBubble._idleTimer = setTimeout(() => activityBubble.classList.remove('pulse'), 2500);
      }
    }

    function addAgentLog(level, text) { addLlmEvent({ts: Date.now()/1000, event: 'agent_log', data: {level, text}}); }

    function streamStart(data) {
      const id = data.stream_id;
      if (!id) return;
      if (streams.has(id)) return;
      const streamType = data.stream_type || 'assistant';
      const isToolExecution = streamType === 'tool_execution';
      const isSupervisorReview = streamType === 'supervisor_review';
      const isAssistantStream = !isToolExecution && !isSupervisorReview;
      const div = document.createElement('div');
      div.className = `entry stream-entry running stream-${streamType}`;
      div.dataset.streamId = id;
      const meta = document.createElement('div');
      meta.className = 'meta';
      meta.innerHTML = `<span>${isToolExecution ? 'tool execution stream' : (isSupervisorReview ? 'supervisor review stream' : 'assistant stream')}</span><span>${asTime()}</span>`;
      const header = document.createElement('div');
      header.className = 'summary';
      header.textContent = isToolExecution
        ? `TOOL STREAM step=${data.step} ${data.tool_name || 'tool'}`
        : (isSupervisorReview
          ? `SUPERVISOR STREAM step=${data.step} model=${data.model || '?'} reasoning=${data.reasoning_effort || '?'} trigger=${data.trigger || ''} control=${data.control_mode || 'balanced'}`
          : `STREAM step=${data.step} model=${data.model} reasoning=${data.reasoning_effort}`);
      const thinking = document.createElement('div');
      thinking.className = 'thinking-block';
      thinking.style.display = 'none';
      thinking.innerHTML = '<span class="label">thinking / reasoning</span><span class="thinking-text"></span>';
      const content = document.createElement('div');
      content.className = 'content-block';
      content.style.display = 'none';
      content.innerHTML = '<span class="label">content</span><span class="content-text"></span>';
      const tool = document.createElement('div');
      tool.className = 'tool-stream';
      tool.style.display = 'none';
      tool.innerHTML = '<span class="label">tool call / execution</span><span class="tool-text"></span>';
      const result = document.createElement('div');
      result.className = 'result-block';
      result.style.display = 'none';
      result.innerHTML = `<span class="label">${isSupervisorReview ? 'supervisor status / decision' : 'tool result / output'}</span><span class="result-text"></span>`;
      div.appendChild(meta); div.appendChild(header); div.appendChild(thinking); div.appendChild(content); div.appendChild(tool); div.appendChild(result);
      if (isSupervisorReview) {
        result.style.display = '';
        result.querySelector('.result-text').textContent = 'Supervisor review is running...';
      }
      llmLog.appendChild(div);
      streams.set(id, {div, meta, header, thinking, content, tool, result, isToolExecution, isSupervisorReview, isAssistantStream,
        startedAtMs: Date.now(),
        finishedAtMs: null,
        chunksSeen: 0,
        contentChars: 0,
        thinkingChars: 0,
        toolChars: 0,
        rateSamples: [],
        contextChars: Number(data.request_chars_estimate || 0),
        contextBudgetChars: Number(data.context_budget_chars || 0),
        contextBudgetTokens: Number(data.context_budget_tokens || 0),
        contextTokens: Number(data.estimated_context_tokens || 0),
        requestMessageCount: Number(data.request_message_count || 0),
        lastActivityStatsAt: 0,
        thinkingText: thinking.querySelector('.thinking-text'),
        contentText: content.querySelector('.content-text'),
        toolText: tool.querySelector('.tool-text'),
        resultText: result.querySelector('.result-text')});
      updateActivityFromStream(streams.get(id), isSupervisorReview ? `Supervisor reviewing step ${data.step}...` : `LLM generating step ${data.step}...`, null, true);
      if (isAssistantStream || isSupervisorReview) {
        activeSkippableStreamId = id;
        skipRequestedForStreamId = null;
        updateSkipButton();
      }
      scrollBottom(true);
    }

    function scrollStreamBlockToBottom(block) {
      if (!block) return;
      requestAnimationFrame(() => {
        block.scrollTop = block.scrollHeight;
      });
    }

    function streamDelta(id, kind, text) {
      const s = streams.get(id);
      if (!s || !text) return;
      let block = s.content;
      if (kind === 'thinking') { s.thinking.style.display = ''; s.thinkingText.textContent += text; s.thinkingChars += text.length; block = s.thinking; }
      else if (kind === 'tool') { s.tool.style.display = ''; s.toolText.textContent += text; s.toolChars += text.length; block = s.tool; }
      else if (kind === 'result' || kind === 'status') { s.result.style.display = ''; s.resultText.textContent += text; block = s.result; }
      else { s.content.style.display = ''; s.contentText.textContent += text; s.contentChars += text.length; block = s.content; }
      if (kind === 'thinking' || kind === 'content' || kind === 'tool') {
        s.chunksSeen += 1;
        s.rateSamples.push({t: Date.now(), chars: text.length});
        updateActivityFromStream(s, s.isSupervisorReview ? 'Supervisor generating review...' : 'LLM generating...', null, false);
      } else if (kind === 'status') {
        updateActivityFromStream(s, text.trim() || 'LLM status update...', null, false);
      }
      scrollStreamBlockToBottom(block);
      scrollBottom();
    }

    function streamDone(id, data) {
      const s = streams.get(id);
      if (!s) return;
      const isToolExecution = data.stream_type === 'tool_execution';
      const isSupervisorReview = data.stream_type === 'supervisor_review';
      s.finishedAtMs = Date.now();
      if (!s.isToolExecution) {
        updateActivityFromStream(
          s,
          isSupervisorReview ? `Supervisor finished step ${data.step}` : `LLM stream finished step ${data.step}`,
          data,
          true
        );
      }
      s.div.classList.remove('running');
      s.header.textContent = isToolExecution
        ? `TOOL DONE step=${data.step} ${data.tool_name || 'tool'} ok=${data.ok === false ? 'false' : 'true'}`
        : (isSupervisorReview
          ? (data.finish_reason === 'skipped'
            ? `SUPERVISOR SKIPPED step=${data.step}`
            : `SUPERVISOR DONE step=${data.step} decision=${data.decision || '?'} ok=${data.ok === false ? 'false' : 'true'}`)
          : (data.finish_reason === 'skipped'
          ? `STREAM SKIPPED step=${data.step} chunks=${data.chunks_seen} discarded_from_history=true`
          : `STREAM DONE step=${data.step} finish=${data.finish_reason || '?'} chunks=${data.chunks_seen} tool_calls=${data.tool_calls_count || 0}`));
      if (!isToolExecution && id === activeSkippableStreamId) {
        activeSkippableStreamId = null;
        skipRequestedForStreamId = null;
        updateSkipButton();
      }
      // For tool streams the call/result JSON was already streamed into the card.
      // Do not add another final JSON block, because it repeats the same information in the panel.
      if (!isToolExecution) {
        const details = document.createElement('details');
        const summary = document.createElement('summary');
        summary.textContent = 'stream final JSON';
        const pre = document.createElement('pre');
        pre.textContent = JSON.stringify(data, null, 2);
        details.appendChild(summary); details.appendChild(pre); s.div.appendChild(details);
      }
      scrollBottom(true);
    }

    ws.onopen = () => { wsStatus.textContent = 'connected'; sendResize(); term.focus(); };
    ws.onclose = () => { wsStatus.textContent = 'disconnected'; addAgentLog('error', 'WebSocket disconnected'); };
    ws.onerror = () => { wsStatus.textContent = 'error'; };
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'terminal_sessions') updateTerminalSessions(msg);
      if (msg.type === 'terminal_snapshot') {
        activeSessionId = msg.session_id || activeSessionId;
        renderTerminalTabs();
        writeTerminalSnapshot(msg.data || '');
      }
      if (msg.type === 'terminal') {
        const sid = msg.session_id || activeSessionId;
        if (!activeSessionId || sid === activeSessionId) term.write(msg.data);
      }
      if (msg.type === 'terminal_error') addAgentLog('error', msg.error || 'Terminal session error');
      if (msg.type === 'agent') addAgentLog(msg.level, msg.data);
      if (msg.type === 'llm_event') addLlmEvent(msg.item);
      if (msg.type === 'llm_history') { llmLog.innerHTML = ''; streams.clear(); for (const item of msg.events || []) addLlmEvent(item); }
      if (msg.type === 'llm_stream_start') streamStart(msg.data);
      if (msg.type === 'llm_stream_delta') streamDelta(msg.stream_id, msg.kind, msg.text);
      if (msg.type === 'llm_stream_done') streamDone(msg.stream_id, msg.data);
      if (msg.type === 'session_snapshot') saveSnapshotToFile(msg.result || {}).catch(err => addAgentLog('error', `Save failed: ${err}`));
      if (msg.type === 'create_terminal_session_result') {
        const r = msg.result || {};
        if (!r.ok) addAgentLog('error', `Create terminal session failed: ${r.error || 'unknown error'}`);
        else {
          activeSessionId = r.session_id || r.current_session_id || activeSessionId;
          renderTerminalTabs();
          addAgentLog('info', `Terminal session opened: ${activeSessionId}`);
        }
      }
      if (msg.type === 'close_terminal_session_result') {
        const r = msg.result || {};
        if (!r.ok) addAgentLog('error', `Close terminal session failed: ${r.error || 'unknown error'}`);
        else {
          activeSessionId = r.current_session_id || activeSessionId;
          renderTerminalTabs();
          addAgentLog('info', `Terminal session closed: ${r.closed_session_id || ''}`);
        }
      }
      if (msg.type === 'set_control_mode_result') {
        const r = msg.result || {};
        if (!r.ok) addAgentLog('error', `Control mode change failed: ${r.error || 'unknown error'}`);
      }
      if (msg.type === 'set_model_settings_result') {
        const r = msg.result || {};
        if (!r.ok) addAgentLog('error', `Model settings change failed: ${r.error || 'unknown error'}`);
      }
      if (msg.type === 'set_llm_config_result') {
        const r = msg.result || {};
        if (!r.ok) addAgentLog('error', `LLM configuration failed: ${r.error || 'unknown error'}`);
        else addAgentLog('info', 'LLM configuration saved.');
      }
      if (msg.type === 'load_session_result') {
        const r = msg.result || {};
        if (!r.ok) addAgentLog('error', `Load failed: ${r.error || 'unknown error'}`);
        else addAgentLog('info', `Session loaded: ${r.messages || 0} messages, ${r.terminal_sessions || 0} terminals`);
      }
      if (msg.type === 'status') {
        agentRunning = !!msg.agent_running;
        agentPaused = !!msg.agent_paused;
        agentStatus.textContent = agentPaused ? 'agent paused' : (agentRunning ? 'agent pracuje' : 'agent idle');
        if (msg.llm_config) {
          currentLlmConfig = {
            ...msg.llm_config,
            control_mode: msg.control_mode || 'balanced',
            supervisor_execution_mode: msg.supervisor_execution_mode || msg.llm_config.supervisor_execution_mode || 'inline',
            supervisor_effective_execution_mode: msg.supervisor_effective_execution_mode || msg.llm_config.supervisor_effective_execution_mode || 'inline',
            supervisor_execution_fallback_reason: msg.supervisor_execution_fallback_reason || msg.llm_config.supervisor_execution_fallback_reason || '',
          };
        }
        const activeStreamId = msg.active_llm_stream_id || msg.active_supervisor_stream_id || null;
        if (activeStreamId) {
          activeSkippableStreamId = activeStreamId;
          if (msg.skip_generation_requested || msg.skip_supervisor_requested) skipRequestedForStreamId = activeStreamId;
        } else {
          activeSkippableStreamId = null;
          skipRequestedForStreamId = null;
        }
        updateAgentButtons();
      }
    };

    window.addEventListener('resize', () => setRightPanelWidth(currentRightPanelWidth(), false));
    term.onData(data => {
      if (terminalReplayInProgress) return;
      safeSend({type:'terminal_input', session_id: activeSessionId, data});
    });
    term.onResize(size => safeSend({type:'resize', session_id: activeSessionId, cols:size.cols, rows:size.rows}));
    let panelResizeActive = false;
    splitHandle.addEventListener('pointerdown', ev => {
      ev.preventDefault();
      panelResizeActive = true;
      document.body.classList.add('resizing-layout');
      splitHandle.setPointerCapture(ev.pointerId);
    });
    splitHandle.addEventListener('pointermove', ev => {
      if (!panelResizeActive) return;
      ev.preventDefault();
      resizeRightPanelFromPointer(ev.clientX, false);
    });
    function stopPanelResize(ev) {
      if (!panelResizeActive) return;
      panelResizeActive = false;
      document.body.classList.remove('resizing-layout');
      if (ev && splitHandle.hasPointerCapture(ev.pointerId)) splitHandle.releasePointerCapture(ev.pointerId);
      if (ev) resizeRightPanelFromPointer(ev.clientX, true);
    }
    splitHandle.addEventListener('pointerup', stopPanelResize);
    splitHandle.addEventListener('pointercancel', stopPanelResize);

    document.getElementById('chatForm').addEventListener('submit', ev => {
      ev.preventDefault();
      const input = document.getElementById('chatInput');
      const text = input.value.trim();
      input.value = '';
      if (!text) return;
      safeSend({type:'chat', text});
    });
    settingsBtn.addEventListener('click', openConfigModal);
    configCloseBtn.addEventListener('click', closeConfigModal);
    configCancelBtn.addEventListener('click', closeConfigModal);
    configSaveBtn.addEventListener('click', saveLlmConfig);
    supervisorInherit.addEventListener('change', updateSupervisorFieldsVisibility);
    configModal.addEventListener('click', ev => {
      if (ev.target === configModal) closeConfigModal();
    });
    document.addEventListener('keydown', ev => {
      if (ev.key === 'Escape' && configModal.classList.contains('open')) closeConfigModal();
    });
    agentActionBtn.addEventListener('click', () => {
      if (agentPaused) {
        safeSend({type:'resume_agent'});
        return;
      }
      if (agentRunning) {
        safeSend({type:'pause_agent'});
        return;
      }
      const promptEl = document.getElementById('prompt');
      const prompt = promptEl.value.trim();
      if (!prompt) return addAgentLog('error', 'Provide a startup prompt.');
      safeSend({type:'agent_prompt', prompt});
      promptEl.value = '';
    });
    saveBtn.addEventListener('click', () => safeSend({type:'save_session'}));
    loadBtn.addEventListener('click', () => loadFile.click());
    loadFile.addEventListener('change', ev => {
      const file = ev.target.files && ev.target.files[0];
      ev.target.value = '';
      loadSnapshotFromFile(file).catch(err => addAgentLog('error', `Load failed: ${err}`));
    });
    skipBtn.addEventListener('click', () => {
      if (!activeSkippableStreamId) return;
      skipRequestedForStreamId = activeSkippableStreamId;
      const s = streams.get(activeSkippableStreamId);
      if (s && !s.isToolExecution) s.header.textContent += ' — SKIP REQUESTED';
      updateSkipButton();
      safeSend({type:'skip_generation'});
    });
    document.getElementById('clearBtn').addEventListener('click', () => {
      llmLog.innerHTML = '';
      streams.clear();
      activeSkippableStreamId = null;
      skipRequestedForStreamId = null;
      agentPaused = false;
      agentRunning = false;
      updateAgentButtons();
      safeSend({type:'clear_conversation'});
    });
    updateAgentButtons();
  </script>
</body>
</html>
"""


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    debug_path = log_dir / "agent_debug.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(threadName)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(debug_path, encoding="utf-8"), logging.StreamHandler(sys.stderr)],
    )
    logging.info("Debug log: %s", debug_path)


def make_app(terminal: PtyTerminal, agent: TerminalAgent, hub: WebHub, startup_prompt: Optional[str]) -> FastAPI:
    app = FastAPI(title=APP_FULL_NAME)

    async def session_status_monitor() -> None:
        """Background monitor that keeps GUI tabs in sync with shell prompts."""
        while True:
            try:
                if agent._refresh_session_states():
                    await agent._broadcast_sessions()
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                raise
            except Exception:
                logging.exception("Terminal session status monitor error")
                await asyncio.sleep(1.0)

    @app.on_event("startup")
    async def on_startup() -> None:
        hub.set_loop(asyncio.get_running_loop())
        terminal.start(hub)
        app.state.session_status_monitor_task = asyncio.create_task(session_status_monitor())
        if startup_prompt:
            await asyncio.sleep(0.5)
            await agent.add_user_message(startup_prompt, source="startup_prompt")

    @app.on_event("shutdown")
    async def on_shutdown() -> None:
        task = getattr(app.state, "session_status_monitor_task", None)
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if agent.supervisor_task and not agent.supervisor_task.done():
            agent.supervisor_task.cancel("app_shutdown")
            try:
                await agent.supervisor_task
            except asyncio.CancelledError:
                pass
        # Stop all managed terminal sessions, not only the primary one.
        for session in list(agent.sessions.values()):
            session.terminal.stop()

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(HTML)

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({
            "ok": True,
            "app": APP_FULL_NAME,
            "api_provider": agent.cfg.api_provider,
            "model": agent.cfg.model,
            "base_url": agent.cfg.base_url,
            "reasoning_effort": agent.cfg.reasoning_effort,
            "api_key_configured": bool(agent.cfg.api_key),
            "llm_config": agent._redacted_llm_config(),
            "memory_enabled": agent.cfg.memory_enabled,
            "memory_items": agent.memory.list_recent(1).get("total_memories", 0) if agent.memory else 0,
            "memory_variable_count": agent.memory.variable_count() if agent.memory else 0,
            "root_goal_status": agent.root_goal.status,
            "root_goal_summary_chars": len(agent.root_goal.goal_summary),
            "task_strategy_status": agent.task_strategy.status,
            "task_strategy_summary_chars": len(agent.task_strategy.strategy_summary),
            "control_mode": agent.control_mode,
            "flm_tools_mode": agent.cfg.flm_tools_mode,
            "flm_inline_tools_active": bool(agent._use_flm_inline_tools()),
            "native_tooling_disabled": agent.native_tooling_disabled,
            "effective_inline_tool_prompt_active": bool(agent._use_flm_inline_tools() or agent.native_tooling_disabled),
            "agent_paused": agent.paused,
            "pause_requested": agent.pause_requested,
            "active_control_directive_source": agent.control_directives.status(agent.current_agent_step).get("active_source"),
            "active_control_directive_age_steps": agent.control_directives.status(agent.current_agent_step).get("active_age_steps"),
            "supervisor_enabled": agent.supervisor.enabled,
            "supervisor_memory_curator_enabled": bool(agent.cfg.memory_enabled and agent.memory and agent.supervisor.enabled),
            "supervisor_running": bool(agent.supervisor_task and not agent.supervisor_task.done()),
            "supervisor_execution_mode": agent._supervisor_execution_status()["configured"],
            "supervisor_effective_execution_mode": agent._supervisor_execution_status()["effective"],
            "supervisor_execution_fallback_reason": agent._supervisor_execution_status()["fallback_reason"],
            "pending_supervisor_decisions_count": len(agent.pending_supervisor_decisions),
            "supervisor_timeout_cooldown_remaining_steps": agent.supervisor.timeout_cooldown_remaining(agent.current_agent_step),
            "parallel_work_count": len(agent.terminal_work.active_items()),
            "parallel_work": agent.terminal_work.active_items(),
            "terminal_backend": agent.terminal_backend,
            "current_session_id": agent.current_session_id,
            "terminal_sessions": [agent._session_info_with_work(session, current=(sid == agent.current_session_id)) for sid, session in agent.sessions.items()],
        })

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        connected = False
        try:
            await hub.connect(ws)
            connected = True
            await ws.send_json(agent._sessions_payload())
            await agent._send_terminal_snapshot(ws, agent.current_session_id, max_chars=20_000)
            await ws.send_json({"type": "llm_history", "events": list(hub.llm_history)})
            await ws.send_json(agent._status_payload())
            while True:
                msg = await ws.receive_json()
                msg_type = msg.get("type")
                if msg_type == "terminal_input":
                    data = msg.get("data", "")
                    sid = str(msg.get("session_id") or agent.current_session_id)
                    session = agent.get_session(sid)
                    if data and session:
                        session.terminal.write(str(data).encode("utf-8", errors="replace"))
                        # Human pressing Enter usually advances work in the shell/app;
                        # mark it Working until prompt/app detection refreshes it.
                        if "\r" in str(data) or "\n" in str(data):
                            session.busy = True
                            session.last_prompt_idle = False
                            await agent._broadcast_sessions()
                elif msg_type == "resize":
                    sid = str(msg.get("session_id") or agent.current_session_id)
                    session = agent.get_session(sid) or agent.get_session()
                    if session:
                        cols = int(msg.get("cols", session.terminal.cols))
                        rows = int(msg.get("rows", session.terminal.rows))
                        session.terminal.resize(rows=rows, cols=cols)
                        await agent._broadcast_sessions()
                elif msg_type == "switch_session":
                    sid = str(msg.get("session_id") or "")
                    session = agent._set_current_session(sid)
                    if session:
                        await agent._broadcast_sessions()
                        await agent._send_terminal_snapshot(ws, session.id, max_chars=20_000)
                    else:
                        await ws.send_json({"type": "terminal_error", "error": f"invalid session_id: {sid}"})
                elif msg_type == "create_terminal_session":
                    session = agent._create_terminal_session(switch_current=True)
                    await agent._broadcast_sessions()
                    await agent._send_terminal_snapshot(ws, session.id, max_chars=20_000)
                    await ws.send_json({
                        "type": "create_terminal_session_result",
                        "result": {
                            "ok": True,
                            "session_id": session.id,
                            "current_session_id": agent.current_session_id,
                            "session": agent._session_info_with_work(session, current=True),
                        },
                    })
                elif msg_type == "close_terminal_session":
                    result = await agent._close_terminal_session(str(msg.get("session_id") or ""))
                    await ws.send_json({"type": "close_terminal_session_result", "result": result})
                elif msg_type == "request_session_snapshot":
                    sid = str(msg.get("session_id") or agent.current_session_id)
                    await agent._send_terminal_snapshot(ws, sid, max_chars=20_000)
                elif msg_type == "chat":
                    await agent.add_user_message(str(msg.get("text", "")), source="chat")
                elif msg_type == "agent_prompt":
                    if msg.get("model") is not None or msg.get("reasoning_effort") is not None:
                        await agent.set_model_settings(msg.get("model"), msg.get("reasoning_effort"), source="web_start")
                    if msg.get("control_mode") is not None:
                        await agent.set_control_mode(msg.get("control_mode"), source="web_start")
                    await agent.add_user_message(str(msg.get("prompt", "")), source="web_start")
                elif msg_type == "set_control_mode":
                    result = await agent.set_control_mode(msg.get("mode"), source="web")
                    await ws.send_json({"type": "set_control_mode_result", "result": result})
                elif msg_type == "set_model_settings":
                    result = await agent.set_model_settings(msg.get("model"), msg.get("reasoning_effort"), source="web")
                    await ws.send_json({"type": "set_model_settings_result", "result": result})
                elif msg_type == "set_llm_config":
                    result = await agent.set_llm_config(msg.get("config") or msg, source="web")
                    await ws.send_json({"type": "set_llm_config_result", "result": result})
                elif msg_type == "skip_generation":
                    await agent.request_skip_generation(source="web")
                elif msg_type == "pause_agent":
                    result = await agent.request_pause(source="web")
                    await ws.send_json({"type": "pause_result", "result": result})
                elif msg_type == "resume_agent":
                    result = await agent.resume_agent(source="web")
                    await ws.send_json({"type": "resume_result", "result": result})
                elif msg_type == "save_session":
                    result = await agent.save_session_snapshot(source="web")
                    await ws.send_json({"type": "session_snapshot", "result": result})
                elif msg_type == "load_session":
                    result = await agent.load_session_snapshot(msg.get("snapshot"), source="web")
                    await ws.send_json({"type": "load_session_result", "result": result})
                    if result.get("ok"):
                        await agent._send_terminal_snapshot(ws, agent.current_session_id, max_chars=20_000)
                elif msg_type == "clear_conversation":
                    await agent.reset_conversation()
                else:
                    await agent.emit_agent("warn", f"Unknown WebSocket message type: {msg_type}", msg)
        except asyncio.CancelledError:
            raise
        except WebSocketDisconnect:
            logging.info("WebSocket disconnected")
        except Exception:
            logging.exception("WebSocket error")
        finally:
            if connected:
                await hub.disconnect(ws)

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TALK — Terminal Agent Linux Kit: a single-file terminal agent for FastFlowLM, OpenAI-compatible APIs, and native Ollama")
    parser.add_argument(
        "--api-provider",
        choices=["openai", "ollama"],
        default=os.getenv("TALK_API_PROVIDER", os.getenv("LLM_API_PROVIDER", "openai")).lower(),
        help="openai = OpenAI-compatible /v1 chat completions; ollama = native Ollama /api/chat.",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL or Ollama host/API URL. Defaults depend on --api-provider.")
    parser.add_argument("--api-key", default=None, help="API key. For local native Ollama this can be empty; for ollama.com use OLLAMA_API_KEY.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--shell", default=os.getenv("SHELL", "/bin/bash"))
    parser.add_argument("--cwd", default=os.getcwd())
    parser.add_argument(
        "--terminal-backend",
        choices=["auto", "pty", "tmux"],
        default=os.getenv("TALK_TERMINAL_BACKEND", "auto"),
        help="Terminal runtime backend. auto uses tmux when available so sessions can be reattached from saved snapshots.",
    )
    parser.add_argument("--prompt", default=None, help="Startup prompt; if omitted, provide it in the UI")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument(
        "--tool-choice",
        choices=["required", "auto", "none", "omit"],
        default=os.getenv("FASTFLOWLM_TOOL_CHOICE", "required"),
        help="Defaults to required so the model does not end the loop with an empty response without tool_calls. Use auto/omit if the backend rejects required.",
    )
    parser.add_argument(
        "--flm-tools-mode",
        choices=["auto", "native", "inline"],
        default=os.getenv("TALK_FLM_TOOLS_MODE", "auto"),
        help="For FastFlowLM OpenAI-compatible streaming: native sends OpenAI tools; inline omits backend tools and lets TALK parse <|tool_call> blocks itself; auto enables inline for common local FLM/gemma4-it setups.",
    )
    parser.add_argument("--empty-retries", type=int, default=2, help="How many times to retry when the model returns an empty response without tool_calls. Also used as the retry budget for thinking-only responses without tool_calls, with a minimum of one thinking-only retry.")
    parser.add_argument("--llm-error-retries", type=int, default=5, help="How many times to retry transient LLM transport/backend errors such as ReadTimeout before stopping the current run without marking the task complete.")
    parser.add_argument("--terminal-context-chars", type=int, default=6000, help="How many trailing terminal characters to attach to each LLM request.")
    parser.add_argument("--terminal-tool-delay-ms", type=int, default=500, help="Delay before automatically attaching fresh terminal output after terminal-changing tools.")
    parser.add_argument("--memory-enabled", action=argparse.BooleanOptionalAction, default=True, help="Enable small session RAG memory tools and automatic memory context injection.")
    parser.add_argument("--memory-max-items", type=int, default=200, help="Maximum number of facts kept in session memory.")
    parser.add_argument("--memory-context-items", type=int, default=5, help="How many relevant memory items to attach automatically to each LLM request.")
    parser.add_argument("--supervisor-enabled", action=argparse.BooleanOptionalAction, default=True, help="Enable the passive supervisor that can add short course-correction directives.")
    parser.add_argument("--no-supervisor", dest="supervisor_enabled", action="store_false", help="Disable the passive supervisor.")
    parser.add_argument("--supervisor-api-provider", choices=["openai", "ollama"], default=os.getenv("TALK_SUPERVISOR_API_PROVIDER") or None, help="Optional provider override for supervisor LLM. Omit to inherit the agent profile.")
    parser.add_argument("--supervisor-base-url", default=os.getenv("TALK_SUPERVISOR_BASE_URL") or None, help="Optional base URL override for supervisor LLM.")
    parser.add_argument("--supervisor-api-key", default=os.getenv("TALK_SUPERVISOR_API_KEY") or None, help="Optional API key override for supervisor LLM.")
    parser.add_argument("--supervisor-model", default=os.getenv("TALK_SUPERVISOR_MODEL") or None, help="Optional model override for supervisor LLM.")
    parser.add_argument("--supervisor-reasoning-effort", choices=["none", "low", "medium", "high"], default=os.getenv("TALK_SUPERVISOR_REASONING_EFFORT") or None, help="Optional thinking/reasoning override for supervisor LLM.")
    parser.add_argument("--supervisor-execution-mode", choices=["inline", "parallel"], default=os.getenv("TALK_SUPERVISOR_EXECUTION_MODE", "inline"), help="Run supervisor inline before agent streams, or in parallel when supervisor uses a separate override LLM profile.")
    parser.add_argument("--supervisor-interval-steps", type=int, default=5, help="Run the passive supervisor after this many completed agent steps.")
    parser.add_argument("--supervisor-timeout-seconds", type=float, default=0.0, help="Maximum time for one background supervisor review before it is ignored. Use 0 to disable supervisor timeouts.")
    parser.add_argument("--supervisor-timeout-cooldown-steps", type=int, default=10, help="How many agent steps to skip supervisor reviews after a supervisor timeout.")
    parser.add_argument("--control-directive-ttl-steps", type=int, default=5, help="How many agent steps a human/supervisor control directive remains active.")
    parser.add_argument("--control-mode", choices=["fast", "balanced", "strict"], default=os.getenv("TALK_CONTROL_MODE", DEFAULT_CONTROL_MODE), help="Runtime supervision strictness. Can also be changed from the web UI while the agent is running.")
    parser.add_argument("--max-request-tokens", type=int, default=int(os.getenv("TALK_MAX_REQUEST_TOKENS", "128000")), help="Approximate token budget for the full request sent to the LLM; older history is compacted when this is exceeded.")
    parser.add_argument("--max-request-chars", type=int, default=None, help="Deprecated compatibility override for the request budget in approximate characters. If omitted, TALK derives this from --max-request-tokens.")
    parser.add_argument("--compact-keep-recent-messages", type=int, default=30, help="How many newest conversation messages to keep verbatim before inserting a compacted-history summary.")
    parser.add_argument("--compact-tool-result-chars", type=int, default=4000, help="Maximum size of large strings inside tool results in the request copy sent to the LLM.")
    parser.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default=os.getenv("TALK_REASONING_EFFORT", os.getenv("FASTFLOWLM_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)),
        help="Controls thinking/reasoning. Defaults to high, the maximum thinking mode in FastFlowLM.",
    )
    parser.add_argument("--no-think", action="store_true", help="Shortcut that sets --reasoning-effort none.")
    parser.add_argument("--think", action="store_true", help="Kept for compatibility; thinking is high by default anyway.")
    parser.add_argument("--log-dir", default="logs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_think:
        args.reasoning_effort = "none"
    args.reasoning_effort = TerminalAgent._normalize_reasoning_effort(args.reasoning_effort)
    args.control_mode = TerminalAgent._normalize_control_mode(args.control_mode)
    args.supervisor_execution_mode = TerminalAgent._normalize_supervisor_execution_mode(args.supervisor_execution_mode)
    args.api_provider = (args.api_provider or "openai").strip().lower()
    if args.base_url is None:
        if args.api_provider == "ollama":
            args.base_url = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
        else:
            args.base_url = os.getenv("FASTFLOWLM_BASE_URL", "http://127.0.0.1:52625/v1")
    if args.api_key is None:
        if args.api_provider == "ollama":
            args.api_key = os.getenv("OLLAMA_API_KEY", "")
        else:
            args.api_key = os.getenv("FASTFLOWLM_API_KEY", "flm")
    if args.model is None:
        if args.api_provider == "ollama":
            args.model = os.getenv("OLLAMA_MODEL", os.getenv("FASTFLOWLM_MODEL", "qwen3.5:9b"))
        else:
            args.model = os.getenv("FASTFLOWLM_MODEL", "qwen3.5:9b")
    agent_profile = LLMProfile(
        api_provider=TerminalAgent._normalize_api_provider(args.api_provider),
        base_url=str(args.base_url or ""),
        api_key=str(args.api_key or ""),
        model=str(args.model or ""),
        reasoning_effort=TerminalAgent._normalize_reasoning_effort(args.reasoning_effort),
    )
    supervisor_profile = agent_profile.copy()
    supervisor_cli_overrides = [
        args.supervisor_api_provider,
        args.supervisor_base_url,
        args.supervisor_api_key,
        args.supervisor_model,
        args.supervisor_reasoning_effort,
    ]
    supervisor_profile_mode = "override" if any(value is not None for value in supervisor_cli_overrides) else "inherit"
    if args.supervisor_api_provider is not None:
        supervisor_profile.api_provider = TerminalAgent._normalize_api_provider(args.supervisor_api_provider)
    if args.supervisor_base_url is not None:
        supervisor_profile.base_url = str(args.supervisor_base_url or "")
    if args.supervisor_api_key is not None:
        supervisor_profile.api_key = str(args.supervisor_api_key or "")
    if args.supervisor_model is not None:
        supervisor_profile.model = str(args.supervisor_model or "")
    if args.supervisor_reasoning_effort is not None:
        supervisor_profile.reasoning_effort = TerminalAgent._normalize_reasoning_effort(args.supervisor_reasoning_effort)
    requested_terminal_backend = (args.terminal_backend or "auto").strip().lower()
    if requested_terminal_backend == "auto":
        terminal_backend = "tmux" if PtyTerminal.tmux_available() else "pty"
    else:
        terminal_backend = requested_terminal_backend
    if terminal_backend == "tmux" and not PtyTerminal.tmux_available():
        logging.warning("tmux backend requested but tmux is not available; falling back to pty")
        terminal_backend = "pty"
    if args.max_request_chars is not None:
        max_request_chars = max(8000, min(int(args.max_request_chars), 4_000_000))
        max_request_tokens = max(1, int(round(max_request_chars / 4)))
    else:
        max_request_tokens = max(4096, min(int(args.max_request_tokens or 128_000), 1_000_000))
        max_request_chars = max_request_tokens * 4
    terminal_run_id = f"talk_{uuid.uuid4().hex[:10]}"
    log_dir = Path(args.log_dir)
    setup_logging(log_dir)
    logging.info("Starting %s with provider=%s model=%s base_url=%s shell=%s cwd=%s terminal_backend=%s reasoning_effort=%s memory_enabled=%s", APP_FULL_NAME, args.api_provider, args.model, args.base_url, args.shell, args.cwd, terminal_backend, args.reasoning_effort, args.memory_enabled)
    if args.api_provider == "ollama":
        logging.info("Run command hint: ollama serve; ollama pull %s", shlex.quote(args.model))
    else:
        logging.info("Run command hint: flm serve %s", shlex.quote(args.model))

    hub = WebHub()
    terminal = PtyTerminal(
        shell=args.shell,
        cwd=args.cwd,
        runtime_backend=terminal_backend,
        tmux_name=f"{terminal_run_id}_session_1" if terminal_backend == "tmux" else None,
    )
    convo_log = JsonlLogger(log_dir / "llm_conversation.jsonl")
    memory = SessionMemory(max_items=max(1, args.memory_max_items), log_path=log_dir / "session_memory.jsonl") if args.memory_enabled else None
    agent = TerminalAgent(
        AgentConfig(
            agent_profile=agent_profile,
            supervisor_profile_mode=supervisor_profile_mode,
            supervisor_profile=supervisor_profile,
            temperature=args.temperature,
            max_steps=args.max_steps,
            tool_choice=args.tool_choice,
            empty_retries=max(0, args.empty_retries),
            llm_error_retries=max(0, args.llm_error_retries),
            terminal_context_chars=max(100, min(args.terminal_context_chars, 50_000)),
            terminal_tool_delay_ms=max(0, min(args.terminal_tool_delay_ms, 10_000)),
            memory_enabled=bool(args.memory_enabled),
            memory_max_items=max(1, args.memory_max_items),
            memory_context_items=max(0, min(args.memory_context_items, 20)),
            max_request_tokens=max_request_tokens,
            max_request_chars=max_request_chars,
            compact_keep_recent_messages=max(4, min(args.compact_keep_recent_messages, 200)),
            compact_tool_result_chars=max(500, min(args.compact_tool_result_chars, 50_000)),
            flm_tools_mode=args.flm_tools_mode,
            terminal_backend=terminal_backend,
            terminal_run_id=terminal_run_id,
            supervisor_enabled=bool(args.supervisor_enabled),
            supervisor_execution_mode=args.supervisor_execution_mode,
            supervisor_interval_steps=max(1, args.supervisor_interval_steps),
            supervisor_timeout_seconds=max(0.0, args.supervisor_timeout_seconds),
            supervisor_timeout_cooldown_steps=max(0, args.supervisor_timeout_cooldown_steps),
            control_directive_ttl_steps=max(1, args.control_directive_ttl_steps),
            control_mode=args.control_mode,
        ),
        terminal=terminal,
        hub=hub,
        convo_log=convo_log,
        memory=memory,
    )
    app = make_app(terminal=terminal, agent=agent, hub=hub, startup_prompt=args.prompt)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
