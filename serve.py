#!/usr/bin/env python3
"""empire-ple-harness — an agent harness for Physical-Engineering's Last Exam.

Implements serve protocol v1 (docs/protocol.md of google-research/ple):
a WebSocket server the evaluator connects to once per task. The evaluator
sends one `task` message; this server drives an LLM through the task by
sending exec / read_file / write_file / http requests back over the same
socket, reports token usage, and finishes with a `done` frame.

The model endpoint is injected by the environment (MODEL_* / OPENAI_*), so
the same code runs against the Google-sponsored gateway in evaluation and
against a self-hosted OpenAI-compatible server for local dev runs.

Design notes:
  - Sequential request/response (one request in flight). Simple and safe;
    the protocol allows up to 8, which is a later optimization.
  - Plan-first loop: the model must produce a short plan before tools run,
    then a verification pass (deliverables listed and re-read) before it
    may finish. Both are enforced by the system prompt plus a nudge if the
    model tries to stop early.
  - Hard time budgeting: the loop stops starting new model calls once the
    task's remaining time falls below a reserve, and always answers a
    `cancel` frame with `done` and the best summary available.
"""

import asyncio
import base64
import json
import os
import time
import uuid

import websockets
from openai import AsyncOpenAI

MAX_FRAME = 16 * 2**20
TOOL_RESULT_CAP = 24_000          # chars of a tool result fed back to the model
WRITE_CHUNK = 8 * 1024 * 1024     # stay under the 10 MB write_file limit
MAX_TURNS = int(os.environ.get("HARNESS_MAX_TURNS", "240"))
RESERVE_SEC = 150                 # stop new work this long before the deadline

SYSTEM_PROMPT = """You are an autonomous engineering agent working inside an isolated task container.
You complete real engineering deliverables: calculation packages, design checks, memos, drawings data, and models.

How you work:
1. INSPECT first. List the workdir, read every instruction file, drawing register, spreadsheet, and data file the task ships with. Never guess at inputs you have not read.
2. PLAN. In your first reply, write a short plan: the deliverables the task asks for (exact paths), the checks or code clauses that govern them, and the order you will produce them.
3. EXECUTE with tools. Use bash for computation (python3 is available in the container), read_file/write_file for documents, and the task's MCP servers when the task provides them (documents, spreadsheets, email, CAD). Show your calculations in files, not just in chat.
4. VERIFY before finishing. Re-list the deliverable paths, re-read what you wrote, and check numbers, units, and constraint compliance the way a reviewing engineer would. Fix what fails.
5. FINISH with the finish tool. The final message is graded alongside your files: summarize what you produced, where each deliverable lives, the key results, and any assumptions.

Rules:
- Work only inside the task container. You have no internet access.
- Prefer plain, directly graded formats: .md, .txt, .csv, .json, .py, .html, .xml, .docx, .xlsx, .pdf, or the exact format the task specifies.
- Watch your remaining time; a finished, verified deliverable beats a perfect unfinished one.
- If a tool call fails, read the error and adapt; do not repeat the identical failing call.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command inside the task container (starts in the task workdir; each call is a fresh subshell, files persist, cd/exports do not).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer", "description": "Seconds, default 120."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the task container (absolute path, or relative to the workdir). Returns text when decodable, otherwise size/metadata.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file in the task container, creating parent directories. Overwrites unless append is true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mcp_call",
            "description": "Call a tool on one of the task's MCP servers (listed in the task briefing). Give the server name, the tool name, and its arguments object. Handles the MCP Streamable HTTP handshake for you.",
            "parameters": {
                "type": "object",
                "properties": {
                    "server": {"type": "string"},
                    "tool": {"type": "string"},
                    "arguments": {"type": "object"},
                },
                "required": ["server", "tool", "arguments"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "End the task. Call only after deliverables are written and verified. The summary is graded with your files.",
            "parameters": {
                "type": "object",
                "properties": {"summary": {"type": "string"}},
                "required": ["summary"],
            },
        },
    },
]


def clip(text: str, cap: int = TOOL_RESULT_CAP) -> str:
    if len(text) <= cap:
        return text
    head = cap * 3 // 4
    tail = cap - head
    return text[:head] + f"\n... [truncated {len(text) - cap} chars] ...\n" + text[-tail:]


class TaskBridge:
    """One task session: owns the WebSocket and the request/response pairing."""

    def __init__(self, ws, task: dict):
        self.ws = ws
        self.task = task
        self.workdir = task.get("workdir") or "/app"
        limits = task.get("limits") or {}
        timeout = limits.get("agent_timeout_sec")
        self.deadline = (time.monotonic() + timeout) if timeout else None
        self.mcp_servers = {s["name"]: s for s in task.get("mcp_servers") or []}
        self._mcp_state = {}  # server name -> {"session": str|None, "protocol": str|None}
        self._seq = 0
        self.cancelled = False

    def time_left(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    async def _send(self, obj: dict):
        await self.ws.send(json.dumps(obj))

    async def log(self, text: str):
        try:
            await self._send({"type": "log", "text": str(text)[:4000]})
        except Exception:
            pass

    async def usage(self, model: str | None, usage) -> None:
        if usage is None:
            return
        frame = {
            "type": "usage",
            "model": model,
            "input_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "output_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }
        details = getattr(usage, "prompt_tokens_details", None)
        cached = getattr(details, "cached_tokens", None) if details else None
        if cached:
            frame["cache_read_tokens"] = int(cached)
        try:
            await self._send(frame)
        except Exception:
            pass

    async def call(self, request: dict) -> dict:
        """Send one protocol request and await its result frame."""
        self._seq += 1
        rid = f"r{self._seq}"
        await self._send({**request, "id": rid})
        while True:
            raw = await self.ws.recv()
            msg = json.loads(raw)
            mtype = msg.get("type")
            if mtype == "cancel":
                self.cancelled = True
                raise TimeoutError("evaluator cancelled the task")
            if mtype == "result" and msg.get("id") == rid:
                return msg

    # -- tool implementations -------------------------------------------------

    async def tool_bash(self, args: dict) -> str:
        timeout = int(args.get("timeout_sec") or 120)
        res = await self.call({"type": "exec", "command": args["command"], "timeout_sec": timeout})
        out = res.get("output", "")
        status = f"exit_code={res.get('exit_code')}"
        if res.get("timed_out"):
            status += " TIMED_OUT"
        if res.get("truncated"):
            status += " output_truncated_by_evaluator"
        return clip(f"[{status}]\n{out}")

    async def tool_read_file(self, args: dict) -> str:
        res = await self.call({"type": "read_file", "path": args["path"]})
        if not res.get("ok"):
            return f"read_file failed: {res.get('error', 'unknown error')}"
        raw = base64.b64decode(res.get("content_b64") or "")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return (f"(binary file, {res.get('size', len(raw))} bytes — "
                    f"use bash to inspect it, e.g. `file`, `xxd`, or a python parser)")
        note = " [evaluator-truncated]" if res.get("truncated") else ""
        return clip(text) + note

    async def tool_write_file(self, args: dict) -> str:
        data = args["content"].encode("utf-8")
        append = bool(args.get("append"))
        first = True
        offset = 0
        while first or offset < len(data):
            chunk = data[offset:offset + WRITE_CHUNK]
            res = await self.call({
                "type": "write_file",
                "path": args["path"],
                "content_b64": base64.b64encode(chunk).decode("ascii"),
                "append": append or not first,
            })
            if not res.get("ok"):
                return f"write_file failed at byte {offset}: {res.get('error', 'unknown error')}"
            offset += len(chunk)
            first = False
            if not chunk:
                break
        return f"wrote {len(data)} bytes to {args['path']}"

    async def _mcp_http(self, server: dict, payload: dict, state: dict) -> dict:
        headers = {"Accept": "application/json, text/event-stream",
                   "Content-Type": "application/json"}
        if state.get("session"):
            headers["Mcp-Session-Id"] = state["session"]
        if state.get("protocol"):
            headers["MCP-Protocol-Version"] = state["protocol"]
        res = await self.call({
            "type": "http", "method": "POST", "url": server["url"],
            "headers": headers,
            "body_b64": base64.b64encode(json.dumps(payload).encode()).decode("ascii"),
        })
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "http request failed"))
        rheaders = {k.lower(): v for k, v in (res.get("headers") or {}).items()}
        if rheaders.get("mcp-session-id"):
            state["session"] = rheaders["mcp-session-id"]
        body = base64.b64decode(res.get("body_b64") or b"").decode("utf-8", "replace")
        # Replies may be plain JSON or an SSE stream of data: lines.
        for candidate in [body] + [ln[5:].strip() for ln in body.splitlines() if ln.startswith("data:")]:
            try:
                return json.loads(candidate)
            except Exception:
                continue
        return {"raw": clip(body, 4000)}

    async def tool_mcp_call(self, args: dict) -> str:
        server = self.mcp_servers.get(args["server"])
        if server is None:
            return f"unknown MCP server {args['server']!r}; available: {sorted(self.mcp_servers)}"
        state = self._mcp_state.setdefault(args["server"], {"session": None, "protocol": None})
        if state["protocol"] is None:
            init = await self._mcp_http(server, {
                "jsonrpc": "2.0", "id": "init", "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                           "clientInfo": {"name": "empire-ple-harness", "version": "0.1"}},
            }, state)
            proto = (init.get("result") or {}).get("protocolVersion")
            state["protocol"] = proto or "2025-03-26"
            await self._mcp_http(server, {
                "jsonrpc": "2.0", "method": "notifications/initialized", "params": {},
            }, state)
        reply = await self._mcp_http(server, {
            "jsonrpc": "2.0", "id": uuid.uuid4().hex[:12], "method": "tools/call",
            "params": {"name": args["tool"], "arguments": args.get("arguments") or {}},
        }, state)
        return clip(json.dumps(reply, default=str))

    async def dispatch_tool(self, name: str, args: dict) -> str:
        try:
            if name == "bash":
                return await self.tool_bash(args)
            if name == "read_file":
                return await self.tool_read_file(args)
            if name == "write_file":
                return await self.tool_write_file(args)
            if name == "mcp_call":
                return await self.tool_mcp_call(args)
            return f"unknown tool {name!r}"
        except TimeoutError:
            raise
        except Exception as exc:  # tool failures are data for the model, not crashes
            return f"tool {name} error: {exc}"


# -- agent loop ---------------------------------------------------------------

def model_messages(task: dict) -> list[dict]:
    limits = task.get("limits") or {}
    briefing = [
        f"Workdir: {task.get('workdir') or '/app'}",
        f"Time limit (seconds): {limits.get('agent_timeout_sec')}",
        f"Per-command timeout cap (seconds): {limits.get('exec_timeout_sec')}",
    ]
    servers = task.get("mcp_servers") or []
    if servers:
        briefing.append("MCP servers available via the mcp_call tool: "
                        + ", ".join(f"{s['name']} ({s.get('url')})" for s in servers))
    else:
        briefing.append("No MCP servers for this task.")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(briefing) + "\n\nTASK:\n" + (task.get("instruction") or "")},
    ]


def mark_cache(messages: list[dict], model: str) -> list[dict]:
    """Claude models only cache at explicit breakpoints; mark system + newest."""
    if "claude" not in model.lower():
        return messages
    out = list(messages)
    for i in {0, len(out) - 1}:
        content = out[i].get("content")
        if isinstance(content, str) and content:
            out[i] = {**out[i], "content": [
                {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]}
    return out


async def run_task(ws) -> None:
    first = json.loads(await ws.recv())
    if first.get("type") != "task":
        await ws.send(json.dumps({"type": "error", "message": "expected a task message"}))
        return
    bridge = TaskBridge(ws, first)
    model = os.environ.get("MODEL_NAME") or os.environ.get("MODEL_API", "")
    client = AsyncOpenAI(timeout=1800.0, max_retries=2)
    messages = model_messages(first)
    summary = "Task ended before any deliverable was confirmed."
    nudged = False

    await bridge.log(f"empire-ple-harness: starting task, model={model}")
    try:
        for _turn in range(MAX_TURNS):
            left = bridge.time_left()
            if left is not None and left < RESERVE_SEC:
                await bridge.log("time reserve reached; finishing with current state")
                break
            response = await client.chat.completions.create(
                model=model,
                messages=mark_cache(messages, model),
                tools=TOOLS,
                tool_choice="auto",
                stream=False,
            )
            await bridge.usage(model, getattr(response, "usage", None))
            choice = response.choices[0]
            message = choice.message
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in (message.tool_calls or [])
                ] or None,
            })
            tool_calls = message.tool_calls or []
            if not tool_calls:
                if not nudged:
                    nudged = True
                    messages.append({"role": "user", "content":
                        "You stopped without calling finish. If deliverables are written and "
                        "verified, call finish with the summary. Otherwise continue working."})
                    continue
                summary = message.content or summary
                break
            finished = False
            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {}
                if name == "finish":
                    summary = args.get("summary") or summary
                    finished = True
                    messages.append({"role": "tool", "tool_call_id": tc.id,
                                     "content": "Task finished."})
                    continue
                result = await bridge.dispatch_tool(name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            if finished:
                break
    except TimeoutError:
        await bridge.log("cancelled by evaluator; sending best summary")
    except Exception as exc:  # never die silently: report, then done with what we have
        await bridge.log(f"harness error: {exc!r}")
        try:
            await ws.send(json.dumps({"type": "error", "message": f"harness error: {exc}"}))
        except Exception:
            pass
        return
    await ws.send(json.dumps({"type": "done", "final_message": summary}))


async def main() -> None:
    port = int(os.environ["PORT"])
    async with websockets.serve(run_task, "0.0.0.0", port,
                                max_size=MAX_FRAME, ping_interval=None):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
