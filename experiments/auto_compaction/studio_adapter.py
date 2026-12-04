"""Talk to a running Studio over its HTTP API: auth, load/status, threads, streamed completions.

The pure parts (request builders, SSE parsing, saved-row metadata, status checks) are unit
tested offline. ``StudioClient`` uses only the standard library so the notebook needs no extra
installs to reach Studio. Nothing here imports Studio itself.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional


class AdapterError(RuntimeError):
    """A request the harness refuses to send, or a response it cannot trust."""


# --- request builders -------------------------------------------------------------------


def _explicit_context(context_length: Any) -> int:
    if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length <= 0:
        raise AdapterError(
            f"context_length must be an explicit positive integer, got {context_length!r}; "
            "0 lets Studio size the window itself"
        )
    return context_length


def load_payload(model_path: str, gguf_variant: str, *, context_length: int) -> dict:
    """POST /api/inference/load body: explicit window, one slot, no speculation, fresh runtime."""
    return {
        "model_path": model_path,
        "gguf_variant": gguf_variant,
        "max_seq_length": _explicit_context(context_length),
        "speculative_type": "off",
        "n_parallel": 1,
        "force_reload": True,
    }


def native_completion_payload(
    messages: list[dict],
    *,
    thread_id: str,
    user_message_id: Optional[str] = None,
    max_tokens: int = 512,
    seed: int = 3407,
    temperature: float = 0.0,
    force_compaction: bool = False,
    smoke_tag: Optional[str] = None,
    studio_tool_history: bool = False,
) -> dict:
    """Native: Studio's checkpoint compaction on a saved thread, everything else at defaults.

    ``studio_tool_history`` marks tool messages as Studio's own saved history; without it a
    request carrying tool messages is read as a client tool contract and skips compaction."""
    if not thread_id:
        raise AdapterError("Native needs a saved thread_id; without one Studio cannot archive")
    if force_compaction and not smoke_tag:
        raise AdapterError("forced compact_context is allowed only in a tagged smoke case")
    payload = {
        "model": "default",
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "enable_thinking": False,
        "context_overflow": "truncate_oldest",
        "context_policy": "checkpoint",
        "thread_id": thread_id,
        "session_id": thread_id,
    }
    if user_message_id:
        payload["user_message_id"] = user_message_id
    if force_compaction:
        payload["compact_context"] = True
    if studio_tool_history:
        payload["studio_tool_history"] = True
    return payload


def baseline_completion_payload(
    messages: list[dict],
    *,
    max_tokens: int = 512,
    seed: int = 3407,
    temperature: float = 0.0,
    studio_tool_history: bool = False,
) -> dict:
    """Trim/Mask/Summary/Full: overflow is an error and no thread, tools or retrieval ride along.

    ``studio_tool_history`` keeps tool turns on the same rendering path Native uses, so the
    baselines differ from Native only in how they compact."""
    payload = {
        "model": "default",
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "enable_thinking": False,
        "enable_tools": False,
        "context_overflow": "error",
    }
    if studio_tool_history:
        payload["studio_tool_history"] = True
    return payload


def has_tool_history(messages: list[dict]) -> bool:
    """True if any message is a tool result or carries tool calls (canonical or wire form)."""
    return any(m.get("role") == "tool" or m.get("tool_calls") for m in messages)


def unload_payloads(status: dict, *, fallback: str) -> list[dict]:
    """POST /api/inference/unload bodies. Studio unloads by the ids in status.serving_checkpoints
    (a local path for a downloaded GGUF); the config repo is the fallback when none are listed."""
    ids = [i for i in (status.get("serving_checkpoints") or []) if isinstance(i, str) and i]
    return [{"model_path": i} for i in (ids or [fallback])]


# --- verifying what actually loaded -----------------------------------------------------


def verify_loaded_status(status: dict, *, context_length: int) -> list[str]:
    """Problems with GET /api/inference/status for a constrained load. Missing fields count as
    problems: a size or slot count we cannot see is a size we cannot claim."""
    expected = {
        "is_gguf": True,
        "context_length": context_length,
        "requested_context_length": context_length,
        "speculative_type": "off",
        "parallel_slots": 1,
        "resident_on_gpu": True,
        "supports_tools": True,
    }
    problems = []
    for key, want in expected.items():
        if key not in status:
            problems.append(f"{key}: missing from status")
        elif status[key] != want:
            problems.append(f"{key}: expected {want!r}, got {status[key]!r}")
    return problems


def _flag_value(cmd: list[str], names: tuple[str, ...]) -> Optional[str]:
    for index, token in enumerate(cmd):
        if token in names and index + 1 < len(cmd):
            return cmd[index + 1]
        for name in names:
            if token.startswith(name + "="):
                return token.split("=", 1)[1]
    return None


def llama_server_flag_problems(cmd: list[str], *, context_length: int) -> list[str]:
    """Problems with the running llama-server command line: context shift must be off, one slot,
    and -c equal to the requested window (with one slot that is also the per-slot size)."""
    problems = []
    if "--context-shift" in cmd or "--no-context-shift" not in cmd:
        problems.append("context shift: --no-context-shift is not in effect")
    slots = _flag_value(cmd, ("--parallel", "-np"))
    if slots != "1":
        problems.append(f"parallel: expected 1 slot, got {slots!r}")
    ctx = _flag_value(cmd, ("-c", "--ctx-size"))
    if ctx != str(context_length):
        problems.append(f"-c: expected {context_length}, got {ctx!r}")
    return problems


def running_llama_server_cmdlines() -> list[list[str]]:
    """Linux /proc scan (Colab). Empty elsewhere."""
    found = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        parts = [p.decode("utf-8", "replace") for p in raw.split(b"\0") if p]
        if parts and os.path.basename(parts[0]).startswith("llama-server"):
            found.append(parts)
    return found


# --- streamed responses -----------------------------------------------------------------


def merge_context_truncation(current: Optional[dict], incoming: dict) -> dict:
    """Same merge the Studio frontend applies to successive ``context_truncated`` chunks before
    it saves the result (mergeContextTruncation in context-truncation.ts)."""
    if not current:
        return dict(incoming)
    merged = {**current, **incoming}
    merged["dropped_messages"] = int(current.get("dropped_messages") or 0) + int(
        incoming.get("dropped_messages") or 0
    )
    if "checkpoint_started" in current or "checkpoint_started" in incoming:
        merged["checkpoint_started"] = (
            current.get("checkpoint_started") is True or incoming.get("checkpoint_started") is True
        )
    before = current.get("prompt_tokens_before")
    merged["prompt_tokens_before"] = before if before is not None else incoming.get("prompt_tokens_before")
    after = incoming.get("prompt_tokens_after")
    merged["prompt_tokens_after"] = after if after is not None else current.get("prompt_tokens_after")
    for key in ("archived_messages", "recalled_chunks"):
        if current.get(key) is not None or incoming.get(key) is not None:
            merged[key] = int(current.get(key) or 0) + int(incoming.get(key) or 0)
        else:
            merged.pop(key, None)
    if incoming.get("fits"):
        for key in ("irreducible_tokens", "latest_turn_tokens", "latest_turn_exact", "shared_prompt_tokens"):
            merged.pop(key, None)
    return merged


@dataclass
class StreamResult:
    text: str = ""
    reasoning: str = ""
    finish_reason: Optional[str] = None
    usage: Optional[dict] = None
    context_truncation: Optional[dict] = None
    error: Optional[dict] = None
    done: bool = False
    events: list[dict] = field(default_factory = list)


def parse_sse_lines(lines: Iterable[str]) -> StreamResult:
    """Fold an OpenAI-style SSE stream. Usage is cumulative per chunk, so only the last one is
    kept (summing would double count). Every JSON event is kept for the call log."""
    result = StreamResult()
    text, reasoning = [], []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            result.done = True
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError as exc:
            raise AdapterError(f"malformed SSE data: {data[:200]!r}") from exc
        result.events.append(chunk)
        if chunk.get("error"):
            result.error = chunk["error"] if isinstance(chunk["error"], dict) else {"message": str(chunk["error"])}
        if isinstance(chunk.get("context_truncated"), dict):
            result.context_truncation = merge_context_truncation(
                result.context_truncation, chunk["context_truncated"]
            )
        if isinstance(chunk.get("usage"), dict):
            result.usage = chunk["usage"]
        for choice in chunk.get("choices") or ():
            delta = choice.get("delta") or {}
            if delta.get("content"):
                text.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if choice.get("finish_reason"):
                result.finish_reason = choice["finish_reason"]
    result.text = "".join(text)
    result.reasoning = "".join(reasoning)
    return result


# --- saved rows -------------------------------------------------------------------------


def stored_row(
    thread_id: str,
    message_id: str,
    role: str,
    text: str,
    *,
    parent_id: Optional[str],
    created_at: int,
    metadata: Optional[dict] = None,
) -> dict:
    """A Studio chat_history ChatMessage for a plain text turn. Tool loops go through
    ``stored_rows``, which folds them into one assistant row as Studio stores them."""
    if role not in ("system", "user", "assistant"):
        raise AdapterError(f"unsupported stored role {role!r}")
    return {
        "id": message_id,
        "threadId": thread_id,
        "parentId": parent_id,
        "role": role,
        "content": [{"type": "text", "text": text}],
        "metadata": metadata,
        "createdAt": created_at,
    }


def fit_metadata(truncation: Optional[dict], previous: Optional[dict]) -> tuple[dict, bool]:
    """``metadata.custom`` for a scripted assistant row saved after a Native request, plus
    whether the epoch was carried forward by the harness.

    Studio reads the epoch from the newest assistant row, and a completed row with no
    contextTruncation ends it. A request that reported no fit therefore re-saves the previous
    successful boundary as an epoch already in force (checkpoint_started false). Whether Studio
    itself re-reports the boundary on such turns is checked live on Day 1.
    """
    custom: dict[str, Any] = {"generationStatus": "completed"}
    carried = False
    if truncation is not None:
        custom["contextTruncation"] = copy.deepcopy(truncation)
    elif previous is not None and previous.get("fits"):
        kept = copy.deepcopy(previous)
        kept["checkpoint_started"] = False
        kept.pop("manual", None)
        custom["contextTruncation"] = kept
        carried = True
    return custom, carried


def assistant_row(
    thread_id: str,
    message_id: str,
    text: str,
    *,
    parent_id: Optional[str],
    created_at: int,
    truncation: Optional[dict],
    previous: Optional[dict],
) -> tuple[dict, bool]:
    """A plain scripted assistant row with ``fit_metadata``, plus whether the epoch was carried."""
    custom, carried = fit_metadata(truncation, previous)
    row = stored_row(
        thread_id,
        message_id,
        "assistant",
        text,
        parent_id = parent_id,
        created_at = created_at,
        metadata = {"custom": custom},
    )
    return row, carried


def row_id(thread_id: str, message_id: str) -> str:
    """Row ids are namespaced by thread: one case is replayed into several threads (contexts,
    attempts), and a canonical id alone would collide across them."""
    return f"{thread_id}-{message_id}"


def _tool_part(call: dict, result: dict) -> dict:
    function = call.get("function") or {}
    arguments = function.get("arguments")
    if not isinstance(arguments, str):
        raise AdapterError(f"tool call {call.get('id')!r} arguments must be a JSON string")
    content = result.get("content")
    if not isinstance(content, str) or not content:
        # Studio swaps an empty result for a sentinel, which would not round-trip.
        raise AdapterError(f"tool result {result.get('id')!r} content must be a non-empty string")
    return {
        "type": "tool-call",
        "toolCallId": call["id"],
        "toolName": function.get("name"),
        "args": json.loads(arguments),
        "argsText": arguments,
        "result": content,
        "provenance": {"source": "local"},
    }


def _tool_loop_parts(messages: list[dict], start: int) -> tuple[list[dict], int]:
    """Parts for the tool loop starting at ``messages[start]`` and the index just past it.

    One call per assistant message, each followed at once by its result: Studio replays every
    completed local call as its own round, so any other shape would not round-trip.
    """
    parts: list[dict] = []
    i = start
    while i < len(messages) and messages[i].get("role") == "assistant":
        message = messages[i]
        if message.get("content"):
            parts.append({"type": "text", "text": message["content"]})
        calls = message.get("tool_calls") or []
        if not calls:
            return parts, i + 1
        if len(calls) != 1:
            raise AdapterError(
                f"assistant message {message.get('id')!r} has {len(calls)} tool calls; Studio "
                "replays each completed local call as its own round, so use one per message"
            )
        result = messages[i + 1] if i + 1 < len(messages) else {}
        if result.get("role") != "tool" or result.get("tool_call_id") != calls[0].get("id"):
            raise AdapterError(
                f"tool call {calls[0].get('id')!r} is not followed by its result; Studio drops "
                "calls without one"
            )
        parts.append(_tool_part(calls[0], result))
        i += 2
    return parts, i


def stored_rows(thread_id: str, messages: list[dict], *, parent_id: Optional[str] = None) -> list[dict]:
    """Canonical messages -> Studio rows, as Studio itself stores them.

    An assistant message with ``tool_calls``, its ``tool`` results and the next assistant text
    become ONE assistant row whose parts are the calls (results inline) and texts in order.
    Parents follow row order from ``parent_id``; ids (namespaced by ``row_id``) and createdAt
    come from the first canonical message of each row. Inputs are not mutated.
    """
    rows: list[dict] = []
    parent = parent_id
    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role")
        if role == "tool":
            raise AdapterError(f"tool message {message.get('id')!r} has no preceding tool call")
        if role == "assistant" and message.get("tool_calls"):
            parts, i = _tool_loop_parts(messages, i)
            row = {
                "id": row_id(thread_id, message["id"]),
                "threadId": thread_id,
                "parentId": parent,
                "role": "assistant",
                "content": parts,
                "metadata": None,
                "createdAt": message["created_at"],
            }
        else:
            content = message.get("content")
            if not isinstance(content, str):
                raise AdapterError(f"message {message.get('id')!r} content must be a string")
            row = stored_row(
                thread_id,
                row_id(thread_id, message["id"]),
                role,
                content,
                parent_id = parent,
                created_at = message["created_at"],
            )
            i += 1
        rows.append(row)
        parent = row["id"]
    return rows


def _wire_call(part: dict) -> tuple[dict, dict]:
    call = {
        "id": part.get("toolCallId"),
        "type": "function",
        "function": {"name": part.get("toolName"), "arguments": part.get("argsText")},
    }
    result = {
        "role": "tool",
        "tool_call_id": part.get("toolCallId"),
        "name": part.get("toolName"),
        "content": part.get("result"),
    }
    return call, result


def wire_messages(rows: list[dict]) -> list[dict]:
    """Saved rows -> OpenAI chat messages, in order.

    Tool-call parts replay like Studio's archive (conversation_archive._as_wire): parts in
    order, each completed local call flushed as an assistant ``tool_calls`` message (with any
    text pending before it) followed by its ``tool`` result; trailing text is its own message.
    """
    out = []
    for row in rows:
        content = row.get("content")
        parts = content if isinstance(content, list) else None
        if not parts or not any(isinstance(p, dict) and p.get("type") == "tool-call" for p in parts):
            if parts is not None:
                content = "".join(
                    str(part.get("text") or "") for part in parts if isinstance(part, dict) and part.get("type") == "text"
                )
            out.append({"role": row["role"], "content": content or ""})
            continue
        pending_text: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                pending_text.append(str(part.get("text") or ""))
            elif part.get("type") == "tool-call":
                call, result = _wire_call(part)
                out.append({"role": row["role"], "content": "".join(pending_text), "tool_calls": [call]})
                out.append(result)
                pending_text = []
        if pending_text:
            out.append({"role": row["role"], "content": "".join(pending_text)})
    return out


# --- HTTP client ------------------------------------------------------------------------

_CREDENTIALS_FILE = ".harness_credentials.json"


class StudioClient:
    """Bearer-authenticated calls against a loopback Studio, following the Kaggle GPU client."""

    def __init__(self, base_url: str, *, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.token: Optional[str] = None

    def _request(self, method: str, path: str, body: Optional[dict] = None, *, auth: bool = True, timeout=None):
        headers = {"Accept": "application/json"}
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(f"{self.base_url}{path}", data = data, headers = headers, method = method)
        try:
            with urllib.request.urlopen(request, timeout = timeout or self.timeout) as response:
                raw, status = response.read().decode("utf-8", "replace"), response.status
        except urllib.error.HTTPError as exc:
            raw, status = exc.read().decode("utf-8", "replace"), exc.code
        try:
            return status, json.loads(raw)
        except json.JSONDecodeError:
            return status, raw

    def expect(self, method: str, path: str, body: Optional[dict] = None, **kw) -> Any:
        status, payload = self._request(method, path, body, **kw)
        if status != 200:
            detail = payload if isinstance(payload, str) else json.dumps(payload)[:800]
            raise AdapterError(f"{method} {path} -> HTTP {status}: {detail}")
        return payload

    # auth

    def login_from_home(self, home: Path) -> None:
        """Log in with the harness credentials kept in the isolated Studio home, retiring the
        bootstrap password on first use. Credentials never leave that directory."""
        from experiments.auto_compaction.studio_server import read_bootstrap_password

        creds_path = Path(home) / _CREDENTIALS_FILE
        if creds_path.exists():
            password = json.loads(creds_path.read_text(encoding = "utf-8"))["password"]
            self._login(password)
            return
        bootstrap = read_bootstrap_password(Path(home))
        must_change = self._login(bootstrap)
        if not must_change:
            password = bootstrap
        else:
            import secrets

            password = secrets.token_urlsafe(24)
            reply = self.expect(
                "POST",
                "/api/auth/change-password",
                {"current_password": bootstrap, "new_password": password},
            )
            self.token = str(reply["access_token"])
        creds_path.write_text(json.dumps({"password": password}), encoding = "utf-8")
        os.chmod(creds_path, 0o600)

    def _login(self, password: str) -> bool:
        reply = self.expect(
            "POST", "/api/auth/login", {"username": "unsloth", "password": password}, auth = False
        )
        if not reply.get("access_token"):
            raise AdapterError("login returned no access_token")
        self.token = str(reply["access_token"])
        return bool(reply.get("must_change_password"))

    # model

    def health(self) -> Any:
        return self.expect("GET", "/api/health", auth = False)

    def load(self, payload: dict, *, timeout: float = 3600.0) -> Any:
        return self.expect("POST", "/api/inference/load", payload, timeout = timeout)

    def status(self) -> dict:
        return self.expect("GET", "/api/inference/status")

    def unload(self, model_path: str) -> Any:
        return self.expect("POST", "/api/inference/unload", {"model_path": model_path})

    def unload_all(self, *, fallback: str) -> dict:
        """Unload everything Studio reports serving, then return the status afterwards."""
        for body in unload_payloads(self.status(), fallback = fallback):
            self.unload(body["model_path"])
        return self.status()

    def count_tokens(self, payload: dict) -> Any:
        return self.expect("POST", "/api/inference/chat/count_tokens", payload)

    # threads

    def create_thread(self, thread_id: str, *, model_id: str, gguf_variant: Optional[str], title: str) -> Any:
        return self.expect(
            "POST",
            "/api/chat/threads",
            {
                "id": thread_id,
                "title": title,
                "modelType": "base",
                "modelId": model_id,
                "modelGgufVariant": gguf_variant,
                "createdAt": int(time.time() * 1000),
            },
        )

    def put_messages(self, thread_id: str, rows: list[dict]) -> list[dict]:
        reply = self.expect(
            "PUT",
            f"/api/chat/threads/{thread_id}/messages",
            {"messages": rows, "pruneMissing": False},
        )
        return reply["messages"]

    def get_messages(self, thread_id: str) -> list[dict]:
        return self.expect("GET", f"/api/chat/threads/{thread_id}/messages")["messages"]

    # generation

    def stream_completion(self, payload: dict, *, timeout: float = 1800.0) -> StreamResult:
        if not payload.get("stream"):
            raise AdapterError("completions are streamed so mechanism events are kept")
        headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data = json.dumps(payload).encode("utf-8"),
            headers = headers,
            method = "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout = timeout) as response:
                return parse_sse_lines(_decoded_lines(response))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:
                detail = json.loads(body)
            except json.JSONDecodeError:
                detail = {"message": body}
            return StreamResult(error = {"http_status": exc.code, **(detail if isinstance(detail, dict) else {"detail": detail})})


def _decoded_lines(response) -> Iterator[str]:
    for raw in response:
        yield raw.decode("utf-8", "replace")


# --- preflight --------------------------------------------------------------------------


def preflight_cli(config, *, base_url: Optional[str], only: Optional[str]) -> int:
    """Load each constrained size and check what actually ran. Writes the evidence under the
    experiment directory and exits non-zero on any problem."""
    base_url = base_url or f"http://{config.studio.host}:{config.studio.port}"
    client = StudioClient(base_url)
    client.health()
    client.login_from_home(config.studio.home)
    evidence_dir = config.experiment_dir / "preflight"
    evidence_dir.mkdir(parents = True, exist_ok = True)
    failed = False
    names = [only] if only else list(config.contexts)
    for name in names:
        ctx = config.contexts[name]
        started = time.time()
        load_reply = client.load(
            load_payload(config.model.repo, config.model.gguf_variant, context_length = ctx.context_length)
        )
        load_seconds = time.time() - started
        status = client.status()
        problems = verify_loaded_status(status, context_length = ctx.context_length)
        cmdlines = running_llama_server_cmdlines()
        if len(cmdlines) != 1:
            problems.append(f"expected one llama-server process, found {len(cmdlines)}")
        else:
            problems += llama_server_flag_problems(cmdlines[0], context_length = ctx.context_length)
        record = {
            "context": name,
            "load_seconds": round(load_seconds, 1),
            "load_reply": load_reply,
            "status": status,
            "llama_server_cmdlines": cmdlines,
            "problems": problems,
        }
        (evidence_dir / f"{name}.json").write_text(json.dumps(record, indent = 2, default = str), encoding = "utf-8")
        verdict = "ok" if not problems else "FAILED"
        print(f"{name}: {verdict} (load {load_seconds:.0f}s)")
        for problem in problems:
            print(f"  - {problem}", file = sys.stderr)
        failed = failed or bool(problems)
    return 1 if failed else 0
