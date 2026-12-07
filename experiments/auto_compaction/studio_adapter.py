"""Talk to a running Studio over its HTTP API: auth, load/status, threads, streamed completions.

The pure parts (request builders, SSE parsing, saved-row metadata, status checks) are unit
tested offline. ``StudioClient`` uses only the standard library so the notebook needs no extra
installs to reach Studio. Nothing here imports Studio itself.
"""

from __future__ import annotations

import copy
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional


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

    ``studio_tool_history`` marks tool messages as Studio's own saved history, so they stay on
    Native's local path; without it Studio reads them as a client tool contract and passes them
    through, skipping compaction."""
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


def llama_cpp_pins(status: dict, prebuilt_info: Optional[dict], *, release: str) -> dict:
    """The llama.cpp build for the manifest, checked against the config's pinned release.
    status gives Studio's view (installed_tag is the upstream build bNNNN; latest_tag is the
    newest published release; prebuilt_stale means >= 3 days behind it, which a pin reaches by
    design and so is recorded, not refused). UNSLOTH_PREBUILT_INFO.json names the exact
    release, source commit and file hashes on disk."""
    problems = []
    tag = release.split("-mix-", 1)[0]
    installed = status.get("llama_cpp_installed_tag")
    if not installed:
        problems.append("llama_cpp_installed_tag: missing from status")
    elif installed != tag:
        problems.append(f"llama_cpp_installed_tag is {installed}, pinned build is {tag}")
    if not isinstance(prebuilt_info, dict):
        problems.append("UNSLOTH_PREBUILT_INFO.json: not found next to llama-server")
        prebuilt_info = None
    else:
        for key in ("release_tag", "binary_release_tag"):
            value = prebuilt_info.get(key)
            if key == "release_tag" or value is not None:
                if value != release:
                    problems.append(f"installed {key} is {value}, pinned release is {release}")
    return {
        "pinned_release": release,
        "installed_tag": installed,
        "latest_tag": status.get("llama_cpp_latest_tag"),
        "prebuilt_stale": status.get("llama_cpp_prebuilt_stale"),
        "prebuilt_info": copy.deepcopy(prebuilt_info),
        "problems": problems,
    }


_NVIDIA_SMI_FIELDS = ("name", "compute_capability", "memory_total", "driver_version")
_NVIDIA_SMI_QUERY = "name,compute_cap,memory.total,driver_version"


def parse_nvidia_smi(text: str) -> list[dict]:
    """Rows of ``nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version
    --format=csv,noheader``."""
    gpus = []
    for line in text.splitlines():
        if not line.strip():
            continue
        values = [value.strip() for value in line.split(",")]
        gpus.append(dict(zip(_NVIDIA_SMI_FIELDS, values)))
    return gpus


def gpu_inventory() -> list[dict]:
    """The GPUs this process can see (Colab). Empty when nvidia-smi is missing or fails."""
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_NVIDIA_SMI_QUERY}", "--format=csv,noheader"],
            capture_output = True,
            text = True,
            timeout = 30,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia_smi(out.stdout) if out.returncode == 0 else []


def gpu_pin_problems(gpus: list[dict], *, name: str, compute_capability: str) -> list[str]:
    """Exactly one GPU whose name contains ``name`` as a whole model ("L4" matches "NVIDIA L4",
    not "NVIDIA L40S"; "A100" matches "NVIDIA A100-SXM4-40GB"), with the exact compute capability."""
    if len(gpus) != 1:
        return [f"expected exactly one GPU, found {len(gpus)}: {[g.get('name') for g in gpus]}"]
    gpu = gpus[0]
    problems = []
    whole = re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])")
    if not whole.search(gpu.get("name") or ""):
        problems.append(f"GPU is {gpu.get('name')}, pinned GPU is {name}")
    if gpu.get("compute_capability") != compute_capability:
        problems.append(
            f"GPU compute capability is {gpu.get('compute_capability')}, pinned is {compute_capability}"
        )
    return problems


def model_revision_problems(cmd: list[str], *, revision: Optional[str]) -> list[str]:
    """Studio loads by repo name (no revision field), so the pin is checked where it lands:
    the -m (and --mmproj) path must sit in the Hugging Face cache snapshot of that commit."""
    if not revision:
        return ["model.revision is not pinned in the config"]

    def value(names: tuple[str, ...]) -> Optional[str]:
        for index, arg in enumerate(cmd):
            if arg in names and index + 1 < len(cmd):
                return cmd[index + 1]
            for name in names:
                if name.startswith("--") and arg.startswith(name + "="):
                    return arg.split("=", 1)[1]
        return None

    needle = f"/snapshots/{revision}/"
    problems = []
    model = value(("-m", "--model"))
    if model is None:
        problems.append("llama-server has no -m model path")
    elif needle not in model:
        problems.append(f"llama-server -m is {model}, not the pinned snapshot {revision}")
    mmproj = value(("--mmproj", "-mm"))
    if mmproj is not None and needle not in mmproj:
        problems.append(f"llama-server --mmproj is {mmproj}, not the pinned snapshot {revision}")
    return problems


def preflight_record_problems(experiment_dir: Path, context_name: str) -> list[str]:
    """What preflight found for one size, read back by the live tests so they refuse to run on
    a runtime preflight failed (a missing or unreadable record counts as a failure)."""
    path = Path(experiment_dir) / "preflight" / f"{context_name}.json"
    if not path.is_file():
        return [f"preflight/{context_name}.json is missing: run preflight for {context_name} first"]
    try:
        record = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"preflight/{context_name}.json is unreadable: {exc}"]
    problems = record.get("problems") if isinstance(record, dict) else None
    if not isinstance(problems, list):
        return [f"preflight/{context_name}.json has no problems list"]
    return [f"preflight {context_name}: {problem}" for problem in problems]


def negative_control_problems(truncation: Optional[dict]) -> list[str]:
    """A different-thread control only proves isolation if that thread really searched its
    archive: it must have checkpointed and recalled something (just not the secret)."""
    fit = truncation or {}
    problems = []
    if fit.get("checkpoint_started") is not True:
        problems.append("the control thread did not checkpoint, so its archive was never searched")
    if int(fit.get("recalled_chunks") or 0) <= 0:
        problems.append("the control recalled nothing, so 'not found' proves nothing")
    return problems


def thinking_problems(captured: list[dict], result: "StreamResult") -> list[str]:
    """Thinking is off only per request (llama-server runs with --reasoning on), so every
    captured generation payload must say enable_thinking false and nothing may come back as
    reasoning."""
    problems = []
    for index, record in enumerate(captured):
        kwargs = (record.get("payload") or {}).get("chat_template_kwargs") or {}
        if kwargs.get("enable_thinking") is not False:
            problems.append(f"payload {record.get('sequence', index)} does not set enable_thinking false")
    if result.reasoning:
        problems.append(f"the reply carried {len(result.reasoning)} characters of reasoning")
    details = (result.usage or {}).get("completion_tokens_details") or {}
    if (details.get("reasoning_tokens") or 0) > 0:
        problems.append(f"usage reports {details['reasoning_tokens']} reasoning tokens")
    return problems


def read_prebuilt_info(llama_server_path: str) -> Optional[dict]:
    """UNSLOTH_PREBUILT_INFO.json in the llama-server binary's directory or a parent of it."""
    here = Path(llama_server_path).resolve().parent
    for directory in (here, *here.parents[:2]):
        marker = directory / "UNSLOTH_PREBUILT_INFO.json"
        if marker.is_file():
            try:
                return json.loads(marker.read_text(encoding = "utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
    return None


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
    # llama.cpp's own per-request timings (prompt/decode tokens per second), forwarded by Studio.
    timings: Optional[dict] = None
    # Client-side, from just before the request was sent; only when parsed with a clock.
    first_token_seconds: Optional[float] = None
    elapsed_seconds: Optional[float] = None


def parse_sse_lines(
    lines: Iterable[str],
    *,
    clock: Optional[Callable[[], float]] = None,
    started: Optional[float] = None,
) -> StreamResult:
    """Fold an OpenAI-style SSE stream. Usage is cumulative per chunk, so only the last one is
    kept (summing would double count). Every JSON event is kept for the call log. With a clock,
    time to the first content or reasoning token and the whole stream are measured from
    ``started`` (the moment the request went out)."""
    result = StreamResult()
    text, reasoning = [], []
    if clock is not None and started is None:
        started = clock()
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
        if isinstance(chunk.get("timings"), dict):
            result.timings = chunk["timings"]
        for choice in chunk.get("choices") or ():
            delta = choice.get("delta") or {}
            first = not text and not reasoning
            if delta.get("content"):
                text.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning.append(delta["reasoning_content"])
            if first and (text or reasoning) and clock is not None:
                result.first_token_seconds = clock() - started
            if choice.get("finish_reason"):
                result.finish_reason = choice["finish_reason"]
    if clock is not None:
        result.elapsed_seconds = clock() - started
    result.text = "".join(text)
    result.reasoning = "".join(reasoning)
    return result


# --- Day 1 measurements -----------------------------------------------------------------


def turn_measurement(result: StreamResult) -> dict:
    """One call's cost: client timing, usage and llama.cpp's own rates. studio_overhead_seconds
    is time to first token minus llama.cpp's prompt time: Studio's token counting, archive
    embedding and recall plus transport (and one decoded token), an estimate, not a profile."""
    usage = result.usage or {}
    timings = result.timings or {}
    prompt_ms = timings.get("prompt_ms")
    overhead = None
    if result.first_token_seconds is not None and isinstance(prompt_ms, (int, float)):
        overhead = round(result.first_token_seconds - prompt_ms / 1000.0, 3)
    return {
        "elapsed_seconds": result.elapsed_seconds,
        "first_token_seconds": result.first_token_seconds,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_ms": prompt_ms,
        "predicted_ms": timings.get("predicted_ms"),
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "studio_overhead_seconds": overhead,
    }


def parse_memory_used(text: str) -> list[int]:
    """``nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits``: MiB per GPU."""
    return [int(line.strip()) for line in text.splitlines() if line.strip()]


def read_gpu_memory_mib() -> list[int]:
    import subprocess

    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output = True,
        text = True,
        timeout = 10,
        check = True,
    )
    return parse_memory_used(out.stdout)


class GpuMemorySampler:
    """Polls GPU memory in a background thread while a block runs (the notebook's preflight and
    live tests run as subprocesses, so the kernel thread is free to sample). Keeps the peak per
    GPU; a failed read is counted, never raised."""

    def __init__(self, read: Callable[[], list[int]] = read_gpu_memory_mib, *, interval: float = 1.0):
        self._read = read
        self._interval = interval
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.peak_mib: Optional[list[int]] = None
        self.samples = 0
        self.errors = 0

    def sample_once(self) -> None:
        try:
            values = list(self._read())
        except Exception:
            self.errors += 1
            return
        self.samples += 1
        if self.peak_mib is None or len(self.peak_mib) != len(values):
            self.peak_mib = values
        else:
            self.peak_mib = [max(old, new) for old, new in zip(self.peak_mib, values)]

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.sample_once()

    def start(self) -> "GpuMemorySampler":
        self.sample_once()
        self._thread = threading.Thread(target = self._run, daemon = True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join()
        self._thread = None
        self.sample_once()

    def __enter__(self) -> "GpuMemorySampler":
        return self.start()

    def __exit__(self, *_exc_info) -> bool:
        self.stop()
        return False


def _median(values: list) -> Optional[float]:
    present = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(present) if present else None


def summarize_measurements(
    calls: list[dict],
    *,
    run_id: str,
    expected_contexts: list[str],
    preflight: dict,
    gpu_peak_mib: Optional[list[int]],
    startup: dict,
    session: dict,
) -> dict:
    """The Day 1 cost record for one notebook run (lines from other runs are ignored): per
    context, the first call after load against the warm calls after it; the first checkpoint in
    the process apart from later ones (it may carry one-time archive setup, though Studio also
    prewarms its embedder in the background after earlier threaded requests); load, startup,
    peak memory and session hours against the ceiling. ``problems`` names anything missing,
    so an incomplete record never reads as a complete one."""
    ordered = sorted(
        (c for c in calls if c.get("run_id") == run_id), key = lambda c: c.get("wall_time") or 0
    )
    contexts: dict = {}
    for name in dict.fromkeys(c["context"] for c in ordered):
        mine = [c for c in ordered if c["context"] == name]
        first, rest = mine[0], mine[1:]
        warm = [c for c in rest if isinstance(c.get("predicted_per_second"), (int, float))]
        contexts[name] = {
            "load_seconds": (preflight.get(name) or {}).get("load_seconds"),
            "first_call": {
                key: first.get(key)
                for key in ("label", "first_token_seconds", "prompt_per_second", "predicted_per_second")
            },
            "warm": {
                "calls": len(warm),
                "median_prompt_per_second": _median([c.get("prompt_per_second") for c in warm]),
                "median_predicted_per_second": _median([c.get("predicted_per_second") for c in warm]),
            },
        }
    checkpoints = [
        {"context": c["context"], "label": c["label"], "studio_overhead_seconds": c.get("studio_overhead_seconds")}
        for c in ordered
        if c.get("checkpoint_started") is True
    ]
    hours = round((session["now"] - session["started"]) / 3600.0, 2)
    problems = []
    if not ordered:
        problems.append(f"no calls recorded for run {run_id}")
    for name in expected_contexts:
        if name not in contexts:
            problems.append(f"{name}: no calls in this run")
        elif contexts[name]["first_call"].get("predicted_per_second") is None and not contexts[name]["warm"]["calls"]:
            problems.append(f"{name}: no llama.cpp timings in any call")
    if not checkpoints:
        problems.append("no checkpoint call in this run, so no checkpoint overhead")
    return {
        "run_id": run_id,
        "calls_used": len(ordered),
        "problems": problems,
        "contexts": contexts,
        "checkpoint_overhead": {
            "first_in_process": checkpoints[0] if checkpoints else None,
            "later": checkpoints[1:],
        },
        "gpu_peak_mib": gpu_peak_mib,
        "startup": dict(startup),
        "session": {
            "hours": hours,
            "ceiling_hours": session["ceiling_hours"],
            "within_ceiling": hours <= session["ceiling_hours"],
        },
        "deferred": {
            "full_longest_input": "Days 3-4: needs the diagnostic and LongMemEval histories",
        },
    }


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


def tool_exchange_row(
    thread_id: str,
    message_id: str,
    *,
    parent_id: Optional[str],
    created_at: int,
    call_id: str,
    tool_name: str,
    args: dict,
    result: str,
    text: str,
) -> dict:
    """An inert recorded tool exchange stored the way Studio's chat stores one: a single
    assistant row whose tool-call part carries the result, then the reply text."""
    parts: list[dict] = [
        {
            "type": "tool-call",
            "toolCallId": call_id,
            "toolName": tool_name,
            "args": args,
            "argsText": json.dumps(args),
            "result": result,
        }
    ]
    if text:
        parts.append({"type": "text", "text": text})
    row = stored_row(
        thread_id,
        message_id,
        "assistant",
        "",
        parent_id = parent_id,
        created_at = created_at,
        metadata = {"custom": {"generationStatus": "completed"}},
    )
    row["content"] = parts
    return row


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


def tool_history_problems(messages: list[dict]) -> list[str]:
    """Structural problems in OpenAI-form tool history: every tool_calls id answered by a later
    role "tool" message before the next user turn, no orphan results, JSON arguments."""
    problems = []
    open_calls: dict[str, int] = {}
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "user" and open_calls:
            problems.append(f"message {index}: user turn while tool calls {sorted(open_calls)} are unanswered")
            open_calls.clear()
        for call in message.get("tool_calls") or []:
            call_id = call.get("id")
            arguments = (call.get("function") or {}).get("arguments")
            try:
                json.loads(arguments) if isinstance(arguments, str) else None
            except json.JSONDecodeError:
                problems.append(f"message {index}: tool call {call_id} arguments are not JSON")
            open_calls[call_id] = index
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in open_calls:
                problems.append(f"message {index}: tool result {call_id} answers no open tool call")
            open_calls.pop(call_id, None)
    if open_calls:
        problems.append(f"end: tool calls {sorted(open_calls)} are unanswered")
    return problems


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
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout = timeout) as response:
                return parse_sse_lines(_decoded_lines(response), clock = time.monotonic, started = started)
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
    manifest_llama: dict = {}
    env = config.environment
    gpus = gpu_inventory()
    gpu_problems = gpu_pin_problems(gpus, name = env.gpu_name, compute_capability = env.gpu_compute_capability)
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
            problems += model_revision_problems(cmdlines[0], revision = config.model.revision)
        prebuilt = read_prebuilt_info(cmdlines[0][0]) if len(cmdlines) == 1 else None
        pins = llama_cpp_pins(status, prebuilt, release = env.llama_cpp_release)
        problems += pins["problems"] + gpu_problems
        manifest_llama.setdefault(name, pins)
        record = {
            "context": name,
            "load_seconds": round(load_seconds, 1),
            "load_reply": load_reply,
            "status": status,
            "gpus": gpus,
            "llama_server_cmdlines": cmdlines,
            "problems": problems,
        }
        from experiments.auto_compaction.runner import record_preflight  # runner imports this module

        record_preflight(config, name, record)  # local, a Drive copy and runs/preflight.jsonl (R52)
        verdict = "ok" if not problems else "FAILED"
        print(f"{name}: {verdict} (load {load_seconds:.0f}s)")
        for problem in problems:
            print(f"  - {problem}", file = sys.stderr)
        failed = failed or bool(problems)
    _write_environment(config, manifest_llama, {"inventory": gpus, "problems": gpu_problems})
    return 1 if failed else 0


def _git_commit(repo_root: Path) -> Optional[str]:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd = repo_root, capture_output = True, text = True, timeout = 10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _write_environment(config, llama_by_context: dict, gpu: Optional[dict] = None) -> None:
    """Merge this preflight's verified pins into <experiment_dir>/environment.json (created if
    absent). runner.write_manifest takes the stable part of it into the run manifest."""
    path = config.experiment_dir / "environment.json"
    manifest = json.loads(path.read_text(encoding = "utf-8")) if path.exists() else {}
    manifest.update(
        {
            "experiment_id": config.experiment_id,
            "checkout_commit": _git_commit(Path(__file__).resolve().parents[2]),
            "model": {
                "repo": config.model.repo,
                "gguf_variant": config.model.gguf_variant,
                "revision": config.model.revision,
            },
            "pins": {
                "llama_cpp_release": config.environment.llama_cpp_release,
                "gpu_name": config.environment.gpu_name,
                "gpu_compute_capability": config.environment.gpu_compute_capability,
            },
        }
    )
    if gpu is not None:
        manifest["gpu"] = gpu
    manifest.setdefault("llama_cpp", {}).update(llama_by_context)
    path.write_text(json.dumps(manifest, indent = 2, default = str), encoding = "utf-8")
