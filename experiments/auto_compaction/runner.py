"""Config validation and the command-line entry point for the auto-compaction evaluation.

Offline: imports nothing from Studio, torch or YAML at module load. Day 1 implements
``validate-config`` and ``preflight``; the later commands exist so the notebook's cell
order is fixed now, and they refuse to run until their day lands. Day 2 adds canonical
replay: every policy sees the same capped scripted source, round by round.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import ipaddress
import json
import math
import os
import re
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional, Protocol, Sequence

# Standard library only, like this module.
from experiments.auto_compaction.datasets import Case
from experiments.auto_compaction.policies import (
    CappedText,
    Counter,
    MaskState,
    SummaryState,
    TextCounter,
    TrimState,
    cap_source,
    mask_fit,
    split_prefix,
    summary_fit,
    trim_fit,
)
from experiments.auto_compaction.studio_adapter import (
    StreamResult,
    baseline_completion_payload,
    fit_metadata,
    has_tool_history,
    native_completion_payload,
    stored_rows,
    wire_messages,
)

POLICIES = ("native", "trim", "mask", "summary", "full")
CONSTRAINED = ("constrained_a", "constrained_b")
# Smallest tool cap that still leaves room for the head/tail omission marker after the cut.
MIN_TOOL_RESULT_CAP = 32
_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TRIM_K = ("one_group", "half_evictable")


class ConfigError(ValueError):
    """A config that would let the run silently measure something other than the plan."""


@dataclass(frozen = True)
class ContextConfig:
    name: str
    context_length: int
    max_output_tokens: int
    prompt_budget: int
    tool_result_cap: int


@dataclass(frozen = True)
class FullConfig:
    context_length: Optional[int]
    max_output_tokens: int


@dataclass(frozen = True)
class RuntimeConfig:
    n_parallel: int
    speculative_type: str
    enable_thinking: bool
    seed: int
    temperature: float


@dataclass(frozen = True)
class TuningConfig:
    system_prefix_reserve: int
    summary_allocations: tuple[int, ...]
    summary_thresholds: tuple[float, ...]
    recent_turns: tuple[int, ...]
    trim_k: tuple[str, ...]


@dataclass(frozen = True)
class StudioConfig:
    host: str
    port: int
    home: Path


@dataclass(frozen = True)
class ModelConfig:
    repo: str
    gguf_variant: str
    revision: Optional[str]


@dataclass(frozen = True)
class Config:
    experiment_id: str
    runtime_root: Path
    durable_root: Optional[Path]
    model: ModelConfig
    contexts: dict[str, ContextConfig]
    full: FullConfig
    runtime: RuntimeConfig
    policies: tuple[str, ...]
    tuning: TuningConfig
    studio: StudioConfig

    @property
    def experiment_dir(self) -> Path:
        return self.runtime_root / self.experiment_id


def studio_prompt_budget(context_length: int, max_tokens: int) -> int:
    """Studio's own formula (core/inference/context_window.py ``prompt_budget``), restated so a
    config that disagrees with what Studio will enforce is caught before any GPU time."""
    if context_length <= 1:
        return context_length
    requested = max_tokens if max_tokens > 0 else context_length
    return context_length - min(requested, max(1, context_length // 4))


# --- small validators -------------------------------------------------------------------


def _section(raw: Any, name: str, keys: Sequence[str]) -> dict:
    if not isinstance(raw, dict):
        raise ConfigError(f"{name} must be a mapping")
    unknown = sorted(set(raw) - set(keys))
    if unknown:
        raise ConfigError(f"{name}: unknown key(s) {', '.join(unknown)}")
    missing = [key for key in keys if key not in raw]
    if missing:
        raise ConfigError(f"{name}: missing key(s) {', '.join(missing)}")
    return raw


def _int(value: Any, name: str, *, minimum: int = 1) -> int:
    # bool is an int subclass and "2048"/2048.0 are how an Auto or a typo sneaks through.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{name} must be an explicit integer, got {value!r}")
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ConfigError(f"{name} entries must be numbers in (0, 1], got {value!r}")
    return float(value)


def _candidates(value: Any, name: str, convert) -> tuple:
    if not isinstance(value, list) or len(value) != 2:
        raise ConfigError(f"{name} must list exactly two candidates")
    items = tuple(convert(item, name) for item in value)
    if items[0] == items[1]:
        raise ConfigError(f"{name} candidates must differ")
    return items


def _absolute(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value.startswith("/"):
        raise ConfigError(f"{name} must be an absolute POSIX path, got {value!r}")
    return Path(PurePosixPath(value))


def _inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def _loopback(host: Any) -> str:
    if host == "localhost":
        return host
    try:
        if isinstance(host, str) and ipaddress.ip_address(host).is_loopback:
            return host
    except ValueError:
        pass
    raise ConfigError(f"studio.host must be a loopback address, got {host!r}")


# --- the validator ----------------------------------------------------------------------


def validate_config(raw: Any) -> Config:
    """Validate a parsed config without mutating it. Raises ConfigError naming the bad field."""
    top = _section(
        raw,
        "config",
        (
            "experiment_id",
            "runtime_root",
            "durable_root",
            "model",
            "contexts",
            "full",
            "runtime",
            "policies",
            "tuning",
            "studio",
        ),
    )

    experiment_id = top["experiment_id"]
    if not isinstance(experiment_id, str) or not _SLUG.match(experiment_id):
        raise ConfigError(f"experiment_id must be a simple slug, got {experiment_id!r}")

    runtime_root = _absolute(top["runtime_root"], "runtime_root")
    experiment_dir = runtime_root / experiment_id
    durable_root = None
    if top["durable_root"] is not None:
        durable_root = _absolute(top["durable_root"], "durable_root")
        if _inside(durable_root, runtime_root) or _inside(runtime_root, durable_root):
            raise ConfigError("durable_root must not overlap runtime_root; /content is not durable")

    model_raw = _section(top["model"], "model", ("repo", "gguf_variant", "revision"))
    for key in ("repo", "gguf_variant"):
        if not isinstance(model_raw[key], str) or not model_raw[key].strip():
            raise ConfigError(f"model.{key} must be a non-empty string")
    if model_raw["revision"] is not None and not isinstance(model_raw["revision"], str):
        raise ConfigError("model.revision must be a string or null")
    model = ModelConfig(model_raw["repo"], model_raw["gguf_variant"], model_raw["revision"])

    contexts_raw = _section(top["contexts"], "contexts", CONSTRAINED)
    contexts: dict[str, ContextConfig] = {}
    for name in CONSTRAINED:
        entry = _section(
            contexts_raw[name],
            f"contexts.{name}",
            ("context_length", "max_output_tokens", "prompt_budget", "tool_result_cap"),
        )
        length = _int(entry["context_length"], f"{name}.context_length", minimum = 256)
        output = _int(entry["max_output_tokens"], f"{name}.max_output_tokens")
        if output >= length:
            raise ConfigError(f"{name}.max_output_tokens must be below context_length")
        budget = _int(entry["prompt_budget"], f"{name}.prompt_budget")
        expected = studio_prompt_budget(length, output)
        if budget != expected:
            raise ConfigError(
                f"{name}.prompt_budget is {budget} but Studio will enforce {expected} "
                f"for context {length} with {output} output tokens"
            )
        cap = _int(entry["tool_result_cap"], f"{name}.tool_result_cap")
        if not MIN_TOOL_RESULT_CAP <= cap < budget:
            raise ConfigError(
                f"{name}.tool_result_cap must be in [{MIN_TOOL_RESULT_CAP}, {budget}), got {cap}"
            )
        contexts[name] = ContextConfig(name, length, output, budget, cap)
    if contexts["constrained_a"].context_length >= contexts["constrained_b"].context_length:
        raise ConfigError("constrained_a.context_length must be smaller than constrained_b's")

    full_raw = _section(top["full"], "full", ("context_length", "max_output_tokens"))
    largest = contexts["constrained_b"].context_length
    full_length = full_raw["context_length"]
    if full_length is not None:
        # Null means "derive from the longest measured history"; anything else must be a real size.
        full_length = _int(full_length, "full.context_length", minimum = largest + 1)
    full = FullConfig(full_length, _int(full_raw["max_output_tokens"], "full.max_output_tokens"))

    runtime_raw = _section(
        top["runtime"],
        "runtime",
        ("n_parallel", "speculative_type", "enable_thinking", "seed", "temperature"),
    )
    if runtime_raw["n_parallel"] != 1 or isinstance(runtime_raw["n_parallel"], bool):
        raise ConfigError("runtime.n_parallel must be 1: one slot per the plan")
    if runtime_raw["speculative_type"] != "off":
        raise ConfigError("runtime.speculative_type must be 'off'")
    if runtime_raw["enable_thinking"] is not False:
        raise ConfigError("runtime.enable_thinking must be false")
    seed = _int(runtime_raw["seed"], "runtime.seed", minimum = 0)
    temperature = runtime_raw["temperature"]
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
        raise ConfigError("runtime.temperature must be a number >= 0")
    runtime = RuntimeConfig(1, "off", False, seed, float(temperature))

    policies = top["policies"]
    if not isinstance(policies, list) or not policies:
        raise ConfigError("policies must be a non-empty list")
    unknown = [p for p in policies if p not in POLICIES]
    if unknown or len(set(policies)) != len(policies):
        raise ConfigError(f"policies must be distinct names from {', '.join(POLICIES)}")
    if "native" not in policies:
        raise ConfigError("policies must include native: every difference is against Native")

    tuning_raw = _section(
        top["tuning"],
        "tuning",
        ("system_prefix_reserve", "summary_allocations", "summary_thresholds", "recent_turns", "trim_k"),
    )
    smallest_budget = contexts["constrained_a"].prompt_budget
    prefix = _int(tuning_raw["system_prefix_reserve"], "tuning.system_prefix_reserve")
    if prefix >= smallest_budget:
        raise ConfigError(
            f"tuning.system_prefix_reserve {prefix} leaves no room in a {smallest_budget}-token prompt"
        )
    allocations = _candidates(
        tuning_raw["summary_allocations"], "tuning.summary_allocations", lambda v, n: _int(v, n)
    )
    for allocation in allocations:
        if prefix + allocation >= smallest_budget:
            raise ConfigError(
                f"tuning.summary_allocations: {allocation} plus a {prefix}-token prefix leaves no room "
                f"for recent turns in a {smallest_budget}-token prompt"
            )
    thresholds = _candidates(tuning_raw["summary_thresholds"], "tuning.summary_thresholds", _fraction)
    recent = _candidates(tuning_raw["recent_turns"], "tuning.recent_turns", lambda v, n: _int(v, n))

    def _trim_k(value, name):
        if value not in _TRIM_K:
            raise ConfigError(f"{name} entries must be one of {', '.join(_TRIM_K)}")
        return value

    trim_k = _candidates(tuning_raw["trim_k"], "tuning.trim_k", _trim_k)
    tuning = TuningConfig(prefix, allocations, thresholds, recent, trim_k)

    studio_raw = _section(top["studio"], "studio", ("host", "port", "home_dir"))
    host = _loopback(studio_raw["host"])
    port = _int(studio_raw["port"], "studio.port", minimum = 1024)
    home_dir = studio_raw["home_dir"]
    if not isinstance(home_dir, str) or not home_dir or home_dir.startswith("/"):
        raise ConfigError("studio.home_dir must be a relative path inside the experiment directory")
    home = experiment_dir / PurePosixPath(home_dir)
    if ".." in PurePosixPath(home_dir).parts or not _inside(home, experiment_dir) or home == experiment_dir:
        raise ConfigError("studio.home_dir must stay inside the experiment directory")
    studio = StudioConfig(host, port, home)

    return Config(
        experiment_id = experiment_id,
        runtime_root = runtime_root,
        durable_root = durable_root,
        model = model,
        contexts = contexts,
        full = full,
        runtime = runtime,
        policies = tuple(policies),
        tuning = tuning,
        studio = studio,
    )


def load_config(path: str | Path) -> Config:
    """Read YAML (PyYAML, present in Colab) or JSON, then validate."""
    path = Path(path)
    text = path.read_text(encoding = "utf-8")
    if path.suffix == ".json":
        raw = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ConfigError("PyYAML is needed to read a .yaml config; use .json here") from exc
        raw = yaml.safe_load(text)
    return validate_config(raw)


# --- canonical replay -------------------------------------------------------------------

CallLog = Callable[[dict], None]
"""Receives one call-record dict per Studio call (or counted message list)."""


class ReplayError(RuntimeError):
    """A replay call Studio answered with an error; ``record`` is the logged call."""

    def __init__(self, message: str, record: dict):
        super().__init__(message)
        self.record = record


class PolicyRunner(Protocol):
    def observe(self, round_index: int) -> None: ...

    def answer(self, probe: str) -> str: ...


@dataclass(frozen = True)
class ReplayTuning:
    allocation: int
    threshold: float
    recent: int
    k_mode: str


def replay_tuning(tuning: TuningConfig) -> ReplayTuning:
    """The one place a replay picks its tuning: Day 2 smoke takes the first candidate of each
    pair (ruling R6); Day 3 swaps in the tuned winner here."""
    return ReplayTuning(
        allocation = tuning.summary_allocations[0],
        threshold = tuning.summary_thresholds[0],
        recent = tuning.recent_turns[0],
        k_mode = tuning.trim_k[0],
    )


def prepare_case(
    case: Case, ctx: ContextConfig, count_text: TextCounter
) -> tuple[list[dict], dict[str, CappedText]]:
    """Cap the scripted tool results once per (case, context). Every policy, Full included,
    replays the returned messages; the originals are kept for the record, never sent."""
    return cap_source(list(case.source), ctx.tool_result_cap, count_text)


def full_margin(longest_prompt_tokens: int) -> int:
    """Headroom over the longest measured prompt for template drift: max(256, 5%)."""
    return max(256, math.ceil(0.05 * longest_prompt_tokens))


def derive_full_context(longest_prompt_tokens: int, max_output: int) -> int:
    """Full's window: longest prompt + output + margin, rounded up to a multiple of 1,024."""
    total = longest_prompt_tokens + max_output + full_margin(longest_prompt_tokens)
    return -(-total // 1024) * 1024


def full_reuse_key(case: Case) -> Optional[str]:
    """Key under which one Full result serves every context cell, or None. Only tool-free
    cases share one: the tool cap differs per context, so a tool case's capped source does."""
    if any(m.get("role") == "tool" for m in case.source):
        return None
    return f"{case.case_id}/full"


def plan_full_runs(cells: list[tuple[Case, str]]) -> list[dict]:
    """Decide, in order, which (case, context) Full cells run and which reuse an earlier one.

    A tool-free case runs at its first context and every later cell records
    ``"reused_from": "<first context>"``; a tool case always runs, since its capped source
    differs per context.
    """
    first: dict[str, str] = {}
    plan: list[dict] = []
    for case, context in cells:
        key = full_reuse_key(case)
        entry: dict[str, Any] = {"case_id": case.case_id, "context": context}
        if key is not None and key in first:
            entry.update(run = False, reused_from = first[key])
        else:
            entry["run"] = True
            if key is not None:
                first[key] = context
        plan.append(entry)
    return plan


def _wire(messages: list[dict]) -> list[dict]:
    """Canonical -> wire: drop the harness's ``id`` and ``created_at``."""
    return [{k: v for k, v in m.items() if k not in ("id", "created_at")} for m in messages]


def _with_system(case: Case, source: list[dict]) -> list[dict]:
    if not case.system:
        return list(source)
    first = source[0]["created_at"] if source else 0
    return [{"id": "system", "role": "system", "content": case.system, "created_at": first - 1000}, *source]


def _probe_message(probe: str, messages: list[dict]) -> dict:
    last = messages[-1]["created_at"] if messages else 0
    return {"id": "probe", "role": "user", "content": probe, "created_at": last + 1000}


def _call_record(purpose: str, round_index: Optional[int], request: dict, result: StreamResult, elapsed: float) -> dict:
    return {
        "purpose": purpose,
        "round": round_index,
        "request": request,
        "output": result.text,
        "usage": result.usage if result.usage is not None else "unknown",
        "finish_reason": result.finish_reason,
        "context_truncation": result.context_truncation,
        "error": result.error,
        "elapsed_s": round(elapsed, 3),
    }


def _timed(stream: Callable[[dict], StreamResult], payload: dict) -> tuple[StreamResult, float]:
    started = time.monotonic()
    result = stream(payload)
    return result, time.monotonic() - started


class _Rounds:
    """Shared round bookkeeping: rounds are observed once each, in order, then answered."""

    def __init__(self, case: Case, source: list[dict]):
        if len(source) != len(case.source):
            raise ValueError("source must be the case's capped source, message for message")
        self.case = case
        self.source = list(source)
        self.next_round = 0
        self.answered = False
        self.round_records: list[dict] = []

    def _start_round(self, round_index: int) -> int:
        if round_index != self.next_round or round_index >= len(self.case.rounds):
            raise ValueError(f"expected round {self.next_round}, got {round_index}")
        end = self.case.rounds[round_index] + 1
        if self.source[end - 1].get("role") != "user":
            raise ValueError(f"round {round_index} does not point at a user message")
        return end

    def _check_answerable(self) -> None:
        if self.answered:
            raise ValueError("a replay answers once")
        self.answered = True
        if self.next_round != len(self.case.rounds):
            raise ValueError(f"answer before all rounds: {self.next_round} of {len(self.case.rounds)} observed")

    def _continuation_end(self, round_index: int) -> int:
        rounds = self.case.rounds
        return rounds[round_index + 1] if round_index + 1 < len(rounds) else len(self.source)


class NativeReplay(_Rounds):
    """Studio's checkpoint compaction on a saved thread, replaying the scripted source.

    Each round saves the rows through the round's user message, sends the whole visible
    branch, logs the generated text as bookkeeping (it is discarded, never saved), and then
    saves the scripted continuation with the fit Studio reported, or the carried epoch.
    """

    def __init__(
        self,
        client,
        case: Case,
        ctx: ContextConfig,
        config: Config,
        log: CallLog,
        *,
        source: list[dict],
        thread_id: str,
        capture_position: Optional[Callable[[], int]] = None,
    ):
        super().__init__(case, source)
        self.client = client
        self.ctx = ctx
        self.config = config
        self.log = log
        self.thread_id = thread_id
        self.capture_position = capture_position
        self.messages = _with_system(case, self.source)
        self.offset = len(self.messages) - len(self.source)
        self.rows: list[dict] = []
        self.saved = 0  # canonical messages covered by self.rows
        self.previous: Optional[dict] = None  # last saved contextTruncation
        self.created = False

    def _ensure_thread(self) -> None:
        if not self.created:
            self.client.create_thread(
                self.thread_id,
                model_id = self.config.model.repo,
                gguf_variant = self.config.model.gguf_variant,
                title = f"{self.case.case_id} {self.ctx.name}",
            )
            self.created = True

    def _save_through(self, end: int, *, fit: Optional[dict] = None, use_fit: bool = False) -> bool:
        """Append rows for messages[saved:end]; with ``use_fit``, give the assistant rows the
        fit metadata. Returns whether the epoch was carried."""
        parent = self.rows[-1]["id"] if self.rows else None
        new = stored_rows(self.thread_id, self.messages[self.saved : end], parent_id = parent)
        carried = False
        if use_fit and any(row["role"] == "assistant" for row in new):
            custom, carried = fit_metadata(fit, self.previous)
            for row in new:
                if row["role"] == "assistant":
                    row["metadata"] = {"custom": json.loads(json.dumps(custom))}
            self.previous = custom.get("contextTruncation")
        self.rows += new
        self.saved = end
        self.client.put_messages(self.thread_id, self.rows)
        return carried

    def _generate(self, purpose: str, round_index: Optional[int], *, force: bool) -> tuple[StreamResult, dict]:
        messages = wire_messages(self.rows)
        payload = native_completion_payload(
            messages,
            thread_id = self.thread_id,
            user_message_id = self.rows[-1]["id"],
            max_tokens = self.ctx.max_output_tokens,
            seed = self.config.runtime.seed,
            temperature = self.config.runtime.temperature,
            force_compaction = force,
            smoke_tag = "smoke-forced" if force else None,
            studio_tool_history = has_tool_history(messages),
        )
        start = self.capture_position() if self.capture_position else None
        result, elapsed = _timed(self.client.stream_completion, payload)
        end = self.capture_position() if self.capture_position else None
        record = _call_record(purpose, round_index, payload, result, elapsed)
        record["capture"] = {"start": start, "end": end}
        return result, record

    def observe(self, round_index: int) -> None:
        end = self._start_round(round_index) + self.offset
        self._ensure_thread()
        self._save_through(end)
        # Forced compaction exists only for the case tagged for it, on its observation rounds.
        result, record = self._generate("bookkeeping", round_index, force = "smoke-forced" in self.case.tags)
        if result.error:
            self.log(record)
            raise ReplayError(f"native round {round_index} failed: {result.error}", record)
        carried = self._save_through(
            self._continuation_end(round_index) + self.offset, fit = result.context_truncation, use_fit = True
        )
        record["carried"] = carried
        record["saved_truncation"] = self.previous
        self.log(record)
        self.round_records.append(
            {
                "round": round_index,
                "reported_truncation": result.context_truncation,
                "saved_truncation": self.previous,
                "carried": carried,
                "capture": record["capture"],
            }
        )
        self.next_round += 1

    def answer(self, probe: str) -> str:
        self._check_answerable()
        self._ensure_thread()
        self.messages.append(_probe_message(probe, self.messages))
        self._save_through(len(self.messages))
        result, record = self._generate("final", None, force = False)
        self.log(record)
        if result.error:
            raise ReplayError(f"native answer failed: {result.error}", record)
        return result.text


class OfflineReplay(_Rounds):
    """Trim, Mask or Summary over the same capped source, with persistent state.

    Rounds only fit (count calls, evictions, summary calls); the one answer generation is a
    baseline completion: overflow is an error, no thread, no tools. ``CannotFit`` from a fit
    propagates with the state as it stood, for the caller to record as ``cannot_fit``.
    """

    def __init__(
        self,
        case: Case,
        ctx: ContextConfig,
        policy: str,
        count: Counter,
        generate: Callable[[dict], StreamResult],
        log: CallLog,
        tuning: TuningConfig,
        *,
        source: list[dict],
        count_text: TextCounter,
        runtime: RuntimeConfig,
        summary_prompt: Optional[str] = None,
    ):
        super().__init__(case, source)
        if policy not in ("trim", "mask", "summary"):
            raise ValueError(f"OfflineReplay runs trim, mask or summary, not {policy!r}")
        if policy == "summary" and not summary_prompt:
            raise ValueError("summary needs its prompt template")
        self.ctx = ctx
        self.policy = policy
        self.count = count
        self.count_text = count_text
        self.generate = generate
        self.log = log
        self.runtime = runtime
        self.summary_prompt = summary_prompt
        self.tuning = replay_tuning(tuning)
        self.state: Any = {
            "trim": TrimState,
            "mask": lambda: MaskState(masked_ids = set(), trim = TrimState()),
            "summary": SummaryState,
        }[policy]()
        self.messages = _with_system(case, self.source)
        self.offset = len(self.messages) - len(self.source)
        self.round: Optional[int] = None

    def _counted(self, messages: list[dict]) -> int:
        started = time.monotonic()
        tokens = self.count(messages)
        self.log(
            {
                "purpose": "count",
                "round": self.round,
                "request": {"messages": _wire(messages)},
                "output": "",
                "tokens": tokens,
                "usage": "unknown",
                "context_truncation": None,
                "error": None,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
        )
        return tokens

    def _summarize(self, request: list[dict], max_tokens: int) -> tuple[str, dict]:
        payload = baseline_completion_payload(
            request, max_tokens = max_tokens, seed = self.runtime.seed, temperature = self.runtime.temperature
        )
        result, elapsed = _timed(self.generate, payload)
        record = _call_record("summary", self.round, payload, result, elapsed)
        self.log(record)
        if result.error:
            raise ReplayError(f"summary call failed: {result.error}", record)
        return result.text, record

    def _fit(self, messages: list[dict]) -> list[dict]:
        prefix, groups = split_prefix(messages)
        budget = self.ctx.prompt_budget
        t = self.tuning
        if self.policy == "trim":
            return trim_fit(prefix, groups, self.state, budget = budget, count = self._counted, k_mode = t.k_mode)
        if self.policy == "mask":
            return mask_fit(
                prefix, groups, self.state, budget = budget, count = self._counted, keep_recent = t.recent, k_mode = t.k_mode
            )
        return summary_fit(
            prefix,
            groups,
            self.state,
            budget = budget,
            count = self._counted,
            count_text = self.count_text,
            summarize = self._summarize,
            prompt_template = self.summary_prompt,
            allocation = t.allocation,
            threshold = t.threshold,
            recent = t.recent,
        )

    def _state_record(self) -> dict:
        state = self.state
        if self.policy == "trim":
            return {"evicted_groups": state.evicted_groups}
        if self.policy == "mask":
            return {"evicted_groups": state.trim.evicted_groups, "masked_ids": sorted(state.masked_ids)}
        return {"evicted_groups": state.consumed_groups, "summary_calls": len(state.calls)}

    def observe(self, round_index: int) -> None:
        end = self._start_round(round_index) + self.offset
        self.round = round_index
        fitted = self._fit(self.messages[:end])
        self.round_records.append({"round": round_index, "prompt_messages": len(fitted), **self._state_record()})
        self.next_round += 1

    def answer(self, probe: str) -> str:
        self._check_answerable()
        self.round = None
        messages = self.messages + [_probe_message(probe, self.messages)]
        wire = _wire(self._fit(messages))
        payload = baseline_completion_payload(
            wire,
            max_tokens = self.ctx.max_output_tokens,
            seed = self.runtime.seed,
            temperature = self.runtime.temperature,
            studio_tool_history = has_tool_history(wire),
        )
        result, elapsed = _timed(self.generate, payload)
        record = _call_record("final", None, payload, result, elapsed)
        self.log(record)
        if result.error:
            raise ReplayError(f"{self.policy} answer failed: {result.error}", record)
        return result.text


class FullReplay(_Rounds):
    """No compaction: the whole capped source plus the probe in one baseline completion, on a
    model loaded at ``derive_full_context``. Rounds are no-ops."""

    def __init__(self, client, case: Case, config: Config, log: CallLog, *, source: list[dict]):
        super().__init__(case, source)
        self.client = client
        self.config = config
        self.log = log

    def observe(self, round_index: int) -> None:
        self._start_round(round_index)
        self.next_round += 1

    def answer(self, probe: str) -> str:
        self._check_answerable()
        messages = _with_system(self.case, self.source)
        wire = _wire(messages + [_probe_message(probe, messages)])
        payload = baseline_completion_payload(
            wire,
            max_tokens = self.config.full.max_output_tokens,
            seed = self.config.runtime.seed,
            temperature = self.config.runtime.temperature,
            studio_tool_history = has_tool_history(wire),
        )
        result, elapsed = _timed(self.client.stream_completion, payload)
        record = _call_record("final", None, payload, result, elapsed)
        self.log(record)
        if result.error:
            raise ReplayError(f"full answer failed: {result.error}", record)
        return result.text


# --- CLI --------------------------------------------------------------------------------

_LATER = {
    "generate-diagnostics": "Day 3",
    "smoke": "Day 2",
    "run": "Day 3",
    "freeze": "Day 3",
}


# --- append-only logs, durable results, resume and run manifest ---------------------------

FULL_MARGIN_RULE = "max(256, ceil(0.05 * longest)) then round up to 1024"
_SECRET_KEYS = ("authorization", "token", "password", "api_key")
_USAGE_FIELDS = ("prompt_tokens", "completion_tokens")
_ARTIFACT_MARKERS = ("complete.json", "interrupted.json")


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys = True, separators = (",", ":"), ensure_ascii = False, default = str)


def config_hash(config: Config) -> str:
    """sha256 of the Config tree as canonical JSON (Paths become strings).

    Location-only fields (runtime_root, durable_root, the Studio home path) are excluded, so
    resuming from Drive at a different path keeps completed cases valid."""
    tree = dataclasses.asdict(config)
    tree.pop("runtime_root", None)
    tree.pop("durable_root", None)
    tree["studio"].pop("home", None)
    return hashlib.sha256(_canonical(tree).encode("utf-8")).hexdigest()


def _secret_key(key: Any, value: Any) -> bool:
    # Numeric values are counts (``prompt_tokens``, ``max_tokens``), not credentials.
    if value is None or isinstance(value, (bool, int, float)):
        return False
    return any(marker in str(key).lower() for marker in _SECRET_KEYS)


def _redact(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            key: "[redacted]" if _secret_key(key, value) else _redact(value)
            for key, value in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return [_redact(item) for item in obj]
    return obj


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_atomic(path: Path, text: str) -> None:
    """Temp file in the same directory, fsync, then ``os.replace``: readers see all or nothing."""
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding = "utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _attempt_files(directory: Path) -> list[str]:
    return sorted(
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.name not in _ARTIFACT_MARKERS and not path.name.endswith(".tmp")
    )


def _copy_attempt(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, dirs_exist_ok = True, ignore = shutil.ignore_patterns(*_ARTIFACT_MARKERS))


def _verifies(directory: Path, listed: dict) -> bool:
    for name, digest in listed.items():
        path = directory / name
        if not path.is_file() or _sha256_file(path) != digest:
            return False
    return True


class Attempt:
    """One run of a (case, context, policy) cell from its beginning."""

    def __init__(self, store: "ArtifactStore", directory: Path, number: int, identity: dict, hashes: dict):
        self._store = store
        self.dir = directory
        self.number = number
        self._identity = identity
        self._hashes = hashes
        self.thread_id = f"ace-{identity['case']}-{identity['context']}-a{number}-{uuid.uuid4().hex[:8]}"
        self._calls = 0

    def log_call(self, record: dict) -> str:
        """Append one call. The request payload goes to its own file; the line keeps its hash."""
        self._calls += 1
        call_id = f"c{self._calls:04d}"
        row = {k: v for k, v in record.items() if k != "request"}
        identity = {**self._identity, "attempt": self.number, "call_id": call_id}
        clashes = sorted(k for k, v in identity.items() if k in row and row[k] != v)
        if clashes:
            raise ValueError(f"call record overrides identity keys: {clashes}")
        payload = _redact(record.get("request"))
        request_text = json.dumps(payload, sort_keys = True, indent = 1, ensure_ascii = False, default = str)
        request_path = f"requests/{call_id}.json"
        _write_atomic(self.dir / request_path, request_text)
        usage = row.get("usage")
        if not isinstance(usage, dict):
            row["usage"] = "unknown"
            row.setdefault("usage_unknown_reason", "no usage reported by the backend for this call")
        elif not all(_is_count(usage.get(k)) for k in _USAGE_FIELDS):
            missing = [k for k in _USAGE_FIELDS if not _is_count(usage.get(k))]
            row.setdefault("usage_unknown_reason", f"usage lacks integer {', '.join(missing)}")
        row = {**row, **identity}
        row["request_sha256"] = hashlib.sha256(request_text.encode("utf-8")).hexdigest()
        row["request_path"] = request_path
        line = _canonical(_redact(row))
        with open(self.dir / "calls.jsonl", "a", encoding = "utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return call_id

    def save_state(self, obj: Any) -> None:
        _write_atomic(self.dir / "state.json", json.dumps(_redact(obj), sort_keys = True, default = str))

    def complete(self, result: dict) -> None:
        """Durable first, local second; ``complete.json`` exists only after every checksum verified."""
        result = dict(result)
        result.setdefault(
            "cost",
            self._store.cell_cost(self._identity["case"], self._identity["context"], self._identity["policy"]),
        )
        _write_atomic(self.dir / "result.json", json.dumps(_redact(result), sort_keys = True, default = str))
        files = {name: _sha256_file(self.dir / name) for name in _attempt_files(self.dir)}
        manifest = json.dumps({"files": files, "attempt": self.number, **self._hashes}, sort_keys = True)
        durable = self._store.durable_attempt_dir(self.dir)
        if durable is not None:
            if durable.exists():
                raise RuntimeError(f"durable attempt directory already exists, refusing to overwrite: {durable}")
            _copy_attempt(self.dir, durable)
            if not _verifies(durable, files):
                raise RuntimeError(f"durable copy of {self.dir} failed checksum verification")
            _write_atomic(durable / "complete.json", manifest)
        _write_atomic(self.dir / "complete.json", manifest)
        marker = self.dir / "interrupted.json"
        if marker.exists():
            marker.unlink()


class ArtifactStore:
    def __init__(self, experiment_dir: Path, durable_root: Optional[Path], *, experiment_id: Optional[str] = None):
        self.experiment_dir = Path(experiment_dir)
        self.durable_root = Path(durable_root) if durable_root else None
        self.experiment_id = experiment_id or self.experiment_dir.name

    def _cell(self, case_id: str, context: str, policy: str) -> Path:
        return self.experiment_dir / "cases" / case_id / context / policy

    def _durable_cell(self, case_id: str, context: str, policy: str) -> Optional[Path]:
        if self.durable_root is None:
            return None
        return self.durable_root / self.experiment_id / "cases" / case_id / context / policy

    def _attempts(self, case_id: str, context: str, policy: str, *, local_only: bool = False) -> list[tuple[int, Path]]:
        """Attempt dirs from both sides; a number present on both sides resolves to the local one."""
        roots = [self._cell(case_id, context, policy)]
        durable = None if local_only else self._durable_cell(case_id, context, policy)
        if durable is not None:
            roots.append(durable)
        found: dict[int, Path] = {}
        for root in roots:
            for path in root.glob("attempt-*"):
                suffix = path.name[len("attempt-") :]
                if path.is_dir() and suffix.isdigit():
                    found.setdefault(int(suffix), path)
        return sorted(found.items())

    def _all_attempt_dirs(self, case_id: str, context: str, policy: str) -> list[Path]:
        paths = [p for _, p in self._attempts(case_id, context, policy)]
        durable = self._durable_cell(case_id, context, policy)
        if durable is not None:
            paths += [p for p in durable.glob("attempt-*") if p.is_dir() and p not in paths]
        return paths

    def durable_attempt_dir(self, local: Path) -> Optional[Path]:
        if self.durable_root is None:
            return None
        return self.durable_root / self.experiment_id / local.relative_to(self.experiment_dir)

    def begin(
        self, case_id: str, context: str, policy: str, *, case_hash: str, config_hash: str, suite: str = ""
    ) -> Attempt:
        earlier = self._attempts(case_id, context, policy)
        number = earlier[-1][0] + 1 if earlier else 1
        for old, path in self._attempts(case_id, context, policy, local_only = True):
            if not (path / "complete.json").exists():
                _write_atomic(path / "interrupted.json", json.dumps({"attempt": old, "marked_at": time.time()}))
        directory = self._cell(case_id, context, policy) / f"attempt-{number}"
        (directory / "requests").mkdir(parents = True)
        identity = {
            "experiment": self.experiment_id, "suite": suite, "case": case_id,
            "policy": policy, "context": context,
        }
        return Attempt(self, directory, number, identity, {"case_hash": case_hash, "config_hash": config_hash})

    def is_completed(self, case_id: str, context: str, policy: str, *, case_hash: str, config_hash: str) -> bool:
        for path in self._all_attempt_dirs(case_id, context, policy):
            try:
                done = json.loads((path / "complete.json").read_text(encoding = "utf-8"))
                if done["case_hash"] == case_hash and done["config_hash"] == config_hash:
                    if _verifies(path, done["files"]) and "result.json" in done["files"]:
                        return True
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return False

    def cell_cost(self, case_id: str, context: str, policy: str) -> dict:
        """Cost over every attempt, failed ones included. Unknown usage is counted, never zero."""
        cost = {
            "attempts": 0, "calls": 0, "calls_with_unknown_usage": 0, "calls_with_unknown_elapsed": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "elapsed_s": 0.0,
        }
        for _, path in self._attempts(case_id, context, policy):
            cost["attempts"] += 1
            log = path / "calls.jsonl"
            if not log.exists():
                continue
            for line in log.read_text(encoding = "utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                cost["calls"] += 1
                elapsed = row.get("elapsed_s")
                if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
                    cost["elapsed_s"] += float(elapsed)
                else:
                    cost["calls_with_unknown_elapsed"] += 1
                usage = row.get("usage")
                usage = usage if isinstance(usage, dict) else {}
                if not all(_is_count(usage.get(k)) for k in _USAGE_FIELDS):
                    cost["calls_with_unknown_usage"] += 1
                for key in _USAGE_FIELDS:
                    if _is_count(usage.get(key)):
                        cost[key] += usage[key]
        return cost

    def save_originals(self, case_id: str, originals: dict[str, CappedText]) -> Path:
        """Uncapped tool text for the record; lives beside the run, never under the Studio home."""
        path = self.experiment_dir / "originals" / f"{case_id}.json"
        text = json.dumps({k: dataclasses.asdict(v) for k, v in originals.items()}, sort_keys = True, indent = 1)
        _write_atomic(path, text)
        if self.durable_root is not None:
            _write_atomic(self.durable_root / self.experiment_id / "originals" / f"{case_id}.json", text)
        return path


def write_manifest(config: Config, *, commit: str, preflight_dir: Path, cases: dict[str, str]) -> Path:
    tags = {}
    for path in sorted(Path(preflight_dir).glob("*.json")):
        status = json.loads(path.read_text(encoding = "utf-8")).get("status")
        tag = status.get("llama_cpp_installed_tag") if isinstance(status, dict) else None
        if not tag:
            raise ValueError(f"{path.name} has no status.llama_cpp_installed_tag")
        tags[path.name] = tag
    if not tags:
        raise ValueError(f"no preflight reports in {preflight_dir}")
    if len(set(tags.values())) != 1:
        raise ValueError(f"preflight reports disagree on llama_cpp_installed_tag: {tags}")
    manifest = {
        "commit": commit,
        "model": {
            "repo": config.model.repo,
            "gguf_variant": config.model.gguf_variant,
            "revision": config.model.revision,
        },
        "llama_cpp_installed_tag": next(iter(tags.values())),
        "seed": config.runtime.seed,
        "cases": dict(cases),
        "config_hash": config_hash(config),
        "full_margin_rule": FULL_MARGIN_RULE,
    }
    path = config.experiment_dir / "manifest.json"
    sides = [path]
    if config.durable_root is not None:
        sides.append(Path(config.durable_root) / config.experiment_id / "manifest.json")
    existing = next((json.loads(p.read_text(encoding = "utf-8")) for p in sides if p.exists()), None)
    if existing is not None:
        differing = sorted(
            k for k in set(existing) | set(manifest)
            if k != "cases" and existing.get(k) != manifest.get(k)
        )
        old_cases = existing.get("cases", {})
        differing += sorted(
            f"cases.{k}" for k, v in manifest["cases"].items() if k in old_cases and old_cases[k] != v
        )
        if differing:
            raise ValueError(f"manifest already exists and differs in: {', '.join(differing)}")
        manifest["cases"] = {**old_cases, **manifest["cases"]}
        if manifest == existing and all(p.exists() for p in sides):
            return path
    text = json.dumps(manifest, sort_keys = True, indent = 1)
    for side in sides:
        _write_atomic(side, text)
    return path


def _describe(config: Config) -> str:
    lines = [f"experiment {config.experiment_id} -> {config.experiment_dir}"]
    for ctx in config.contexts.values():
        lines.append(
            f"{ctx.name}: context {ctx.context_length}, prompt budget {ctx.prompt_budget}, "
            f"tool cap {ctx.tool_result_cap}"
        )
    full = config.full.context_length or "derive from longest measured history"
    lines.append(f"full: context {full}")
    lines.append(f"policies: {', '.join(config.policies)}")
    lines.append(f"studio home: {config.studio.home}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog = "python -m experiments.auto_compaction.runner")
    sub = parser.add_subparsers(dest = "command", required = True)
    for name in ("validate-config", "preflight", *_LATER):
        command = sub.add_parser(name)
        command.add_argument("--config", required = True)
        if name == "run":
            command.add_argument("--suite", choices = ("diagnostic", "longmemeval"), required = True)
            command.add_argument("--split", choices = ("dev", "heldout"), required = True)
            command.add_argument("--resume", action = "store_true")
        if name == "preflight":
            command.add_argument("--base-url", default = None)
            command.add_argument("--context", choices = CONSTRAINED, default = None)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except (ConfigError, OSError, json.JSONDecodeError) as exc:
        print(f"config rejected: {exc}", file = sys.stderr)
        return 1

    if args.command == "validate-config":
        print(_describe(config))
        return 0
    if args.command == "preflight":
        from experiments.auto_compaction import studio_adapter

        return studio_adapter.preflight_cli(config, base_url = args.base_url, only = args.context)
    print(f"{args.command} is not implemented yet (lands on {_LATER[args.command]})", file = sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
