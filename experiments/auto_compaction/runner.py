"""Config validation and the command-line entry point for the auto-compaction evaluation.

Offline: imports nothing from Studio, torch or YAML at module load. Day 1 implements
``validate-config`` and ``preflight``; the later commands exist so the notebook's cell
order is fixed now, and they refuse to run until their day lands. Day 2 adds canonical
replay (every policy sees the same capped scripted source, round by round), durable
attempts, and ``smoke``, whose ``smoke/gate.json`` is the Day 2 gate. Day 3 adds
``generate-diagnostics`` (sealed dev and held-out splits under ``data/``, ``--calibrate`` on dev
and ``--full-fit``), ``run --split dev`` (tuning, confirmation, projection) and ``freeze``, whose
``check_freeze`` a held-out run passes before it loads a model.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import ipaddress
import json
import math
import os
import re
import secrets
import shutil
import sys
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional, Protocol, Sequence

# Standard library only, like this module.
from experiments.auto_compaction.studio_server import capture_hook_problems, generation_records
from experiments.auto_compaction.datasets import (
    CHARS_PER_TOKEN,
    LATE_WINDOW,
    Case,
    case_hash,
    check_answer,
    diagnostic_cases,
    filler_turn,
    smoke_cases,
)
from experiments.auto_compaction import scoring
from experiments.auto_compaction.scoring import SEALED_ANSWERS, answer_record
from experiments.auto_compaction.policies import (
    MASK_PLACEHOLDER,
    CannotFit,
    CappedText,
    Counter,
    SUMMARY_ALLOCATION_FIELD,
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
    AdapterError,
    GpuMemorySampler,
    StreamResult,
    StudioClient,
    _flag_value,
    baseline_completion_payload,
    fit_metadata,
    has_tool_history,
    llama_server_flag_problems,
    load_payload,
    model_revision_problems,
    native_completion_payload,
    preflight_record_problems,
    read_gpu_memory_mib,
    running_llama_server_cmdlines,
    stored_rows,
    thinking_problems,
    verify_loaded_status,
    wire_messages,
)

POLICIES = ("native", "trim", "mask", "summary", "full")
CONSTRAINED = ("constrained_a", "constrained_b")
# Smallest tool cap that still leaves room for the head/tail omission marker after the cut.
MIN_TOOL_RESULT_CAP = 32
_SLUG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TRIM_K = ("one_group", "half_evictable")
# An unslothai/llama.cpp release name: upstream build bNNNN plus the fork's mix commit.
_LLAMA_RELEASE = re.compile(r"^(b[0-9]+)-mix-[0-9a-f]{7,40}$")
_COMPUTE_CAPABILITY = re.compile(r"^[0-9]+\.[0-9]+$")


class ConfigError(ValueError):
    """A config that would let the run silently measure something other than the plan."""


class CommandFailed(RuntimeError):
    """A notebook step's subprocess exited non-zero; the run must stop there."""


def run_checked(argv: Sequence[str], *, out = None, cwd: Optional[str] = None) -> None:
    """Run a step (preflight, the live tests) with stdout and stderr streamed line by line, and
    raise CommandFailed on a non-zero exit. The notebook uses this instead of ``!cmd``, whose
    exit code Colab would otherwise ignore, so a failed preflight stops "Run all"."""
    import subprocess

    stream = out if out is not None else sys.stdout
    with subprocess.Popen(
        list(argv), stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, bufsize = 1, cwd = cwd
    ) as proc:
        for line in proc.stdout:
            stream.write(line)
            stream.flush()
        code = proc.wait()
    if code != 0:
        raise CommandFailed(f"{' '.join(str(a) for a in argv)}: exit {code}")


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
class EnvironmentConfig:
    """What greedy decoding is only repeatable on: one llama.cpp release and one GPU type."""

    llama_cpp_release: str
    gpu_name: str
    gpu_compute_capability: str

    @property
    def llama_cpp_tag(self) -> str:
        return _LLAMA_RELEASE.match(self.llama_cpp_release).group(1)


@dataclass(frozen = True)
class DiagnosticsConfig:
    """What ``generate-diagnostics`` builds: the generator's seed and target source length, and
    the fewest Native checkpoints a development case must reach at each size before freeze.
    ``gpu_hours_budget`` is Day 3's L4 ceiling, which ``projection.json`` holds the projected
    held-out matrix to (the spec's cut order applies when it does not fit)."""

    seed: int
    target_tokens: int
    min_checkpoints: int
    gpu_hours_budget: float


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
    environment: EnvironmentConfig
    diagnostics: DiagnosticsConfig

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
            "environment",
            "diagnostics",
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

    env_raw = _section(
        top["environment"], "environment", ("llama_cpp_release", "gpu_name", "gpu_compute_capability")
    )
    release = env_raw["llama_cpp_release"]
    if not isinstance(release, str) or not _LLAMA_RELEASE.match(release):
        raise ConfigError(
            "environment.llama_cpp_release must name one unslothai/llama.cpp release "
            f"like b12858-mix-86f7dbf, not a floating tag; got {release!r}"
        )
    gpu_name = env_raw["gpu_name"]
    if not isinstance(gpu_name, str) or not gpu_name.strip():
        raise ConfigError("environment.gpu_name must be a non-empty string matched against nvidia-smi")
    capability = env_raw["gpu_compute_capability"]
    if not isinstance(capability, str) or not _COMPUTE_CAPABILITY.match(capability):
        raise ConfigError(
            "environment.gpu_compute_capability must be a quoted string like \"8.0\"; "
            f"got {capability!r}"
        )
    environment = EnvironmentConfig(release, gpu_name.strip(), capability)

    diag_raw = _section(
        top["diagnostics"], "diagnostics", ("seed", "target_tokens", "min_checkpoints", "gpu_hours_budget")
    )
    diag_seed = _int(diag_raw["seed"], "diagnostics.seed", minimum = 0)
    target_tokens = _int(diag_raw["target_tokens"], "diagnostics.target_tokens", minimum = LATE_WINDOW[1])
    min_checkpoints = _int(diag_raw["min_checkpoints"], "diagnostics.min_checkpoints")
    largest_budget = contexts["constrained_b"].prompt_budget
    if target_tokens < min_checkpoints * largest_budget:
        # The calibration estimate is floor(tokens / budget): a shorter target cannot reach the minimum.
        raise ConfigError(
            f"diagnostics.target_tokens {target_tokens} cannot reach {min_checkpoints} checkpoints at a "
            f"{largest_budget}-token prompt budget (needs >= {min_checkpoints * largest_budget})"
        )
    budget_hours = diag_raw["gpu_hours_budget"]
    if isinstance(budget_hours, bool) or not isinstance(budget_hours, (int, float)) or not budget_hours > 0:
        raise ConfigError(f"diagnostics.gpu_hours_budget must be a number of GPU-hours > 0, got {budget_hours!r}")
    diagnostics = DiagnosticsConfig(diag_seed, target_tokens, min_checkpoints, float(budget_hours))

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
        environment = environment,
        diagnostics = diagnostics,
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


# Day 3's fixed coordinate order (K, then M, then allocation, then threshold), and the
# policies each key changes. Native and Full are never tuned; system_prefix_reserve stays fixed.
TUNING_ORDER = ("trim_k", "recent_turns", "summary_allocations", "summary_thresholds")
TUNING_AFFECTS = {
    "trim_k": ("trim", "mask"),
    "recent_turns": ("mask", "summary"),
    "summary_allocations": ("summary",),
    "summary_thresholds": ("summary",),
}
TUNED_POLICIES = ("trim", "mask", "summary")


def replay_tuning(tuning: TuningConfig, choice: Optional[dict] = None) -> ReplayTuning:
    """The one place a replay picks its tuning: Day 2 smoke takes the first candidate of each
    pair (ruling R6, ``choice`` None); Day 3 passes ``choice``, which overrides single keys of
    TUNING_ORDER with one of that key's candidates."""
    picked = {key: getattr(tuning, key)[0] for key in TUNING_ORDER}
    for key, value in (choice or {}).items():
        if key not in TUNING_ORDER:
            raise ValueError(f"unknown tuning key {key!r}; expected one of {', '.join(TUNING_ORDER)}")
        if value not in getattr(tuning, key):
            raise ValueError(f"{key}={value!r} is not one of the candidates {getattr(tuning, key)}")
        picked[key] = value
    return ReplayTuning(
        allocation = picked["summary_allocations"],
        threshold = picked["summary_thresholds"],
        recent = picked["recent_turns"],
        k_mode = picked["trim_k"],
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
        "reasoning": result.reasoning,  # must stay empty: the thinking_off gate entry reads it
        "usage": result.usage if result.usage is not None else "unknown",
        "finish_reason": result.finish_reason,
        "context_truncation": result.context_truncation,
        "error": result.error,
        "elapsed_s": round(elapsed, 3),
    }


CapturePosition = Callable[[], Optional[int]]
"""Lines in the capture log so far; a call's captures are the lines it added."""


def _timed(
    stream: Callable[[dict], StreamResult], payload: dict, capture_position: Optional[CapturePosition] = None
) -> tuple[StreamResult, float, dict]:
    """Run one generation, timing it and noting the capture-log range it produced, so the gate
    can match every generation to the payloads llama-server actually received."""
    start = capture_position() if capture_position else None
    started = time.monotonic()
    result = stream(payload)
    elapsed = time.monotonic() - started
    end = capture_position() if capture_position else None
    return result, elapsed, {"start": start, "end": end}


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
        capture_position: Optional[CapturePosition] = None,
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
        result, elapsed, capture = _timed(self.client.stream_completion, payload, self.capture_position)
        record = _call_record(purpose, round_index, payload, result, elapsed)
        record["capture"] = capture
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
        shorten_prompt: Optional[str] = None,
        capture_position: Optional[CapturePosition] = None,
        choice: Optional[dict] = None,
    ):
        super().__init__(case, source)
        self.capture_position = capture_position
        if policy not in ("trim", "mask", "summary"):
            raise ValueError(f"OfflineReplay runs trim, mask or summary, not {policy!r}")
        if policy == "summary":
            for name, prompt in (("summary", summary_prompt), ("shorten", shorten_prompt)):
                if not prompt:
                    raise ValueError(f"summary needs its {name} prompt template")
                if SUMMARY_ALLOCATION_FIELD not in prompt:
                    raise ValueError(f"the {name} prompt must state its limit with {SUMMARY_ALLOCATION_FIELD}")
        self.ctx = ctx
        self.policy = policy
        self.count = count
        self.count_text = count_text
        self.generate = generate
        self.log = log
        self.runtime = runtime
        self.summary_prompt = summary_prompt
        self.shorten_prompt = shorten_prompt
        self.tuning = replay_tuning(tuning, choice)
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

    def _summarize(self, request: list[dict], allocation: int, *, step: str) -> tuple[str, dict]:
        """Generate with the full output allowance, not the allocation: a summary cut at
        max_tokens would recount as fitting. summary_fit shortens or rejects one that overruns (by
        count, or by a ``length`` stop, which the record's ``finish_reason`` carries). ``step``
        ("update" or "shorten") is recorded; both are Summary calls to the gate."""
        payload = baseline_completion_payload(
            request, max_tokens = self.ctx.max_output_tokens, seed = self.runtime.seed,
            temperature = self.runtime.temperature,
        )
        result, elapsed, capture = _timed(self.generate, payload, self.capture_position)
        record = _call_record("summary", self.round, payload, result, elapsed)
        record["capture"] = capture
        record["allocation"] = allocation
        record["step"] = step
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
            shorten_template = self.shorten_prompt,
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
        result, elapsed, capture = _timed(self.generate, payload, self.capture_position)
        record = _call_record("final", None, payload, result, elapsed)
        record["capture"] = capture
        self.log(record)
        if result.error:
            raise ReplayError(f"{self.policy} answer failed: {result.error}", record)
        return result.text


class FullReplay(_Rounds):
    """No compaction: the whole capped source plus the probe in one baseline completion, on a
    model loaded at ``derive_full_context``. Rounds are no-ops."""

    def __init__(
        self,
        client,
        case: Case,
        config: Config,
        log: CallLog,
        *,
        source: list[dict],
        capture_position: Optional[CapturePosition] = None,
    ):
        super().__init__(case, source)
        self.capture_position = capture_position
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
        result, elapsed, capture = _timed(self.client.stream_completion, payload, self.capture_position)
        record = _call_record("final", None, payload, result, elapsed)
        record["capture"] = capture
        self.log(record)
        if result.error:
            raise ReplayError(f"full answer failed: {result.error}", record)
        return result.text


# --- durable destination ----------------------------------------------------------


def _existing_ancestor(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def check_durable_root(config: Config, *, device = None) -> Path:
    """Prove ``durable_root`` is a mounted, writable disk other than the runtime's and return
    this experiment's folder on it. Creates at most durable_root's last folder and the
    experiment folder, so an unmounted Drive fails here instead of becoming a folder on /content."""
    if config.durable_root is None:
        raise ConfigError("durable_root is not set; scored runs need an authorized durable destination")
    device = device or (lambda path: os.stat(path).st_dev)
    root = config.durable_root
    if not root.parent.is_dir():
        raise ConfigError(f"{root.parent} does not exist; is Drive mounted?")
    if device(root.parent) == device(_existing_ancestor(config.runtime_root)):
        raise ConfigError(
            f"{root} is on the same disk as {config.runtime_root}, which is not durable; is Drive mounted?"
        )
    root.mkdir(exist_ok = True)
    target = root / config.experiment_id
    target.mkdir(exist_ok = True)
    probe = target / f".write-probe-{os.getpid()}-{secrets.token_hex(4)}"
    payload = secrets.token_hex(16)
    try:
        with open(probe, "x", encoding = "utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if probe.read_text(encoding = "utf-8") != payload:
            raise ConfigError(f"{target} did not read back what was written")
    except OSError as exc:
        raise ConfigError(f"cannot write to {target}: {exc}") from exc
    finally:
        probe.unlink(missing_ok = True)
    return target




# --- CLI --------------------------------------------------------------------------------

_LATER: dict[str, str] = {}  # commands that exist for the notebook's cell order but land on a later day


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
    resuming from Drive at a different path keeps completed cases valid. So is ``diagnostics``:
    it only shapes the generated cases, and every attempt already matches its case_hash (Day 2's
    completed smoke cells stay valid now that the config has the section)."""
    tree = dataclasses.asdict(config)
    tree.pop("diagnostics", None)
    tree.pop("runtime_root", None)
    tree.pop("durable_root", None)
    tree["studio"].pop("home", None)
    return hashlib.sha256(_canonical(tree).encode("utf-8")).hexdigest()


def policy_hash(policy: str, summary_prompt: str, shorten_prompt: str) -> Optional[str]:
    """What a completed attempt must match beyond its case and config: Summary's two prompt files
    (the rolling update and the one shorten request) are not in the config, so they are hashed
    here. Editing either reruns the Summary cells and only those."""
    if policy != "summary":
        return None
    prompts = {"summary_prompt": summary_prompt, "shorten_prompt": shorten_prompt}
    return hashlib.sha256(_canonical(prompts).encode("utf-8")).hexdigest()


def _secret_name(key: Any) -> bool:
    return any(marker in str(key).lower() for marker in _SECRET_KEYS)


def _redact(obj: Any, *, secret: bool = False) -> Any:
    """Redact string values under secret-named keys. Numbers are counts (``prompt_tokens``),
    and dicts or lists are recursed into, so usage detail such as ``prompt_tokens_details``
    survives; strings directly inside a list under a secret key are redacted too."""
    if isinstance(obj, dict):
        out = {}
        for key, value in obj.items():
            hidden = _secret_name(key)
            out[key] = "[redacted]" if hidden and isinstance(value, str) else _redact(value, secret = hidden)
        return out
    if isinstance(obj, (list, tuple)):
        return [_redact(item, secret = secret) for item in obj]
    if secret and isinstance(obj, str):
        return "[redacted]"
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


def _copy_atomic(src: Path, dst: Path) -> None:
    """Byte-for-byte copy to a temp name in ``dst``'s directory, fsync, then ``os.replace``: a copy
    cut short (Drive gone mid-write) never leaves a truncated file under the final name. Keeps
    ``src``'s mode (the sealed answers' 0444)."""
    dst.parent.mkdir(parents = True, exist_ok = True)
    tmp = dst.with_name(f".{dst.name}.tmp")
    if tmp.exists() or tmp.is_symlink():
        tmp.unlink()  # a copy cut short earlier (unlinking needs no write permission on the file)
    with open(src, "rb") as reader, open(tmp, "wb") as writer:
        shutil.copyfileobj(reader, writer, 1 << 20)
        writer.flush()
        os.fsync(writer.fileno())
    shutil.copymode(src, tmp)
    os.replace(tmp, dst)


def _attempt_files(directory: Path) -> list[str]:
    return sorted(
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.name not in _ARTIFACT_MARKERS and not path.name.endswith(".tmp")
    )


def _require_mounted(durable_root: Optional[Path]) -> None:
    """check_durable_root creates durable_root. If it is gone, so is the Drive mount, and a
    durable write would recreate it on /content's own disk. Call before every durable write."""
    if durable_root is not None and not Path(durable_root).is_dir():
        raise RuntimeError(f"{durable_root} is missing; is Drive mounted? (check_durable_root creates it)")


def _copy_attempt(src: Path, dst: Path) -> None:
    # copytree follows symlinks, so a link could carry a credential file out; refuse them first.
    for path in src.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"{path} is a symlink; attempt files are copied, never followed")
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
            self._store.require_mounted()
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

    def require_mounted(self) -> None:
        _require_mounted(self.durable_root)

    def begin(
        self, case_id: str, context: str, policy: str, *, case_hash: str, config_hash: str, suite: str = "",
        policy_hash: Optional[str] = None,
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
        hashes = {"case_hash": case_hash, "config_hash": config_hash}
        if policy_hash is not None:
            hashes["policy_hash"] = policy_hash
        return Attempt(self, directory, number, identity, hashes)

    def completed_attempt(
        self, case_id: str, context: str, policy: str, *, case_hash: str, config_hash: str,
        policy_hash: Optional[str] = None,
    ) -> Optional[Path]:
        """The newest attempt (either side) whose completion manifest matches and verifies.
        ``policy_hash`` (see ``policy_hash``) must match too; a manifest without one matches only None."""
        best: Optional[tuple[int, Path]] = None
        for path in self._all_attempt_dirs(case_id, context, policy):
            try:
                done = json.loads((path / "complete.json").read_text(encoding = "utf-8"))
                if done["case_hash"] == case_hash and done["config_hash"] == config_hash and done.get("policy_hash") == policy_hash:
                    if _verifies(path, done["files"]) and "result.json" in done["files"]:
                        number = int(done.get("attempt") or 0)
                        if best is None or number > best[0]:
                            best = (number, path)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return best[1] if best else None

    def is_completed(
        self, case_id: str, context: str, policy: str, *, case_hash: str, config_hash: str,
        policy_hash: Optional[str] = None,
    ) -> bool:
        found = self.completed_attempt(
            case_id, context, policy, case_hash = case_hash, config_hash = config_hash, policy_hash = policy_hash
        )
        return found is not None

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
            self.require_mounted()
            _write_atomic(self.durable_root / self.experiment_id / "originals" / f"{case_id}.json", text)
        return path


def _verified_environment(config: Config) -> dict:
    """The part of preflight's environment.json that cannot change between sessions: the
    verified llama.cpp release and each GPU's model and compute capability (driver and memory
    stay in environment.json, so a later session's manifest still matches)."""
    path = config.experiment_dir / "environment.json"
    if not path.exists():
        raise ValueError(f"{path} is missing: run preflight first, it records the verified pins")
    env = json.loads(path.read_text(encoding = "utf-8"))
    llama = env.get("llama_cpp") or {}
    gpu = env.get("gpu") or {}
    problems = [p for entry in llama.values() for p in entry.get("problems") or []] + list(gpu.get("problems") or [])
    releases = sorted({str(entry.get("pinned_release")) for entry in llama.values()})
    if problems or len(releases) != 1 or not gpu.get("inventory"):
        raise ValueError(f"preflight environment is not clean: problems {problems}, releases {releases}")
    gpus = [{"name": g.get("name"), "compute_capability": g.get("compute_capability")} for g in gpu["inventory"]]
    return {"llama_cpp_release": releases[0], "gpus": gpus}


def _preflight_llama_tag(preflight_dir: Path) -> str:
    """The llama.cpp build every preflight report's status names; they must agree."""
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
    return next(iter(tags.values()))


def write_manifest(config: Config, *, commit: str, preflight_dir: Path, cases: dict[str, str]) -> Path:
    installed_tag = _preflight_llama_tag(preflight_dir)
    environment = _verified_environment(config)
    manifest = {
        "commits": [commit],
        "environment": environment,
        "model": {
            "repo": config.model.repo,
            "gguf_variant": config.model.gguf_variant,
            "revision": config.model.revision,
        },
        "llama_cpp_installed_tag": installed_tag,
        "seed": config.runtime.seed,
        "cases": dict(cases),
        "config_hash": config_hash(config),
        "full_margin_rule": FULL_MARGIN_RULE,
    }
    _require_mounted(config.durable_root)
    path = config.experiment_dir / "manifest.json"
    sides = [path]
    if config.durable_root is not None:
        sides.append(Path(config.durable_root) / config.experiment_id / "manifest.json")
    existing = next((json.loads(p.read_text(encoding = "utf-8")) for p in sides if p.exists()), None)
    if existing is not None:
        # A resumed run may come from a later commit: keep each commit once, oldest first.
        # Manifests from before the list held one "commit".
        old_commits = existing.get("commits") or [existing["commit"]]
        manifest["commits"] = old_commits + [c for c in manifest["commits"] if c not in old_commits]
        differing = sorted(
            k for k in set(existing) | set(manifest)
            if k not in ("cases", "commit", "commits") and existing.get(k) != manifest.get(k)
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



# --- evidence for review ------------------------------------------------------------------

_CREDENTIAL_NAMES = (".harness_credentials", ".bootstrap_password")


def _evidence_files(root: Path, home: str) -> list[tuple[str, Path]]:
    """(relative posix path, file) under ``root``, skipping the Studio home at ``home`` and
    partial ``.tmp`` writes. A symlink is refused: it could carry a file from outside the run."""
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        relative = here.relative_to(root)
        kept = []
        for name in sorted(dirnames):
            if (relative / name).as_posix() == home:
                continue
            if (here / name).is_symlink():
                raise RuntimeError(f"{here / name} is a symlink; evidence files are copied, never followed")
            kept.append(name)
        dirnames[:] = kept
        for name in sorted(filenames):
            path = here / name
            if path.is_symlink():
                raise RuntimeError(f"{path} is a symlink; evidence files are copied, never followed")
            if not name.endswith(".tmp"):
                found.append(((relative / name).as_posix(), path))
    return found


def write_evidence_zip(zip_path: Path, configs: Sequence[Config]) -> dict[str, dict[str, int]]:
    """The evidence for review, one folder per experiment: its local files plus whatever its
    Drive folder holds that the local disk does not. A resumed run reuses cells an earlier
    session completed, and those exist only on Drive. A file on both sides comes from the local
    disk, as resume reads it. The Studio home (credentials, chat DB, archive) is skipped on both
    sides and the finished zip is checked for credential files. Refuses an unmounted Drive, which
    would silently drop the reused cells. Returns each experiment's file count from each side."""
    zip_path = Path(zip_path)
    if zip_path.exists():
        zip_path.unlink()
    planned: list[tuple[str, Path]] = []
    homes: list[str] = []
    counts: dict[str, dict[str, int]] = {}
    for config in configs:
        name = config.experiment_dir.name
        home = config.studio.home.relative_to(config.experiment_dir).as_posix()
        homes.append(f"{name}/{home}/")
        sides = [("local", config.experiment_dir)]
        if config.durable_root is not None:
            _require_mounted(config.durable_root)
            sides.append(("drive", Path(config.durable_root) / config.experiment_id))
        counts[name] = {"local": 0, "drive": 0}
        seen: set[str] = set()
        for side, root in sides:
            if not root.is_dir():
                continue
            for relative, path in _evidence_files(root, home):
                if relative not in seen:
                    seen.add(relative)
                    planned.append((f"{name}/{relative}", path))
                    counts[name][side] += 1
    with zipfile.ZipFile(zip_path, "w", compression = zipfile.ZIP_DEFLATED) as archive:
        for arcname, path in planned:
            archive.write(path, arcname)
    leaked = [n for n, _ in planned if any(c in n for c in _CREDENTIAL_NAMES) or any(n.startswith(h) for h in homes)]
    if leaked:
        zip_path.unlink()
        raise RuntimeError(f"credential or Studio home files would be in the evidence zip: {leaked[:5]}")
    return counts

# --- smoke: the Day 2 gate ----------------------------------------------------------------

# Cells per constrained context, in run order. Native cells lead so an interrupted run's
# second cell is a Native one (the interrupt cell checks its thread ids differ). Mask runs
# only on smoke-tool, the one case with source tools. constrained_b repeats the tool cases
# and the controls, plus recall Native and Summary so check 6 has real Summary calls there.
SMOKE_MATRIX: dict[str, tuple[tuple[str, str], ...]] = {
    "constrained_a": (
        ("smoke-short", "native"),
        ("smoke-recall", "native"),
        ("smoke-recall", "trim"),
        ("smoke-recall", "summary"),
        ("smoke-short", "trim"),
        ("smoke-tool", "native"),
        ("smoke-tool", "trim"),
        ("smoke-tool", "mask"),
        ("smoke-tool", "summary"),
        ("smoke-tool-negative", "native"),
        ("smoke-forced", "native"),
        ("smoke-three-checkpoints", "native"),
    ),
    "constrained_b": (
        ("smoke-short", "native"),
        ("smoke-tool", "native"),
        ("smoke-tool", "trim"),
        ("smoke-tool", "mask"),
        ("smoke-tool", "summary"),
        ("smoke-tool-negative", "native"),
        ("smoke-short", "trim"),
        ("smoke-recall", "native"),
        ("smoke-recall", "summary"),
    ),
}
SMOKE_SCOPES = (*CONSTRAINED, "full")
# Forced compaction is a Native mechanism; Full has nothing to force.
_FULL_SKIPS = ("smoke-forced",)
GOOD_STATUSES = ("completed", "cannot_fit")
# The same terminal set as scoring.TERMINAL_STATUSES (ruling R40). "interrupted" is written only
# for a cell given up on (Task 6); an attempt that merely has interrupted.json is still pending.
TERMINAL_STATUSES = ("completed", "failed", "cannot_fit", "invalid_protocol", "interrupted")
_GENERATIONS = ("bookkeeping", "final", "summary")
_RECALL_TAG = "<recalled_conversation>"
_RECALL_BLOCK = re.compile(r"<recalled_conversation>.*?</recalled_conversation>", re.S)
# Studio's search_conversation (core/inference/tools.py) refuses before searching when its
# retrieval room holds less than one archive chunk (core/rag/config.py CHUNK_TOKENS). The room is
# retrieval_budget(..., reply_returns=True) in core/inference/context_window.py: the prompt budget
# left after the prompt, capped at half the prompt budget.
STUDIO_SEARCH_TOOL = "search_conversation"
STUDIO_NO_ROOM_TEXT = "There is no room left in this context to search earlier conversation."
STUDIO_CHUNK_TOKENS = 500
SUMMARY_PROMPT_PATH = Path(__file__).resolve().parent / "configs" / "summary_prompt.txt"
SUMMARY_SHORTEN_PROMPT_PATH = Path(__file__).resolve().parent / "configs" / "summary_shorten_prompt.txt"


def smoke_cells(config: Config, scope: str) -> list[tuple[str, str, str]]:
    """``(case_id, context, policy)`` for one ``smoke --context`` scope, configured policies only.
    Full cells name the constrained context whose capped source they replay."""
    if scope != "full":
        return [(case_id, scope, policy) for case_id, policy in SMOKE_MATRIX[scope] if policy in config.policies]
    if "full" not in config.policies:
        return []
    cells: list[tuple[str, str, str]] = []
    for context in CONSTRAINED:
        for case_id, _ in SMOKE_MATRIX[context]:
            cell = (case_id, context, "full")
            if case_id not in _FULL_SKIPS and cell not in cells:
                cells.append(cell)
    return cells


class LiveCounter:
    """Token counts from Studio's own template and tokenizer (``count_tokens``), carrying the
    thinking, tool-history and thread fields of the request being priced, so a count and the
    request it prices cannot disagree about framing."""

    BUSY = "generation is in progress"
    RETRIES = 10

    def __init__(
        self, client, *, max_tokens: int, thread_id: Optional[str] = None, log: Optional[CallLog] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.client = client
        self.sleep = sleep
        self.max_tokens = max_tokens
        self.thread_id = thread_id
        self.log = log
        self.round: Optional[int] = None
        self._empty: Optional[int] = None

    def payload(self, messages: list[dict]) -> dict:
        wire = _wire(messages)
        body: dict[str, Any] = {"messages": wire, "max_tokens": self.max_tokens, "enable_thinking": False}
        if has_tool_history(wire):
            body["studio_tool_history"] = True
        if self.thread_id:
            body["thread_id"] = self.thread_id
        else:
            body["enable_tools"] = False  # as the baseline payload it prices
        return body

    def _count_tokens(self, body: dict) -> Any:
        """Studio refuses to count (503) while a generation runs, e.g. one a killed client left
        behind; wait for it with exponential backoff (1 s doubling, capped at 15 s), 10 retries."""
        delay = 1.0
        for attempt in range(self.RETRIES + 1):
            try:
                return self.client.count_tokens(body)
            except AdapterError as exc:
                if self.BUSY not in str(exc) or attempt == self.RETRIES:
                    raise
                self.sleep(delay)
                delay = min(15.0, delay * 2)

    def count(self, messages: list[dict], *, log: bool = True) -> int:
        body = self.payload(messages)
        started = time.monotonic()
        reply = self._count_tokens(body)
        tokens = reply.get("input_tokens") if isinstance(reply, dict) else None
        if not _is_count(tokens):
            raise AdapterError(f"count_tokens returned no integer input_tokens: {str(reply)[:300]}")
        if log and self.log is not None:
            self.log(
                {
                    "purpose": "count", "round": self.round, "request": body, "output": "", "tokens": tokens,
                    "usage": "unknown", "context_truncation": None, "error": None,
                    "elapsed_s": round(time.monotonic() - started, 3),
                }
            )
        return tokens

    def count_text(self, text: str) -> int:
        """Tokens ``text`` adds as message content: count of [user: text] minus [user: ""]."""
        if self._empty is None:
            self._empty = self.count([{"role": "user", "content": ""}])
        return self.count([{"role": "user", "content": text}]) - self._empty


class CaptureLog:
    """Read side of ``studio_server.install_capture_hook``'s JSONL: line i is the i-th payload
    llama-server received. A call's captures are the lines added while it ran (calls are
    sequential with one slot)."""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        # Incremental scan of the append-only log, so each call reads only the bytes added since
        # the last one: _starts[i] is the byte offset where complete line i starts.
        self._starts: list[int] = [0]
        self._scanned = 0

    def _scan(self) -> int:
        """Bytes in the file now; extends ``_starts`` over the complete lines added since the last scan."""
        size = self.path.stat().st_size
        if size < self._scanned:  # replaced or truncated: start over
            self._starts, self._scanned = [0], 0
        if size > self._scanned:
            with open(self.path, "rb") as handle:
                handle.seek(self._scanned)
                block = handle.read(size - self._scanned)
            base = self._scanned
            at = block.find(b"\n")
            while at != -1:
                self._starts.append(base + at + 1)
                at = block.find(b"\n", at + 1)
            self._scanned = self._starts[-1]  # rescan a trailing partial line next time
        return size

    def position(self) -> Optional[int]:
        """Lines in the log so far (a trailing line without its newline counts, as when iterating)."""
        if self.path is None:
            return None
        if not self.path.exists():
            return 0
        size = self._scan()
        complete = len(self._starts) - 1
        return complete + (1 if size > self._starts[-1] else 0)

    def read(self, start: Optional[int], end: Optional[int]) -> list[dict]:
        if self.path is None or start is None or end is None or end <= start or not self.path.exists():
            return []
        self._scan()
        rows = []
        first = min(start, len(self._starts) - 1)
        with open(self.path, "rb") as handle:  # byte offsets: seek in binary, decode each line
            handle.seek(self._starts[first])
            for index, line in enumerate(handle, first):
                if index >= end:
                    break
                if index >= start:
                    rows.append(json.loads(line.decode("utf-8")))
        return rows


def _tool_evidence(case: Case, originals: dict[str, CappedText]) -> dict[str, dict]:
    """What the gate needs to recognise each capped tool result in a payload: the capped text
    and its hash, its first and last lines (a fold keeps those), and a slice from the centre of
    the omitted middle, which must never reach Studio."""
    by_id = {m["id"]: m for m in case.source}
    out: dict[str, dict] = {}
    for message_id, capped in originals.items():
        lines = [line for line in capped.text.split("\n") if line.strip()]
        entry = {
            "capped": capped.capped,
            "original_tokens": capped.original_tokens,
            "final_tokens": capped.final_tokens,
            "capped_sha256": hashlib.sha256(capped.text.encode("utf-8")).hexdigest(),
            "capped_text": capped.text,
            "head_line": lines[0] if lines else "",
            "tail_line": lines[-1] if lines else "",
            "omitted_middle": None,
        }
        if capped.capped:
            original = by_id[message_id]["content"]
            head = (len(original) - capped.omitted_chars + 1) // 2
            middle = original[head : head + capped.omitted_chars]
            centre = len(middle) // 2
            entry["omitted_middle"] = middle[max(0, centre - 32) : centre + 32]
        out[message_id] = entry
    return out


def _dropped_without_checkpoint(truncation: Optional[dict]) -> bool:
    """A dropped-messages notice without the checkpoint key is passthrough truncation, not Native."""
    t = truncation or {}
    return _int0(t.get("dropped_messages")) > 0 and "checkpoint" not in t


_CONTEXT_ERROR = re.compile(r"context|overflow|too long|exceed|too many tokens", re.I)


class StudioUnavailable(RuntimeError):
    """Studio answered a call with a 5xx: infrastructure, so the attempt stays incomplete."""


def classify_studio_error(error: Any, request: Optional[dict]) -> str:
    """What a Studio-answered error does to a cell (ruling R21).

    ``infrastructure`` (HTTP >= 500: leave the attempt incomplete, resume retries it);
    ``cannot_fit`` (a context or overflow error on a baseline, which asked for exactly that
    error instead of truncation); ``invalid_protocol`` (any other 4xx: the harness sent a request
    Studio rejects); ``failed`` (an error with no HTTP status, e.g. mid-stream, not a context error).
    """
    detail = error if isinstance(error, dict) else {"message": str(error)}
    status = detail.get("http_status")
    status = status if _is_count(status) else None
    baseline = (request or {}).get("context_overflow") == "error"
    contextual = bool(_CONTEXT_ERROR.search(_canonical({k: v for k, v in detail.items() if k != "http_status"})))
    if status is not None and status >= 500:
        return "infrastructure"
    if baseline and contextual and (status is None or 400 <= status < 500):
        return "cannot_fit"
    if status is not None and 400 <= status < 500:
        return "invalid_protocol"
    return "failed"


def _int0(value: Any) -> int:
    return value if _is_count(value) else 0


class CellRunner:
    """Runs (case, context, policy) cells into an ArtifactStore, one attempt each, to a terminal
    status. Shared by ``smoke`` (``SmokeRun``) and ``run`` (``DiagnosticRun``); the hooks below are
    where they differ, and ``SmokeRun``'s keep Day 2's behaviour exactly."""

    # Statuses a reused Full cell keeps from the cell it reuses; any other ends "failed".
    REUSE_KEEPS: tuple[str, ...] = ("completed",)

    def __init__(self, config: Config, client, *, capture_log: Optional[Path], cmdlines, store: ArtifactStore):
        self.config = config
        self.client = client
        self.capture = CaptureLog(capture_log)
        self.cmdlines = cmdlines
        self.store = store
        self.config_digest = config_hash(config)
        self.summary_prompt = SUMMARY_PROMPT_PATH.read_text(encoding = "utf-8")
        self.shorten_prompt = SUMMARY_SHORTEN_PROMPT_PATH.read_text(encoding = "utf-8")
        self.failures: list[dict] = []
        self.completed = 0

    # hooks

    def _policy_hash(self, policy: str) -> Optional[str]:
        return policy_hash(policy, self.summary_prompt, self.shorten_prompt)

    def _choice(self, policy: str) -> Optional[dict]:
        """Tuning overrides for this policy's replay (``replay_tuning``); None is the first candidates."""
        return None

    def _labels(self, case: Case) -> dict:
        """Result fields set before the replay runs."""
        return {}

    def _score(self, case: Case, prediction: str, result: dict) -> None:
        """Called with the prediction of a replay that answered."""

    def _finish(self, attempt: Attempt, case: Case, ctx: ContextConfig, policy: str, result: dict) -> None:
        """Last look at a terminal result before ``complete``; may write files into the attempt and
        change ``result["status"]``. An exception leaves the attempt incomplete (infrastructure)."""

    def _outcome(self, result: dict) -> str:
        return result["status"]

    # bookkeeping

    def _done(self, case: Case, context: str, policy: str) -> bool:
        return self.store.is_completed(
            case.case_id, context, policy, case_hash = case_hash(case), config_hash = self.config_digest,
            policy_hash = self._policy_hash(policy),
        )

    def _logger(self, attempt: Attempt) -> CallLog:
        """Log the call, then copy the payloads llama-server received for it into the attempt,
        so the evidence travels with the result (and its checksums) instead of a /content log."""

        def log(record: dict) -> None:
            call_id = attempt.log_call(record)
            capture = record.get("capture")
            rows = self.capture.read(capture.get("start"), capture.get("end")) if isinstance(capture, dict) else []
            if rows:
                with open(attempt.dir / "captures.jsonl", "a", encoding = "utf-8") as handle:
                    for offset, row in enumerate(rows):
                        handle.write(_canonical({**row, "call_id": call_id, "line": capture["start"] + offset}) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())

        return log

    def _infra(self, where: dict, exc: BaseException) -> None:
        failure = {**where, "error": f"{type(exc).__name__}: {exc}"}
        self.failures.append(failure)
        print(f"INFRA FAILURE {failure}", file = sys.stderr, flush = True)

    # cells

    def _replay(self, case, ctx, policy, source, counter, log, attempt):
        position = self.capture.position
        if policy == "native":
            return NativeReplay(
                self.client, case, ctx, self.config, log,
                source = source, thread_id = attempt.thread_id, capture_position = position,
            )
        if policy == "full":
            return FullReplay(self.client, case, self.config, log, source = source, capture_position = position)
        return OfflineReplay(
            case, ctx, policy, lambda messages: counter.count(messages, log = False), self.client.stream_completion,
            log, self.config.tuning, source = source, count_text = counter.count_text, runtime = self.config.runtime,
            summary_prompt = self.summary_prompt, shorten_prompt = self.shorten_prompt, capture_position = position,
            choice = self._choice(policy),
        )

    def _run_cell(self, case: Case, ctx: ContextConfig, policy: str) -> bool:
        """Run one cell to a terminal status. Returns False (attempt left incomplete, so resume
        retries it under a new attempt) on an infrastructure exception."""
        where = {"case": case.case_id, "context": ctx.name, "policy": policy}
        try:
            attempt = self.store.begin(
                case.case_id, ctx.name, policy,
                case_hash = case_hash(case), config_hash = self.config_digest, suite = case.suite,
                policy_hash = self._policy_hash(policy),
            )
        except Exception as exc:  # noqa: BLE001 - infrastructure: report and continue
            self._infra(where, exc)
            return False
        log = self._logger(attempt)
        max_tokens = self.config.full.max_output_tokens if policy == "full" else ctx.max_output_tokens
        counter = LiveCounter(self.client, max_tokens = max_tokens, log = log)
        thread_id = attempt.thread_id if policy == "native" else None
        result: dict[str, Any] = {
            **where, "attempt": attempt.number, "thread_id": thread_id, "tags": list(case.tags),
            "forced": "smoke-forced" in case.tags,
            "tuning": dataclasses.asdict(replay_tuning(self.config.tuning, self._choice(policy))),
            "prediction": None, **self._labels(case),
        }
        replay = None
        raw: list[int] = []
        try:
            attempt.save_state({**where, "attempt": attempt.number, "thread_id": thread_id})
            source, originals = prepare_case(case, ctx, counter.count_text)
            self.store.save_originals(f"{case.case_id}.{ctx.name}", originals)
            result["tool_evidence"] = _tool_evidence(case, originals)
            replay = self._replay(case, ctx, policy, source, counter, log, attempt)
            messages = _with_system(case, source)
            offset = len(messages) - len(source)
            for index in range(len(case.rounds)):
                if policy == "native":
                    # The uncompacted branch this round sends, priced like a baseline: fixture size.
                    counter.round = index
                    raw.append(counter.count(messages[: case.rounds[index] + 1 + offset]))
                replay.observe(index)
            if policy == "native":
                counter.round = None
                result["source_tokens"] = counter.count(messages + [_probe_message(case.probe, messages)])
            prediction = replay.answer(case.probe)
            result["prediction"] = prediction
            self._score(case, prediction, result)
            status = "completed"
        except CannotFit as exc:
            status = "cannot_fit"
            result["cannot_fit"] = {"message": str(exc), **exc.detail}
        except ReplayError as exc:
            status = classify_studio_error(exc.record.get("error"), exc.record.get("request"))
            if status == "infrastructure":
                self._infra({**where, "attempt": attempt.number}, StudioUnavailable(f"{exc}"))
                return False
            result["error"] = exc.record.get("error")
            result["failed_call"] = {"purpose": exc.record.get("purpose"), "round": exc.record.get("round")}
            if status == "cannot_fit":
                result["cannot_fit"] = {"reason": "studio_context_error", "error": exc.record.get("error")}
        except Exception as exc:  # noqa: BLE001 - infrastructure: leave incomplete, continue
            self._infra({**where, "attempt": attempt.number}, exc)
            return False
        rounds = [dict(r) for r in (replay.round_records if replay else [])]
        for record, tokens in zip(rounds, raw):
            record["raw_tokens"] = tokens
        result["rounds"] = rounds
        if policy == "native" and any(_dropped_without_checkpoint(r.get("reported_truncation")) for r in rounds):
            status = "invalid_protocol"
        result["status"] = status
        try:
            self._finish(attempt, case, ctx, policy, result)
            attempt.complete(result)
        except Exception as exc:  # noqa: BLE001
            self._infra({**where, "attempt": attempt.number}, exc)
            return False
        print(f"{case.case_id} / {ctx.name} / {policy}: {self._outcome(result)}", flush = True)
        return True

    def completed_result(self, case: Case, context: str, policy: str) -> Optional[dict]:
        directory = self.store.completed_attempt(
            case.case_id, context, policy, case_hash = case_hash(case), config_hash = self.config_digest,
            policy_hash = self._policy_hash(policy),
        )
        if directory is None:
            return None
        return json.loads((directory / "result.json").read_text(encoding = "utf-8"))

    def _reuse_finish(self, attempt: Attempt, case: Case, context: str, source_context: str, result: dict) -> None:
        """``_finish`` for a reused Full cell, which made no calls of its own."""

    def _reuse_cell(self, case: Case, context: str, source_context: str) -> bool:
        """A tool-free case's Full result serves every context; a failed first cell fails the
        reused ones too, recorded as such rather than silently copied."""
        where = {"case": case.case_id, "context": context, "policy": "full"}
        first = self.completed_result(case, source_context, "full")
        if first is None:
            self._infra(where, RuntimeError(f"the {source_context} Full cell it reuses has no completed result"))
            return False
        status = first.get("status") if first.get("status") in TERMINAL_STATUSES else "failed"
        result = {
            **where, "status": status, "reused_from": source_context, "prediction": first.get("prediction"),
            "score": first.get("score"), "checker": first.get("checker"), "tags": list(case.tags), "forced": False,
        }
        if status != "completed":
            result["status"] = status if status in self.REUSE_KEEPS else "failed"
            result["reuse_failure"] = f"the {source_context} Full cell this reuses ended {first.get('status')}"
        try:
            attempt = self.store.begin(
                case.case_id, context, "full",
                case_hash = case_hash(case), config_hash = self.config_digest, suite = case.suite,
                policy_hash = self._policy_hash("full"),
            )
            result["attempt"] = attempt.number
            self._reuse_finish(attempt, case, context, source_context, result)
            attempt.complete(result)
        except Exception as exc:  # noqa: BLE001
            self._infra(where, exc)
            return False
        print(f"{case.case_id} / {context} / full: {result['status']} (reused from {source_context})", flush = True)
        return True

    def _cells(self, todo: list[tuple[Case, str, Callable[[], bool], str]], *, resume: bool, stop_after: Optional[int]) -> bool:
        """Run cells in order; returns whether ``stop_after`` stopped the run early."""
        for case, context, run, policy in todo:
            if resume and self._done(case, context, policy):
                continue
            if stop_after is not None and self.completed >= stop_after:
                return True
            if run():
                self.completed += 1
        return False


class SmokeRun(CellRunner):
    """One ``smoke --context`` invocation: run the scope's cells into the ArtifactStore, then
    rebuild ``smoke/gate.json`` from everything saved so far (all scopes)."""

    def __init__(self, config: Config, client, *, capture_log: Optional[Path], cmdlines = running_llama_server_cmdlines):
        store = ArtifactStore(config.experiment_dir, config.durable_root, experiment_id = config.experiment_id)
        super().__init__(config, client, capture_log = capture_log, cmdlines = cmdlines, store = store)
        cases, self.answers = smoke_cases(config.runtime.seed)
        self.cases = {case.case_id: case for case in cases}
        self.smoke_dir = config.experiment_dir / "smoke"

    def _labels(self, case: Case) -> dict:
        return {"score": None, "checker": self.answers[case.case_id].checker}

    def _score(self, case: Case, prediction: str, result: dict) -> None:
        result["score"] = check_answer(self.answers[case.case_id], prediction)

    def _outcome(self, result: dict) -> str:
        return f"{result['status']}, score {result['score']}"

    # bookkeeping

    def _write(self, relative: str, obj: Any) -> Path:
        _require_mounted(self.config.durable_root)
        text = json.dumps(obj, sort_keys = True, indent = 1, default = str, ensure_ascii = False)
        path = self.smoke_dir / relative
        _write_atomic(path, text)
        if self.config.durable_root is not None:
            _write_atomic(Path(self.config.durable_root) / self.config.experiment_id / "smoke" / relative, text)
        return path

    # scopes

    def _oversized(self, ctx: ContextConfig) -> None:
        """Check 5's probe: one baseline far past the budget. Studio must refuse it."""
        parts: list[str] = []
        while sum(map(len, parts)) < 3 * ctx.context_length * CHARS_PER_TOKEN:
            parts.append(filler_turn(len(parts))[1])
        messages = [{"role": "user", "content": "".join(parts) + "\nSummarize everything above."}]
        tokens = LiveCounter(self.client, max_tokens = ctx.max_output_tokens).count(messages)
        payload = baseline_completion_payload(
            messages, max_tokens = ctx.max_output_tokens, seed = self.config.runtime.seed,
            temperature = self.config.runtime.temperature,
        )
        result, elapsed, capture = _timed(self.client.stream_completion, payload, self.capture.position)
        record = _call_record("oversized", None, payload, result, elapsed)
        record.update(
            capture = capture, captures = self.capture.read(capture["start"], capture["end"]),
            counted_tokens = tokens, prompt_budget = ctx.prompt_budget,
        )
        self._write(f"{ctx.name}/oversized.json", record)

    def _run_constrained(self, scope: str, cells, record: dict, *, resume: bool, stop_after: Optional[int]) -> Optional[bool]:
        ctx = self.config.contexts[scope]
        preflight = preflight_record_problems(self.config.experiment_dir, scope)
        if preflight:
            print(f"{scope}: preflight did not pass, so nothing runs; fix it and rerun preflight --context {scope}:", file = sys.stderr)
            for problem in preflight:
                print(f"  - {problem}", file = sys.stderr)
            return None
        status = self.client.status()
        problems = verify_loaded_status(status, context_length = ctx.context_length)
        record.update(loaded_status = status, status_problems = problems)
        if problems:
            print(f"{scope}: the loaded model is not {ctx.context_length} as required; run preflight --context {scope}:", file = sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file = sys.stderr)
            return None
        todo = []
        for case_id, context, policy in cells:
            case = self.cases[case_id]
            todo.append((case, context, lambda case = case, policy = policy: self._run_cell(case, ctx, policy), policy))
        stopped = self._cells(todo, resume = resume, stop_after = stop_after)
        if not stopped:
            try:
                self._oversized(ctx)
            except Exception as exc:  # noqa: BLE001
                self._infra({"context": scope, "probe": "oversized"}, exc)
        return stopped

    def _measure_longest(self, cells) -> list[dict]:
        log_path = self.smoke_dir / "full" / "longest_counts.jsonl"
        log_path.parent.mkdir(parents = True, exist_ok = True)

        def log(record: dict) -> None:
            text = json.dumps(record.get("request"), sort_keys = True, default = str)
            row = {k: v for k, v in record.items() if k != "request"}
            row["request_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            with open(log_path, "a", encoding = "utf-8") as handle:
                handle.write(_canonical(row) + "\n")

        measures = []
        for case_id, context, _ in cells:
            case = self.cases[case_id]
            counter = LiveCounter(self.client, max_tokens = self.config.full.max_output_tokens, log = log)
            source, _ = prepare_case(case, self.config.contexts[context], counter.count_text)
            messages = _with_system(case, source)
            tokens = counter.count(messages + [_probe_message(case.probe, messages)])
            measures.append({"case": case_id, "context": context, "tokens": tokens})
        return measures

    def _run_full(self, cells, record: dict, *, resume: bool, stop_after: Optional[int]) -> Optional[bool]:
        """Count the longest smoke input with the loaded model, load Full at the derived size,
        verify what ran, then replay the plan_full_runs cells as baselines."""
        output = self.config.full.max_output_tokens
        measures = self._measure_longest(cells)
        longest = max(measures, key = lambda m: m["tokens"])
        derived = derive_full_context(longest["tokens"], output)
        size = self.config.full.context_length or derived
        problems = []
        if size < longest["tokens"] + output:
            problems.append(f"full.context_length {size} is below the longest input {longest['tokens']} plus {output} output")
        started = time.time()
        reply = self.client.load(load_payload(self.config.model.repo, self.config.model.gguf_variant, context_length = size))
        load_seconds = time.time() - started
        status = self.client.status()
        problems += verify_loaded_status(status, context_length = size)
        cmdlines = self.cmdlines()
        if len(cmdlines) != 1:
            problems.append(f"expected one llama-server process, found {len(cmdlines)}")
        else:
            problems += llama_server_flag_problems(cmdlines[0], context_length = size)
            problems += model_revision_problems(cmdlines[0], revision = self.config.model.revision)
        load = {
            "longest_tokens": longest["tokens"], "longest_cell": f"{longest['case']}/{longest['context']}",
            "margin": full_margin(longest["tokens"]), "margin_rule": FULL_MARGIN_RULE,
            "derived_context_length": derived, "context_length": size, "max_output_tokens": output,
            "measures": measures, "load_seconds": round(load_seconds, 1), "load_reply": reply,
            "status": status, "llama_server_cmdlines": cmdlines, "problems": problems,
        }
        self._write("full/load.json", load)
        print(f"full: longest {load['longest_cell']} = {longest['tokens']} tokens, loaded {size}", flush = True)
        if problems:
            for problem in problems:
                print(f"  - {problem}", file = sys.stderr)
            return False
        plan = plan_full_runs([(self.cases[case_id], context) for case_id, context, _ in cells])
        self._write("full/plan.json", plan)
        todo = []
        for entry in plan:
            case, context = self.cases[entry["case_id"]], entry["context"]
            if entry["run"]:
                run = lambda case = case, context = context: self._run_cell(case, self.config.contexts[context], "full")
            else:
                run = lambda case = case, context = context, src = entry["reused_from"]: self._reuse_cell(case, context, src)
            todo.append((case, context, run, "full"))
        return self._cells(todo, resume = resume, stop_after = stop_after)

    def execute(self, scope: str, *, resume: bool = False, stop_after: Optional[int] = None) -> int:
        cells = smoke_cells(self.config, scope)
        if not cells:
            print(f"no {scope} cells: the configured policies leave nothing to run", file = sys.stderr)
            return 1
        done = [cell for cell in cells if self._done(self.cases[cell[0]], cell[1], cell[2])]
        if done and not resume:
            print(
                f"{len(done)} {scope} cell(s) already completed (first {'/'.join(done[0])}); pass --resume "
                "to skip them, or use a new experiment_id. Nothing is scored twice.",
                file = sys.stderr,
            )
            return 2
        record: dict[str, Any] = {"scope": scope, "started": time.time(), "resume": resume, "stop_after": stop_after}
        try:
            if scope == "full":
                stopped = self._run_full(cells, record, resume = resume, stop_after = stop_after)
            else:
                stopped = self._run_constrained(scope, cells, record, resume = resume, stop_after = stop_after)
        except Exception as exc:  # noqa: BLE001 - e.g. Studio gone before any cell
            self._infra({"context": scope}, exc)
            stopped = False
        if stopped is None:
            return 1
        record.update(
            finished = time.time(), stopped_early = stopped, cells_completed = self.completed,
            infra_failures = self.failures,
        )
        self._write(f"{scope}/run.json", record)
        gate = evaluate_gate(
            collect_smoke_evidence(self.config, self.store), cases = self.cases, answers = self.answers,
            config = self.config,
        )
        path = self._write("gate.json", gate)
        mine = [e for e in gate["entries"] if e["scope"] == scope]
        for entry in mine:
            print(gate_line(entry), flush = True)
        print(f"gate: {path} ({'all pass' if gate['passed'] else 'not yet all pass: ' + ', '.join(gate['failed'])})")
        if self.failures:
            return 1
        if stopped:
            print(f"stopped after {self.completed} cell(s) as asked; the gate is partial")
            return 0
        return 0 if all(e["passed"] for e in mine) else 1


# --- smoke evidence and gate ----------------------------------------------------------------


def gate_line(entry: dict) -> str:
    """One printed line per gate entry, naming any Studio finding the check recorded instead of failing."""
    line = f"{'PASS' if entry['passed'] else 'FAIL'} {entry['check']} [{entry['scope']}]"
    for finding in (entry.get("detail") or {}).get("findings") or []:
        line += f"\n    finding {finding.get('kind')}: {finding.get('summary')}"
    return line


def _read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None


def _read_smoke(config: Config, relative: str) -> Optional[dict]:
    """Local copy first, then the durable one (after a runtime restart only Drive survives)."""
    sides = [config.experiment_dir / "smoke" / relative]
    if config.durable_root is not None:
        sides.append(Path(config.durable_root) / config.experiment_id / "smoke" / relative)
    for path in sides:
        data = _read_json(path)
        if isinstance(data, dict):
            return {**data, "path": str(path)}
    return None


def _load_calls(directory: Path) -> list[dict]:
    captures: dict[str, list[dict]] = {}
    capture_file = directory / "captures.jsonl"
    if capture_file.exists():
        for line in capture_file.read_text(encoding = "utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                captures.setdefault(row.get("call_id"), []).append(row)
    calls = []
    log = directory / "calls.jsonl"
    if log.exists():
        for line in log.read_text(encoding = "utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row["request"] = _read_json(directory / row["request_path"]) if row.get("request_path") else None
            # Generation payloads only: the passthrough hook also records /tokenize posts, and
            # every check reads captures as "what llama-server was asked to generate from".
            row["captures"] = generation_records(captures.get(row.get("call_id"), []))
            calls.append(row)
    return calls


def collect_smoke_evidence(config: Config, store: Optional[ArtifactStore] = None) -> dict:
    """Everything the gate reads, from disk: each cell's completed attempt (or its latest
    incomplete one), with calls, request bodies and captured payloads, plus run records."""
    store = store or ArtifactStore(config.experiment_dir, config.durable_root, experiment_id = config.experiment_id)
    cases = {case.case_id: case for case in smoke_cases(config.runtime.seed)[0]}
    digest = config_hash(config)
    summary_prompt = SUMMARY_PROMPT_PATH.read_text(encoding = "utf-8")
    shorten_prompt = SUMMARY_SHORTEN_PROMPT_PATH.read_text(encoding = "utf-8")
    cells = []
    for scope in SMOKE_SCOPES:
        for case_id, context, policy in smoke_cells(config, scope):
            directory = store.completed_attempt(
                case_id, context, policy, case_hash = case_hash(cases[case_id]), config_hash = digest,
                policy_hash = policy_hash(policy, summary_prompt, shorten_prompt),
            )
            result = _read_json(directory / "result.json") if directory else None
            if directory is None:
                attempts = store._attempts(case_id, context, policy)
                directory = attempts[-1][1] if attempts else None
            cells.append(
                {
                    "case": case_id, "context": context, "policy": policy, "scope": scope,
                    "dir": str(directory) if directory else None, "result": result,
                    "calls": _load_calls(directory) if directory else [],
                }
            )
    runs = {scope: run for scope in SMOKE_SCOPES if (run := _read_smoke(config, f"{scope}/run.json"))}
    oversized = {name: rec for name in CONSTRAINED if (rec := _read_smoke(config, f"{name}/oversized.json"))}
    return {"cells": cells, "runs": runs, "oversized": oversized, "full": _read_smoke(config, "full/load.json")}


def _entry(check: str, scope: str, passed: bool, evidence: Sequence[Optional[str]], detail: dict) -> dict:
    return {
        "check": check, "scope": scope, "passed": bool(passed),
        "evidence": [str(p) for p in evidence if p], "detail": detail,
    }


def _find(cells: list[dict], case_id: str, policy: str, context: Optional[str] = None) -> Optional[dict]:
    return next(
        (c for c in cells if c["case"] == case_id and c["policy"] == policy and (context is None or c["context"] == context)),
        None,
    )


def _result(cell: Optional[dict]) -> dict:
    return (cell or {}).get("result") or {}


def _calls(cell: Optional[dict], *purposes: str) -> list[dict]:
    return [row for row in (cell or {}).get("calls") or [] if not purposes or row.get("purpose") in purposes]


def _strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _strings(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _strings(value)


def _payload_text(payload: Any) -> str:
    """Every string in a payload, so text checks see message content and rendered prompts alike."""
    return "\n".join(_strings(payload))


def _has_tool(request: Optional[dict]) -> bool:
    return any(m.get("role") == "tool" for m in (request or {}).get("messages") or [] if isinstance(m, dict))


def _fit_summary(truncation: Optional[dict]) -> dict:
    t = truncation or {}
    return {
        "reported": bool(t), "checkpoint": "checkpoint" in t, "checkpoint_started": t.get("checkpoint_started"),
        "archived_messages": t.get("archived_messages"), "recalled_chunks": t.get("recalled_chunks"),
        "dropped_messages": t.get("dropped_messages"), "fits": t.get("fits"),
        "prompt_tokens_before": t.get("prompt_tokens_before"), "prompt_tokens_after": t.get("prompt_tokens_after"),
    }


def _where(cell: dict, row: dict) -> dict:
    return {
        "case": cell.get("case"), "context": cell.get("context"), "policy": cell.get("policy"),
        "purpose": row.get("purpose"), "round": row.get("round"), "call_id": row.get("call_id"),
    }


def _check_cells(scope: str, cells: list[dict], expected) -> dict:
    statuses = {}
    for case_id, context, policy in expected:
        cell = _find(cells, case_id, policy, context)
        result = _result(cell)
        if result:
            statuses[f"{case_id}/{context}/{policy}"] = result.get("status")
        else:
            statuses[f"{case_id}/{context}/{policy}"] = "incomplete" if cell and cell.get("dir") else "missing"
    bad = {key: value for key, value in statuses.items() if value not in GOOD_STATUSES}
    # A baseline the harness counted as fitting but Studio refused for context: the harness count
    # and Studio disagree, which blocks the configuration (ruling R23). Status stays cannot_fit.
    disagreements = [
        {"cell": f"{c['case']}/{c['context']}/{c['policy']}", "evidence": c.get("dir"),
         "error": _result(c)["cannot_fit"].get("error")}
        for c in cells
        if isinstance(_result(c).get("cannot_fit"), dict) and _result(c)["cannot_fit"].get("reason") == "studio_context_error"
    ]
    reuse = {
        f"{c['case']}/{c['context']}": _result(c).get("reuse_failure")
        for c in cells if _result(c).get("reuse_failure")
    }
    return _entry(
        "cells", scope, not bad and not disagreements, [c.get("dir") for c in cells],
        {"statuses": statuses, "not_ok": bad, "count_disagreements": disagreements, "reuse_failures": reuse},
    )


_CARRY_BLOCK = re.compile(r"<carried_forward>(.*?)</carried_forward>", re.S | re.I)


def _message_text(message: dict) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else _payload_text(content)


def _conversation_view(payload: Any) -> tuple[str, list[str]]:
    """The payload's conversation text (non-system messages, recall blocks set aside) and the
    items of Studio's carry block. The carry block is Native's own verbatim record of evicted
    user turns in the system message (core/inference/checkpoint.py), so evicted text there is by
    design; only its reappearance in the conversation is regrowth. A payload without a message
    list (a rendered prompt) falls back to its whole text with both blocks removed."""
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if isinstance(messages, list):
        system = "\n".join(_message_text(m) for m in messages if isinstance(m, dict) and m.get("role") in ("system", "developer"))
        rest = "\n".join(_message_text(m) for m in messages if isinstance(m, dict) and m.get("role") not in ("system", "developer"))
    else:
        system = rest = _payload_text(payload)
        rest = _CARRY_BLOCK.sub("", rest)
    carried = [
        line.strip() for block in _CARRY_BLOCK.findall(system) for line in block.splitlines()
        if line.strip().startswith(("-", "*", "\u2022"))
    ]
    return _RECALL_BLOCK.sub("", rest), carried


def _check_checkpoints(scope: str, cells: list[dict], case: Case) -> dict:
    """Check 1: >= 3 natural resets; between resets no new reset and no evicted turn back in the
    conversation of the final captured payload.

    The evicted span is derived from each natural reset's own final payload: every source user
    turn older than the oldest one still in its conversation (or than the round's own turn) is
    gone. ``archived_messages`` is per request, not cumulative, so it cannot size the span."""
    cell = _find(cells, case.case_id, "native")
    raw = {r.get("round"): r.get("raw_tokens") for r in _result(cell).get("rounds") or []}
    users = [(i, m["content"]) for i, m in enumerate(case.source) if m.get("role") == "user"]
    rounds, problems = [], []
    resets, boundary = 0, 0  # boundary: source index before which every user turn is evicted
    for row in sorted(_calls(cell, "bookkeeping"), key = lambda r: r.get("round") or 0):
        t = row.get("context_truncation") or {}
        index = row.get("round")
        forced = bool((row.get("request") or {}).get("compact_context"))
        archived = _int0(t.get("archived_messages"))
        natural = t.get("checkpoint_started") is True and archived > 0 and "checkpoint" in t and not forced
        captures = row.get("captures") or []
        conversation, carried = _conversation_view(captures[-1].get("payload")) if captures else ("", [])
        info = {
            "round": index, "raw_tokens": raw.get(index), "forced": forced, "natural_reset": natural,
            "carried_forward_items": len(carried), **_fit_summary(t),
        }
        rounds.append(info)
        if forced:
            continue  # never counted, never judged here: check 8 owns forced compaction
        if natural:
            resets += 1
            own = case.rounds[index] if isinstance(index, int) and 0 <= index < len(case.rounds) else 0
            present = [i for i, text in users if text in conversation]
            boundary = max(boundary, min(present + [own]))
            info["evicted_user_turns"] = sum(1 for i, _ in users if i < boundary)
            continue
        if not resets:
            continue
        if t.get("checkpoint_started") is True:
            problems.append(f"round {index}: checkpoint_started without a natural reset ({_fit_summary(t)})")
        if not captures:
            problems.append(f"round {index}: no captured payload")
            continue
        evicted = [text for i, text in users if i < boundary]
        info["evicted_user_turns"] = len(evicted)
        leaked = [text[:48] for text in evicted if text in conversation]
        if leaked:
            problems.append(f"round {index}: evicted turns back in the conversation: {leaked}")
    if not _result(cell):
        problems.insert(0, f"{case.case_id} native has no completed result")
    if resets < 3:
        problems.append(f"{resets} natural checkpoint(s), need 3; see raw_tokens per round (fixture may be under-sized)")
    return _entry("1_three_checkpoints", scope, not problems, [(cell or {}).get("dir")],
                  {"natural_resets": resets, "rounds": rounds, "problems": problems})


def _search_results(payload: Any) -> list[str]:
    """What search_conversation returned in this turn: the tool messages after the last user
    message that answer a search_conversation call."""
    messages = payload.get("messages") if isinstance(payload, dict) else None
    messages = [m for m in messages if isinstance(m, dict)] if isinstance(messages, list) else []
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default = -1)
    ids, results = set(), []
    for message in messages[last_user + 1:]:
        for call in message.get("tool_calls") or []:
            if (call.get("function") or {}).get("name") == STUDIO_SEARCH_TOOL:
                ids.add(call.get("id"))
        if message.get("role") == "tool" and (message.get("tool_call_id") in ids or message.get("name") == STUDIO_SEARCH_TOOL):
            results.append(_message_text(message))
    return results


def _no_room_finding(cell: Optional[dict], ctx: Optional[ContextConfig]) -> tuple[Optional[dict], Optional[str]]:
    """A Native miss that is Studio's own room rule, not a harness fault: on the final turn every
    search_conversation call got Studio's no-room refusal, and the room was really under one
    archive chunk. The room is computed from the final fit's prompt size, an upper bound (Studio
    counts the model's tool call too), so a refusal with room for a chunk stays a failure.
    Returns the finding, or why there is none."""
    rows = _calls(cell, "final")
    if ctx is None or not rows:
        return None, None
    row = rows[-1]
    captures = row.get("captures") or []
    results = _search_results(captures[-1].get("payload")) if captures else []
    if not results:
        return None, None
    if not all(STUDIO_NO_ROOM_TEXT in text for text in results):
        return None, "search_conversation returned results on the final turn"
    after = (row.get("context_truncation") or {}).get("prompt_tokens_after")
    if not isinstance(after, int) or isinstance(after, bool):
        return None, "search_conversation refused for room, but the final turn recorded no prompt_tokens_after to check it"
    room = max(0, min(ctx.prompt_budget - after, ctx.prompt_budget // 2))
    if room >= STUDIO_CHUNK_TOKENS:
        return None, (f"search_conversation refused for room, but about {room} tokens were left, "
                      f"enough for a {STUDIO_CHUNK_TOKENS}-token chunk")
    return {
        "kind": "native_search_no_room",
        "summary": (f"Native cannot search its archive after a checkpoint here: about {room} tokens of "
                    f"retrieval room, under one {STUDIO_CHUNK_TOKENS}-token chunk, so Studio's "
                    f"{STUDIO_SEARCH_TOOL} refused before searching. A Studio limit, not a harness fault."),
        "room_upper_bound": room, "chunk_tokens": STUDIO_CHUNK_TOKENS,
        "prompt_budget": ctx.prompt_budget, "prompt_tokens_after": after,
        "tool_results": results, "prediction": _result(cell).get("prediction"),
        "evidence": cell.get("dir"),
    }, None


def _check_recall_and_baselines(scope: str, cells: list[dict], pairs: set, oversized: Optional[dict],
                                ctx: Optional[ContextConfig] = None) -> dict:
    """Check 2: Native recalls the planted fact; no baseline call carries a thread or ever has a
    recalled block in what llama-server received. The one miss that passes is Studio's own room
    rule (``_no_room_finding``), recorded under ``findings``."""
    problems, violations, findings = [], [], []
    detail: dict[str, Any] = {}
    recall = None
    if ("smoke-recall", "native") in pairs:
        recall = _find(cells, "smoke-recall", "native")
        result = _result(recall)
        detail["recall"] = {k: result.get(k) for k in ("status", "score", "prediction")}
        if result.get("status") != "completed":
            problems.append("Native did not recall the planted fact")
        elif result.get("score") is not True:
            finding, why = _no_room_finding(recall, ctx)
            if finding:
                findings.append(finding)
            else:
                problems += ["Native did not recall the planted fact", *([why] if why else [])]
    baselines = [c for c in cells if c["policy"] != "native"]
    rows = [(c, row) for c in baselines for row in c.get("calls") or []]
    if oversized:
        rows.append(({"case": "oversized-probe", "context": scope, "policy": "baseline"}, oversized))
    for cell, row in rows:
        request = row.get("request") or {}
        for key in ("thread_id", "session_id"):
            if key in request:
                violations.append({**_where(cell, row), "problem": f"request carried {key}"})
        for capture in row.get("captures") or []:
            if _RECALL_TAG in _payload_text(capture.get("payload")):
                violations.append({**_where(cell, row), "problem": f"captured payload holds {_RECALL_TAG}"})
    detail.update(baseline_calls_checked = len(rows), violations = violations, problems = problems, findings = findings)
    evidence = [c.get("dir") for c in [recall, *baselines] if c] + [(oversized or {}).get("path")]
    return _entry("2_recall_and_clean_baselines", scope, not problems and not violations, evidence, detail)


def _structured_tool(payload: Any, capped: str) -> bool:
    messages = payload.get("messages") if isinstance(payload, dict) else None
    seen: set = set()
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict):
            continue
        for call in message.get("tool_calls") or []:
            seen.add(call.get("id"))
        if message.get("role") == "tool" and message.get("content") == capped and message.get("tool_call_id") in seen:
            return True
    return False


def _tool_mode(captures: list[dict], evidence: dict) -> Optional[str]:
    """How the capped tool text reached llama-server: as a call/result pair, verbatim in a
    rendered prompt, or folded (Studio keeps first and last lines); None if absent."""
    payloads = [c.get("payload") for c in captures]
    if any(_structured_tool(p, evidence["capped_text"]) for p in payloads):
        return "structured"
    texts = [_payload_text(p) for p in payloads]
    if any(evidence["capped_text"] in t for t in texts):
        return "verbatim"
    if evidence["head_line"] and any(evidence["head_line"] in t and evidence["tail_line"] in t for t in texts):
        return "fold"
    return None


def _check_tool_history(scope: str, cells: list[dict], answers: dict) -> dict:
    """Check 3: inert tool history on the checkpoint path, the cap respected everywhere, and a
    different thread unable to recall the tool evidence."""
    cell = _find(cells, "smoke-tool", "native")
    negative = _find(cells, "smoke-tool-negative", "native")
    evidence = list((_result(cell).get("tool_evidence") or {}).values())
    problems: list[str] = []
    if not _result(cell):
        problems.append("smoke-tool native has no completed result")
    if evidence and not all(e.get("capped") for e in evidence):
        problems.append("the tool result was not capped: the fixture must exceed the cap")
    generations = _calls(cell, *_GENERATIONS)
    with_tool = [row for row in generations if _has_tool(row.get("request"))]
    if not with_tool:
        problems.append("no Native generation carried the tool exchange")
    flagless = [row.get("round") for row in with_tool if (row.get("request") or {}).get("studio_tool_history") is not True]
    if flagless:
        problems.append(f"Native requests without studio_tool_history: true (rounds {flagless})")
    modes = [_tool_mode(with_tool[0].get("captures") or [], e) for e in evidence] if with_tool else []
    if with_tool and (not modes or None in modes):
        problems.append(f"first captured payload with the tool lacks the capped tool text ({modes})")
    middles = [e["omitted_middle"] for e in evidence if e.get("omitted_middle")]
    # count_tokens must see the original to cap it; what matters is that no generation request
    # and nothing llama-server received ever holds the omitted middle.
    leaks = []
    for c in cells:
        for row in _calls(c, *_GENERATIONS):
            texts = [_payload_text(row.get("request"))] + [_payload_text(x.get("payload")) for x in row.get("captures") or []]
            if any(m in t for m in middles for t in texts):
                leaks.append(_where(c, row))
    if leaks:
        problems.append(f"the uncapped middle reached Studio in {len(leaks)} call(s)")
    reported = [row.get("context_truncation") for row in generations if row.get("context_truncation")]
    passthrough = [t for t in reported if "checkpoint" not in t]
    if not reported:
        problems.append("Studio reported no context_truncation for smoke-tool, so the checkpoint path is not shown")
    if passthrough:
        problems.append(f"{len(passthrough)} truncation report(s) without the checkpoint key (passthrough)")
    needles = [n for n in answers["smoke-tool"].expected.split("\n") if n]
    negative_result = _result(negative)
    seen = sorted(
        {
            n for row in negative.get("calls") or [] for x in row.get("captures") or []
            for n in needles if n in _payload_text(x.get("payload"))
        }
    ) if negative else []
    if (
        negative_result.get("status") != "completed" or negative_result.get("score") is not True
        or not str(negative_result.get("prediction") or "").strip() or seen
    ):
        problems.append("the different-thread negative control recalled (or failed to answer about) the tool evidence")
    detail = {
        "first_tool_payload": modes, "studio_tool_history_requests": len(with_tool),
        "uncapped_middle_leaks": leaks, "truncations": [_fit_summary(t) for t in reported],
        "negative_control": {"status": negative_result.get("status"), "score": negative_result.get("score"),
                             "prediction": negative_result.get("prediction"), "evidence_in_payloads": seen},
        "problems": problems,
    }
    return _entry("3_inert_tool_history", scope, not problems, [(cell or {}).get("dir"), (negative or {}).get("dir")], detail)


def _first_tool_shas(cell: dict) -> Optional[list[str]]:
    for row in cell.get("calls") or []:
        tools = [m.get("content") for m in (row.get("request") or {}).get("messages") or [] if isinstance(m, dict) and m.get("role") == "tool"]
        if tools:
            return [hashlib.sha256(str(t).encode("utf-8")).hexdigest() for t in tools]
    return None


def _check_tool_text(scope: str, groups: dict[str, list[dict]]) -> dict:
    """Check 4: each policy's first request with the tool carries the same capped text."""
    problems, detail, paths = [], {}, []
    for context, group in groups.items():
        shas = {c["policy"]: _first_tool_shas(c) for c in group}
        expected = next(
            ([e["capped_sha256"] for e in (_result(c).get("tool_evidence") or {}).values()] for c in group if _result(c).get("tool_evidence")),
            None,
        )
        missing = sorted(p for p, s in shas.items() if s is None)
        distinct = {tuple(s) for s in shas.values() if s}
        if missing:
            problems.append(f"{context}: no request with the tool for {missing}")
        if len(distinct) > 1 or (expected and distinct and distinct != {tuple(expected)}):
            problems.append(f"{context}: capped tool text differs across policies")
        detail[context] = {"first_request_sha256": shas, "capped_sha256": expected}
        paths += [c.get("dir") for c in group]
    if not any(groups.values()):
        problems.append("no smoke-tool cells")
    detail["problems"] = problems
    return _entry("4_same_capped_tool_text", scope, not problems, paths, detail)


def _check_oversized(scope: str, record: Optional[dict], ctx: ContextConfig) -> dict:
    if not record:
        return _entry("5_oversized_baseline_errors", scope, False, [], {"problems": ["no oversized probe recorded"]})
    output = record.get("output") or ""
    counted = record.get("counted_tokens")
    problems = []
    if not (_is_count(counted) and counted > ctx.prompt_budget):
        problems.append(f"probe counted {counted} tokens, not past the {ctx.prompt_budget}-token budget")
    if output.strip():
        problems.append(f"Studio returned {len(output)} characters of text instead of refusing")
    kind = classify_studio_error(record.get("error"), record.get("request")) if record.get("error") else None
    if kind != "cannot_fit":
        problems.append(f"expected a context error, got {kind or 'no error'}: {record.get('error')}")
    detail = {
        "counted_tokens": counted, "prompt_budget": ctx.prompt_budget, "error": record.get("error"),
        "error_class": kind, "output_chars": len(output), "problems": problems,
    }
    return _entry("5_oversized_baseline_errors", scope, not problems, [record.get("path")], detail)


def _check_summary_calls(scope: str, cells: list[dict], ctx: ContextConfig) -> dict:
    """Check 6: >= 2 real Summary calls, each request counted within the budget before it went."""
    calls = []
    summary_cells = [c for c in cells if c["policy"] == "summary"]
    for cell in summary_cells:
        counts = _calls(cell, "count")
        for row in _calls(cell, "summary"):
            messages = (row.get("request") or {}).get("messages")
            matched = [r.get("tokens") for r in counts if (r.get("request") or {}).get("messages") == messages]
            tokens = matched[-1] if matched else None
            cut = row.get("finish_reason") == "length"
            ok = not row.get("error") and not cut and _is_count(tokens) and tokens <= ctx.prompt_budget
            calls.append({**_where(cell, row), "counted_tokens": tokens, "error": row.get("error"),
                          "finish_reason": row.get("finish_reason"), "ok": ok})
    real = [c for c in calls if c["ok"]]
    passed = len(real) >= 2 and len(real) == len(calls)
    return _entry("6_summary_calls", scope, passed, [c.get("dir") for c in summary_cells],
                  {"real_summary_calls": len(real), "budget": ctx.prompt_budget, "calls": calls})


def _check_captures(scope: str, cells: list[dict]) -> dict:
    """Check 7: every Native generation reached llama-server (extra captures are recall
    continuations, listed), and every baseline generation exactly once."""
    mismatches, continuations, errored = [], [], []
    generations = captures = 0
    for cell in cells:
        native = cell["policy"] == "native"
        for row in _calls(cell, *_GENERATIONS):
            generations += 1
            n = len(row.get("captures") or [])
            captures += n
            where = _where(cell, row)
            capture = row.get("capture") or {}
            if capture.get("start") is None or capture.get("end") is None:
                mismatches.append({**where, "captures": n, "problem": "no capture range recorded"})
            elif row.get("error"):
                errored.append({**where, "captures": n})
            elif native and n < 1:
                mismatches.append({**where, "captures": n, "expected": ">= 1"})
            elif native and n > 1:
                continuations.append({**where, "extra": n - 1})
            elif not native and n != 1:
                mismatches.append({**where, "captures": n, "expected": 1})
    detail = {
        "generation_calls": generations, "captures": captures,
        "recall_continuations": continuations, "mismatches": mismatches, "errored_calls": errored,
    }
    return _entry("7_captures", scope, generations > 0 and not mismatches, [c.get("dir") for c in cells], detail)


def _check_thinking(scope: str, cells: list[dict]) -> dict:
    """Thinking is off per request only (llama-server runs with --reasoning on): every captured
    payload must say enable_thinking false and no generation may return reasoning."""
    problems, generations = [], 0
    for cell in cells:
        for row in _calls(cell, *_GENERATIONS):
            generations += 1
            if "reasoning" not in row:
                found = ["the call record has no reasoning field"]
            else:
                usage = row.get("usage") if isinstance(row.get("usage"), dict) else None
                found = thinking_problems(row.get("captures") or [], StreamResult(reasoning = row["reasoning"] or "", usage = usage))
            problems += [{**_where(cell, row), "problem": p} for p in found]
    if not generations:
        problems.append({"problem": "no generation calls to check"})
    detail = {"generation_calls": generations, "problems": problems}
    return _entry("thinking_off", scope, not problems, [c.get("dir") for c in cells], detail)


def _check_forced(scope: str, cells: list[dict], cases: dict[str, Case], pairs: set) -> dict:
    """Check 8: forced compaction only in the tagged case, which exists and is never a natural reset."""
    outside = []
    for cell in cells:
        case = cases.get(cell["case"])
        tagged = case is not None and "smoke-forced" in case.tags
        for row in cell.get("calls") or []:
            if (row.get("request") or {}).get("compact_context") and not tagged:
                outside.append(_where(cell, row))
    problems = []
    forced_cell = None
    manual: list = []
    has_forced = ("smoke-forced", "native") in pairs
    if has_forced:
        forced_cell = _find(cells, "smoke-forced", "native")
        result = _result(forced_cell)
        if result.get("status") != "completed" or result.get("forced") is not True:
            problems.append(f"smoke-forced did not complete as a forced case ({result.get('status')})")
        forced_rows = [r for r in _calls(forced_cell, "bookkeeping") if (r.get("request") or {}).get("compact_context") is True]
        if not forced_rows:
            problems.append("smoke-forced never sent compact_context")
        manual = [
            r.get("round") for r in forced_rows
            if (r.get("context_truncation") or {}).get("checkpoint_started") is True
            and (r.get("context_truncation") or {}).get("manual") is True
        ]
        if not manual:
            problems.append("no forced round reported checkpoint_started: true with manual: true")
    if outside:
        problems.append(f"compact_context outside the tagged case in {len(outside)} call(s)")
    entry = _entry(
        "8_forced_compaction", scope, not problems, [c.get("dir") for c in cells],
        {"forced_outside_tagged_case": outside, "counted_under_check_1": False,
         "manual_resets": manual if has_forced else [], "problems": problems},
    )
    entry["forced"] = has_forced
    return entry


def _check_short_control(scope: str, cells: list[dict], pairs: set) -> dict:
    """The no-overflow control: Native reports no checkpoint and drops nothing; its baseline completes."""
    problems = []
    native = _find(cells, "smoke-short", "native")
    baselines = [c for c in cells if c["case"] == "smoke-short" and c["policy"] != "native"]
    for cell in [native, *baselines]:
        if _result(cell).get("status") != "completed":
            problems.append(f"smoke-short {(cell or {}).get('policy', 'native')} did not complete")
    reported = [(row, row.get("context_truncation") or {}) for row in _calls(native, *_GENERATIONS)]
    for row, t in reported:
        if t.get("checkpoint_started") is True or _int0(t.get("dropped_messages")) > 0:
            problems.append(f"{row.get('purpose')} round {row.get('round')}: {_fit_summary(t)}")
    if not any(p != "native" for c, p in pairs if c == "smoke-short"):
        problems.append("no smoke-short baseline in this scope")
    return _entry("short_control", scope, not problems, [c.get("dir") for c in [native, *baselines] if c],
                  {"truncations": [_fit_summary(t) for _, t in reported], "problems": problems})


def _check_mask_masked(scope: str, cells: list[dict]) -> dict:
    """Mask must actually mask a tool result at this size, or it measured Trim under another name."""
    cell = _find(cells, "smoke-tool", "mask")
    rounds = _result(cell).get("rounds") or []
    masked = sorted({i for r in rounds for i in r.get("masked_ids") or []})
    problems = [] if masked else ["smoke-tool mask masked no tool result"]
    return _entry("mask_masked", scope, not problems, [(cell or {}).get("dir")],
                  {"masked_ids": masked, "rounds": [{"round": r.get("round"), "masked_ids": r.get("masked_ids")} for r in rounds],
                   "problems": problems})


def _check_checkpoint_path(scope: str, cells: list[dict]) -> dict:
    without, invalid = [], []
    natives = [c for c in cells if c["policy"] == "native"]
    for cell in natives:
        if _result(cell).get("status") == "invalid_protocol":
            invalid.append(cell["case"])
        for row in _calls(cell, *_GENERATIONS):
            if _dropped_without_checkpoint(row.get("context_truncation")):
                without.append({**_where(cell, row), "truncation": row.get("context_truncation")})
    return _entry("native_checkpoint_path", scope, not without and not invalid, [c.get("dir") for c in natives],
                  {"without_checkpoint": without, "invalid_protocol_cells": invalid})


def _check_full_load(load: Optional[dict], config: Config) -> dict:
    if not load:
        return _entry("full_load", "full", False, [], {"problems": ["Full was never loaded"]})
    problems = list(load.get("problems") or [])
    longest = load.get("longest_tokens")
    if _is_count(longest):
        expected = config.full.context_length or derive_full_context(longest, config.full.max_output_tokens)
        if load.get("context_length") != expected:
            problems.append(f"loaded {load.get('context_length')}, expected {expected}")
    keys = ("longest_tokens", "longest_cell", "margin", "margin_rule", "derived_context_length", "context_length")
    return _entry("full_load", "full", not problems, [load.get("path")], {**{k: load.get(k) for k in keys}, "problems": problems})


def _fixtures(cells: list[dict], load: Optional[dict]) -> dict:
    """Measured sizes, so an under-sized fixture is visible rather than silently regenerated."""
    out: dict[str, dict] = {}
    for cell in cells:
        result = _result(cell)
        if cell["policy"] != "native" or not result:
            continue
        out.setdefault(cell["scope"], {})[cell["case"]] = {
            "source_tokens": result.get("source_tokens"),
            "rounds": [
                {"round": r.get("round"), "raw_tokens": r.get("raw_tokens"), "carried": r.get("carried"),
                 **_fit_summary(r.get("reported_truncation"))}
                for r in result.get("rounds") or []
            ],
        }
    if load:
        out["full"] = {"measures": load.get("measures"), "longest_tokens": load.get("longest_tokens")}
    return out


def evaluate_gate(evidence: dict, *, cases: dict[str, Case], answers: dict, config: Config) -> dict:
    """The Day 2 gate from saved evidence only (pure, so CPU tests drive it with synthetic
    evidence). One entry per check and scope; a scope that has not run is one failing entry."""
    entries: list[dict] = []
    all_cells = evidence.get("cells") or []
    for scope in SMOKE_SCOPES:
        expected = smoke_cells(config, scope)
        if not expected:
            continue
        run = (evidence.get("runs") or {}).get(scope)
        if run is None:
            entries.append(_entry("context_ran", scope, False, [], {"problems": [f"smoke --context {scope} has not run"]}))
            continue
        cells = [c for c in all_cells if c["scope"] == scope]
        failures = run.get("infra_failures") or []
        entries.append(_entry("infrastructure", scope, not failures, [run.get("path")], {"failures": failures}))
        entries.append(_check_cells(scope, cells, expected))
        if scope == "full":
            groups = {
                context: [c for c in all_cells if c["case"] == "smoke-tool" and c["context"] == context]
                for context in CONSTRAINED
            }
            entries += [
                _check_full_load(evidence.get("full"), config),
                _check_recall_and_baselines(scope, cells, set(), None),
                _check_tool_text(scope, {k: v for k, v in groups.items() if any(c["scope"] == "full" for c in v)}),
                _check_captures(scope, cells),
                _check_thinking(scope, cells),
            ]
            continue
        ctx = config.contexts[scope]
        pairs = {(case_id, policy) for case_id, _, policy in expected}
        oversized = (evidence.get("oversized") or {}).get(scope)
        if ("smoke-three-checkpoints", "native") in pairs:
            entries.append(_check_checkpoints(scope, cells, cases["smoke-three-checkpoints"]))
        entries.append(_check_recall_and_baselines(scope, cells, pairs, oversized, ctx))
        if ("smoke-short", "native") in pairs:
            entries.append(_check_short_control(scope, cells, pairs))
        if ("smoke-tool", "native") in pairs:
            entries.append(_check_tool_history(scope, cells, answers))
            entries.append(_check_tool_text(scope, {scope: [c for c in cells if c["case"] == "smoke-tool"]}))
        if ("smoke-tool", "mask") in pairs:
            entries.append(_check_mask_masked(scope, cells))
        entries.append(_check_oversized(scope, oversized, ctx))
        if any(policy == "summary" for _, policy in pairs):
            entries.append(_check_summary_calls(scope, cells, ctx))
        entries.append(_check_captures(scope, cells))
        entries.append(_check_thinking(scope, cells))
        entries.append(_check_forced(scope, cells, cases, pairs))
        entries.append(_check_checkpoint_path(scope, cells))
    failed = [f"{e['check']}/{e['scope']}" for e in entries if not e["passed"]]
    return {
        "passed": bool(entries) and not failed,
        "failed": failed,
        "experiment": config.experiment_id,
        "config_hash": config_hash(config),
        "tuning": dataclasses.asdict(replay_tuning(config.tuning)),
        "generated_at": time.time(),
        "entries": entries,
        # Studio behaviour a check recorded instead of failing (for the report), with evidence.
        "findings": [
            {"check": e["check"], "scope": e["scope"], **f} for e in entries for f in e["detail"].get("findings") or []
        ],
        "fixtures": _fixtures(all_cells, evidence.get("full")),
    }


# --- diagnostics: sealed splits, development calibration, Full sizing ----------------------

DIAGNOSTIC_SPLITS = ("dev", "heldout")
_DATA_DIR = SEALED_ANSWERS.parent  # data/, beside cases/ (never inside it)
_CASES_NAME = "cases.jsonl"
_SPLITS_NAME = "splits.json"
CALIBRATION_NAME = "calibration.json"
FULL_FIT_NAME = "full_fit.json"
CHECKPOINT_ESTIMATE_RULE = "floor(rendered source tokens / prompt_budget)"
# Every run of a GPU-attached Day 3 step, one line each (local and Drive): a re-run replaces its
# record file but keeps its time here, so the projection counts every run (ruling R52).
RUNS_DIR = "runs"
PREFLIGHT_DIR = "preflight"
PREFLIGHT_RUNS_NAME = f"{RUNS_DIR}/preflight.jsonl"
CALIBRATION_RUNS_NAME = f"{RUNS_DIR}/calibration.jsonl"
FULL_FIT_RUNS_NAME = f"{RUNS_DIR}/full_fit.jsonl"
FULL_DROP_RULE = "Full is dropped from the affected cells and reported, never truncated"


class GenerationMismatch(RuntimeError):
    """Another diagnostic generation (or a changed copy of this one) is already saved: the data
    files are immutable once written, like attempts."""


def _data_sides(config: Config) -> list[Path]:
    """Local data/ first, then Drive's (when configured)."""
    sides = [config.experiment_dir / _DATA_DIR]
    if config.durable_root is not None:
        sides.append(Path(config.durable_root) / config.experiment_id / _DATA_DIR)
    return sides


def diagnostic_files(config: Config) -> dict[str, str]:
    """The generation's files (path under data/ -> text), deterministic in the config's
    ``diagnostics`` section and the generator code. Case lines hold the Case fields only; each
    line is the canonical JSON ``case_hash`` hashes. Answers go only to the sealed file."""
    d = config.diagnostics
    files: dict[str, str] = {}
    answer_lines: list[str] = []
    splits: dict[str, list[dict]] = {}
    for split in DIAGNOSTIC_SPLITS:
        cases, answers = diagnostic_cases(d.seed, split, target_tokens = d.target_tokens)
        files[f"{split}/{_CASES_NAME}"] = "".join(_canonical(dataclasses.asdict(c)) + "\n" for c in cases)
        answer_lines += [_canonical(answer_record(answers[c.case_id])) for c in cases]
        splits[split] = [{"case_id": c.case_id, "case_hash": case_hash(c)} for c in cases]
    files[SEALED_ANSWERS.name] = "".join(line + "\n" for line in answer_lines)
    files[_SPLITS_NAME] = json.dumps(
        {"seed": d.seed, "target_tokens": d.target_tokens, "splits": splits}, sort_keys = True, indent = 1
    )
    return files


def _generation_saved(side: Path, generation: str, digests: dict[str, str], *, overwrite_unfinished: bool = False) -> bool:
    """True when ``side`` holds this generation, complete and verified; False when it holds
    nothing yet, or an unfinished copy of this same generation. Anything else refuses, except an
    unfinished side (no complete.json) when ``overwrite_unfinished``: the caller has a complete,
    verified copy of this generation to overwrite it with (a Drive copy cut short)."""
    marker = side / "complete.json"
    if marker.exists():
        done = _read_json(marker)
        saved = done.get("generation") if isinstance(done, dict) else None
        if saved != generation:
            raise GenerationMismatch(
                f"refusing: {side} already holds diagnostic generation {saved}, and this config generates "
                f"{generation}. Saved generations are never replaced; to regenerate before freeze (a new "
                "diagnostics.target_tokens from calibration), use a new experiment_id."
            )
        if done.get("files") != digests or not _verifies(side, digests):
            raise GenerationMismatch(f"refusing: {side} no longer matches its checksums in complete.json")
        return True
    if overwrite_unfinished:
        return False
    for name, digest in digests.items():
        path = side / name
        if path.exists() and (path.is_symlink() or _sha256_file(path) != digest):
            raise GenerationMismatch(
                f"refusing: {path} belongs to another, unfinished generation; use a new experiment_id"
            )
    return False


def generate_diagnostics(config: Config) -> dict:
    """Write the sealed dev and held-out splits under ``data/`` and copy them to Drive.

    Files: ``{dev,heldout}/cases.jsonl`` (cases, no answers), ``answers.sealed.jsonl`` (mode
    0444, ``scoring.answer_record`` lines, read only by ``scoring``) and ``splits.json`` (seed,
    target, ids and case hashes). As in ``Attempt.complete``: Drive's copy is verified by
    checksum and its ``complete.json`` (file digests plus the generation hash) is written before
    the local one. The same generation again is a no-op (or restores a missing side); another
    generation on either side raises GenerationMismatch."""
    texts = diagnostic_files(config)
    digests = {name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in sorted(texts.items())}
    generation = hashlib.sha256(_canonical(digests).encode("utf-8")).hexdigest()
    _require_mounted(config.durable_root)
    sides = _data_sides(config)
    saved = [_generation_saved(sides[0], generation, digests)]
    # With a complete, verified local copy of this generation, an unfinished Drive side (a copy cut
    # short, no complete.json) is overwritten rather than refused (it would suggest a regeneration).
    saved += [_generation_saved(side, generation, digests, overwrite_unfinished = saved[0]) for side in sides[1:]]
    result = {"generation": generation, "files": digests, "data_dirs": [str(s) for s in sides]}
    if all(saved):
        return {**result, "status": "unchanged"}
    local = sides[0]
    sealed = local / SEALED_ANSWERS.name
    if not saved[0]:
        for name, text in texts.items():
            if not (local / name).exists():
                _write_atomic(local / name, text)
    os.chmod(sealed, 0o444)
    if not _verifies(local, digests):
        raise RuntimeError(f"{local} failed checksum verification after writing")
    done = json.dumps(
        {"generation": generation, "files": digests, "seed": config.diagnostics.seed,
         "target_tokens": config.diagnostics.target_tokens}, sort_keys = True, indent = 1,
    )
    for side, ok in zip(sides[1:], saved[1:]):
        if ok:
            continue
        _require_mounted(config.durable_root)
        for name, digest in digests.items():
            target = side / name
            if target.is_symlink() or not target.is_file() or _sha256_file(target) != digest:
                if target.is_symlink():
                    target.unlink()
                _copy_atomic(local / name, target)  # temp name, then os.replace; keeps the sealed file's 0444
        if not _verifies(side, digests):
            raise RuntimeError(f"durable copy {side} failed checksum verification")
        _write_atomic(side / "complete.json", done)
    if not saved[0]:
        _write_atomic(local / "complete.json", done)
    return {**result, "status": "written"}


def restore_local_data(config: Config) -> bool:
    """A runtime with no local ``data/complete.json`` (a fresh VM after freeze) gets Drive's data
    back: Drive's complete.json and every file it lists verified by sha256, each copied byte for
    byte (temp name, then os.replace; the sealed answers keep 0444, and their bytes are copied,
    never parsed), the copy verified, and the local complete.json written last. Returns whether it
    restored. A local file that differs from Drive's listed digest refuses (ValueError)."""
    sides = _data_sides(config)
    local = sides[0]
    if (local / "complete.json").exists() or len(sides) < 2:
        return False
    drive = sides[1]
    done = _read_json(drive / "complete.json")
    if not isinstance(done, dict) or not isinstance(done.get("files"), dict):
        return False
    digests = done["files"]
    if not _verifies(drive, digests) or any((drive / name).is_symlink() for name in digests):
        raise ValueError(f"{drive} does not match its complete.json; not restoring data/ from it")
    for name, digest in sorted(digests.items()):
        target = local / name
        if target.exists() or target.is_symlink():
            if target.is_symlink() or _sha256_file(target) != digest:
                raise ValueError(f"{target} differs from Drive's {drive / name}; not restoring over it")
            continue
        _copy_atomic(drive / name, target)
    if not _verifies(local, digests):
        raise RuntimeError(f"restored {local} failed checksum verification")
    _copy_atomic(drive / "complete.json", local / "complete.json")
    print(f"restored data/ from {drive} (every file verified by sha256)", file = sys.stderr)
    return True


def read_diagnostic_cases(config: Config, split: str) -> list[Case]:
    """One split's cases from the local ``data/`` (restored from Drive first when it is missing,
    ``restore_local_data``), each verified against ``splits.json``. Opens no answer file and no
    other split."""
    if split not in DIAGNOSTIC_SPLITS:
        raise ValueError(f"split must be one of {DIAGNOSTIC_SPLITS}, got {split!r}")
    restore_local_data(config)
    data = config.experiment_dir / _DATA_DIR
    done = _read_json(data / "complete.json")
    if not isinstance(done, dict):
        raise ValueError(f"{data} has no completed generation; run generate-diagnostics first")
    path = data / split / _CASES_NAME
    for name in (f"{split}/{_CASES_NAME}", _SPLITS_NAME):
        if not (data / name).is_file() or _sha256_file(data / name) != (done.get("files") or {}).get(name):
            raise ValueError(f"{data / name} does not match the generation's complete.json")
    listed = json.loads((data / _SPLITS_NAME).read_text(encoding = "utf-8"))["splits"][split]
    cases = []
    for line in path.read_text(encoding = "utf-8").splitlines():
        row = json.loads(line)
        cases.append(Case(**{**row, "tags": tuple(row["tags"]), "source": tuple(row["source"]), "rounds": tuple(row["rounds"])}))
    found = [{"case_id": c.case_id, "case_hash": case_hash(c)} for c in cases]
    if found != listed:
        raise ValueError(f"{path} does not match the ids and case hashes in splits.json")
    return cases


def _generation_id(config: Config) -> str:
    restore_local_data(config)
    return json.loads((config.experiment_dir / _DATA_DIR / "complete.json").read_text(encoding = "utf-8"))["generation"]


def _write_record(config: Config, name: str, obj: Any) -> Path:
    """A measurement record at the experiment's top level, local and on Drive. Re-measuring
    replaces it; each one names the generation it measured."""
    _require_mounted(config.durable_root)
    text = json.dumps(obj, sort_keys = True, indent = 1, default = str, ensure_ascii = False)
    path = config.experiment_dir / name
    _write_atomic(path, text)
    if config.durable_root is not None:
        _write_atomic(Path(config.durable_root) / config.experiment_id / name, text)
    return path


def _rendered(case: Case, ctx: ContextConfig, counter: "LiveCounter") -> list[dict]:
    """What a replay sends at ``ctx`` before its probe: the system prompt and the capped source."""
    source, _ = prepare_case(case, ctx, counter.count_text)
    return _with_system(case, source)


def _record_run(config: Config, history: str, started: float, line: dict) -> None:
    """One line in ``runs/<kind>.jsonl`` for a GPU-attached step, success or not (ruling R62):
    a run that raised still spent its time. A failed run's line carries ``error``; if the line
    itself cannot be written then (e.g. Drive gone), say so rather than hide the original error."""
    line = {"elapsed_s": round(time.monotonic() - started, 3), "measured_at": time.time(), **line}
    if "error" not in line:
        _append_stage(config, line, history)
        return
    try:
        _append_stage(config, line, history)
    except Exception as exc:  # noqa: BLE001 - the original exception is what propagates
        print(f"could not record the failed run's time in {history}: {type(exc).__name__}: {exc}", file = sys.stderr)


def _generation_or_none(config: Config) -> Optional[str]:
    try:
        return _generation_id(config)
    except (OSError, ValueError, KeyError):
        return None


def calibrate_diagnostics(config: Config, client) -> dict:
    """``_calibrate_diagnostics``, with every run's time in runs/calibration.jsonl, a run that
    raises included (rulings R52, R62)."""
    started = time.monotonic()
    try:
        record = _calibrate_diagnostics(config, client, started)
    except BaseException as exc:
        _record_run(config, CALIBRATION_RUNS_NAME, started,
                    {"generation": _generation_or_none(config), "error": f"{type(exc).__name__}: {exc}"})
        raise
    _record_run(config, CALIBRATION_RUNS_NAME, started, {
        "elapsed_s": record["elapsed_s"], "measured_at": record["measured_at"],
        "generation": record["generation"], "passed": record["passed"]})
    return record


def _calibrate_diagnostics(config: Config, client, started: float) -> dict:
    """Development only: count each dev case's rendered source with Studio's tokenizer at both
    sizes and estimate its Native checkpoints as floor(tokens / prompt_budget). The measured
    count comes from the dev Native cells (Task 4); a case below ``min_checkpoints`` means
    adjusting ``diagnostics.target_tokens`` and regenerating before freeze. Writes calibration.json."""
    cases = read_diagnostic_cases(config, "dev")
    minimum = config.diagnostics.min_checkpoints
    counters = {name: LiveCounter(client, max_tokens = ctx.max_output_tokens) for name, ctx in config.contexts.items()}
    window = _loaded_window(client)  # R64: whatever is loaded; counting does not depend on it
    rows = []
    for case in cases:
        for name in CONSTRAINED:
            ctx = config.contexts[name]
            tokens = _count_or_refuse(counters[name], _rendered(case, ctx, counters[name]),
                                      case_id = case.case_id, context = name, window = window)
            estimate = tokens // ctx.prompt_budget
            rows.append({
                "case_id": case.case_id, "case_hash": case_hash(case), "context": name,
                "source_tokens": tokens, "prompt_budget": ctx.prompt_budget,
                "estimated_checkpoints": estimate, "below_min": estimate < minimum,
            })
    below = [
        {"case_id": r["case_id"], "context": r["context"], "estimated_checkpoints": r["estimated_checkpoints"]}
        for r in rows if r["below_min"]
    ]
    record = {
        "split": "dev", "generation": _generation_id(config), "seed": config.diagnostics.seed,
        "target_tokens": config.diagnostics.target_tokens, "min_checkpoints": minimum,
        "estimate_rule": CHECKPOINT_ESTIMATE_RULE,
        "measured_checkpoints": "measured from the dev Native cells' checkpoints (Task 4), not here",
        "contexts": {n: dataclasses.asdict(c) for n, c in config.contexts.items()},
        "cases": rows, "below_min": below, "passed": not below, "measured_at": time.time(),
        "counting_context_length": window,
        "elapsed_s": round(time.monotonic() - started, 3),  # GPU-attached time, for projection.json (R48)
    }
    _write_record(config, CALIBRATION_NAME, record)
    return record


FULL_ERROR_RULE = (
    "a configuration problem (llama-server flags, model revision, a loaded window other than the one "
    "requested, an explicit full.context_length below the longest input) is an error to fix and re-run, "
    "never a reason to drop Full; only a capacity failure at the derived window (load failure such as "
    "out of memory, or the model not resident on the GPU) drops it"
)


def full_fit_outcome(fit: bool, case_ids: Sequence[str], config_problems: Sequence[str] = ()) -> dict:
    """The scope cut: Full runs at the window it was sized for, or not at all. A configuration
    problem is neither: the outcome is ``error`` and nothing downstream decides on it."""
    if config_problems:
        return {"full": "error", "config_problems": list(config_problems), "rule": FULL_ERROR_RULE}
    if fit:
        return {"full": "included"}
    return {"full": "dropped", "affected_cases": sorted(case_ids), "rule": FULL_DROP_RULE}


class CountRefused(RuntimeError):
    """Studio refused a token count (R64): names the case, the size and the window loaded."""


def _loaded_window(client) -> Optional[int]:
    """The context window Studio reports loaded now (None when the status cannot be read)."""
    try:
        status = client.status()
    except Exception:  # noqa: BLE001 - recorded as unknown, never guessed
        return None
    window = status.get("context_length") if isinstance(status, dict) else None
    return window if _is_count(window) else None


def _count_or_refuse(counter: "LiveCounter", messages: list[dict], *, case_id: str, context: str, window: Optional[int]) -> int:
    try:
        return counter.count(messages)
    except (AdapterError, ValueError) as exc:
        raise CountRefused(f"Studio refused to count {case_id} [{context}] with a {window}-token window loaded: {exc}. "
                           "Counting is tokenize-only and should not depend on the loaded window (R64); bring this "
                           "message to the user") from exc


def full_fit(
    config: Config, client, *, cmdlines = running_llama_server_cmdlines,
    read_memory: Callable[[], list[int]] = read_gpu_memory_mib,
) -> dict:
    """``_full_fit``, with every run's time in runs/full_fit.jsonl, a run that raises included
    (rulings R52, R62)."""
    started = time.monotonic()
    try:
        record = _full_fit(config, client, cmdlines = cmdlines, read_memory = read_memory, began = started)
    except BaseException as exc:
        _record_run(config, FULL_FIT_RUNS_NAME, started,
                    {"generation": _generation_or_none(config), "error": f"{type(exc).__name__}: {exc}"})
        raise
    _record_run(config, FULL_FIT_RUNS_NAME, started, {
        "elapsed_s": record["elapsed_s"], "measured_at": record["measured_at"],
        "generation": record["generation"], "fit": record["fit"]})
    return record


def _full_fit(
    config: Config, client, *, cmdlines, read_memory: Callable[[], list[int]], began: float,
) -> dict:
    """Size Full on every split's longest rendered input (tokenize-only: held-out cases are
    counted, never generated from, and no answer is opened), load it once at
    ``derive_full_context`` (or the configured size) while sampling GPU memory, verify what
    llama-server runs, and write full_fit.json. A window that does not fit is never shrunk: Full
    is dropped from the affected cells and reported."""
    output = config.full.max_output_tokens
    measures, ids = [], []
    window = _loaded_window(client)  # R64: recorded, not required (count_tokens ignores n_ctx)
    for split in DIAGNOSTIC_SPLITS:
        for case in read_diagnostic_cases(config, split):
            ids.append(case.case_id)
            for name in CONSTRAINED:
                counter = LiveCounter(client, max_tokens = output)
                messages = _rendered(case, config.contexts[name], counter)
                tokens = _count_or_refuse(counter, messages + [_probe_message(case.probe, messages)],
                                          case_id = case.case_id, context = name, window = window)
                measures.append({"case_id": case.case_id, "split": split, "context": name, "tokens": tokens})
    longest = max(measures, key = lambda m: m["tokens"])
    derived = derive_full_context(longest["tokens"], output)
    size = config.full.context_length or derived
    record: dict[str, Any] = {
        "generation": _generation_id(config), "splits_counted": list(DIAGNOSTIC_SPLITS), "tokenize_only": True,
        "longest_tokens": longest["tokens"], "longest_cell": f"{longest['case_id']}/{longest['context']}",
        "margin": full_margin(longest["tokens"]), "margin_rule": FULL_MARGIN_RULE,
        "derived_context_length": derived, "context_length": size, "max_output_tokens": output,
        "counting_context_length": window,
        "measures": measures, "load_reply": None, "load_error": None, "load_seconds": None, "status": None,
        "llama_server_cmdlines": [], "peak_vram_mib": None, "vram_samples": 0, "vram_read_errors": 0,
    }
    problems, config_problems = [], []  # capacity failures drop Full; configuration problems are errors
    if size < longest["tokens"] + output:
        config_problems.append(f"full.context_length {size} is below the longest input {longest['tokens']} plus {output} output")
    else:
        sampler = GpuMemorySampler(read_memory)
        started = time.time()
        with sampler:
            try:
                record["load_reply"] = client.load(
                    load_payload(config.model.repo, config.model.gguf_variant, context_length = size)
                )
            except (AdapterError, OSError, RuntimeError, ValueError) as exc:
                record["load_error"] = str(exc)
                problems.append(f"loading Full at {size} failed: {exc}")
            record["load_seconds"] = round(time.time() - started, 1)
            if record["load_error"] is None:
                record["status"] = status = client.status()
                for problem in verify_loaded_status(status, context_length = size):
                    # Not resident on the GPU is capacity; any other status mismatch is configuration.
                    (problems if problem.startswith("resident_on_gpu") else config_problems).append(problem)
                found = record["llama_server_cmdlines"] = cmdlines()
                if len(found) != 1:
                    config_problems.append(f"expected one llama-server process, found {len(found)}")
                else:
                    config_problems += llama_server_flag_problems(found[0], context_length = size)
                    config_problems += model_revision_problems(found[0], revision = config.model.revision)
        record.update(peak_vram_mib = sampler.peak_mib, vram_samples = sampler.samples, vram_read_errors = sampler.errors)
    fit = not problems and not config_problems
    record.update(problems = config_problems + problems, config_problems = config_problems, capacity_problems = problems,
                  fit = fit, outcome = full_fit_outcome(fit, ids, config_problems), measured_at = time.time(),
                  elapsed_s = round(time.monotonic() - began, 3))  # counting + load, for projection.json (R48)
    _write_record(config, FULL_FIT_NAME, record)
    return record


# --- diagnostics: development run, coordinate tuning, confirmation and projection -----------

DEV_DIR = "dev"
TUNING_DIR = "tuning"
FIXED_RUN = "fixed"  # Native and Full: never tuned, run once with the first step and reused
CONFIRMATION_RUN = "confirmation"
CONFIRMATION_NAME = f"{TUNING_DIR}/confirmation.json"
PROJECTION_NAME = "projection.json"
STAGES_NAME = f"{DEV_DIR}/stages.jsonl"
VALIDITY_NAME = "validity.json"
# The spec's scope cuts, in order, "based on measured feasibility rather than held-out accuracy".
# Only the first applies to the diagnostic matrix; the other two are LongMemEval (Day 4) cuts.
SPEC_CUT_ORDER = ("mask", "full_on_longmemeval", "longmemeval_heldout_40_to_25")
DENOMINATOR_RULE = (
    "attempted cells: every registered cell of the candidate (both sizes and every affected policy pooled) "
    "except invalid_protocol ones, which are excluded from numerator and denominator and listed; "
    "cannot_fit and failed cells count as unsuccessful"
)
COST_RULE = (
    "prompt plus completion tokens of every generation call of the candidate's cells, every attempt "
    "included: bookkeeping, summary updates, shortens, final answers and retries; count calls are "
    "tokenize-only and priced at 0"
)


def has_tool_exchange(case: Case) -> bool:
    """Whether the case's source holds a real tool exchange: an assistant tool call answered by a
    tool result. Mask eligibility reads this, never the case's tags (ruling R35)."""
    calls = {
        call.get("id") for m in case.source if m.get("role") == "assistant" for call in m.get("tool_calls") or []
    }
    return any(m.get("role") == "tool" and m.get("tool_call_id") in calls for m in case.source)


def dev_cells(cases: Sequence[Case], policies: Sequence[str]) -> list[tuple[str, str, str]]:
    """``(case_id, context, policy)`` for ``policies`` over ``cases`` at both constrained sizes.
    Mask runs only where the case has a source tool exchange."""
    return [
        (case.case_id, context, policy)
        for policy in policies
        for case in cases
        if policy != "mask" or has_tool_exchange(case)
        for context in CONSTRAINED
    ]


def tuning_candidates(tuning: TuningConfig, step: str, winners: dict) -> list[dict]:
    """One complete choice per candidate of ``step``: earlier keys at their winners, ``step`` at
    the candidate, later keys at their first candidate."""
    index = TUNING_ORDER.index(step)
    missing = [key for key in TUNING_ORDER[:index] if key not in winners]
    if missing:
        raise ValueError(f"step {step} needs the winners of {', '.join(missing)} first")
    out = []
    for value in getattr(tuning, step):
        choice = {}
        for position, key in enumerate(TUNING_ORDER):
            if key == step:
                choice[key] = value
            elif position < index:
                choice[key] = winners[key]
            else:
                choice[key] = getattr(tuning, key)[0]
        replay_tuning(tuning, choice)  # every value must be one of its key's candidates
        out.append(choice)
    return out


def step_policies(step: str, policies: Sequence[str]) -> tuple[str, ...]:
    return tuple(p for p in TUNING_AFFECTS[step] if p in policies)


def _final_policy_step(policy: str, policies: Sequence[str]) -> Optional[str]:
    """The last tuning step that changes ``policy``: its winning run already used the final choice."""
    steps = [step for step in TUNING_ORDER if policy in step_policies(step, policies)]
    return steps[-1] if steps else None


def candidate_run(step: str, value: Any) -> str:
    name = str(value)
    if not _SLUG.match(name):
        raise ValueError(f"candidate {value!r} of {step} is not a safe directory name")
    return f"{step}/{name}"


def dev_stage_plan(
    config: Config, cases: Sequence[Case], winners: dict, stage: str, *, full_included: bool
) -> list[dict]:
    """The run groups of one development stage, each ``{"run", "choice", "cells"}`` with its own
    artifact directory ``dev/<run>/``. A tuning step reruns only the policies its key affects,
    for both candidates; the first step also runs the ``fixed`` group (Native, and Full when it
    fits), which every later stage reuses. ``confirmation`` reruns the tuned policies at the
    winning choice."""
    policies = config.policies
    if stage == "confirmation":
        missing = [key for key in TUNING_ORDER if key not in winners]
        if missing:
            raise ValueError(f"confirmation needs every tuning step first; missing {', '.join(missing)}")
        tuned = [p for p in TUNED_POLICIES if p in policies]
        return [{"run": CONFIRMATION_RUN, "choice": {k: winners[k] for k in TUNING_ORDER}, "cells": dev_cells(cases, tuned)}]
    if stage not in TUNING_ORDER:
        raise ValueError(f"not a development run stage: {stage!r}")
    groups = []
    if stage == TUNING_ORDER[0]:
        fixed = ["native"] + (["full"] if full_included and "full" in policies else [])
        groups.append({"run": FIXED_RUN, "choice": None, "cells": dev_cells(cases, fixed)})
    affected = step_policies(stage, policies)
    for choice in tuning_candidates(config.tuning, stage, winners):
        groups.append({"run": candidate_run(stage, choice[stage]), "choice": choice, "cells": dev_cells(cases, affected)})
    return groups


def _read_record(config: Config, name: str) -> Optional[Any]:
    """A record under the experiment directory, local first, then Drive's copy."""
    sides = [config.experiment_dir / name]
    if config.durable_root is not None:
        sides.append(Path(config.durable_root) / config.experiment_id / name)
    for path in sides:
        data = _read_json(path)
        if data is not None:
            return data
    return None


def tuning_winners(config: Config) -> dict:
    """The winners of the tuning steps recorded so far, in order."""
    winners = {}
    for step in TUNING_ORDER:
        record = _read_record(config, f"{TUNING_DIR}/{step}.json")
        if not isinstance(record, dict) or "winner" not in record:
            break
        winners[step] = record["winner"]
    return winners


def next_dev_stage(config: Config) -> str:
    """The first development stage without its record: a tuning step (``tuning/<step>.json``),
    then ``confirmation`` (``tuning/confirmation.json``), then ``projection`` (``projection.json``,
    again when it was projected against another ``gpu_hours_budget``), else ``done``."""
    for step in TUNING_ORDER:
        if not isinstance(_read_record(config, f"{TUNING_DIR}/{step}.json"), dict):
            return step
    if not isinstance(_read_record(config, CONFIRMATION_NAME), dict):
        return "confirmation"
    if not isinstance(_read_record(config, PROJECTION_NAME), dict) or projection_stale(config):
        return "projection"
    return "done"


def full_plan(config: Config) -> tuple[bool, Optional[int], str]:
    """Whether Full has dev cells, at which window, and why: full_fit.json decides (Task 3)."""
    if "full" not in config.policies:
        return False, None, "full is not a configured policy"
    record = _read_record(config, FULL_FIT_NAME)
    if not isinstance(record, dict):
        raise ValueError(f"{FULL_FIT_NAME} is missing: run generate-diagnostics --full-fit before dev tuning")
    outcome = record.get("outcome") or {}
    if outcome.get("full") == "error" or record.get("config_problems"):
        raise ValueError(f"{FULL_FIT_NAME} records a configuration problem, not a capacity failure: "
                         f"{outcome.get('config_problems') or record.get('config_problems')}. Fix it and re-run "
                         "generate-diagnostics --full-fit; Full is never dropped for a configuration problem")
    if outcome.get("full") != "included" or record.get("fit") is not True:
        return False, None, f"Full dropped by {FULL_FIT_NAME}: {outcome.get('rule') or record.get('problems')}"
    size = record.get("context_length")
    if not _is_count(size):
        raise ValueError(f"{FULL_FIT_NAME} has no integer context_length")
    return True, size, f"Full included at {size} ({FULL_FIT_NAME})"


def dev_store(config: Config, run: str) -> ArtifactStore:
    """``dev/<run>/cases/<case>/<context>/<policy>/attempt-N``, the Day 2 layout (ruling R31) under
    one directory per run group, mirrored on Drive at the same relative path."""
    return ArtifactStore(
        config.experiment_dir / DEV_DIR / run, config.durable_root,
        experiment_id = f"{config.experiment_id}/{DEV_DIR}/{run}",
    )


def tuned_policy_hash(config: Config, policy: str, choice: Optional[dict], summary_prompt: str, shorten_prompt: str) -> Optional[str]:
    """What a diagnostic attempt records as its policy_hash: ``policy_hash`` and, for a tuned
    policy, the replay tuning of ``choice``, so a resume never reuses a cell replayed at other
    settings."""
    base = policy_hash(policy, summary_prompt, shorten_prompt)
    if policy not in TUNED_POLICIES:
        return base
    tuning = dataclasses.asdict(replay_tuning(config.tuning, choice))
    return hashlib.sha256(_canonical({"policy_hash": base, "tuning": tuning}).encode("utf-8")).hexdigest()


# --- per-cell validity: Day 2's checks applied to one cell --------------------------------------


def _sha(text: Any) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _tool_messages(payload: Any) -> list[dict]:
    messages = payload.get("messages") if isinstance(payload, dict) else None
    return [m for m in messages if isinstance(m, dict) and m.get("role") == "tool"] if isinstance(messages, list) else []


def _middle_needles(case: Case, evidence: dict) -> list[str]:
    """Text only the capped-away middle of a tool result holds: the gate's centre slice plus every
    line of 24+ characters that is neither in the capped text nor anywhere else in the case. Any
    of these in a generation request or a captured payload is a leak (the decoy lives there)."""
    needles: list[str] = []
    for message_id, entry in evidence.items():
        if not entry.get("capped"):
            continue
        original = next((str(m.get("content") or "") for m in case.source if m.get("id") == message_id), "")
        others = "\n".join(str(m.get("content") or "") for m in case.source if m.get("id") != message_id)
        capped = entry.get("capped_text") or ""
        if entry.get("omitted_middle"):
            needles.append(entry["omitted_middle"])
        for line in original.split("\n"):
            text = line.strip()
            if len(text) >= 24 and text not in capped and text not in others and text not in needles:
                needles.append(text)
    return needles


def _natural_checkpoints(cell: dict) -> int:
    """Check 1's natural reset: checkpoint_started with archived messages and the checkpoint key, not forced."""
    count = 0
    for row in _calls(cell, "bookkeeping"):
        t = row.get("context_truncation") or {}
        forced = bool((row.get("request") or {}).get("compact_context"))
        if t.get("checkpoint_started") is True and _int0(t.get("archived_messages")) > 0 and "checkpoint" in t and not forced:
            count += 1
    return count


def _summary_problems(cell: dict, ctx: ContextConfig, tuning: Optional[ReplayTuning], answered: bool) -> tuple[list[str], list[dict]]:
    counts = _calls(cell, "count")

    def counted(messages: Any) -> Optional[int]:
        found = [r.get("tokens") for r in counts if (r.get("request") or {}).get("messages") == messages]
        return found[-1] if found and _is_count(found[-1]) else None

    empty = counted([{"role": "user", "content": ""}])
    rows = _calls(cell, "summary")
    problems, calls = [], []
    for index, row in enumerate(rows):
        where = f"summary call {row.get('call_id')} (round {row.get('round')})"
        tokens = counted((row.get("request") or {}).get("messages"))
        info = {**_where(cell, row), "request_tokens": tokens, "allocation": row.get("allocation"), "step": row.get("step")}
        if row.get("error"):
            problems.append(f"{where}: error {row.get('error')}")
        if row.get("finish_reason") == "length" and answered:
            # Summary itself ends a cut summary as cannot_fit; in a completed cell it must not happen.
            problems.append(f"{where}: cut at max_tokens")
        if tokens is None or tokens > ctx.prompt_budget:
            problems.append(f"{where}: request counted {tokens}, not within the {ctx.prompt_budget}-token budget")
        if tuning is not None and row.get("allocation") != tuning.allocation:
            problems.append(f"{where}: allocation {row.get('allocation')}, but this cell's tuning is {tuning.allocation}")
        accepted = index + 1 >= len(rows) or rows[index + 1].get("step") != "shorten"
        if accepted and answered:
            output = counted([{"role": "user", "content": row.get("output") or ""}])
            used = output - empty if output is not None and empty is not None else None
            info["summary_tokens"] = used
            limit = tuning.allocation if tuning is not None else row.get("allocation")
            if used is None:
                problems.append(f"{where}: the kept summary was never counted")
            elif _is_count(limit) and used > limit:
                problems.append(f"{where}: kept summary is {used} tokens, over its {limit}-token allocation")
        calls.append(info)
    return problems, calls


def cell_validity(cell: dict, *, case: Case, ctx: ContextConfig, tuning: Optional[ReplayTuning]) -> dict:
    """Day 2's validity checks for one cell (``cell`` in ``collect_smoke_evidence``'s shape): the
    checkpoint path (Native), baselines isolated, captures complete, thinking off, tool text
    parity (the generation requests, never a count request: ruling R32), no uncapped middle,
    Summary within its allocation. ``native_search_no_room`` is recorded as a finding, not a
    failure. A cell failing any applicable check is ``invalid_protocol``."""
    policy = cell["policy"]
    result = _result(cell)
    status = result.get("status")
    answered = status == "completed"
    generations = _calls(cell, *_GENERATIONS)
    checks: dict[str, dict] = {}
    findings: list[dict] = []

    def put(name: str, problems: list, *, applies: bool = True, **detail) -> None:
        checks[name] = {"applies": applies, "passed": not problems, "problems": problems, **detail}

    if policy == "native":
        without = [
            {**_where(cell, row), "truncation": row.get("context_truncation")}
            for row in generations if _dropped_without_checkpoint(row.get("context_truncation"))
        ]
        put("checkpoint_path", [f"{len(without)} generation(s) dropped messages without a checkpoint"] if without else [],
            without_checkpoint = without)
        put("baselines_isolated", [], applies = False)
    else:
        put("checkpoint_path", [], applies = False)
        violations = []
        for row in cell.get("calls") or []:
            request = row.get("request") or {}
            for key in ("thread_id", "session_id"):
                if key in request:
                    violations.append({**_where(cell, row), "problem": f"request carried {key}"})
            for capture in row.get("captures") or []:
                if _RECALL_TAG in _payload_text(capture.get("payload")):
                    violations.append({**_where(cell, row), "problem": f"captured payload holds {_RECALL_TAG}"})
        put("baselines_isolated", [v["problem"] for v in violations], violations = violations)

    captures = _check_captures(cell.get("context") or "", [cell])["detail"]
    problems = [f"{m.get('purpose')} call {m.get('call_id')}: {m.get('problem') or 'captures ' + str(m.get('captures'))}"
                for m in captures["mismatches"]]
    if answered and not captures["generation_calls"]:
        problems.append("no generation call to check")
    put("captures_complete", problems, **captures)

    thinking = _check_thinking(cell.get("context") or "", [cell])["detail"]
    problems = [p.get("problem") for p in thinking["problems"] if p.get("call_id") is not None or answered]
    put("thinking_off", problems, generation_calls = thinking["generation_calls"])

    evidence = result.get("tool_evidence") or {}
    if has_tool_exchange(case):
        capped = {e.get("capped_sha256") for e in evidence.values()}
        allowed = capped | ({_sha(MASK_PLACEHOLDER)} if policy == "mask" else set())
        problems, first = [], None
        if not evidence and status not in ("failed", "invalid_protocol"):
            problems.append("no tool_evidence recorded for a case with a tool exchange")
        for row in generations:
            shas = [_sha(m.get("content")) for m in _tool_messages(row.get("request"))]
            if shas and first is None:
                first = {"call_id": row.get("call_id"), "purpose": row.get("purpose"), "round": row.get("round"), "sha256": shas}
            if evidence and any(s not in allowed for s in shas):
                problems.append(f"{row.get('purpose')} call {row.get('call_id')}: a tool result is not the shared capped text")
        if answered and policy in ("native", "full") and first is None:
            problems.append(f"no {policy} generation request carried the tool exchange")
        put("tool_text_parity", problems, first_generation_tool_sha256 = first, capped_sha256 = sorted(c for c in capped if c))
    else:
        put("tool_text_parity", [], applies = False)

    needles = _middle_needles(case, evidence)
    leaks = []
    for row in generations:
        texts = [_payload_text(row.get("request"))] + [_payload_text(x.get("payload")) for x in row.get("captures") or []]
        if any(n in t for n in needles for t in texts):
            leaks.append(_where(cell, row))
    put("no_uncapped_middle", [f"the uncapped middle reached Studio in {len(leaks)} call(s)"] if leaks else [],
        applies = bool(needles), leaks = leaks, needles = len(needles))

    if policy == "summary":
        problems, calls = _summary_problems(cell, ctx, tuning, answered)
        put("summary_within_allocation", problems, summary_calls = calls)
    else:
        put("summary_within_allocation", [], applies = False)

    natural = None
    if policy == "native":
        finding, why = _no_room_finding(cell, ctx)
        if finding:
            findings.append(finding)
        natural = _natural_checkpoints(cell)
    failed = [name for name, check in checks.items() if check["applies"] and not check["passed"]]
    return {
        "case": cell.get("case"), "context": cell.get("context"), "policy": policy, "status": status,
        "passed": not failed, "failed": failed, "checks": checks, "findings": findings,
        "natural_checkpoints": natural, "tuning": dataclasses.asdict(tuning) if tuning else None,
    }


# --- the development run ------------------------------------------------------------------------


class DiagnosticRun(CellRunner):
    """One development run group (``dev/<run>/``): its cells at one tuning choice. Never opens
    the sealed answers (scored afterwards through ``scoring``); every cell gets ``validity.json``
    and ends ``invalid_protocol`` when a check fails."""

    # A reused Full cell keeps the terminal status of the cell it reuses: cannot_fit stays
    # cannot_fit (ruling R32).
    REUSE_KEEPS = TERMINAL_STATUSES

    def __init__(self, config: Config, client, *, capture_log: Optional[Path], cmdlines, run: str,
                 choice: Optional[dict], cases: dict[str, Case], full_size: Optional[int] = None,
                 store: Optional[ArtifactStore] = None):
        super().__init__(config, client, capture_log = capture_log, cmdlines = cmdlines,
                         store = store or dev_store(config, run))
        self.run = run
        self.choice = choice
        self.cases = cases
        self.full_size = full_size

    def _choice(self, policy: str) -> Optional[dict]:
        return self.choice if policy in TUNED_POLICIES else None

    def _policy_hash(self, policy: str) -> Optional[str]:
        return tuned_policy_hash(self.config, policy, self._choice(policy), self.summary_prompt, self.shorten_prompt)

    def window(self, policy: str, ctx: ContextConfig) -> Optional[int]:
        return self.full_size if policy == "full" else ctx.context_length

    def _run_cell(self, case: Case, ctx: ContextConfig, policy: str) -> bool:
        """Check the loaded window is this cell's size before anything is generated (ruling R46)."""
        size = self.window(policy, ctx)
        where = {"case": case.case_id, "context": ctx.name, "policy": policy, "run": self.run}
        try:
            problems = [] if _is_count(size) else [f"no window known for {policy}"]
            problems += verify_loaded_status(self.client.status(), context_length = size) if not problems else []
        except Exception as exc:  # noqa: BLE001 - infrastructure
            problems = [f"status: {type(exc).__name__}: {exc}"]
        if problems:
            self._infra(where, RuntimeError(f"the loaded model is not {size}: {problems}"))
            return False
        return super()._run_cell(case, ctx, policy)

    def _finish(self, attempt: Attempt, case: Case, ctx: ContextConfig, policy: str, result: dict) -> None:
        cell = {"case": case.case_id, "context": ctx.name, "policy": policy, "dir": str(attempt.dir),
                "result": result, "calls": _load_calls(attempt.dir)}
        tuning = replay_tuning(self.config.tuning, self._choice(policy)) if policy in TUNED_POLICIES else None
        validity = cell_validity(cell, case = case, ctx = ctx, tuning = tuning)
        _write_atomic(attempt.dir / VALIDITY_NAME, json.dumps(validity, sort_keys = True, indent = 1, default = str))
        result["validity"] = {"passed": validity["passed"], "failed": validity["failed"],
                              "findings": [f["kind"] for f in validity["findings"]]}
        result["run"] = self.run
        if policy == "native":
            result["natural_checkpoints"] = validity["natural_checkpoints"]
        if not validity["passed"]:
            result["status_before_validity"] = result["status"]
            result["status"] = "invalid_protocol"

    def _reuse_finish(self, attempt: Attempt, case: Case, context: str, source_context: str, result: dict) -> None:
        source = self.store.completed_attempt(
            case.case_id, source_context, "full", case_hash = case_hash(case), config_hash = self.config_digest,
            policy_hash = self._policy_hash("full"),
        )
        saved = _read_json(source / VALIDITY_NAME) if source else None
        passed = isinstance(saved, dict) and saved.get("passed") is True
        validity = {"case": case.case_id, "context": context, "policy": "full", "reused_from": source_context,
                    "source": str(source) if source else None, "passed": passed,
                    "failed": [] if passed else ["reused_source_validity"], "checks": {}, "findings": []}
        _write_atomic(attempt.dir / VALIDITY_NAME, json.dumps(validity, sort_keys = True, indent = 1, default = str))
        result["validity"] = {"passed": passed, "failed": validity["failed"], "findings": []}
        result["run"] = self.run
        if not passed and result["status"] == "completed":
            result["status_before_validity"] = "completed"
            result["status"] = "invalid_protocol"


def _restore_durable(store: ArtifactStore, cells: Sequence[tuple[str, str, str]]) -> int:
    """Copy back to local every completed durable attempt whose local copy is missing (a runtime
    restart leaves only Drive), verified by its complete.json, so scoring sees what Drive holds
    (ruling R40). Returns how many attempts were restored."""
    restored = 0
    for case_id, context, policy in cells:
        durable = store._durable_cell(case_id, context, policy)
        if durable is None or not durable.is_dir():
            continue
        for path in sorted(durable.glob("attempt-*")):
            target = store._cell(case_id, context, policy) / path.name
            done = _read_json(path / "complete.json")
            if target.exists() or not isinstance(done, dict) or not _verifies(path, done.get("files") or {}):
                continue
            for item in path.rglob("*"):
                if item.is_symlink():
                    raise RuntimeError(f"{item} is a symlink; attempt files are copied, never followed")
            shutil.copytree(path, target)
            if not _verifies(target, done["files"]):
                raise RuntimeError(f"restored copy {target} failed checksum verification")
            restored += 1
    return restored


def _latest_attempt_number(store: ArtifactStore, cell: tuple[str, str, str]) -> Optional[int]:
    attempts = store._attempts(*cell, local_only = True)
    return attempts[-1][0] if attempts else None


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding = "utf-8").splitlines() if line.strip()]


def _latest_scores(run_dir: Path) -> Optional[Path]:
    out = run_dir / DEV_DIR
    regrades = sorted(
        (int(m.group(1)), p) for p in out.glob("scores.regrade-*.jsonl")
        if (m := re.match(r"scores\.regrade-(\d+)\.jsonl$", p.name))
    )
    if regrades:
        return regrades[-1][1]
    original = out / scoring.SCORES_NAME
    return original if original.exists() else None


def score_group(config: Config, store: ArtifactStore, cells: Sequence[tuple[str, str, str]]) -> list[dict]:
    """Dev scoring through ``scoring.score_run`` only (ruling R40), over the registered cells, after
    restoring Drive-only attempts. Scores that still name each cell's latest attempt are reused;
    otherwise a regrade file records why. Each scores file is copied to Drive."""
    _restore_durable(store, cells)
    _restore_scores(store)
    run_dir = store.experiment_dir
    registered = sorted(set(cells))
    latest = _latest_scores(run_dir)
    reason = None
    if latest is not None:
        rows = _read_jsonl(latest)
        current = {(r["case_id"], r["context"], r["policy"]): r.get("attempt") for r in rows}
        same_attempts = set(current) == set(registered) and all(current[c] == _latest_attempt_number(store, c) for c in registered)
        digest = scoring.checker_hash()
        stale = sorted({r.get("checker_hash") for r in rows if r.get("checker_hash") != digest}, key = str)
        if same_attempts and not stale:
            return rows
        reason = (f"checkers changed since the last dev scoring (checker_hash {', '.join(map(str, stale))} -> {digest})"
                  if same_attempts else "new attempts since the last dev scoring (resume)")
    path = scoring.score_run(
        run_dir, "dev", cells = registered, answers_path = config.experiment_dir / SEALED_ANSWERS,
        regrade_reason = reason,
    )
    if config.durable_root is not None:
        store.require_mounted()
        for written in [path, *path.parent.glob(path.name.replace(".jsonl", ".reason.json"))]:
            _write_atomic(store.durable_attempt_dir(written), written.read_text(encoding = "utf-8"))
    return _read_jsonl(path)


def _restore_scores(store: ArtifactStore) -> None:
    """After a restart only Drive holds a run group's dev scores files: copy back (byte for byte)
    the ones missing locally, so a regrade numbers after them and never rewrites history."""
    local = store.experiment_dir / DEV_DIR
    durable = store.durable_attempt_dir(local) if store.durable_root is not None else None
    if durable is None or not durable.is_dir():
        return
    for path in sorted(durable.glob("scores*.json*")):
        target = local / path.name
        if not target.exists() and path.is_file() and not path.is_symlink():
            _copy_atomic(path, target)


def dev_score_rows(config: Config, run: str) -> list[dict]:
    """The latest dev scores rows of run group ``run`` (local, else Drive's copy); [] if unscored."""
    store = dev_store(config, run)
    _restore_scores(store)
    latest = _latest_scores(store.experiment_dir)
    return _read_jsonl(latest) if latest is not None else []


def dev_decision_runs(config: Config) -> list[str]:
    """Every run group whose scores feed a tuning decision or the confirmation: the fixed group,
    every candidate of every tuning step, and the confirmation."""
    return [FIXED_RUN, *(candidate_run(step, value) for step in TUNING_ORDER for value in getattr(config.tuning, step)),
            CONFIRMATION_RUN]


def stale_checker_rows(config: Config) -> list[str]:
    """``run:case/context/policy (checker_hash X)`` for every dev score row scored under other
    checkers than ``scoring.checker_hash()`` now (I3)."""
    digest = scoring.checker_hash()
    out = []
    for run in dev_decision_runs(config):
        for row in dev_score_rows(config, run):
            if row.get("checker_hash") != digest:
                out.append(f"{run}:{_cell_key(row)} (checker_hash {row.get('checker_hash')})")
    return out


def cell_usage(store: ArtifactStore, cell: tuple[str, str, str]) -> dict:
    """Cost and time of one cell over every attempt (both sides), by call purpose. Tokens are the
    prompt plus completion of every generation call; count calls are timed, not priced."""
    usage: dict[str, Any] = {
        "attempts": 0, "calls": 0, "calls_with_unknown_usage": 0, "prompt_tokens": 0, "completion_tokens": 0,
        "elapsed_s": 0.0, "by_purpose": {},
    }
    for _, path in store._attempts(*cell):
        usage["attempts"] += 1
        log = path / "calls.jsonl"
        if not log.exists():
            continue
        for row in _read_jsonl(log):
            purpose = row.get("purpose") or "unknown"
            kind = usage["by_purpose"].setdefault(purpose, {"calls": 0, "elapsed_s": 0.0})
            kind["calls"] += 1
            elapsed = row.get("elapsed_s")
            if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool):
                kind["elapsed_s"] += float(elapsed)
                usage["elapsed_s"] += float(elapsed)
            if purpose == "count":
                continue
            usage["calls"] += 1
            tokens = row.get("usage") if isinstance(row.get("usage"), dict) else {}
            if not all(_is_count(tokens.get(k)) for k in _USAGE_FIELDS):
                usage["calls_with_unknown_usage"] += 1
            for key in _USAGE_FIELDS:
                if _is_count(tokens.get(key)):
                    usage[key] += tokens[key]
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return usage


def _sum_usage(usages: Sequence[dict]) -> dict:
    keys = ("calls", "calls_with_unknown_usage", "prompt_tokens", "completion_tokens")
    total = {key: sum(u.get(key, 0) for u in usages) for key in keys}
    total["total_tokens"] = total["prompt_tokens"] + total["completion_tokens"]
    return total


def _cell_key(row: dict) -> str:
    return f"{row['case_id']}/{row['context']}/{row['policy']}"


def candidate_result(value: Any, choice: Optional[dict], rows: Sequence[dict], cost: dict) -> dict:
    """One candidate's dev numbers: accuracy over the attempted cells (DENOMINATOR_RULE) and its
    total cost (COST_RULE)."""
    invalid = sorted(_cell_key(r) for r in rows if r.get("status") == "invalid_protocol")
    counted = [r for r in rows if r.get("status") != "invalid_protocol"]
    correct = sum(1 for r in counted if r.get("label") == "correct")
    labels: dict[str, int] = {}
    statuses: dict[str, int] = {}
    for r in counted:
        labels[r.get("label")] = labels.get(r.get("label"), 0) + 1
    for r in rows:
        statuses[r.get("status")] = statuses.get(r.get("status"), 0) + 1
    total = dict(cost)
    total["total_tokens"] = total.get("prompt_tokens", 0) + total.get("completion_tokens", 0)
    return {
        "value": value, "choice": choice, "cells": len(rows), "attempted": len(counted), "correct": correct,
        "accuracy": correct / len(counted) if counted else None, "labels": labels, "statuses": statuses,
        "invalid_protocol": invalid, "cost": total,
    }


class NoValidCells(ValueError):
    """A tuning candidate has no attempted (non-invalid_protocol) cell: nothing to decide on."""


def choose(step_results: Sequence[dict]) -> dict:
    """The winner: highest dev accuracy (exact fractions, so 1/4 ties 2/8); then the lowest total
    cost; then the first candidate. Refuses (NoValidCells) when any candidate attempted no valid
    cell, so a step is never decided on all-invalid data. When an accuracy tie involves a
    candidate with unknown usage, cost cannot be compared, so the first tied candidate wins and
    ``decided_by`` says why (ruling R51)."""
    from fractions import Fraction

    empty = [r["value"] for r in step_results if not r["attempted"]]
    if empty:
        raise NoValidCells(f"candidate(s) {empty} have no attempted cell (all invalid_protocol or none registered)")
    accuracy = lambda result: Fraction(result["correct"], result["attempted"])
    best = max(accuracy(r) for r in step_results)
    tied = [i for i, r in enumerate(step_results) if accuracy(r) == best]
    decided_by = "accuracy"
    if len(tied) > 1 and any(step_results[i]["cost"].get("calls_with_unknown_usage") for i in tied):
        decided_by = "first_candidate_unknown_usage"
    elif len(tied) > 1:
        cheapest = min(step_results[i]["cost"]["total_tokens"] for i in tied)
        tied = [i for i in tied if step_results[i]["cost"]["total_tokens"] == cheapest]
        decided_by = "total_cost" if len(tied) == 1 else "first_candidate"
    index = tied[0]
    return {"index": index, "value": step_results[index]["value"], "decided_by": decided_by}


def _append_stage(config: Config, record: dict, name: str = STAGES_NAME) -> None:
    """Append one line to ``name`` (default dev/stages.jsonl), local and Drive: a stage run's loads
    and wall time feed the projection. Reads the local copy, else Drive's (after a restart)."""
    local = config.experiment_dir / name
    durable = Path(config.durable_root) / config.experiment_id / name if config.durable_root else None
    existing = local.read_text(encoding = "utf-8") if local.exists() else (
        durable.read_text(encoding = "utf-8") if durable is not None and durable.exists() else "")
    text = existing + json.dumps(record, sort_keys = True, default = str) + "\n"
    _require_mounted(config.durable_root)
    _write_atomic(local, text)
    if durable is not None:
        _write_atomic(durable, text)


HEARTBEATS_DIR = f"{DEV_DIR}/heartbeats"


def _write_heartbeat(config: Config, record: dict, directory: str = HEARTBEATS_DIR) -> None:
    """``dev/heartbeats/<run_id>.json`` (local and Drive): when this stage run was last alive."""
    beat = {"run_id": record["run_id"], "stage": record["stage"], "started": record["started"], "last_seen": time.time()}
    _write_record(config, f"{directory}/{record['run_id']}.json", beat)


def dev_stage_seconds(config: Config) -> dict:
    """Wall time of every dev stage run: finished runs by their wall_s, and runs with a started
    line but no finished one (killed mid-run) from start to their last heartbeat."""
    lines = _stage_records(config)
    finished = {r.get("run_id"): r for r in lines if r.get("event", "finished") == "finished"}
    finished_s = sum(float(r.get("wall_s") or 0.0) for r in finished.values())
    interrupted = []
    for line in lines:
        if line.get("event") != "started" or line.get("run_id") in finished:
            continue
        beat = _read_record(config, f"{HEARTBEATS_DIR}/{line['run_id']}.json")
        last = beat.get("last_seen") if isinstance(beat, dict) else None
        seconds = max(0.0, float(last) - float(line["started"])) if isinstance(last, (int, float)) else 0.0
        interrupted.append({"run_id": line["run_id"], "stage": line.get("stage"), "seconds": round(seconds, 3),
                            "heartbeat": last is not None})
    return {"finished_s": round(finished_s, 3), "interrupted_s": round(sum(i["seconds"] for i in interrupted), 3),
            "interrupted_runs": interrupted, "total_s": round(finished_s + sum(i["seconds"] for i in interrupted), 3)}


def _seconds(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def day3_other_seconds(config: Config) -> tuple[dict[str, float], list[str]]:
    """GPU-attached Day 3 time outside the dev stages (R48): preflight loads (both sizes),
    calibration and the Full fit, every run of each (ruling R52: ``runs/<kind>.jsonl``, local or
    Drive, so a re-run or a restart loses nothing). A record written before the run history
    existed counts once from its own file. Returns the seconds per component and the components
    with no record."""
    components: dict[str, float] = {}
    missing: list[str] = []
    preflights = _stage_records(config, PREFLIGHT_RUNS_NAME)
    for name in CONSTRAINED:
        runs = [_seconds(r.get("load_seconds")) for r in preflights if r.get("context") == name]
        if not runs:
            record = _read_record(config, f"{PREFLIGHT_DIR}/{name}.json")
            runs = [_seconds(record.get("load_seconds")) if isinstance(record, dict) else None]
        if any(v is not None for v in runs):
            components[f"preflight_{name}_s"] = sum(v for v in runs if v is not None)
        else:
            missing.append(f"preflight_{name}")
    for key, name, history in (("calibrate_s", CALIBRATION_NAME, CALIBRATION_RUNS_NAME),
                               ("full_fit_s", FULL_FIT_NAME, FULL_FIT_RUNS_NAME)):
        runs = [_seconds(r.get("elapsed_s")) for r in _stage_records(config, history)]
        if not runs:
            record = _read_record(config, name)
            seconds = _seconds(record.get("elapsed_s")) if isinstance(record, dict) else None
            if seconds is None and isinstance(record, dict):
                seconds = _seconds(record.get("load_seconds"))  # a record from before elapsed_s: at least its load
            runs = [seconds]
        if any(v is not None for v in runs):
            components[key] = sum(v for v in runs if v is not None)
        else:
            missing.append(key[:-2])
    return components, missing


def record_preflight(config: Config, name: str, record: dict) -> Path:
    """preflight's record for one size: ``preflight/<name>.json`` locally (as before), a Drive copy
    and a line in ``runs/preflight.jsonl`` (ruling R52), so its load time and the model path it
    saw survive a runtime restart and every preflight run counts against the budget."""
    text = json.dumps(record, indent = 2, default = str)
    path = config.experiment_dir / PREFLIGHT_DIR / f"{name}.json"
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(text, encoding = "utf-8")
    if config.durable_root is not None:
        _require_mounted(config.durable_root)
        _write_atomic(Path(config.durable_root) / config.experiment_id / PREFLIGHT_DIR / f"{name}.json", text)
    _append_stage(config, {"context": name, "load_seconds": record.get("load_seconds"), "at": time.time(),
                           "problems": len(record.get("problems") or [])}, PREFLIGHT_RUNS_NAME)
    return path


def _preflight_record_files(config: Config) -> list[Path]:
    """Each size's preflight record: this runtime's local file, else its Drive copy."""
    sides = [config.experiment_dir / PREFLIGHT_DIR]
    if config.durable_root is not None:
        sides.append(Path(config.durable_root) / config.experiment_id / PREFLIGHT_DIR)
    found: dict[str, Path] = {}
    for side in sides:
        for path in sorted(side.glob("*.json")):
            found.setdefault(path.name, path)
    return [found[name] for name in sorted(found)]


def _stage_records(config: Config, name: str = STAGES_NAME) -> list[dict]:
    for path in (config.experiment_dir / name,
                 *( [Path(config.durable_root) / config.experiment_id / name] if config.durable_root else [])):
        if path.exists():
            return _read_jsonl(path)
    return []


_NO_EXPECTATION = object()


class DevTuning:
    """``run --suite diagnostic --split dev``: each invocation runs the next pending stage (a tuning
    step, then the confirmation pass) to terminal cells, scores them on dev and writes the stage
    record. Loads each size the stage needs (constrained ones, then Full) and verifies it first."""

    def __init__(self, config: Config, client, *, capture_log: Optional[Path], cmdlines = None):
        self.config = config
        self.client = client
        self.capture_log = capture_log
        self.cmdlines = cmdlines or (lambda: running_llama_server_cmdlines())
        self.cases = {case.case_id: case for case in read_diagnostic_cases(config, "dev")}
        self.failures: list[dict] = []
        self._heartbeat: Callable[[], None] = lambda: None

    def _ensure_loaded(self, label: str, size: int, record: dict) -> list[str]:
        """Load ``size`` unless it is already what Studio reports, then verify status, the single
        llama-server command line, its flags and the pinned model revision."""
        entry: dict[str, Any] = {"context": label, "context_length": size, "loaded": False, "load_seconds": 0.0}
        record["loads"].append(entry)
        try:
            status = self.client.status()
            if verify_loaded_status(status, context_length = size):
                started = time.time()
                entry["load_reply"] = self.client.load(
                    load_payload(self.config.model.repo, self.config.model.gguf_variant, context_length = size)
                )
                entry.update(loaded = True, load_seconds = round(time.time() - started, 1))
                status = self.client.status()
            problems = verify_loaded_status(status, context_length = size)
            cmdlines = self.cmdlines()
            if len(cmdlines) != 1:
                problems.append(f"expected one llama-server process, found {len(cmdlines)}")
            else:
                problems += llama_server_flag_problems(cmdlines[0], context_length = size)
                problems += model_revision_problems(cmdlines[0], revision = self.config.model.revision)
            entry.update(status = status, llama_server_cmdlines = cmdlines)
        except Exception as exc:  # noqa: BLE001 - e.g. OOM on load
            problems = [f"loading {label} at {size} failed: {type(exc).__name__}: {exc}"]
        entry["problems"] = problems
        self._heartbeat()
        if problems:
            print(f"{label}: the loaded model is not a verified {size}-token window; nothing runs at this size:", file = sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file = sys.stderr)
        return problems

    def _todo(self, runner_: DiagnosticRun, cells):
        todo = []
        for case_id, context, policy in cells:
            case = self.cases[case_id]
            ctx = self.config.contexts[context]
            todo.append((case, context, self._beating(lambda case = case, ctx = ctx, policy = policy: runner_._run_cell(case, ctx, policy)), policy))
        return todo

    def _beating(self, go: Callable[[], bool]) -> Callable[[], bool]:
        def run() -> bool:
            try:
                return go()
            finally:
                self._heartbeat()
        return run

    def _run(self, groups: list[dict], runners: dict[str, DiagnosticRun], full_size: Optional[int],
             record: dict, *, resume: bool) -> bool:
        """Run every group's cells, one load per size. Returns False when a load failed verification."""
        def pending(run: DiagnosticRun, cells) -> list:
            return [c for c in cells if not (resume and run._done(self.cases[c[0]], c[1], c[2]))]

        try:
            current = self.client.status().get("context_length")
        except Exception:  # noqa: BLE001
            current = None
        order = sorted(CONSTRAINED, key = lambda name: self.config.contexts[name].context_length != current)
        for name in order:
            work = [(g, [c for c in g["cells"] if c[1] == name and c[2] != "full"]) for g in groups]
            work = [(g, cells) for g, cells in work if pending(runners[g["run"]], cells)]
            if not work:
                continue
            if self._ensure_loaded(name, self.config.contexts[name].context_length, record):
                return False
            for group, cells in work:
                runners[group["run"]]._cells(self._todo(runners[group["run"]], cells), resume = resume, stop_after = None)
        for group in groups:
            cells = [c for c in group["cells"] if c[2] == "full"]
            run = runners[group["run"]]
            if not cells or not pending(run, cells):
                continue
            if self._ensure_loaded("full", full_size, record):
                return False
            plan = plan_full_runs([(self.cases[case_id], context) for case_id, context, _ in cells])
            record["full_plan"] = plan
            todo = []
            for entry in plan:
                case, context = self.cases[entry["case_id"]], entry["context"]
                if entry["run"]:
                    ctx = self.config.contexts[context]
                    go = lambda case = case, ctx = ctx: run._run_cell(case, ctx, "full")
                else:
                    go = lambda case = case, context = context, src = entry["reused_from"]: run._reuse_cell(case, context, src)
                todo.append((case, context, self._beating(go), "full"))
            run._cells(todo, resume = resume, stop_after = None)
        return True

    def execute(self, *, resume: bool = False) -> int:
        stage = next_dev_stage(self.config)
        if stage not in (*TUNING_ORDER, "confirmation"):
            print(f"development tuning and confirmation are recorded; next stage: {stage}")
            return 0
        hooks = capture_hook_problems(self.capture_log)
        if hooks:
            print(f"capture hooks not verified active for {self.capture_log}: without them every cell fails "
                  "captures_complete and ends invalid_protocol (ruling R52).", file = sys.stderr)
            for problem in hooks:
                print(f"  - {problem}", file = sys.stderr)
            return 1
        preflight = [p for name in CONSTRAINED for p in preflight_record_problems(self.config.experiment_dir, name)]
        if preflight:
            print("preflight did not pass for both sizes, so nothing loads or runs; run preflight for "
                  f"{' and '.join(CONSTRAINED)} first:", file = sys.stderr)
            for problem in preflight:
                print(f"  - {problem}", file = sys.stderr)
            return 1
        winners = tuning_winners(self.config)
        full_included, full_size, full_note = (False, None, "Full runs with the first step only")
        if stage == TUNING_ORDER[0]:
            full_included, full_size, full_note = full_plan(self.config)
        groups = dev_stage_plan(self.config, list(self.cases.values()), winners, stage, full_included = full_included)
        runners = {
            g["run"]: DiagnosticRun(self.config, self.client, capture_log = self.capture_log, cmdlines = self.cmdlines,
                                    run = g["run"], choice = g["choice"], cases = self.cases, full_size = full_size)
            for g in groups
        }
        done = [(g["run"], *c) for g in groups for c in g["cells"] if runners[g["run"]]._done(self.cases[c[0]], c[1], c[2])]
        if done and not resume:
            print(f"{len(done)} {stage} cell(s) already completed (first {'/'.join(done[0])}); pass --resume to skip "
                  "them, or use a new experiment_id. Nothing is scored twice.", file = sys.stderr)
            return 2
        record: dict[str, Any] = {"stage": stage, "started": time.time(), "resume": resume, "loads": [],
                                  "groups": [g["run"] for g in groups], "full": full_note,
                                  "run_id": uuid.uuid4().hex, "event": "finished"}
        # A started line first, then a heartbeat after every load and cell: a stage killed mid-run
        # still counts from its start to its last heartbeat (ruling R48).
        _append_stage(self.config, {"event": "started", "run_id": record["run_id"], "stage": stage,
                                    "started": record["started"]})
        self._heartbeat = lambda: _write_heartbeat(self.config, record)
        self._heartbeat()
        print(f"dev stage {stage}: {sum(len(g['cells']) for g in groups)} cell(s) in {', '.join(record['groups'])}", flush = True)
        loaded = False
        try:
            loaded = self._run(groups, runners, full_size, record, resume = resume)
        except Exception as exc:  # noqa: BLE001 - e.g. Studio gone
            self.failures.append({"stage": stage, "error": f"{type(exc).__name__}: {exc}"})
            print(f"INFRA FAILURE {self.failures[-1]}", file = sys.stderr, flush = True)
        failures = self.failures + [f for run in runners.values() for f in run.failures]
        record.update(finished = time.time(), infra_failures = failures,
                      cells_completed = sum(run.completed for run in runners.values()))
        record["wall_s"] = round(record["finished"] - record["started"], 3)
        _append_stage(self.config, record)
        if not loaded or failures:
            print(f"{stage}: not every cell is terminal ({len(failures)} infrastructure failure(s)); rerun with --resume",
                  file = sys.stderr)
            return 1
        try:
            scored = {g["run"]: score_group(self.config, runners[g["run"]].store, g["cells"]) for g in groups}
        except RuntimeError as exc:
            print(f"{stage}: not scoring yet: {exc}", file = sys.stderr)
            return 1
        if stage == "confirmation":
            path = self._confirmation(groups[0], runners[groups[0]["run"]], scored[groups[0]["run"]])
            print(f"confirmation: {path}")
            return 0
        return self._tuning_record(stage, groups, runners, scored, winners)

    def rescore(self) -> int:
        """``run --suite diagnostic --split dev --rescore``: no Studio. Every recorded stage's run
        groups are scored again through ``score_group`` (a regrade with its reason wherever a row's
        checker_hash is not the current one), then the tuning records and the confirmation record
        are rewritten from those scores. A tuning winner that would change is not written: the later
        steps ran at the old winner, so the development phase starts over under a new experiment_id."""
        winners: dict = {}
        for stage in [*TUNING_ORDER, "confirmation"]:
            name = CONFIRMATION_NAME if stage == "confirmation" else f"{TUNING_DIR}/{stage}.json"
            recorded = _read_record(self.config, name)
            if not isinstance(recorded, dict):
                print(f"{stage}: not recorded yet, nothing to rescore from here on")
                return 0
            full_included, full_size = False, None
            if stage == TUNING_ORDER[0]:
                full_included, full_size, _ = full_plan(self.config)
            groups = dev_stage_plan(self.config, list(self.cases.values()), winners, stage, full_included = full_included)
            runners = {g["run"]: DiagnosticRun(self.config, None, capture_log = None, cmdlines = self.cmdlines, run = g["run"],
                                               choice = g["choice"], cases = self.cases, full_size = full_size) for g in groups}
            try:
                scored = {g["run"]: score_group(self.config, runners[g["run"]].store, g["cells"]) for g in groups}
            except RuntimeError as exc:
                print(f"{stage}: cannot rescore: {exc}", file = sys.stderr)
                return 1
            if stage == "confirmation":
                print(f"confirmation rescored: {self._confirmation(groups[0], runners[groups[0]['run']], scored[groups[0]['run']])}")
                return 0
            code = self._tuning_record(stage, groups, runners, scored, winners, expect_winner = recorded.get("winner"))
            if code:
                return code
            winners[stage] = recorded["winner"]
        return 0

    def _tuning_record(self, stage, groups, runners, scored, winners, *, expect_winner: Any = _NO_EXPECTATION) -> int:
        candidates = [g for g in groups if g["run"] != FIXED_RUN]
        results = []
        for group in candidates:
            store = runners[group["run"]].store
            cost = _sum_usage([cell_usage(store, cell) for cell in group["cells"]])
            result = candidate_result(group["choice"][stage], group["choice"], scored[group["run"]], cost)
            result.update(run = group["run"], scores = str(_latest_scores(store.experiment_dir)))
            results.append(result)
        if any(g["cells"] for g in candidates):
            try:
                picked = choose(results)
            except NoValidCells as exc:
                print(f"{stage}: no winner recorded, the step stays pending: {exc}. Every cell's validity.json says "
                      "why; fix the protocol problem and rerun under a new experiment_id.", file = sys.stderr)
                return 1
        else:
            picked = {"index": 0, "value": results[0]["value"], "decided_by": "no_affected_policy_configured"}
        if expect_winner is not _NO_EXPECTATION and picked["value"] != expect_winner:
            print(f"{stage}: rescored under the current checkers the winner would be {picked['value']}, not the recorded "
                  f"{expect_winner}. Regrade score files (scores.regrade-N.jsonl with their reasons) were written for the "
                  f"stages up to and including {stage}, but tuning/{stage}.json and the later records are not rewritten: "
                  f"the later steps ran at {expect_winner}. Freeze still refuses (the later stages' rows are still from "
                  "the old checkers); start development over under a new experiment_id (pre-freeze, development only).",
                  file = sys.stderr)
            return 1
        winner = candidates[picked["index"]]["choice"]
        fixed = next((g for g in groups if g["run"] == FIXED_RUN), None)
        record = {
            "step": stage, "key": stage, "order": list(TUNING_ORDER), "candidates": list(getattr(self.config.tuning, stage)),
            "policies": list(step_policies(stage, self.config.policies)),
            "fixed_earlier": {k: winners[k] for k in TUNING_ORDER[:TUNING_ORDER.index(stage)]},
            "later_at_first_candidate": {k: getattr(self.config.tuning, k)[0] for k in TUNING_ORDER[TUNING_ORDER.index(stage) + 1:]},
            "results": results, "winner": picked["value"], "winner_index": picked["index"],
            "decided_by": picked["decided_by"], "choice": winner,
            "tuning": dataclasses.asdict(replay_tuning(self.config.tuning, winner)),
            "denominator_rule": DENOMINATOR_RULE, "cost_rule": COST_RULE,
            "tie_rule": "highest accuracy, then lowest total cost, then the first candidate",
            "fixed_run": {"run": FIXED_RUN, "cells": len(fixed["cells"]),
                          "scores": str(_latest_scores(runners[FIXED_RUN].store.experiment_dir))} if fixed else None,
            "split": "dev", "generation": _generation_id(self.config), "config_hash": config_hash(self.config),
            "generated_at": time.time(),
        }
        path = _write_record(self.config, f"{TUNING_DIR}/{stage}.json", record)
        for r in results:
            acc = "n/a" if r["accuracy"] is None else f"{r['correct']}/{r['attempted']}"
            print(f"{stage}={r['value']}: dev accuracy {acc}, {r['cost']['total_tokens']} tokens, "
                  f"{len(r['invalid_protocol'])} invalid_protocol")
        print(f"{stage}: winner {picked['value']} (by {picked['decided_by']}) -> {path}")
        return 0

    def _confirmation(self, group: dict, run: DiagnosticRun, rows: list[dict]) -> Path:
        """Frozen-config dev evidence: the confirmation cells' scores beside the fixed Native/Full
        scores, each with its label and reason (the abstention phrases and checker edge cases are
        reviewed against these real outputs before freeze, ruling R41; nothing changes a checker
        automatically), per-policy accuracy, whether each cell repeated its tuning run, and the
        observed Native checkpoints per dev case and size."""
        policies = self.config.policies
        fixed_store = dev_store(self.config, FIXED_RUN)
        fixed_full = [c for c in dev_cells(list(self.cases.values()), ["native", "full"]) if c[2] in policies]
        fixed_rows = _read_jsonl(_latest_scores(fixed_store.experiment_dir)) if _latest_scores(fixed_store.experiment_dir) else []
        keep = ("case_id", "context", "policy", "status", "label", "reason", "matched", "checker", "prediction", "attempt")
        scores = [{"run": CONFIRMATION_RUN, **{k: r.get(k) for k in keep}} for r in rows]
        scores += [{"run": FIXED_RUN, **{k: r.get(k) for k in keep}} for r in fixed_rows]
        accuracy = {}
        for policy in sorted({r["policy"] for r in scores}):
            mine = [r for r in scores if r["policy"] == policy]
            accuracy[policy] = candidate_result(None, None, mine, {})
            accuracy[policy].pop("cost")
            for context in CONSTRAINED:
                sub = candidate_result(None, None, [r for r in mine if r["context"] == context], {})
                accuracy[policy][context] = {k: sub[k] for k in ("attempted", "correct", "accuracy", "invalid_protocol")}
        repeats = []
        winners = group["choice"]
        for r in rows:
            step = _final_policy_step(r["policy"], policies)
            if step is None:
                continue
            tuning_run = candidate_run(step, winners[step])
            latest = _latest_scores(dev_store(self.config, tuning_run).experiment_dir)
            earlier = next((t for t in (_read_jsonl(latest) if latest else [])
                            if (t["case_id"], t["context"], t["policy"]) == (r["case_id"], r["context"], r["policy"])), None)
            repeats.append({"cell": _cell_key(r), "tuning_run": tuning_run,
                            "same_prediction": earlier is not None and earlier.get("prediction") == r.get("prediction"),
                            "same_label": earlier is not None and earlier.get("label") == r.get("label")})
        checkpoints, findings = {}, []
        minimum = self.config.diagnostics.min_checkpoints
        for case_id, context, policy in fixed_full:
            if policy != "native":
                continue
            found = fixed_store.completed_attempt(case_id, context, "native", case_hash = case_hash(self.cases[case_id]),
                                                  config_hash = config_hash(self.config), policy_hash = None)
            result = _read_json(found / "result.json") if found else {}
            validity = _read_json(found / VALIDITY_NAME) if found else {}
            observed = (result or {}).get("natural_checkpoints")
            checkpoints[f"{case_id}/{context}"] = {"observed": observed, "below_min": not _is_count(observed) or observed < minimum}
            findings += [{"cell": f"{case_id}/{context}/native", **{k: f.get(k) for k in ("kind", "summary")}}
                         for f in (validity or {}).get("findings") or []]
        record = {
            "split": "dev", "choice": winners, "tuning": dataclasses.asdict(replay_tuning(self.config.tuning, winners)),
            "run": CONFIRMATION_RUN, "cells": len(rows), "scores": scores, "accuracy": accuracy,
            "repeats_tuning": repeats, "native_checkpoints": checkpoints, "min_checkpoints": minimum,
            "native_below_min": sorted(k for k, v in checkpoints.items() if v["below_min"]),
            "findings": findings, "tool_text_parity_across_cells": _cross_cell_parity(self.config),
            "invalid_protocol": sorted(f"{r['run']}:{_cell_key(r)}" for r in scores if r["status"] == "invalid_protocol"),
            "review": {
                "note": "R41: check the abstention phrase list and checker edge cases against these real outputs "
                        "before freeze; any change is development-only and never automatic",
                "uncertain": [f"{r['run']}:{_cell_key(r)}" for r in scores if r["label"] == "uncertain"],
                "checkers": sorted({r["checker"] for r in scores if r.get("checker")}),
            },
            "generation": _generation_id(self.config), "config_hash": config_hash(self.config), "generated_at": time.time(),
        }
        if record["native_below_min"]:
            print(f"dev Native cells below {minimum} observed checkpoints: {record['native_below_min']} "
                  "(adjust diagnostics.target_tokens on dev and regenerate under a new experiment_id before freeze)",
                  file = sys.stderr)
        return _write_record(self.config, CONFIRMATION_NAME, record)


def _cross_cell_parity(config: Config) -> dict:
    """Check 4 across cells: every dev cell of a (case, size) recorded the same capped tool text
    (each cell's own validity already checked its generation requests against it)."""
    seen: dict[str, dict[str, list[str]]] = {}
    for path in sorted((config.experiment_dir / DEV_DIR).rglob(VALIDITY_NAME)):
        validity = _read_json(path)
        check = ((validity or {}).get("checks") or {}).get("tool_text_parity") or {}
        if not check.get("applies") or not check.get("capped_sha256"):
            continue
        key = f"{validity.get('case')}/{validity.get('context')}"
        seen.setdefault(key, {}).setdefault(",".join(check["capped_sha256"]), []).append(str(path.parent))
    return {
        "cells_by_capped_sha256": {key: {sha: len(paths) for sha, paths in shas.items()} for key, shas in seen.items()},
        "differs": sorted(key for key, shas in seen.items() if len(shas) > 1),
    }


# --- held-out cost projection --------------------------------------------------------------------


def heldout_matrix(heldout: Sequence[tuple[str, bool]], policies: Sequence[str]) -> dict[str, int]:
    """Cell counts of the held-out matrix by ``policy/context``: Native, Trim and Summary on every
    case at both sizes, Mask on the cases with a tool exchange, and Full once per tool-free case
    plus once per size for each tool case (``plan_full_runs``), under ``full/full``."""
    tools = sum(1 for _, tool in heldout if tool)
    matrix: dict[str, int] = {}
    for policy in policies:
        if policy == "full":
            matrix["full/full"] = (len(heldout) - tools) + len(CONSTRAINED) * tools
            continue
        for context in CONSTRAINED:
            matrix[f"{policy}/{context}"] = tools if policy == "mask" else len(heldout)
    return matrix


def project_heldout(
    *, measured: Sequence[dict], loads: dict[str, list[float]], wall_s: float, heldout: Sequence[tuple[str, bool]],
    policies: Sequence[str], budget_hours: float, other_spent: Optional[dict[str, float]] = None,
    proxies: Optional[dict[str, str]] = None,
) -> dict:
    """Project the held-out matrix from measured dev time, and cut scope in the spec's order when it
    does not fit what is left of ``budget_hours``.

    ``measured``: one row per dev cell, ``{"policy", "context", "ran", "by_purpose": {purpose:
    {"calls", "elapsed_s"}}}`` (all attempts). Seconds per cell for a ``policy/context`` is the
    mean over the dev cells that ran (Full: over every Full cell, under ``full/full``; Summary's
    candidates pooled). Projected time = (cells x seconds per cell + one load per size) x
    overhead, where overhead = measured stage wall time / (call time + load time), at least 1.
    Spent = the larger of the two for the dev stages, plus ``other_spent`` (preflights,
    calibration, Full fit: everything GPU-attached on Day 3, ruling R48). If the
    projection is over the remaining budget, Mask is cut first (SPEC_CUT_ORDER); the other cuts
    are LongMemEval's, so if it still does not fit the run stops before freeze. No validity gate
    is ever cut. ``proxies`` (policy -> measured policy) projects a policy with no dev cell yet at
    another's per-cell time at the same size (the early projection's lower bound, EARLY_PROXY_RULE)."""
    per_kind: dict[str, dict] = {}
    for row in measured:
        for purpose, kind in (row.get("by_purpose") or {}).items():
            total = per_kind.setdefault(purpose, {"calls": 0, "elapsed_s": 0.0})
            total["calls"] += kind.get("calls", 0)
            total["elapsed_s"] += kind.get("elapsed_s", 0.0)
    for total in per_kind.values():
        total["mean_s"] = total["elapsed_s"] / total["calls"] if total["calls"] else None
    per_cell: dict[str, dict] = {}
    for row in measured:
        if not row.get("ran"):
            continue
        key = "full/full" if row["policy"] == "full" else f"{row['policy']}/{row['context']}"
        cell = per_cell.setdefault(key, {"cells": 0, "elapsed_s": 0.0})
        cell["cells"] += 1
        cell["elapsed_s"] += sum(k.get("elapsed_s", 0.0) for k in (row.get("by_purpose") or {}).values())
    for cell in per_cell.values():
        cell["mean_s"] = cell["elapsed_s"] / cell["cells"]
    load_means = {name: sum(v) / len(v) for name, v in loads.items() if v}
    call_s = sum(c["elapsed_s"] for c in per_cell.values())
    load_s = sum(sum(v) for v in loads.values())
    measured_s = call_s + load_s
    overhead = max(1.0, wall_s / measured_s) if measured_s > 0 and wall_s > 0 else 1.0
    dev_s = max(wall_s, measured_s)
    spent_components = {**(other_spent or {}), "dev_stages_s": round(dev_s, 3)}
    spent_s = sum(spent_components.values())
    ceiling_s = budget_hours * 3600.0
    remaining_s = ceiling_s - spent_s

    proxied: dict[str, str] = {}

    def projected(kept: Sequence[str]) -> tuple[float, dict, list[str]]:
        matrix = heldout_matrix(heldout, kept)
        problems, compute = [], 0.0
        for key, n in matrix.items():
            if n and key not in per_cell:
                policy, _, context = key.partition("/")
                stand_in = f"{(proxies or {}).get(policy)}/{context}"
                if stand_in in per_cell:
                    proxied[key] = stand_in
                    compute += n * per_cell[stand_in]["mean_s"]
                    continue
                problems.append(f"{key}: no measured dev cell to project {n} held-out cell(s) from")
                continue
            compute += n * per_cell[key]["mean_s"] if n else 0.0
        sizes = [*CONSTRAINED, *(["full"] if "full" in kept else [])]
        load_total = 0.0
        for name in sizes:
            if name in load_means:
                load_total += load_means[name]
            elif load_means:
                load_total += max(load_means.values())  # unmeasured: the slowest measured load
            else:
                problems.append(f"no measured model load to project the {name} load from")
        return (compute + load_total) * overhead, matrix, problems

    kept = list(policies)
    total_s, matrix, problems = projected(kept)
    record: dict[str, Any] = {
        "ceiling_hours": budget_hours, "ceiling_s": ceiling_s, "spent_s": round(spent_s, 1),
        "spent_components": spent_components,
        "remaining_s": round(remaining_s, 1), "overhead_ratio": round(overhead, 4),
        "measured_call_s": round(call_s, 1), "measured_load_s": round(load_s, 1), "measured_wall_s": round(wall_s, 1),
        "per_call_kind": per_kind, "per_cell": per_cell, "load_seconds": load_means,
        "projected_before_cuts_s": round(total_s, 1), "matrix_before_cuts": matrix,
        "cut_order": list(SPEC_CUT_ORDER), "cuts": [], "validity_gates_cut": [],
        "rule": ("projected = (held-out cells x mean measured seconds per dev cell of that policy/size, Summary's "
                 "candidates pooled and Full pooled over sizes, + one load per size) x overhead; spent = every "
                 "GPU-attached Day 3 component in spent_components (preflights, calibration, Full fit, every dev "
                 "stage including interrupted ones); fits when projected <= ceiling - spent; cut in the spec's "
                 "order, never a validity gate"),
    }
    fits = not problems and total_s <= remaining_s
    if not fits and not problems and "mask" in kept:
        before = total_s
        kept.remove("mask")
        total_s, matrix, problems = projected(kept)
        record["cuts"].append({
            "cut": "mask", "order": 1, "at": time.time(),
            "reason": (f"projected {before / 3600:.2f} h of held-out work exceeds the {remaining_s / 3600:.2f} h left of the "
                       f"{budget_hours:g} h budget ({spent_s / 3600:.2f} h of Day 3 GPU time spent); Mask is first in the "
                       "spec's cut order, decided on measured cost, never on held-out accuracy"),
            "projected_before_s": round(before, 1), "projected_after_s": round(total_s, 1),
        })
        fits = not problems and total_s <= remaining_s
    record.update(
        projected_s = round(total_s, 1), projected_hours = round(total_s / 3600, 3), matrix = matrix,
        heldout_policies = kept, problems = problems, fits = fits, proxied = proxied,
    )
    if not fits:
        record["next_step"] = ("stop before freeze and bring projection.json to the user: the remaining cuts "
                               "(Full on LongMemEval, LongMemEval held-out 40 to 25) are Day 4 scope, and no "
                               "validity gate is ever cut")
    return record


def heldout_shape(config: Config) -> list[tuple[str, bool]]:
    """The held-out cases' ids and whether each has a source tool exchange: structure only, for the
    projection. Nothing of theirs is sent to Studio, counted against a candidate or scored."""
    return [(case.case_id, has_tool_exchange(case)) for case in read_diagnostic_cases(config, "heldout")]


def _dev_measured(config: Config, cases: Sequence[Case]) -> list[dict]:
    """Every registered dev cell of every recorded run group, with its per-purpose time."""
    policies = config.policies
    groups: list[tuple[str, list]] = [(FIXED_RUN, dev_cells(cases, [p for p in ("native", "full") if p in policies]))]
    winners = tuning_winners(config)
    for step in TUNING_ORDER:
        for value in getattr(config.tuning, step):
            groups.append((candidate_run(step, value), dev_cells(cases, step_policies(step, policies))))
    if len(winners) == len(TUNING_ORDER):
        groups.append((CONFIRMATION_RUN, dev_cells(cases, [p for p in TUNED_POLICIES if p in policies])))
    rows = []
    for run, cells in groups:
        store = dev_store(config, run)
        for cell in cells:
            usage = cell_usage(store, cell)
            if not usage["attempts"]:
                continue
            rows.append({"run": run, "case": cell[0], "context": cell[1], "policy": cell[2],
                         "ran": bool(usage["by_purpose"]), "by_purpose": usage["by_purpose"]})
    return rows


def _measured_loads(config: Config, stages: Sequence[dict]) -> dict[str, list[float]]:
    loads: dict[str, list[float]] = {}
    for stage in stages:
        if stage.get("event", "finished") != "finished":
            continue
        for load in stage.get("loads") or []:
            if load.get("loaded") and not load.get("problems"):
                loads.setdefault(load["context"], []).append(float(load.get("load_seconds") or 0.0))
    fit = _read_record(config, FULL_FIT_NAME) or {}
    if "full" not in loads and isinstance(fit.get("load_seconds"), (int, float)):
        loads["full"] = [float(fit["load_seconds"])]
    return loads


def _projection_record(config: Config, *, proxies: Optional[dict[str, str]] = None) -> dict:
    """The held-out projection from every dev cell measured so far (R48 accounting)."""
    cases = read_diagnostic_cases(config, "dev")
    measured = _dev_measured(config, cases)
    stages = _stage_records(config)
    loads = _measured_loads(config, stages)
    included, _, full_note = full_plan(config)
    policies = [p for p in config.policies if p != "full" or included]
    dev_time = dev_stage_seconds(config)
    other, missing = day3_other_seconds(config)
    record = project_heldout(
        measured = measured, loads = loads, wall_s = dev_time["total_s"],
        heldout = heldout_shape(config), policies = policies, budget_hours = config.diagnostics.gpu_hours_budget,
        other_spent = other, proxies = proxies,
    )
    record.update(dev_stage_time = dev_time, spent_components_missing = missing, full = full_note, gpu = config.environment.gpu_name, dev_cells_measured = len(measured),
                  stage_runs = sum(1 for st in stages if st.get("event", "finished") == "finished"), generation = _generation_id(config), config_hash = config_hash(config),
                  generated_at = time.time())
    return record


def _archive_record(config: Config, name: str) -> Optional[str]:
    """Keep the current ``name`` (say projection.json) as ``projection.<n>.json``, local and Drive,
    before it is replaced; ``n`` is the first number free on both sides. Returns the kept name."""
    current = None
    for side in [config.experiment_dir, *([Path(config.durable_root) / config.experiment_id] if config.durable_root else [])]:
        if (side / name).is_file():
            current = (side / name).read_text(encoding = "utf-8")
            break
    if current is None:
        return None
    stem, suffix = name.rsplit(".", 1)
    sides = [config.experiment_dir, *([Path(config.durable_root) / config.experiment_id] if config.durable_root else [])]
    n = 1
    while any((side / f"{stem}.{n}.{suffix}").exists() for side in sides):
        n += 1
    kept = f"{stem}.{n}.{suffix}"
    _require_mounted(config.durable_root)
    for side in sides:
        _write_atomic(side / kept, current)
    return kept


def write_projection(config: Config, *, reproject: bool = False) -> dict:
    """After the confirmation pass: measured seconds per call kind on this GPU, the projected
    held-out matrix against ``diagnostics.gpu_hours_budget``, and any scope cut -> projection.json.
    An existing projection.json is replaced only by ``reproject`` (``run ... --reproject``) or when
    its ``ceiling_hours`` is not the config's budget; the old one is kept as projection.<n>.json."""
    if not isinstance(_read_record(config, CONFIRMATION_NAME), dict):
        raise ValueError("the projection comes after the confirmation pass; run --split dev until it is recorded")
    record = _projection_record(config)
    previous = _read_record(config, PROJECTION_NAME)
    if isinstance(previous, dict):
        kept = _archive_record(config, PROJECTION_NAME)
        record["replaces"] = {"kept_as": kept, "reason": "--reproject" if reproject else (
            f"ceiling_hours {previous.get('ceiling_hours')} differs from diagnostics.gpu_hours_budget "
            f"{config.diagnostics.gpu_hours_budget}")}
    _write_record(config, PROJECTION_NAME, record)
    return record


def projection_stale(config: Config) -> bool:
    """projection.json exists but was projected against another budget than the config's."""
    record = _read_record(config, PROJECTION_NAME)
    return isinstance(record, dict) and record.get("ceiling_hours") != config.diagnostics.gpu_hours_budget


EARLY_PROJECTION_NAME = "projection.early.json"
EARLY_PROXY = {"mask": "trim", "summary": "trim"}
EARLY_PROXY_RULE = (
    "after the first tuning step (fixed Native/Full cells and Trim's candidates), a policy with no dev "
    "cell yet is projected at Trim's mean seconds per cell at the same size: a lower bound, since Mask "
    "and Summary make the same final call plus their own; the projection stops dev tuning only when even "
    "that lower bound does not fit what is left after the Mask-first cut"
)


def write_early_projection(config: Config) -> dict:
    """``projection.early.json`` (local and Drive): the held-out projection from the first tuning
    step's measured cells against what is left of the budget (R48), Mask and Summary at Trim's
    per-cell time (EARLY_PROXY_RULE). A re-run keeps the previous one as projection.early.<n>.json."""
    if not isinstance(_read_record(config, f"{TUNING_DIR}/{TUNING_ORDER[0]}.json"), dict):
        raise ValueError(f"the early projection comes after the first tuning step ({TUNING_ORDER[0]})")
    record = _projection_record(config, proxies = EARLY_PROXY)
    record.update(early = True, proxy_rule = EARLY_PROXY_RULE, after_step = TUNING_ORDER[0])
    if isinstance(_read_record(config, EARLY_PROJECTION_NAME), dict):
        record["replaces"] = {"kept_as": _archive_record(config, EARLY_PROJECTION_NAME)}
    _write_record(config, EARLY_PROJECTION_NAME, record)
    return record


def early_projection_problem(config: Config) -> Optional[str]:
    """None when dev tuning may go on: before the first step is recorded, or when the early
    projection (written now if missing or projected against another budget) fits after its cuts.
    Otherwise the message to stop on."""
    if not isinstance(_read_record(config, f"{TUNING_DIR}/{TUNING_ORDER[0]}.json"), dict):
        return None
    record = _read_record(config, EARLY_PROJECTION_NAME)
    if not isinstance(record, dict) or record.get("ceiling_hours") != config.diagnostics.gpu_hours_budget:
        record = write_early_projection(config)
    if record.get("fits") is True:
        return None
    left = float(record.get("remaining_s") or 0.0) / 3600
    cuts = [c.get("cut") for c in record.get("cuts") or []]
    detail = "; ".join(record.get("problems") or [])
    return (f"early projection ({EARLY_PROJECTION_NAME}): projected {record.get('projected_hours', 0):.2f} h > "
            f"{left:.2f} h left of {record.get('ceiling_hours'):g} h even after the cuts {cuts}; stop before spending "
            f"more dev time and bring {EARLY_PROJECTION_NAME} to the user" + (f" ({detail})" if detail else ""))


# --- freeze: data, checkers, tuned policies, pins and scope, before any held-out cell -------------

FREEZE_DIR = "freeze"
FREEZE_FILE = "freeze.json"
FREEZE_NAME = f"{FREEZE_DIR}/{FREEZE_FILE}"
FREEZE_SCHEMA = 1
REQUIREMENTS_LOCK_PATH = Path(__file__).resolve().parent / "requirements.lock.txt"
MASK_ELIGIBILITY_RULE = (
    "Mask runs only on cases whose source holds a real tool exchange (an assistant tool call answered "
    "by a tool result: has_tool_exchange), never decided by the case's tags (ruling R35); its report "
    "shows its own denominator"
)
EXCLUSION_RULE = (
    "A held-out case is excluded only when its probe is independently verified ambiguous or broken: an "
    "audit of the case text and its sealed answer, never a policy's held-out output (a Full miss alone "
    "proves nothing; Full is not an upper bound). An excluded case is excluded for every policy and "
    "size, never regenerated or edited, and every exclusion is reported with its evidence (spec 5)."
)
# Everything that decides a diagnostic cell's validity (validity.json and the status it forces). Their
# source is hashed into the freeze, so a later edit cannot silently regrade held-out cells.
VALIDITY_FUNCTIONS = (
    cell_validity, _summary_problems, _natural_checkpoints, _middle_needles, _tool_messages, _sha,
    _check_captures, _check_thinking, _entry, _no_room_finding, _search_results, _dropped_without_checkpoint,
    _int0, _is_count, _calls, _result, _where, _payload_text, _strings, has_tool_exchange, thinking_problems,
    DiagnosticRun._finish, DiagnosticRun._reuse_finish,
)
_GGUF_SPLIT = re.compile(r"^(?P<stem>.+)-(?P<index>[0-9]{5})-of-(?P<count>[0-9]{5})\.gguf$")


class FreezeRefused(ValueError):
    """Development is not finished (or not durable), so there is nothing to freeze yet."""


class FreezeMismatch(RuntimeError):
    """A completed freeze already exists with other content: freeze.json is immutable."""


def validity_source_hash() -> str:
    """sha256 of the source of every function that decides a cell's validity, in a fixed order,
    plus the constants they compare against."""
    digest = hashlib.sha256()
    for function in VALIDITY_FUNCTIONS:
        digest.update(f"{function.__module__}.{function.__qualname__}\n".encode("utf-8"))
        digest.update(inspect.getsource(function).encode("utf-8"))
    constants = {
        "generations": list(_GENERATIONS), "recall_tag": _RECALL_TAG, "mask_placeholder": MASK_PLACEHOLDER,
        "no_room_text": STUDIO_NO_ROOM_TEXT, "chunk_tokens": STUDIO_CHUNK_TOKENS,
    }
    digest.update(_canonical(constants).encode("utf-8"))
    return digest.hexdigest()


def _checkout_commit() -> Optional[str]:
    from experiments.auto_compaction.studio_adapter import _git_commit

    return _git_commit(Path(__file__).resolve().parents[2])


HARNESS_DIR = "experiments/auto_compaction"


def _harness_porcelain() -> Optional[str]:
    """``git status --porcelain -- experiments/auto_compaction`` of the checkout (None if git fails):
    the commit pin means nothing if the harness has uncommitted or untracked changes (R57)."""
    import subprocess

    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", HARNESS_DIR], cwd = Path(__file__).resolve().parents[2],
                             capture_output = True, text = True, timeout = 30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def harness_change_problems() -> list[str]:
    status = _harness_porcelain()
    if status is None:
        return [f"pins.commit: cannot read git status of {HARNESS_DIR}"]
    if status.strip():
        changed = [line.strip() for line in status.splitlines() if line.strip()]
        return [f"pins.commit: {HARNESS_DIR} has uncommitted or untracked changes: {changed[:10]}"]
    return []


def dev_checkpoint_shortfall(config: Config) -> list[dict]:
    """Every dev Native cell (Native runs once, in the fixed group every tuning step and the
    confirmation reuse; the confirmation record lists their observed checkpoints) below
    ``diagnostics.min_checkpoints``, with its count (None when never observed)."""
    record = _read_record(config, CONFIRMATION_NAME)
    observed = (record or {}).get("native_checkpoints") if isinstance(record, dict) else None
    if not isinstance(observed, dict) or not observed:
        raise ValueError(f"{CONFIRMATION_NAME} records no dev Native checkpoint counts")
    minimum = config.diagnostics.min_checkpoints
    out = []
    for cell in sorted(observed):
        count = (observed[cell] or {}).get("observed")
        if not _is_count(count) or count < minimum:
            out.append({"cell": f"{cell}/native", "observed": count})
    return out


def _gguf_parts(model: Path) -> list[Path]:
    """The file llama-server's ``-m`` names and, for a split GGUF (``-00001-of-0000N.gguf``), every
    part beside it, which llama.cpp loads too."""
    match = _GGUF_SPLIT.match(model.name)
    if not match:
        return [model]
    count = int(match["count"])
    return [model.with_name(f"{match['stem']}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]


def model_file_paths(config: Config) -> list[Path]:
    """Every GGUF file the loaded model reads, from this session's preflight records: the ``-m``
    (and any ``--mmproj``) path of the one llama-server each preflight saw, which must agree, sit in
    the Hugging Face snapshot of ``model.revision`` and name the configured variant. Studio picks
    the cache (inside the experiment's Studio home or the runtime's default), so the path is read
    from what llama-server actually loaded, never guessed."""
    preflight = config.experiment_dir / "preflight"
    records = _preflight_record_files(config)  # local first, else Drive's copy (ruling R52)
    if not records:
        raise ValueError(f"no preflight records in {preflight} or on Drive: run preflight in this session first "
                         "(the model files are found from llama-server's -m path)")
    problems, loaded = [], set()
    for path in records:
        record = _read_json(path)
        if not isinstance(record, dict):
            problems.append(f"{path.name} is unreadable")
            continue
        problems += [f"{path.name}: {p}" for p in record.get("problems") or []]
        cmdlines = record.get("llama_server_cmdlines") or []
        if len(cmdlines) != 1:
            problems.append(f"{path.name}: expected one llama-server command line, found {len(cmdlines)}")
            continue
        cmd = [str(arg) for arg in cmdlines[0]]
        problems += [f"{path.name}: {p}" for p in model_revision_problems(cmd, revision = config.model.revision)]
        model = _flag_value(cmd, ("-m", "--model"))
        for flag, value in (("-m", model), ("--mmproj", _flag_value(cmd, ("--mmproj", "-mm")))):
            if value and ".." in PurePosixPath(value).parts:
                problems.append(f"{path.name}: {flag} {value} has a '..' component")
        if model and config.model.gguf_variant not in model.split(f"/snapshots/{config.model.revision}/", 1)[-1]:
            problems.append(f"{path.name}: -m {model} is not the {config.model.gguf_variant} variant")
        loaded.add((model, _flag_value(cmd, ("--mmproj", "-mm"))))
    if problems:
        raise ValueError("; ".join(problems))
    if len(loaded) != 1:
        raise ValueError(f"preflight records disagree on the loaded model files: {sorted(loaded, key = str)}")
    model, mmproj = loaded.pop()
    files = _gguf_parts(Path(model)) + ([Path(mmproj)] if mmproj else [])
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        raise ValueError(f"model files missing on disk: {missing}")
    return files


def model_file_digests(files: Sequence[Path]) -> list[dict]:
    """Name, size and sha256 of each file, streamed in 1 MiB blocks (constant memory)."""
    return [{"name": f.name, "bytes": f.stat().st_size, "sha256": _sha256_file(f)} for f in files]


def _split_cases(config: Config, split: str) -> list[Case]:
    """One split's cases parsed from the local data/ as they are now, unverified: the freeze
    compares their hashes itself (``read_diagnostic_cases`` verifies them at freeze time)."""
    restore_local_data(config)
    cases = []
    for line in (config.experiment_dir / _DATA_DIR / split / _CASES_NAME).read_text(encoding = "utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cases.append(Case(**{**row, "tags": tuple(row["tags"]), "source": tuple(row["source"]), "rounds": tuple(row["rounds"])}))
    return cases


def _freeze_data(config: Config) -> dict:
    """Ids and case hashes of both splits, every data file's sha256 (the sealed answers' bytes are
    hashed, never parsed), the generation and the generator's seed and target."""
    restore_local_data(config)
    data = config.experiment_dir / _DATA_DIR
    done = _read_json(data / "complete.json")
    if not isinstance(done, dict) or not isinstance(done.get("files"), dict):
        raise ValueError(f"{data} has no completed generation; run generate-diagnostics first")
    files = {name: _sha256_file(data / name) for name in sorted(done["files"])}
    splits = {split: [{"case_id": c.case_id, "case_hash": case_hash(c)} for c in _split_cases(config, split)]
              for split in DIAGNOSTIC_SPLITS}
    return {
        "generation": done.get("generation"), "seed": config.diagnostics.seed,
        "target_tokens": config.diagnostics.target_tokens, "splits": splits, "files": files,
        "sealed_answers_sha256": files.get(SEALED_ANSWERS.name),
    }


def _freeze_policies(config: Config) -> dict:
    winners = tuning_winners(config)
    missing = [step for step in TUNING_ORDER if step not in winners]
    if missing:
        raise ValueError(f"tuning steps without a winner: {', '.join(missing)}")
    prompts = (SUMMARY_PROMPT_PATH.read_text(encoding = "utf-8"), SUMMARY_SHORTEN_PROMPT_PATH.read_text(encoding = "utf-8"))
    included, size, _ = full_plan(config)
    return {
        "configured": list(config.policies), "tuning_order": list(TUNING_ORDER), "winners": winners,
        "tuning": dataclasses.asdict(replay_tuning(config.tuning, winners)),
        "summary_policy_hash": policy_hash("summary", *prompts),
        "attempt_policy_hashes": {p: tuned_policy_hash(config, p, winners, *prompts) for p in config.policies},
        "mask_eligibility": {"rule": MASK_ELIGIBILITY_RULE,
                             "heldout_cases": [c.case_id for c in _split_cases(config, "heldout") if has_tool_exchange(c)]},
        "full": {"included": included, "context_length": size},
    }


def _freeze_environment(config: Config) -> dict:
    environment = _verified_environment(config)
    return {
        "llama_cpp_release": environment["llama_cpp_release"],
        "llama_cpp_installed_tag": _preflight_llama_tag(config.experiment_dir / "preflight"),
        "gpus": environment["gpus"],
    }


def _freeze_scope(config: Config) -> dict:
    """The held-out matrix after any logged cut (projection.json, ruling R54) and Full's fate
    (full_fit.json), each with its reason."""
    projection = _read_record(config, PROJECTION_NAME)
    if not isinstance(projection, dict):
        raise ValueError(f"{PROJECTION_NAME} is missing")
    _, _, full_note = full_plan(config)
    cuts = list(projection.get("cuts") or [])
    return {
        "policies": projection.get("heldout_policies"), "matrix": projection.get("matrix"), "cuts": cuts,
        "reasons": [f"cut {c.get('cut')}: {c.get('reason')}" for c in cuts] + [full_note],
        "projection": {k: projection.get(k) for k in ("fits", "projected_hours", "remaining_s", "ceiling_hours")},
    }


def _set_path(tree: dict, path: str, value: Any) -> None:
    *parents, leaf = path.split(".")
    for key in parents:
        tree = tree.setdefault(key, {})
    tree[leaf] = value


def _get_path(tree: Any, path: str) -> Any:
    for key in path.split("."):
        tree = tree.get(key) if isinstance(tree, dict) else None
    return tree


def _freeze_dev_evidence(config: Config, accepted_invalid: Optional[str]) -> dict:
    """The frozen dev evidence: the confirmation's per-policy accuracy over its scores (the
    confirmation cells and the fixed Native/Full cells), without the invalid_protocol cells, which
    are listed with the user's acceptance reason when ``--accept-invalid-protocol`` took them (R66)."""
    record = _read_record(config, CONFIRMATION_NAME)
    if not isinstance(record, dict):
        raise ValueError(f"{CONFIRMATION_NAME} is missing")
    invalid = sorted(record.get("invalid_protocol") or [])
    excluded = set(invalid)
    kept = [r for r in record.get("scores") or [] if f"{r.get('run')}:{_cell_key(r)}" not in excluded]
    accuracy = {}
    for policy in sorted({r["policy"] for r in kept}):
        result = candidate_result(None, None, [r for r in kept if r["policy"] == policy], {})
        accuracy[policy] = {k: result[k] for k in ("cells", "attempted", "correct", "accuracy")}
    return {"confirmation_accuracy": accuracy, "excluded_invalid_protocol": invalid,
            "accepted_invalid_protocol_reason": accepted_invalid if invalid else None}


def _freeze_sections(config: Config, commit: Optional[str], *, accepted_reason: Optional[str] = None,
                     accepted_invalid: Optional[str] = None) -> tuple[dict, dict[str, str], list[Path]]:
    """freeze.json's content recomputed from disk now, the fields that could not be computed (and
    why), and the model files hashed. The model files are hashed exactly once here (R53)."""
    paths: list[Path] = []

    def model_pin() -> dict:
        paths.extend(model_file_paths(config))
        return {"repo": config.model.repo, "gguf_variant": config.model.gguf_variant,
                "revision": config.model.revision, "files": model_file_digests(paths)}

    def commit_pin() -> str:
        found = commit or _checkout_commit()
        if not found:
            raise ValueError("cannot read the checkout's commit (git rev-parse HEAD)")
        return found

    builders: list[tuple[str, Callable[[], Any]]] = [
        ("data", lambda: _freeze_data(config)),
        ("policies", lambda: _freeze_policies(config)),
        ("checkers", lambda: {"checker_hash": scoring.checker_hash(), "validity_source_sha256": validity_source_hash()}),
        ("pins.model", model_pin),
        ("pins", lambda: _freeze_environment(config)),
        ("pins.commit", commit_pin),
        ("pins.requirements_lock_sha256", lambda: _sha256_file(REQUIREMENTS_LOCK_PATH)),
        ("pins.config_hash", lambda: config_hash(config)),
        ("diagnostics", lambda: {"min_checkpoints": config.diagnostics.min_checkpoints,
                                 "gpu_hours_budget": config.diagnostics.gpu_hours_budget}),
        ("checkpoints", lambda: {"min_checkpoints": config.diagnostics.min_checkpoints,
                                 "dev_native_below_min": dev_checkpoint_shortfall(config),
                                 "accepted_below_min_reason": accepted_reason}),
        ("dev_evidence", lambda: _freeze_dev_evidence(config, accepted_invalid)),
        ("exclusion_rule", lambda: EXCLUSION_RULE),
        ("scope", lambda: _freeze_scope(config)),
    ]
    content: dict[str, Any] = {"schema": FREEZE_SCHEMA, "experiment_id": config.experiment_id}
    failed: dict[str, str] = {}
    for path, build in builders:
        try:
            value = build()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failed[path] = str(exc)
            continue
        if path == "pins":
            for key, item in value.items():
                _set_path(content, f"pins.{key}", item)
        else:
            _set_path(content, path, value)
    return content, failed, paths


_ABSENT = object()


def _keyed(items: Any) -> Optional[dict]:
    """A list of records keyed by case_id or name, so a difference names the case or file."""
    if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
        return None
    for key in ("case_id", "name"):
        if all(key in i for i in items) and len({str(i[key]) for i in items}) == len(items):
            return {str(i[key]): i for i in items}
    return None


def _short(value: Any) -> str:
    text = "absent" if value is _ABSENT else json.dumps(value, sort_keys = True, default = str)
    return text if len(text) <= 160 else text[:157] + "..."


def freeze_diff(frozen: Any, now: Any, path: str = "") -> list[str]:
    """Every leaf where ``now`` differs from ``frozen``, as ``dotted.path: frozen X, now Y``."""
    if isinstance(frozen, dict) and isinstance(now, dict):
        out = []
        for key in sorted(set(frozen) | set(now), key = str):
            out += freeze_diff(frozen.get(key, _ABSENT), now.get(key, _ABSENT), f"{path}.{key}" if path else str(key))
        return out
    keyed = (_keyed(frozen), _keyed(now))
    if keyed[0] is not None and keyed[1] is not None:
        return freeze_diff(keyed[0], keyed[1], path)
    return [] if frozen == now else [f"{path}: frozen {_short(frozen)}, now {_short(now)}"]


def _freeze_sides(config: Config) -> list[Path]:
    sides = [config.experiment_dir / FREEZE_DIR]
    if config.durable_root is not None:
        sides.append(Path(config.durable_root) / config.experiment_id / FREEZE_DIR)
    return sides


def _saved_freeze(side: Path) -> tuple[Optional[bytes], Optional[str]]:
    """``side``'s completed freeze.json bytes, or None; and a problem if it is there but broken."""
    marker = side / "complete.json"
    if not marker.exists():
        return None, None
    done = _read_json(marker)
    digest = (done.get("files") or {}).get(FREEZE_FILE) if isinstance(done, dict) else None
    path = side / FREEZE_FILE
    if not digest or not path.is_file() or path.is_symlink() or _sha256_file(path) != digest:
        return None, f"{path} no longer matches its checksum in {side / 'complete.json'}"
    return path.read_bytes(), None


def _durable_record(config: Config, name: str, what: str) -> dict:
    """A development record present, identical, on both sides (Drive is where a restart resumes).
    A local copy missing after a VM recycle is restored from Drive's, byte for byte, when Drive's
    parses as a record (``_write_record`` replaces it atomically, so it is whole or absent)."""
    local_path = config.experiment_dir / name
    durable_path = Path(config.durable_root) / config.experiment_id / name if config.durable_root is not None else None
    local = _read_json(local_path)
    durable = _read_json(durable_path) if durable_path is not None else None
    if local_path.exists() and not isinstance(local, dict):
        raise FreezeRefused(f"{what} ({name}): the local copy {local_path} is unreadable; compare it with Drive's "
                            f"{durable_path} and remove the broken one")
    if not isinstance(local, dict):
        if not isinstance(durable, dict):
            where = f"locally ({local_path}) or on Drive ({durable_path})" if durable_path else f"locally ({local_path})"
            raise FreezeRefused(f"{what} ({name}) is recorded neither {where}: run the step that writes it first")
        data = durable_path.read_bytes()
        _copy_atomic(durable_path, local_path)
        if local_path.read_bytes() != data:
            raise RuntimeError(f"restored {local_path} does not match Drive's {durable_path} byte for byte")
        print(f"restored {name} from Drive ({durable_path})", file = sys.stderr)
        return durable
    if durable_path is not None:
        if not isinstance(durable, dict):
            raise FreezeRefused(f"{what} ({name}) is recorded locally but its Drive copy {durable_path} is missing or "
                                "unreadable: it is not durable")
        if durable != local:
            raise FreezeRefused(f"{what} ({name}): the local copy {local_path} and the Drive copy {durable_path} "
                                "differ; decide which is right before freezing")
    return local


def _freeze_preconditions(config: Config, *, accept_below_min: Optional[str] = None,
                          accept_invalid: Optional[str] = None) -> None:
    """Refuse unless development is complete, durable and of this generation and config, Full's
    fit is recorded, and the projection says the (post-cut) held-out matrix fits (R54)."""
    if config.durable_root is None:
        raise FreezeRefused("freeze needs durable_root: the freeze is copied to Drive before it counts")
    generation = _generation_id(config)
    digest = config_hash(config)
    records = {step: _durable_record(config, f"{TUNING_DIR}/{step}.json", f"tuning step {step}") for step in TUNING_ORDER}
    records["confirmation"] = _durable_record(config, CONFIRMATION_NAME, "the confirmation pass")
    fit = _durable_record(config, FULL_FIT_NAME, "the Full fit")
    if (fit.get("outcome") or {}).get("full") == "error" or fit.get("config_problems"):
        raise FreezeRefused(f"{FULL_FIT_NAME} records a configuration problem, not a capacity failure: "
                            f"{fit.get('config_problems')}; fix it and re-run generate-diagnostics --full-fit "
                            "(Full is never dropped for a configuration problem)")
    records["projection"] = projection = _durable_record(config, PROJECTION_NAME, "the held-out projection")
    for what, record in records.items():
        for key, expected in (("generation", generation), ("config_hash", digest)):
            if record.get(key) != expected:
                raise FreezeRefused(f"{what} was recorded under {key} {record.get(key)}, this run is {expected}")
    winners = {step: records[step].get("winner") for step in TUNING_ORDER}
    try:
        replay_tuning(config.tuning, winners)
    except (ValueError, KeyError, TypeError) as exc:
        raise FreezeRefused(f"the tuning winners {winners} are not candidates: {exc}") from exc
    if records["confirmation"].get("choice") != winners:
        raise FreezeRefused(f"the confirmation ran at {records['confirmation'].get('choice')}, not the tuning winners {winners}")
    invalid = records["confirmation"].get("invalid_protocol")
    if not isinstance(invalid, list):
        raise FreezeRefused(f"{CONFIRMATION_NAME} has no invalid_protocol list")
    if invalid and accept_invalid is None:
        raise FreezeRefused(f"the confirmation has {len(invalid)} invalid_protocol cell(s) (confirmation and fixed "
                            f"Native/Full dev cells, R58): {invalid}; each cell's validity.json says why. Resolve them, "
                            "or freeze with --accept-invalid-protocol \"<reason>\" to record them and exclude them "
                            "from the frozen dev evidence (R66)")
    stale = stale_checker_rows(config)
    if stale:
        raise FreezeRefused(f"{len(stale)} dev score row(s) were scored under other checkers than now (checker_hash "
                            f"{scoring.checker_hash()}): {stale[:5]}{' ...' if len(stale) > 5 else ''}. Rescore with "
                            "`run --suite diagnostic --split dev --rescore` (a regrade with its reason; no Studio), "
                            "review the rescored confirmation, then freeze")
    try:
        short = dev_checkpoint_shortfall(config)
    except ValueError as exc:
        raise FreezeRefused(str(exc)) from exc
    if short and accept_below_min is None:
        listed = ", ".join(f"{c['cell']} ({c['observed']})" for c in short)
        raise FreezeRefused(f"dev Native cells below {config.diagnostics.min_checkpoints} observed checkpoints: {listed}. "
                            "Regenerate under a new experiment_id, or freeze with --accept-below-min-checkpoints "
                            "\"<reason>\" (R55)")
    if projection.get("ceiling_hours") != config.diagnostics.gpu_hours_budget:
        raise FreezeRefused(f"{PROJECTION_NAME} was projected against {projection.get('ceiling_hours')} GPU-hours, the config's "
                            f"budget is {config.diagnostics.gpu_hours_budget}: run `run --suite diagnostic --split dev --reproject`")
    if projection.get("fits") is not True:
        raise FreezeRefused(f"{PROJECTION_NAME} says the held-out matrix does not fit the budget even after its cuts "
                            f"{[c.get('cut') for c in projection.get('cuts') or []]}: bring it to the user")
    scope = projection.get("heldout_policies")
    try:
        included, _, full_note = full_plan(config)
    except ValueError as exc:
        raise FreezeRefused(str(exc)) from exc
    if not isinstance(scope, list) or not scope or set(scope) - set(config.policies):
        raise FreezeRefused(f"{PROJECTION_NAME} lists held-out policies {scope}, not a subset of {list(config.policies)}")
    if "full" in scope and not included:
        raise FreezeRefused(f"{PROJECTION_NAME} keeps Full, but {full_note}")
    try:
        for split in DIAGNOSTIC_SPLITS:
            read_diagnostic_cases(config, split)  # every file and case hash verified against the generation
        splits = _read_json(config.experiment_dir / _DATA_DIR / _SPLITS_NAME) or {}
        model_file_paths(config)
    except (OSError, ValueError, KeyError) as exc:
        raise FreezeRefused(str(exc)) from exc
    d = config.diagnostics
    if (splits.get("seed"), splits.get("target_tokens")) != (d.seed, d.target_tokens):
        raise FreezeRefused(f"data was generated at seed {splits.get('seed')} target {splits.get('target_tokens')}, "
                            f"the config says seed {d.seed} target {d.target_tokens}")


def freeze(config: Config, *, commit: Optional[str] = None, accept_below_min: Optional[str] = None,
           accept_invalid: Optional[str] = None) -> dict:
    """``runner freeze``: pin everything a held-out run depends on in ``freeze/freeze.json``.

    Refuses (FreezeRefused) unless every tuning step and the confirmation pass are recorded and
    durable, full_fit.json exists and projection.json fits. As in ``generate_diagnostics``, Drive's
    copy is written and verified, and its ``complete.json`` (the file's sha256 and ``frozen_at``)
    written, before the local one. The same content again is a no-op (or restores a missing side
    from the other, byte for byte); other content raises FreezeMismatch naming every differing
    field. A side holding freeze.json without complete.json never froze and is overwritten."""
    if accept_below_min is not None and not accept_below_min.strip():
        raise FreezeRefused("--accept-below-min-checkpoints needs a non-blank reason")
    if accept_invalid is not None and not accept_invalid.strip():
        raise FreezeRefused("--accept-invalid-protocol needs a non-blank reason")
    _require_mounted(config.durable_root)
    changes = harness_change_problems()
    if changes:
        raise FreezeRefused("; ".join(changes))
    _freeze_preconditions(config, accept_below_min = accept_below_min, accept_invalid = accept_invalid)
    content, failed, paths = _freeze_sections(config, commit, accepted_reason = accept_below_min,
                                              accepted_invalid = accept_invalid)
    if failed:
        raise FreezeRefused("; ".join(f"{field}: {why}" for field, why in failed.items()))
    text = json.dumps(content, sort_keys = True, indent = 1, ensure_ascii = False)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    sides = _freeze_sides(config)
    saved = []
    for side in sides:
        found, problem = _saved_freeze(side)
        if problem:
            raise FreezeMismatch(f"refusing: {problem}")
        if found is not None and hashlib.sha256(found).hexdigest() != digest:
            differing = freeze_diff(json.loads(found), content)
            raise FreezeMismatch(f"refusing: {side / FREEZE_FILE} is already frozen and differs in: " + "; ".join(differing))
        saved.append(found is not None)
    result = {"path": str(sides[0] / FREEZE_FILE), "sha256": digest, "model_paths": [str(p) for p in paths],
              "sides": [str(s) for s in sides]}
    if all(saved):
        return {**result, "status": "unchanged"}
    _require_mounted(config.durable_root)
    if any(saved):
        source = sides[saved.index(True)]
        for side, ok in zip(sides, saved):
            if not ok:
                for name in (FREEZE_FILE, "complete.json"):
                    _write_atomic(side / name, (source / name).read_text(encoding = "utf-8"))
        return {**result, "status": "restored"}
    done = json.dumps({"files": {FREEZE_FILE: digest}, "frozen_at": time.time(), "model_paths": result["model_paths"]},
                      sort_keys = True, indent = 1)
    for side in reversed(sides):  # Drive first, local last
        _require_mounted(config.durable_root)
        _write_atomic(side / FREEZE_FILE, text)
        if _sha256_file(side / FREEZE_FILE) != digest:
            raise RuntimeError(f"{side / FREEZE_FILE} failed checksum verification")
        _write_atomic(side / "complete.json", done)
    return {**result, "status": "written"}


def check_freeze(config: Config, *, commit: Optional[str] = None) -> list[str]:
    """What a held-out run checks before loading a model: a completed, verified freeze exists, and
    recomputing every field from disk now (case hashes, data files, sealed answers' bytes, checkers,
    validity source, Summary prompts, winners, Full, scope, model files' sha256, llama.cpp, GPU,
    commit, lock file, config hash) gives exactly freeze.json. Returns every problem, each naming
    its field (``pins.model.files.<name>.sha256: frozen ..., now ...``); empty means it matches."""
    problems, texts = [], []
    for side in _freeze_sides(config):
        found, problem = _saved_freeze(side)
        if problem:
            problems.append(problem)
        elif found is not None:
            texts.append(found)
    if problems:
        return problems
    if not texts:
        return [f"no completed freeze in {' or '.join(str(s) for s in _freeze_sides(config))}: run freeze first"]
    if len(set(texts)) > 1:
        return ["the local and Drive freeze.json differ"]
    frozen = json.loads(texts[0])
    problems += harness_change_problems()
    reason = _get_path(frozen, "checkpoints.accepted_below_min_reason")
    invalid_reason = _get_path(frozen, "dev_evidence.accepted_invalid_protocol_reason")
    now, failed, _ = _freeze_sections(config, commit, accepted_reason = reason if isinstance(reason, str) else None,
                                      accepted_invalid = invalid_reason if isinstance(invalid_reason, str) else None)
    for field, why in failed.items():
        problems.append(f"{field}: cannot recompute: {why}")
        if field == "pins":
            for key in ("llama_cpp_release", "llama_cpp_installed_tag", "gpus"):
                _set_path(now, f"pins.{key}", _get_path(frozen, f"pins.{key}"))
        else:
            _set_path(now, field, _get_path(frozen, field))
    return problems + freeze_diff(frozen, now)


def freeze_cli(config: Config, *, accept_below_min: Optional[str] = None, accept_invalid: Optional[str] = None) -> int:
    try:
        result = freeze(config, accept_below_min = accept_below_min, accept_invalid = accept_invalid)
    except FreezeRefused as exc:
        print(f"freeze refused: {exc}", file = sys.stderr)
        return 1
    except FreezeMismatch as exc:
        print(str(exc), file = sys.stderr)
        return 2
    except RuntimeError as exc:  # an unmounted Drive or a copy that failed verification
        print(f"freeze failed: {exc}", file = sys.stderr)
        return 1
    print(f"freeze {result['status']}: {result['path']} (sha256 {result['sha256']}); model files "
          f"{', '.join(result['model_paths'])}")
    return 0


# --- the held-out diagnostic run ---------------------------------------------------------------

HELDOUT_DIR = "heldout"
HELDOUT_SUMMARY_NAME = f"{HELDOUT_DIR}/summary.json"
HELDOUT_STAGES_NAME = f"{HELDOUT_DIR}/stages.jsonl"
HELDOUT_HEARTBEATS_DIR = f"{HELDOUT_DIR}/heartbeats"
HELDOUT_RUN = "heldout"
HELDOUT_SCOPES = (*CONSTRAINED, "full")
INFRA_FAILURE_NAME = "infrastructure.json"
# A cell is retried (a new attempt, R21) after an infrastructure failure: Studio unreachable, a
# killed process or Colab restart, an exception outside the replay. Once it has this many incomplete
# attempts, a run given --give-up (the user's explicit decision, ruling R62) gives it up: one more
# attempt records the terminal status "interrupted" (R40). Without --give-up it is retried again.
MAX_INCOMPLETE_ATTEMPTS = 3
GIVE_UP_RULE = (
    f"an attempt without complete.json (interrupted.json, or none after a kill) is pending and --resume "
    f"retries the cell as a new attempt; once a cell has {MAX_INCOMPLETE_ATTEMPTS} or more incomplete attempts, "
    "only a run given --give-up (the user's explicit decision) gives it up: a final attempt records status "
    "\"interrupted\" with the earlier attempts and their infrastructure errors, makes no call, and is never "
    "retried; scoring counts it not_applicable, and an interrupted cell fails the Task 7 gate (ruling R61)"
)
HELDOUT_SCORING_NOTE = (
    "run never scores: scoring.score_run(<experiment>/heldout, 'heldout', cells=<registered>) refuses until every "
    "registered cell is terminal; it runs at the end of Day 3 if time allows, else on Day 4"
)


def heldout_store(config: Config) -> ArtifactStore:
    """``heldout/cases/<case>/<context>/<policy>/attempt-N`` (the Day 2 layout, ruling R31),
    mirrored on Drive at the same relative path."""
    return ArtifactStore(config.experiment_dir / HELDOUT_DIR, config.durable_root,
                         experiment_id = f"{config.experiment_id}/{HELDOUT_DIR}")


def read_frozen(config: Config) -> tuple[dict, dict]:
    """The completed freeze (``freeze.json`` content and its ``complete.json``), local first.
    ``check_freeze`` has already verified it against everything on disk."""
    for side in _freeze_sides(config):
        found, problem = _saved_freeze(side)
        if problem:
            raise ValueError(problem)
        if found is not None:
            return json.loads(found), _read_json(side / "complete.json") or {}
    raise ValueError("no completed freeze: run freeze first")


def frozen_heldout_scope(frozen: dict) -> dict:
    """What the held-out run runs, read from the freeze only (ruling R54): the post-cut policies,
    the tuning winners, Mask's eligible held-out cases and Full's inclusion and window."""
    scope = frozen.get("scope") or {}
    policies = frozen.get("policies") or {}
    full = policies.get("full") or {}
    kept = list(scope.get("policies") or [])
    if not kept or set(kept) - set(POLICIES):
        raise ValueError(f"freeze.json scope.policies is {kept}")
    if "full" in kept and (full.get("included") is not True or not _is_count(full.get("context_length"))):
        raise ValueError(f"freeze.json keeps Full in scope but policies.full is {full}")
    winners = policies.get("winners") or {}
    if set(winners) != set(TUNING_ORDER):
        raise ValueError(f"freeze.json policies.winners is {winners}")
    return {
        "policies": [p for p in POLICIES if p in kept], "winners": {k: winners[k] for k in TUNING_ORDER},
        "mask_cases": sorted((policies.get("mask_eligibility") or {}).get("heldout_cases") or []),
        "full_size": full.get("context_length") if "full" in kept else None,
        "matrix": scope.get("matrix"), "cuts": scope.get("cuts") or [], "reasons": scope.get("reasons") or [],
    }


def heldout_cells(cases: Sequence[Case], *, policies: Sequence[str], mask_cases: Sequence[str]) -> list[tuple[str, str, str]]:
    """The registered held-out matrix ``(case_id, context, policy)``: every policy in the frozen
    scope on every case at both sizes, except Mask, which runs only on the frozen Mask-eligible
    cases. Full is registered at both sizes too; ``plan_full_runs`` decides which of its cells run
    and which reuse an earlier one (tool-free cases)."""
    eligible = set(mask_cases)
    return [
        (case.case_id, context, policy)
        for policy in policies
        for case in cases
        if policy != "mask" or case.case_id in eligible
        for context in CONSTRAINED
    ]


class HeldoutCellRunner(DiagnosticRun):
    """Held-out cells at the frozen winners, into ``heldout/``: Day 3's validity per cell
    (``DiagnosticRun._finish``), a timestamp on every call (gate: no held-out call before the
    freeze), each infrastructure error kept in its attempt, and the give-up rule."""

    def __init__(self, config: Config, client, *, capture_log: Optional[Path], cmdlines, choice: dict,
                 cases: dict[str, Case], full_size: Optional[int]):
        super().__init__(config, client, capture_log = capture_log, cmdlines = cmdlines, run = HELDOUT_RUN,
                         choice = choice, cases = cases, full_size = full_size, store = heldout_store(config))
        self.given_up = 0
        self.allow_give_up = False  # set by run --give-up only (ruling R62)

    def _logger(self, attempt: Attempt) -> CallLog:
        log = super()._logger(attempt)
        return lambda record: log({**record, "logged_at": time.time()})

    def _infra(self, where: dict, exc: BaseException) -> None:
        super()._infra(where, exc)
        if "attempt" in where:
            path = self.store._cell(where["case"], where["context"], where["policy"]) / f"attempt-{where['attempt']}"
            if path.is_dir():
                _write_atomic(path / INFRA_FAILURE_NAME, json.dumps({**where, "error": self.failures[-1]["error"],
                                                                     "at": time.time()}, sort_keys = True))

    def incomplete_attempts(self, case_id: str, context: str, policy: str) -> list[dict]:
        out = []
        for number, path in self.store._attempts(case_id, context, policy, local_only = True):
            if (path / "complete.json").exists():
                continue
            failure = _read_json(path / INFRA_FAILURE_NAME)
            out.append({"attempt": number, "interrupted_marker": (path / "interrupted.json").exists(),
                        "error": failure.get("error") if isinstance(failure, dict) else None})
        return out

    def _give_up(self, case: Case, context: str, policy: str, incomplete: list[dict]) -> bool:
        where = {"case": case.case_id, "context": context, "policy": policy}
        reason = (f"given up after {len(incomplete)} incomplete attempt(s) "
                  f"{[i['attempt'] for i in incomplete]} (GIVE_UP_RULE)")
        try:
            attempt = self.store.begin(
                case.case_id, context, policy, case_hash = case_hash(case), config_hash = self.config_digest,
                suite = case.suite, policy_hash = self._policy_hash(policy),
            )
            result = {**where, "attempt": attempt.number, "status": "interrupted", "prediction": None,
                      "tags": list(case.tags), "forced": False, "run": self.run,
                      "gave_up": {"rule": GIVE_UP_RULE, "reason": reason, "incomplete_attempts": incomplete},
                      "validity": {"passed": None, "failed": [], "findings": [], "not_applicable": reason}}
            validity = {**where, "passed": None, "failed": [], "checks": {}, "findings": [], "not_applicable": reason}
            _write_atomic(attempt.dir / VALIDITY_NAME, json.dumps(validity, sort_keys = True, indent = 1))
            attempt.complete(result)
        except Exception as exc:  # noqa: BLE001
            self._infra(where, exc)
            return False
        self.given_up += 1
        print(f"{case.case_id} / {context} / {policy}: interrupted ({reason})", flush = True)
        return True

    def _run_cell(self, case: Case, ctx: ContextConfig, policy: str) -> bool:
        incomplete = self.incomplete_attempts(case.case_id, ctx.name, policy)
        if self.allow_give_up and len(incomplete) >= MAX_INCOMPLETE_ATTEMPTS:
            return self._give_up(case, ctx.name, policy, incomplete)
        return super()._run_cell(case, ctx, policy)

    def _reuse_cell(self, case: Case, context: str, source_context: str) -> bool:
        incomplete = self.incomplete_attempts(case.case_id, context, "full")
        if self.allow_give_up and len(incomplete) >= MAX_INCOMPLETE_ATTEMPTS:
            return self._give_up(case, context, "full", incomplete)
        return super()._reuse_cell(case, context, source_context)


class HeldoutRun(DevTuning):
    """``run --suite diagnostic --split heldout [--context A|B|full] --resume``: the frozen held-out
    matrix (``frozen_heldout_scope``) to terminal cells, one load per size, verified like dev
    tuning. Never opens the sealed answers and never scores; writes ``heldout/summary.json``.
    ``run_cli`` has already checked the freeze (``check_freeze``) and the capture hooks."""

    def __init__(self, config: Config, client, *, capture_log: Optional[Path], cmdlines = None):
        self.config = config
        self.client = client
        self.capture_log = capture_log
        self.cmdlines = cmdlines or (lambda: running_llama_server_cmdlines())
        self.failures: list[dict] = []
        self._heartbeat: Callable[[], None] = lambda: None
        frozen, _ = read_frozen(config)
        self.scope = frozen_heldout_scope(frozen)
        self.cases = {case.case_id: case for case in read_diagnostic_cases(config, "heldout")}
        self.cells = heldout_cells(list(self.cases.values()), policies = self.scope["policies"],
                                   mask_cases = self.scope["mask_cases"])
        self.runner = HeldoutCellRunner(config, client, capture_log = capture_log, cmdlines = self.cmdlines,
                                        choice = self.scope["winners"], cases = self.cases,
                                        full_size = self.scope["full_size"])

    def problems(self) -> list[str]:
        """Refusals before anything loads: both preflights clean in this runtime (R59), and the
        registered matrix exactly the frozen one (Mask eligibility recomputed from the case text)."""
        problems = [p for name in CONSTRAINED for p in preflight_record_problems(self.config.experiment_dir, name)]
        tools = sorted(c.case_id for c in self.cases.values() if has_tool_exchange(c))
        if tools != self.scope["mask_cases"]:
            problems.append(f"Mask-eligible held-out cases {tools} differ from the frozen {self.scope['mask_cases']}")
        shape = [(c.case_id, has_tool_exchange(c)) for c in self.cases.values()]
        if heldout_matrix(shape, self.scope["policies"]) != self.scope["matrix"]:
            problems.append(f"the held-out matrix {heldout_matrix(shape, self.scope['policies'])} is not the frozen "
                            f"scope.matrix {self.scope['matrix']}")
        return problems

    def scoped(self, only: Optional[str]) -> list[tuple[str, str, str]]:
        if only is None:
            return list(self.cells)
        if only == "full":
            return [c for c in self.cells if c[2] == "full"]
        return [c for c in self.cells if c[1] == only and c[2] != "full"]

    def execute(self, *, only: Optional[str] = None, resume: bool = False, give_up: bool = False) -> int:
        self.runner.allow_give_up = give_up
        problems = self.problems()
        if problems:
            print("held-out run refused before loading a model:", file = sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file = sys.stderr)
            return 1
        if only == "full" and "full" not in self.scope["policies"]:
            print(f"Full is not in the frozen held-out scope: {self.scope['reasons']}")
            write_heldout_summary(self.config)
            return 0
        cells = self.scoped(only)
        store, runner_ = self.runner.store, self.runner
        _restore_durable(store, cells)  # cells Drive holds count as done after a restart (R40)
        done = [c for c in cells if runner_._done(self.cases[c[0]], c[1], c[2])]
        if done and not resume:
            print(f"{len(done)} held-out cell(s) already completed (first {'/'.join(done[0])}); pass --resume to skip "
                  "them. Nothing is run or scored twice.", file = sys.stderr)
            return 2
        stage = only or "all"
        record: dict[str, Any] = {"stage": stage, "started": time.time(), "resume": resume, "give_up": give_up, "loads": [],
                                  "groups": [HELDOUT_RUN], "run_id": uuid.uuid4().hex, "event": "finished",
                                  "full": f"Full at {self.scope['full_size']}" if self.scope["full_size"] else "Full not in scope"}
        _append_stage(self.config, {"event": "started", "run_id": record["run_id"], "stage": stage,
                                    "started": record["started"]}, HELDOUT_STAGES_NAME)
        self._heartbeat = lambda: _write_heartbeat(self.config, record, HELDOUT_HEARTBEATS_DIR)
        self._heartbeat()
        print(f"held-out {stage}: {len(cells)} registered cell(s), {len(done)} already terminal", flush = True)
        loaded = False
        try:
            loaded = self._run([{"run": HELDOUT_RUN, "cells": cells}], {HELDOUT_RUN: runner_},
                               self.scope["full_size"], record, resume = True)
        except Exception as exc:  # noqa: BLE001 - e.g. Studio gone
            self.failures.append({"stage": stage, "error": f"{type(exc).__name__}: {exc}"})
            print(f"INFRA FAILURE {self.failures[-1]}", file = sys.stderr, flush = True)
        failures = self.failures + runner_.failures
        record.update(finished = time.time(), infra_failures = failures, cells_completed = runner_.completed,
                      given_up = runner_.given_up)
        record["wall_s"] = round(record["finished"] - record["started"], 3)
        _append_stage(self.config, record, HELDOUT_STAGES_NAME)
        summary = write_heldout_summary(self.config)
        pending = [p for p in summary["pending"] if tuple(p["cell"].split("/")) in set(cells)]
        print(f"held-out {stage}: {len(cells) - len(pending)}/{len(cells)} terminal; whole matrix "
              f"{summary['terminal_cells']}/{summary['registered_cells']} terminal {summary['counts']['by_status']}")
        if not loaded or failures or pending:
            print(f"held-out {stage}: {len(pending)} cell(s) not terminal ({len(failures)} infrastructure failure(s)); "
                  f"rerun with --resume ({GIVE_UP_RULE})", file = sys.stderr)
            for p in pending:
                errors = [i.get("error") for i in p.get("incomplete_attempts") or []]
                print(f"  - {p['cell']}: {p['why']}; infrastructure errors {errors}", file = sys.stderr)
            return 1
        return 0


def _cell_purpose_cost(store: ArtifactStore, cell: tuple[str, str, str]) -> tuple[dict, list[float], int]:
    """Per call kind over every attempt (both sides): calls, seconds and tokens (COST_RULE: count
    calls are timed, not priced); each call's start time (``logged_at`` minus its duration); and
    how many calls carry no ``logged_at``."""
    kinds: dict[str, dict] = {}
    starts: list[float] = []
    untimed = 0
    for _, path in store._attempts(*cell):
        log = path / "calls.jsonl"
        if not log.exists():
            continue
        for row in _read_jsonl(log):
            kind = kinds.setdefault(row.get("purpose") or "unknown", {
                "calls": 0, "elapsed_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "calls_with_unknown_usage": 0})
            kind["calls"] += 1
            elapsed = _seconds(row.get("elapsed_s")) or 0.0
            kind["elapsed_s"] += elapsed
            if row.get("purpose") != "count":
                usage = row.get("usage") if isinstance(row.get("usage"), dict) else {}
                if not all(_is_count(usage.get(k)) for k in _USAGE_FIELDS):
                    kind["calls_with_unknown_usage"] += 1
                for key in _USAGE_FIELDS:
                    if _is_count(usage.get(key)):
                        kind[key] += usage[key]
            logged = _seconds(row.get("logged_at"))
            if logged is None:
                untimed += 1
            else:
                starts.append(logged - elapsed)
    return kinds, starts, untimed


def write_heldout_summary(config: Config) -> dict:
    """``heldout/summary.json`` (local and Drive) from the saved attempts of the frozen matrix:
    terminal and pending cells, counts per status, policy and size, validity (failures with their
    checks, given-up cells with their reason), observed Native checkpoints per case and size
    (below ``min_checkpoints`` reported, never regenerated), ``native_search_no_room`` findings,
    cost per call kind, and the freeze time against the first held-out call. Scores nothing."""
    frozen, done = read_frozen(config)
    scope = frozen_heldout_scope(frozen)
    cases = {case.case_id: case for case in read_diagnostic_cases(config, "heldout")}
    cells = heldout_cells(list(cases.values()), policies = scope["policies"], mask_cases = scope["mask_cases"])
    store = heldout_store(config)
    _restore_durable(store, cells)
    minimum = config.diagnostics.min_checkpoints
    by_status: dict[str, int] = {}
    by_policy: dict[str, dict[str, int]] = {}
    by_context: dict[str, dict[str, int]] = {}
    by_policy_context: dict[str, dict[str, int]] = {}
    pending, invalid, interrupted, unexplained, findings, reused = [], [], [], [], [], []
    checkpoints: dict[str, dict] = {}
    passed = 0
    cost: dict[str, dict] = {}
    cost_by_policy: dict[str, dict] = {}
    starts: list[float] = []
    untimed = 0
    for cell in cells:
        case_id, context, policy = cell
        key = "/".join(cell)
        kinds, cell_starts, cell_untimed = _cell_purpose_cost(store, cell)
        starts += cell_starts
        untimed += cell_untimed
        mine = cost_by_policy.setdefault(policy, {"calls": 0, "elapsed_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0})
        for purpose, kind in kinds.items():
            total = cost.setdefault(purpose, {k: 0 for k in kind})
            for k, v in kind.items():
                total[k] += v
            for k in mine:
                mine[k] += kind[k]
        number, result, why = scoring._terminal_result(store._cell(*cell))
        if result is None:
            incomplete = []
            for n, path in store._attempts(*cell, local_only = True):
                if not (path / "complete.json").exists():
                    failure = _read_json(path / INFRA_FAILURE_NAME)
                    incomplete.append({"attempt": n, "error": failure.get("error") if isinstance(failure, dict) else None})
            pending.append({"cell": key, "why": why, "incomplete_attempts": incomplete,
                            "give_up_eligible": len(incomplete) >= MAX_INCOMPLETE_ATTEMPTS})
            continue
        status = result["status"]
        for table, name in ((by_policy, policy), (by_context, context), (by_policy_context, f"{policy}/{context}")):
            table.setdefault(name, {})
            table[name][status] = table[name].get(status, 0) + 1
        by_status[status] = by_status.get(status, 0) + 1
        if result.get("reused_from"):
            reused.append(key)
        validity = _read_json(store._cell(*cell) / f"attempt-{number}" / VALIDITY_NAME)
        validity = validity if isinstance(validity, dict) else {}
        if status == "interrupted":  # given up here, or a reused Full cell whose source was given up
            interrupted.append({"cell": key, "attempt": number,
                                "reason": (result.get("gave_up") or {}).get("reason") or result.get("reuse_failure"),
                                "incomplete_attempts": (result.get("gave_up") or {}).get("incomplete_attempts")})
        elif validity.get("passed") is True and status != "invalid_protocol":
            passed += 1
        elif status == "invalid_protocol":
            checks = validity.get("checks") or {}
            invalid.append({"cell": key, "attempt": number, "failed": validity.get("failed") or [],
                            "status_before_validity": result.get("status_before_validity"),
                            "problems": {name: (checks.get(name) or {}).get("problems") for name in validity.get("failed") or []}})
        else:
            unexplained.append({"cell": key, "attempt": number, "status": status, "validity_passed": validity.get("passed")})
        if policy == "native":
            observed = result.get("natural_checkpoints")
            checkpoints[f"{case_id}/{context}"] = {"observed": observed, "status": status,
                                                   "below_min": not _is_count(observed) or observed < minimum}
        findings += [{"cell": key, **{k: f.get(k) for k in ("kind", "summary")}} for f in validity.get("findings") or []
                     if f.get("kind") == "native_search_no_room"]
    totals = {k: sum(c[k] for c in cost.values()) for k in ("calls", "elapsed_s", "prompt_tokens", "completion_tokens")}
    totals["total_tokens"] = totals["prompt_tokens"] + totals["completion_tokens"]
    frozen_at = _seconds(done.get("frozen_at"))
    stages = [r for r in _stage_records(config, HELDOUT_STAGES_NAME) if r.get("event") == "started"]
    first_stage = min((float(r["started"]) for r in stages), default = None)
    first_call = min(starts, default = None)
    registered = len(cells)
    no_count = []
    for c in (c for c in cells if c[2] == "native"):
        row = checkpoints.get(f"{c[0]}/{c[1]}")
        if row is None:
            no_count.append({"cell": "/".join(c), "reason": "not terminal (pending)"})
        elif not _is_count(row["observed"]):
            no_count.append({"cell": "/".join(c), "reason": f"no checkpoint count recorded (status {row['status']})"})
    not_valid = ([{"cell": r["cell"], "reason": f"interrupted: {r['reason']}"} for r in interrupted]
                 + [{"cell": r["cell"], "reason": f"status {r['status']}, validity passed {r['validity_passed']}"}
                    for r in unexplained]
                 + [{"cell": p["cell"], "reason": f"not terminal: {p['why']}"} for p in pending])
    freeze_first = (None if frozen_at is None or untimed or first_call is None
                    else frozen_at < first_call and (first_stage is None or frozen_at < first_stage))
    # The plan's Task 7 gate, not widened (ruling R61): an interrupted (given-up) cell fails 3, and a
    # Native cell without a recorded checkpoint count (interrupted or pending included) fails 4.
    gates = {
        "1_freeze_before_first_call": {"met": freeze_first is True, "value": freeze_first},
        "2_every_cell_terminal": {"met": not pending, "failing": [{"cell": p["cell"], "reason": p["why"]} for p in pending]},
        "3_validity_passes_or_invalid_protocol_reported": {"met": not not_valid, "failing": not_valid},
        "4_native_checkpoints_recorded": {"met": not no_count, "failing": no_count},
    }
    summary = {
        "split": "heldout", "experiment_id": config.experiment_id, "generation": _generation_id(config),
        "config_hash": config_hash(config), "generated_at": time.time(),
        "freeze": {"frozen_at": frozen_at, "commit": (frozen.get("pins") or {}).get("commit"),
                   "first_stage_started_at": first_stage, "first_call_at": first_call,
                   "calls_without_timestamp": untimed,
                   "freeze_before_first_call": freeze_first},
        "gates": gates, "gate_passed": all(g["met"] for g in gates.values()),
        "scope": {k: scope[k] for k in ("policies", "winners", "full_size", "cuts", "reasons")},
        "mask_cases": scope["mask_cases"], "matrix": scope["matrix"],
        "registered_cells": registered, "terminal_cells": registered - len(pending), "all_terminal": not pending,
        "pending": pending,
        "counts": {"by_status": by_status, "by_policy": by_policy, "by_context": by_context,
                   "by_policy_context": by_policy_context},
        "reused_full": reused,
        "validity": {"passed": passed, "invalid_protocol": invalid, "interrupted": interrupted, "unexplained": unexplained},
        "native_checkpoints": checkpoints, "min_checkpoints": minimum,
        "native_below_min": sorted(k for k, v in checkpoints.items() if v["below_min"]),
        "native_below_min_rule": "reported, never regenerated: held-out results never change the generator",
        "findings": findings,
        "cost": {"by_call_kind": cost, "by_policy": cost_by_policy, "total": totals, "rule": COST_RULE},
        "give_up_rule": GIVE_UP_RULE, "scoring": HELDOUT_SCORING_NOTE,
    }
    _write_record(config, HELDOUT_SUMMARY_NAME, summary)
    return summary


def _studio_client(config: Config, base_url: Optional[str]):
    base_url = base_url or f"http://{config.studio.host}:{config.studio.port}"
    client = StudioClient(base_url)
    try:
        client.health()
        client.login_from_home(config.studio.home)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"cannot reach Studio at {base_url}: {exc}", file = sys.stderr)
        return None
    return client


def generate_diagnostics_cli(config: Config, *, calibrate: bool, fit_full: bool, base_url: Optional[str]) -> int:
    try:
        result = generate_diagnostics(config)
    except GenerationMismatch as exc:
        print(str(exc), file = sys.stderr)
        return 2
    print(f"diagnostic generation {result['generation']} {result['status']}: {', '.join(result['data_dirs'])}")
    if not (calibrate or fit_full):
        return 0
    client = _studio_client(config, base_url)
    if client is None:
        return 1
    if calibrate:
        try:
            record = calibrate_diagnostics(config, client)
        except CountRefused as exc:
            print(str(exc), file = sys.stderr)
            return 1
        for row in record["cases"]:
            print(f"{row['case_id']} [{row['context']}]: {row['source_tokens']} tokens, "
                  f"~{row['estimated_checkpoints']} checkpoint(s){' BELOW MINIMUM' if row['below_min'] else ''}")
        if not record["passed"]:
            print(f"dev cases below {record['min_checkpoints']} estimated checkpoints: adjust "
                  "diagnostics.target_tokens (development only) and regenerate before freeze", file = sys.stderr)
            return 1
        return 0
    try:
        record = full_fit(config, client)
    except CountRefused as exc:
        print(str(exc), file = sys.stderr)
        return 1
    print(f"full: longest {record['longest_cell']} = {record['longest_tokens']} tokens, window "
          f"{record['context_length']} (counted with {record.get('counting_context_length')} loaded), peak VRAM "
          f"{record['peak_vram_mib']} MiB, fit {record['fit']}")
    if record["outcome"].get("full") == "error":
        for problem in record["config_problems"]:
            print(f"  - {problem}", file = sys.stderr)
        print("Full fit error: a configuration problem, not a capacity failure. Fix it and re-run "
              "generate-diagnostics --full-fit; Full is not dropped for it", file = sys.stderr)
        return 1
    if not record["fit"]:
        for problem in record["problems"]:
            print(f"  - {problem}", file = sys.stderr)
        print(f"{FULL_DROP_RULE}; stop before freeze and bring full_fit.json to the user", file = sys.stderr)
        return 1
    return 0


def smoke_cli(config: Config, *, base_url: Optional[str], scope: str, resume: bool,
              stop_after: Optional[int], capture_log: Optional[str]) -> int:
    client = _studio_client(config, base_url)
    if client is None:
        return 1
    capture = Path(capture_log) if capture_log else config.experiment_dir / "captured_payloads.jsonl"
    if not capture.exists():
        print(f"warning: no capture log at {capture}; check 7 and the payload checks will fail", file = sys.stderr)
    return SmokeRun(config, client, capture_log = capture).execute(scope, resume = resume, stop_after = stop_after)


def _refuse_unhooked(capture: Path) -> bool:
    """Print why and return True unless the capture hooks are verified active (ruling R52): the
    marker ``studio_server.launch`` writes once every hook is installed, from a live process.
    The capture log file itself appears only with the first payload, so its presence proves nothing."""
    problems = capture_hook_problems(capture)
    for problem in problems:
        print(f"  - {problem}", file = sys.stderr)
    if problems:
        print(f"run refused: the capture hooks are not verified active for {capture}; every cell would fail "
              "captures_complete. Launch Studio with the capture hooks (notebook section 5) and pass --capture-log.",
              file = sys.stderr)
    return bool(problems)


def run_cli(config: Config, *, suite: str, split: str, resume: bool, base_url: Optional[str],
            capture_log: Optional[str], context: Optional[str] = None, give_up: bool = False,
            reproject: bool = False, rescore: bool = False) -> int:
    """``run --suite diagnostic --split dev``: the next pending development stage. Tuning steps and
    the confirmation pass need Studio; the projection reads saved records only.
    ``--split heldout [--context constrained_a|constrained_b|full]``: the frozen held-out matrix
    (or one size of it), after ``check_freeze`` and the capture-hook check, before any Studio call."""
    if suite != "diagnostic":
        print(f"run --suite {suite} lands on Day 4", file = sys.stderr)
        return 2
    if (reproject or rescore) and split != "dev":
        print("--reproject and --rescore apply to --split dev only", file = sys.stderr)
        return 2
    if rescore:
        try:
            return DevTuning(config, None, capture_log = None).rescore()
        except ValueError as exc:
            print(f"rescore refused: {exc}", file = sys.stderr)
            return 1
    if split != "dev":
        problems = check_freeze(config)
        if problems:
            for problem in problems:
                print(f"  - {problem}", file = sys.stderr)
            print("run refused before loading a model: the held-out run needs a freeze that matches what is "
                  "on disk now (every field above differs from freeze/freeze.json)", file = sys.stderr)
            return 1
        print("freeze verified (every hash and pin matches freeze/freeze.json)", file = sys.stderr)
        capture = Path(capture_log) if capture_log else config.experiment_dir / "captured_payloads.jsonl"
        if _refuse_unhooked(capture):
            return 1
        try:
            run = HeldoutRun(config, None, capture_log = capture)
            problems = run.problems()
        except ValueError as exc:
            print(f"run refused: {exc}", file = sys.stderr)
            return 1
        if problems:
            for problem in problems:
                print(f"  - {problem}", file = sys.stderr)
            print("run refused before loading a model", file = sys.stderr)
            return 1
        client = _studio_client(config, base_url)
        if client is None:
            return 1
        run.client = run.runner.client = client
        return run.execute(only = context, resume = resume, give_up = give_up)
    if context is not None or give_up:
        print("--context and --give-up apply to --split heldout only; dev stages load each size themselves",
              file = sys.stderr)
        return 2
    try:
        stage = next_dev_stage(config)
        if reproject and stage not in ("done", "projection"):
            print(f"--reproject recomputes projection.json after the confirmation pass; the next dev stage is {stage}",
                  file = sys.stderr)
            return 2
        if stage == "done" and not reproject:
            print("development is recorded: tuning/<step>.json, tuning/confirmation.json and projection.json; next: freeze "
                  "(run --reproject to recompute projection.json)")
            return 0
        if stage in ("done", "projection"):
            record = write_projection(config, reproject = reproject)
            if record.get("replaces"):
                print(f"projection.json replaced ({record['replaces']['reason']}); the previous one is kept as "
                      f"{record['replaces']['kept_as']}")
            print(f"projection: {record['projected_hours']:.2f} h of held-out work against {record['remaining_s'] / 3600:.2f} h "
                  f"left of {record['ceiling_hours']:g} h; policies {', '.join(record['heldout_policies'])}")
            for cut in record["cuts"]:
                print(f"  cut {cut['cut']}: {cut['reason']}")
            if not record["fits"]:
                for problem in record["problems"]:
                    print(f"  - {problem}", file = sys.stderr)
                print(record["next_step"], file = sys.stderr)
                return 1
            return 0
        stop = early_projection_problem(config)  # before any later step spends more dev time (R65)
        if stop:
            print(stop, file = sys.stderr)
            return 1
        capture = Path(capture_log) if capture_log else config.experiment_dir / "captured_payloads.jsonl"
        if _refuse_unhooked(capture):
            return 1
        client = _studio_client(config, base_url)
        if client is None:
            return 1
        code = DevTuning(config, client, capture_log = capture).execute(resume = resume)
        if code == 0 and stage == TUNING_ORDER[0] and isinstance(_read_record(config, f"{TUNING_DIR}/{stage}.json"), dict):
            record = write_early_projection(config)
            print(f"early projection: {record['projected_hours']:.2f} h of held-out work against "
                  f"{record['remaining_s'] / 3600:.2f} h left of {record['ceiling_hours']:g} h "
                  f"(Mask and Summary at Trim's per-cell time, a lower bound) -> {EARLY_PROJECTION_NAME}")
            stop = early_projection_problem(config)
            if stop:
                print(stop, file = sys.stderr)
                return 1
        return code
    except ValueError as exc:
        print(f"run refused: {exc}", file = sys.stderr)
        return 1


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
    env = config.environment
    lines.append(
        f"pins: llama.cpp {env.llama_cpp_release}, GPU {env.gpu_name} (compute {env.gpu_compute_capability})"
    )
    d = config.diagnostics
    lines.append(
        f"diagnostics: seed {d.seed}, target {d.target_tokens} tokens, min {d.min_checkpoints} checkpoints, "
        f"budget {d.gpu_hours_budget:g} GPU-hours"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog = "python -m experiments.auto_compaction.runner")
    sub = parser.add_subparsers(dest = "command", required = True)
    for name in ("validate-config", "preflight", "smoke", "generate-diagnostics", "run", "freeze", *_LATER):
        command = sub.add_parser(name)
        command.add_argument("--config", required = True)
        if name == "run":
            command.add_argument("--suite", choices = ("diagnostic", "longmemeval"), required = True)
            command.add_argument("--split", choices = ("dev", "heldout"), required = True)
            command.add_argument("--resume", action = "store_true")
            command.add_argument("--base-url", default = None)
            command.add_argument("--capture-log", default = None)
            command.add_argument("--context", choices = HELDOUT_SCOPES, default = None,
                                 help = "held-out only: run one size (or Full) of the frozen matrix")
            command.add_argument("--rescore", action = "store_true",
                                 help = "dev only, no Studio: rescore every recorded dev stage under the current checkers")
            command.add_argument("--reproject", action = "store_true",
                                 help = "dev only: recompute projection.json (the previous one is kept as projection.<n>.json)")
            command.add_argument("--give-up", action = "store_true",
                                 help = f"held-out only: give up cells with {MAX_INCOMPLETE_ATTEMPTS}+ incomplete attempts "
                                        "as terminal 'interrupted' (irreversible; the user's decision)")
        if name == "freeze":
            command.add_argument("--accept-below-min-checkpoints", default = None, metavar = "REASON",
                                 help = "freeze although dev Native cells are below min_checkpoints; the reason is recorded")
            command.add_argument("--accept-invalid-protocol", default = None, metavar = "REASON",
                                 help = "freeze although dev cells ended invalid_protocol; they are recorded with the "
                                        "reason and excluded from the frozen dev evidence (R66)")
        if name == "preflight":
            command.add_argument("--base-url", default = None)
            command.add_argument("--context", choices = CONSTRAINED, default = None)
        if name == "generate-diagnostics":
            live = command.add_mutually_exclusive_group()
            live.add_argument("--calibrate", action = "store_true", help = "count dev cases (model loaded)")
            live.add_argument("--full-fit", action = "store_true", help = "size and load Full on the pinned GPU")
            command.add_argument("--base-url", default = None)
        if name == "smoke":
            command.add_argument("--context", choices = SMOKE_SCOPES, default = "constrained_a")
            command.add_argument("--resume", action = "store_true")
            command.add_argument("--stop-after-case", type = int, default = None)
            command.add_argument("--base-url", default = None)
            command.add_argument("--capture-log", default = None)
    args = parser.parse_args(argv)
    if getattr(args, "stop_after_case", None) is not None and args.stop_after_case < 1:
        parser.error("--stop-after-case must be >= 1")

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
    if args.command == "smoke":
        return smoke_cli(
            config, base_url = args.base_url, scope = args.context, resume = args.resume,
            stop_after = args.stop_after_case, capture_log = args.capture_log,
        )
    if args.command == "generate-diagnostics":
        return generate_diagnostics_cli(
            config, calibrate = args.calibrate, fit_full = args.full_fit, base_url = args.base_url
        )
    if args.command == "freeze":
        return freeze_cli(config, accept_below_min = args.accept_below_min_checkpoints,
                          accept_invalid = args.accept_invalid_protocol)
    if args.command == "run":
        return run_cli(
            config, suite = args.suite, split = args.split, resume = args.resume, base_url = args.base_url,
            capture_log = args.capture_log, context = args.context, give_up = args.give_up,
            reproject = args.reproject, rescore = args.rescore,
        )
    print(f"{args.command} is not implemented yet (lands on {_LATER[args.command]})", file = sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
