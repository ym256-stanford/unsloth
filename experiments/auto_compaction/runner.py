"""Config validation and the command-line entry point for the auto-compaction evaluation.

Offline: imports nothing from Studio, torch or YAML at module load. Day 1 implements
``validate-config`` and ``preflight``; the later commands exist so the notebook's cell
order is fixed now, and they refuse to run until their day lands.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Optional, Sequence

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


# --- CLI --------------------------------------------------------------------------------

_LATER = {
    "generate-diagnostics": "Day 3",
    "smoke": "Day 2",
    "run": "Day 3",
    "freeze": "Day 3",
}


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
