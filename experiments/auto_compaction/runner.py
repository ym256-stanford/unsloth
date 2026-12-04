"""Config validation and the command-line entry point for the auto-compaction evaluation.

Offline: imports nothing from Studio, torch or YAML at module load. Day 1 implements
``validate-config`` and ``preflight``; the later commands exist so the notebook's cell
order is fixed now, and they refuse to run until their day lands. Day 2 adds per-case
artifact saving (``CaseStore``) and the check that the durable destination is real.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import secrets
import shutil
import sys
import time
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


# --- Artifacts: append-only logs, atomic results, durable per-case saves ----------------

TERMINAL_STATUSES = ("completed", "failed", "cannot_fit", "invalid_protocol")
CASE_CONTEXTS = (*CONSTRAINED, "full")
_KEY_FIELDS = ("suite", "split", "case_id", "policy", "context")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ATTEMPT_DIR = re.compile(r"^attempt-([1-9][0-9]*)$")


class ArtifactError(RuntimeError):
    """A save that would lose, duplicate or mislabel a case's record."""


def _json_text(obj: Any, *, indent: Optional[int] = None) -> str:
    # allow_nan=False: NaN and Infinity are not JSON, and a later reader would choke on them.
    return json.dumps(obj, sort_keys = True, ensure_ascii = False, allow_nan = False, indent = indent)


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # some filesystems (FUSE mounts such as Drive) refuse a directory fsync
    finally:
        os.close(fd)


def _temp_beside(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}")


def append_jsonl(path: str | Path, record: Any) -> None:
    """Append one record as one line and fsync it. Earlier lines are never rewritten, and a
    record that cannot be serialized writes nothing."""
    line = _json_text(record) + "\n"
    with open(path, "a", encoding = "utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def write_json_atomic(path: str | Path, obj: Any) -> None:
    """Replace ``path`` with ``obj`` in one step: readers see the old file or the new one, never
    half of either, and a failed serialization leaves the old file in place."""
    path = Path(path)
    text = _json_text(obj, indent = 2) + "\n"
    tmp = _temp_beside(path)
    try:
        with open(tmp, "x", encoding = "utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok = True)
        raise
    _fsync_dir(path.parent)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(obj: Any) -> str:
    """Digest of a JSON value that ignores key order: how data and config hashes are made."""
    text = json.dumps(obj, sort_keys = True, ensure_ascii = False, allow_nan = False, separators = (",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _publish_file(src: Path, dst: Path) -> str:
    """Copy one file to durable storage and verify it before it takes its name. A file already
    there must be identical: saved case files are immutable."""
    digest = sha256_file(src)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or not dst.is_file() or sha256_file(dst) != digest:
            raise ArtifactError(f"{dst} already exists with other content; saved case files are immutable")
        return digest
    dst.parent.mkdir(parents = True, exist_ok = True)
    tmp = _temp_beside(dst)
    try:
        with open(src, "rb") as source, open(tmp, "xb") as target:
            shutil.copyfileobj(source, target)
            target.flush()
            os.fsync(target.fileno())
        if sha256_file(tmp) != digest:
            raise ArtifactError(f"the copy of {src} to {dst} did not verify")
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok = True)
        raise
    _fsync_dir(dst.parent)
    return digest


def _publish_tree(src: Path, dst: Path) -> dict[str, str]:
    """Copy every file under ``src`` to ``dst`` and return {relative path: sha256}. Symlinks
    are refused before anything is copied, so a link can never carry a credential out."""
    files = []
    for dirpath, dirnames, filenames in os.walk(src):
        for name in (*dirnames, *filenames):
            if (Path(dirpath) / name).is_symlink():
                raise ArtifactError(f"{Path(dirpath) / name} is a symlink; case files are copied, never followed")
        files += [Path(dirpath) / name for name in filenames]
    return {path.relative_to(src).as_posix(): _publish_file(path, dst / path.relative_to(src)) for path in sorted(files)}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"cannot read {path}: {exc}") from exc


@dataclass(frozen = True)
class CaseKey:
    """One case under one policy at one context size: the unit that completes, resumes and
    retries. Its fields are path parts, so they must be plain slugs."""

    suite: str
    split: str
    case_id: str
    policy: str
    context: str

    def __post_init__(self):
        for name in ("suite", "split", "case_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SLUG.match(value):
                raise ArtifactError(f"case {name} must be a simple slug, got {value!r}")
        if self.policy not in POLICIES:
            raise ArtifactError(f"case policy must be one of {POLICIES}, got {self.policy!r}")
        if self.context not in CASE_CONTEXTS:
            raise ArtifactError(f"case context must be one of {CASE_CONTEXTS}, got {self.context!r}")

    @property
    def relpath(self) -> PurePosixPath:
        return PurePosixPath(self.suite, self.split, self.case_id, self.policy, self.context)

    def fields(self) -> dict[str, str]:
        return {name: getattr(self, name) for name in _KEY_FIELDS}


def _attempt_dirs(case_dir: Path) -> list[tuple[int, Path]]:
    if not case_dir.is_dir():
        return []
    found = []
    for entry in case_dir.iterdir():
        match = _ATTEMPT_DIR.match(entry.name)
        if match and entry.is_dir() and not entry.is_symlink():
            found.append((int(match.group(1)), entry))
    return sorted(found)


class CaseStore:
    """Per-case saves. Work is written under ``local_root`` (on /content); a case counts as done
    only once every file of its attempt is copied to ``durable_root`` (Drive) and verified, and
    a ``complete.json`` listing their checksums is written there last. Resume trusts durable
    storage alone, so losing /content loses at most the cases still running."""

    def __init__(
        self,
        local_root: str | Path,
        durable_root: str | Path,
        *,
        data_hash: str,
        config_hash: str,
        exclude: Sequence[str | Path] = (),
    ):
        self.local_root = Path(local_root)
        self.durable_root = Path(durable_root)
        if _inside(self.local_root, self.durable_root) or _inside(self.durable_root, self.local_root):
            raise ArtifactError("the local and durable case roots must not overlap")
        for path in map(Path, exclude):
            for root in (self.local_root, self.durable_root):
                if _inside(path, root) or _inside(root, path):
                    raise ArtifactError(f"{path} must stay out of case storage (the Studio home holds credentials)")
        for name, value in (("data_hash", data_hash), ("config_hash", config_hash)):
            if not isinstance(value, str) or not _SHA256.match(value):
                raise ArtifactError(f"{name} must be a sha256 hex digest, got {value!r}")
        self.data_hash = data_hash
        self.config_hash = config_hash

    @classmethod
    def from_config(cls, config: "Config", *, data_hash: str, config_hash: str) -> "CaseStore":
        if config.durable_root is None:
            raise ConfigError("durable_root is not set; per-case saves need an authorized durable destination")
        return cls(
            config.experiment_dir / "cases",
            config.durable_root / config.experiment_id / "cases",
            data_hash = data_hash,
            config_hash = config_hash,
            exclude = [config.studio.home],
        )

    def require_mounted(self) -> None:
        # check_durable_root makes the experiment folder. If it is gone, the mount is too, and a
        # mkdir would put "saved" files on /content.
        if not self.durable_root.parent.is_dir():
            raise ArtifactError(f"{self.durable_root.parent} is missing; is Drive mounted?")

    def completed(self, key: CaseKey) -> Optional[dict]:
        """The verified completion record for ``key``, or None if it has none. A record whose
        files changed, or that was made with other data or config, is an error, not a skip. One
        whose files never all arrived is a save that did not land: not complete, so it reruns."""
        self.require_mounted()
        found = []
        for number, directory in _attempt_dirs(self.durable_root / key.relpath):
            if (directory / "complete.json").exists():
                manifest = self._verified(key, number, directory)
                if manifest is not None:
                    found.append(manifest)
        if len(found) > 1:
            raise ArtifactError(f"{key.relpath} has {len(found)} completed attempts; a case completes once")
        return found[0] if found else None

    def _verified(self, key: CaseKey, number: int, directory: Path) -> Optional[dict]:
        manifest = _read_json(directory / "complete.json")
        where = f"{key.relpath}/attempt-{number}"
        if not isinstance(manifest, dict) or manifest.get("key") != key.fields() or manifest.get("attempt") != number:
            raise ArtifactError(f"{where}: complete.json names another case or attempt")
        if (manifest.get("data_hash"), manifest.get("config_hash")) != (self.data_hash, self.config_hash):
            raise ArtifactError(
                f"{where} was made with other data or config; use a new experiment_id rather than mix results"
            )
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ArtifactError(f"{where}: complete.json lists no files")
        missing = []
        for name, digest in files.items():
            rel = PurePosixPath(name)
            path = directory / rel
            if rel.is_absolute() or ".." in rel.parts:
                raise ArtifactError(f"{where}: complete.json lists a path outside its attempt ({name})")
            if not path.exists() and not path.is_symlink():
                missing.append(name)  # Drive uploads in the background; a dead VM can leave gaps
            elif path.is_symlink() or not path.is_file() or sha256_file(path) != digest:
                raise ArtifactError(f"{where}/{name} changed since it was saved")
        return None if missing else manifest

    def begin(self, key: CaseKey) -> "CaseAttempt":
        """Start a fresh attempt. Earlier local attempts that never completed are marked
        interrupted and kept on durable storage, so their cost still counts."""
        if self.completed(key) is not None:
            raise ArtifactError(f"{key.relpath} is already complete; resume must skip it, not score it twice")
        local_case = self.local_root / key.relpath
        durable_case = self.durable_root / key.relpath
        numbers = [n for n, _ in _attempt_dirs(local_case)] + [n for n, _ in _attempt_dirs(durable_case)]
        for number, directory in _attempt_dirs(local_case):
            info_path = directory / "attempt.json"
            if info_path.is_file():
                info = _read_json(info_path)
                if info.get("status") == "running":
                    write_json_atomic(info_path, {**info, "status": "interrupted"})
            _publish_tree(directory, durable_case / directory.name)
        number = max(numbers, default = 0) + 1
        local_dir = local_case / f"attempt-{number}"
        local_dir.mkdir(parents = True)
        write_json_atomic(
            local_dir / "attempt.json",
            {
                **key.fields(),
                "attempt": number,
                "status": "running",
                "started_at": time.time(),
                "data_hash": self.data_hash,
                "config_hash": self.config_hash,
            },
        )
        return CaseAttempt(self, key, number, local_dir)


class CaseAttempt:
    """One try at a case: append-only calls and events, atomically replaced state and result,
    and ``finish``, after which the case is complete and its files are final."""

    def __init__(self, store: CaseStore, key: CaseKey, number: int, local_dir: Path):
        self.store = store
        self.key = key
        self.number = number
        self.local_dir = local_dir
        self.durable_dir = store.durable_root / key.relpath / local_dir.name
        self._finished = False

    def _require_open(self) -> None:
        if self._finished:
            raise ArtifactError(f"{self.key.relpath}/attempt-{self.number} is finished; its files are final")

    def _stamped(self, record: Any) -> dict:
        if not isinstance(record, dict):
            raise ArtifactError("a call or event record must be a JSON object")
        stamp = {**self.key.fields(), "attempt": self.number}
        clash = sorted(k for k in stamp if k in record and record[k] != stamp[k])
        if clash:
            raise ArtifactError(f"record names another case or attempt ({', '.join(clash)})")
        return {**record, **stamp}

    def log_call(self, record: dict) -> None:
        self._require_open()
        append_jsonl(self.local_dir / "calls.jsonl", self._stamped(record))

    def log_event(self, record: dict) -> None:
        self._require_open()
        append_jsonl(self.local_dir / "events.jsonl", self._stamped(record))

    def write_state(self, state: Any) -> None:
        self._require_open()
        write_json_atomic(self.local_dir / "state.json", state)

    def write_result(self, result: dict) -> None:
        self._require_open()
        write_json_atomic(self.local_dir / "result.json", result)

    def finish(self, status: str) -> dict:
        """Save the attempt durably and write its completion record last. Only when this returns
        is the case complete; if it raises, the case is not, and resume will retry it."""
        self._require_open()
        if status not in TERMINAL_STATUSES:
            raise ArtifactError(f"finish needs a terminal status {TERMINAL_STATUSES}, got {status!r}")
        result_path = self.local_dir / "result.json"
        if not result_path.is_file():
            raise ArtifactError("write the result before finishing")
        result = _read_json(result_path)
        if not isinstance(result, dict) or result.get("status") != status:
            raise ArtifactError(f"result.json says {result.get('status') if isinstance(result, dict) else result!r}, not {status!r}")
        self.store.require_mounted()
        info_path = self.local_dir / "attempt.json"
        write_json_atomic(info_path, {**_read_json(info_path), "status": status, "finished_at": time.time()})
        files = _publish_tree(self.local_dir, self.durable_dir)
        manifest = {
            "key": self.key.fields(),
            "attempt": self.number,
            "status": status,
            "data_hash": self.store.data_hash,
            "config_hash": self.store.config_hash,
            "files": files,
            "completed_at": time.time(),
        }
        write_json_atomic(self.durable_dir / "complete.json", manifest)
        self._finished = True
        return manifest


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
