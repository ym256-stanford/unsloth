"""Config validation and CLI skeleton. Pure: no Studio, model or network."""

import copy
import dataclasses
import hashlib
import io
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock
from pathlib import Path, PurePosixPath

from experiments.auto_compaction import runner
from experiments.auto_compaction.datasets import Case, case_hash, smoke_cases
from experiments.auto_compaction.runner import (
    ConfigError,
    ContextConfig,
    FullReplay,
    NativeReplay,
    OfflineReplay,
    derive_full_context,
    full_margin,
    full_reuse_key,
    plan_full_runs,
    ArtifactStore,
    config_hash,
    prepare_case,
    replay_tuning,
    studio_prompt_budget,
    validate_config,
    write_manifest,
)
from experiments.auto_compaction import scoring, studio_server
from experiments.auto_compaction.studio_adapter import StreamResult

REPO_ROOT = Path(__file__).resolve().parents[3]


def sample_config() -> dict:
    return {
        "experiment_id": "day1-gate",
        "runtime_root": "/content/auto-compaction-eval",
        "durable_root": None,
        "model": {
            "repo": "unsloth/Qwen3.8-27B-GGUF",
            "gguf_variant": "UD-Q4_K_XL",
            "revision": None,
        },
        "contexts": {
            "constrained_a": {
                "context_length": 2048,
                "max_output_tokens": 512,
                "prompt_budget": 1536,
                "tool_result_cap": 384,
            },
            "constrained_b": {
                "context_length": 4096,
                "max_output_tokens": 512,
                "prompt_budget": 3584,
                "tool_result_cap": 896,
            },
        },
        "full": {"context_length": None, "max_output_tokens": 512},
        "runtime": {
            "n_parallel": 1,
            "speculative_type": "off",
            "enable_thinking": False,
            "seed": 3407,
            "temperature": 0.0,
        },
        "policies": ["native", "trim", "mask", "summary", "full"],
        "tuning": {
            "system_prefix_reserve": 256,
            "summary_allocations": [256, 512],
            "summary_thresholds": [0.75, 0.9],
            "recent_turns": [1, 3],
            "trim_k": ["one_group", "half_evictable"],
        },
        "studio": {"host": "127.0.0.1", "port": 8888, "home_dir": "studio_home"},
        "environment": {
            "llama_cpp_release": "b12858-mix-86f7dbf",
            "gpu_name": "A100",
            "gpu_compute_capability": "8.0",
        },
        "diagnostics": {"seed": 3407, "target_tokens": 13500, "min_checkpoints": 3, "gpu_hours_budget": 8},
    }


class ValidConfigTests(unittest.TestCase):
    def test_sample_config_validates_with_exact_budgets(self):
        config = validate_config(sample_config())
        self.assertEqual(config.contexts["constrained_a"].prompt_budget, 1536)
        self.assertEqual(config.contexts["constrained_b"].prompt_budget, 3584)
        self.assertEqual(config.contexts["constrained_a"].tool_result_cap, 384)
        self.assertEqual(config.contexts["constrained_b"].tool_result_cap, 896)

    def test_studio_prompt_budget_matches_studio_formula(self):
        # context_window.prompt_budget: context - min(max_tokens, max(1, context // 4)).
        self.assertEqual(studio_prompt_budget(2048, 512), 1536)
        self.assertEqual(studio_prompt_budget(4096, 512), 3584)
        # A reply allowance above a quarter of the window is clamped to the quarter.
        self.assertEqual(studio_prompt_budget(1024, 512), 768)

    def test_paths_resolve_under_the_experiment_directory(self):
        config = validate_config(sample_config())
        self.assertEqual(config.experiment_dir, Path("/content/auto-compaction-eval/day1-gate"))
        self.assertEqual(
            config.studio.home, Path("/content/auto-compaction-eval/day1-gate/studio_home")
        )

    def test_config_is_not_mutated(self):
        raw = sample_config()
        before = copy.deepcopy(raw)
        validate_config(raw)
        self.assertEqual(raw, before)


class RejectedConfigTests(unittest.TestCase):
    def assertRejected(self, raw: dict, fragment: str):
        with self.assertRaises(ConfigError) as caught:
            validate_config(raw)
        self.assertIn(fragment, str(caught.exception))

    def test_rejects_auto_and_invalid_context_sizes(self):
        for bad in ("auto", "Auto", 0, -2048, True, "2048", 2048.0, None):
            raw = sample_config()
            raw["contexts"]["constrained_a"]["context_length"] = bad
            with self.subTest(value = bad):
                self.assertRejected(raw, "constrained_a.context_length")

    def test_rejects_output_not_smaller_than_context(self):
        raw = sample_config()
        raw["contexts"]["constrained_a"]["max_output_tokens"] = 2048
        self.assertRejected(raw, "constrained_a.max_output_tokens")

    def test_rejects_prompt_budget_that_disagrees_with_studio(self):
        raw = sample_config()
        raw["contexts"]["constrained_b"]["prompt_budget"] = 3600
        self.assertRejected(raw, "constrained_b.prompt_budget")

    def test_rejects_tool_cap_that_cannot_fit_or_cannot_hold_marker(self):
        raw = sample_config()
        raw["contexts"]["constrained_a"]["tool_result_cap"] = 1536
        self.assertRejected(raw, "constrained_a.tool_result_cap")
        raw = sample_config()
        raw["contexts"]["constrained_a"]["tool_result_cap"] = 8
        self.assertRejected(raw, "constrained_a.tool_result_cap")

    def test_rejects_impossible_summary_and_prefix_allocations(self):
        raw = sample_config()
        raw["tuning"]["summary_allocations"] = [256, 1400]
        self.assertRejected(raw, "summary_allocations")
        raw = sample_config()
        raw["tuning"]["system_prefix_reserve"] = 1536
        self.assertRejected(raw, "system_prefix_reserve")

    def test_rejects_thresholds_outside_unit_interval(self):
        for bad in (0, 1.5, -0.1, "0.9"):
            raw = sample_config()
            raw["tuning"]["summary_thresholds"] = [0.75, bad]
            with self.subTest(value = bad):
                self.assertRejected(raw, "summary_thresholds")

    def test_rejects_unknown_or_missing_policies(self):
        raw = sample_config()
        raw["policies"] = ["native", "rag"]
        self.assertRejected(raw, "policies")
        raw = sample_config()
        raw["policies"] = ["trim", "summary"]
        self.assertRejected(raw, "native")
        raw = sample_config()
        raw["policies"] = ["native", "trim", "trim"]
        self.assertRejected(raw, "policies")

    def test_rejects_full_context_that_is_auto_or_not_larger(self):
        for bad in ("auto", 4096, 0, True):
            raw = sample_config()
            raw["full"]["context_length"] = bad
            with self.subTest(value = bad):
                self.assertRejected(raw, "full.context_length")

    def test_rejects_runtime_settings_that_break_isolation(self):
        cases = {
            "n_parallel": 2,
            "speculative_type": "auto",
            "enable_thinking": True,
            "seed": -1,
        }
        for key, bad in cases.items():
            raw = sample_config()
            raw["runtime"][key] = bad
            with self.subTest(key = key):
                self.assertRejected(raw, f"runtime.{key}")

    def test_rejects_bad_paths(self):
        raw = sample_config()
        raw["runtime_root"] = "relative/dir"
        self.assertRejected(raw, "runtime_root")
        raw = sample_config()
        raw["durable_root"] = "/content/auto-compaction-eval/day1-gate/drive"
        self.assertRejected(raw, "durable_root")
        raw = sample_config()
        raw["durable_root"] = "drive/relative"
        self.assertRejected(raw, "durable_root")
        for bad in ("../escape", "/root/.unsloth/studio", ""):
            raw = sample_config()
            raw["studio"]["home_dir"] = bad
            with self.subTest(home_dir = bad):
                self.assertRejected(raw, "studio.home_dir")

    def test_accepts_mounted_drive_as_durable_root(self):
        raw = sample_config()
        raw["durable_root"] = "/content/drive/MyDrive/auto-compaction-eval"
        self.assertEqual(
            validate_config(raw).durable_root,
            Path("/content/drive/MyDrive/auto-compaction-eval"),
        )

    def test_rejects_unsafe_experiment_id(self):
        for bad in ("", "../x", "a/b", "has space"):
            raw = sample_config()
            raw["experiment_id"] = bad
            with self.subTest(value = bad):
                self.assertRejected(raw, "experiment_id")

    def test_rejects_non_loopback_host(self):
        for bad in ("0.0.0.0", "192.168.1.5", "example.com"):
            raw = sample_config()
            raw["studio"]["host"] = bad
            with self.subTest(host = bad):
                self.assertRejected(raw, "studio.host")

    def test_rejects_unknown_keys(self):
        raw = sample_config()
        raw["contexts"]["constrained_a"]["tool_cap"] = 384
        self.assertRejected(raw, "tool_cap")
        raw = sample_config()
        raw["polices"] = ["native"]
        self.assertRejected(raw, "polices")

    def test_rejects_missing_sections(self):
        raw = sample_config()
        del raw["contexts"]["constrained_b"]
        self.assertRejected(raw, "constrained_b")
        raw = sample_config()
        del raw["environment"]
        self.assertRejected(raw, "environment")


class EnvironmentPinTests(unittest.TestCase):
    def assertRejected(self, raw: dict, fragment: str):
        with self.assertRaises(ConfigError) as caught:
            validate_config(raw)
        self.assertIn(fragment, str(caught.exception))

    def test_pins_are_exposed_with_the_upstream_tag(self):
        env = validate_config(sample_config()).environment
        self.assertEqual(env.llama_cpp_release, "b12858-mix-86f7dbf")
        self.assertEqual(env.llama_cpp_tag, "b12858")
        self.assertEqual(env.gpu_name, "A100")
        self.assertEqual(env.gpu_compute_capability, "8.0")

    def test_rejects_a_floating_or_malformed_release(self):
        for bad in ("latest", "master", "b12858", "b12858-mix-", "b12858-mix-XYZ", "", None, 12858):
            raw = sample_config()
            raw["environment"]["llama_cpp_release"] = bad
            with self.subTest(release = bad):
                self.assertRejected(raw, "environment.llama_cpp_release")

    def test_rejects_unquoted_or_malformed_compute_capability(self):
        for bad in (8.0, 8, "8", "sm_80", "", None):
            raw = sample_config()
            raw["environment"]["gpu_compute_capability"] = bad
            with self.subTest(cc = bad):
                self.assertRejected(raw, "environment.gpu_compute_capability")

    def test_rejects_an_empty_gpu_name(self):
        for bad in ("", "  ", None, 100):
            raw = sample_config()
            raw["environment"]["gpu_name"] = bad
            with self.subTest(name = bad):
                self.assertRejected(raw, "environment.gpu_name")

    def test_rejects_unknown_environment_keys(self):
        raw = sample_config()
        raw["environment"]["llama_cpp_tag"] = "b12858"
        self.assertRejected(raw, "llama_cpp_tag")


class CliTests(unittest.TestCase):
    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = runner.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def write_config(self, directory: str, raw: dict) -> str:
        path = os.path.join(directory, "run.json")
        with open(path, "w", encoding = "utf-8") as handle:
            json.dump(raw, handle)
        return path

    def test_validate_config_reports_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = self.run_cli("validate-config", "--config", self.write_config(tmp, sample_config()))
        self.assertEqual(code, 0)
        self.assertIn("constrained_a: context 2048, prompt budget 1536, tool cap 384", out)

    def test_validate_config_fails_closed(self):
        raw = sample_config()
        raw["contexts"]["constrained_a"]["context_length"] = "auto"
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = self.run_cli("validate-config", "--config", self.write_config(tmp, raw))
        self.assertEqual(code, 1)
        self.assertIn("constrained_a.context_length", err)

    def test_freeze_is_implemented_and_refuses_without_development(self):
        self.assertEqual(runner._LATER, {})
        with tempfile.TemporaryDirectory() as tmp:
            raw = sample_config()
            raw["runtime_root"] = os.path.join(tmp, "run")
            code, _, err = self.run_cli("freeze", "--config", self.write_config(tmp, raw))
        self.assertEqual(code, 1)
        self.assertIn("freeze refused", err)
        self.assertNotIn("not implemented", err)

    def test_shipped_yaml_config_validates_when_pyyaml_is_available(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML is not installed here; Colab has it")
        config = runner.load_config(REPO_ROOT / "experiments/auto_compaction/configs/run.yaml")
        self.assertEqual(config.contexts["constrained_a"].prompt_budget, 1536)
        # Day 3 runs under its own id (R43); Day 2's day2-smoke records never resume under it.
        # target_tokens 14,500 on dev calibration evidence (2026-12-12) runs under a new id.
        self.assertEqual(config.experiment_id, "day3-diagnostics-14500")
        self.assertEqual(config.diagnostics, runner.DiagnosticsConfig(
            seed = 3407, target_tokens = 14500, min_checkpoints = 3, gpu_hours_budget = 14.0))  # user, 2026-12-07 (C2)


class OfflineImportTests(unittest.TestCase):
    def test_offline_modules_import_without_heavy_dependencies(self):
        code = (
            "import sys\n"
            "import experiments.auto_compaction.runner\n"
            "import experiments.auto_compaction.studio_adapter\n"
            "import experiments.auto_compaction.studio_server\n"
            "heavy = ['torch', 'transformers', 'unsloth', 'llama_cpp', 'fastapi',\n"
            "         'core', 'models', 'routes', 'storage', 'run', 'yaml']\n"
            "loaded = [name for name in heavy if name in sys.modules]\n"
            "print(','.join(loaded))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd = REPO_ROOT,
            capture_output = True,
            text = True,
            timeout = 60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "")


# --- replay -----------------------------------------------------------------------------


def words(text: str) -> int:
    return len(text.split())


def count_messages(messages: list[dict]) -> int:
    return sum(words(str(m.get("content") or "")) + 4 for m in messages)


def msg(mid: str, role: str, content: str, index: int, **extra) -> dict:
    return {"id": mid, "role": role, "content": content, "created_at": 1000 + index, **extra}


def toy_case(*, tools: bool = True) -> Case:
    call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": json.dumps({"q": "pears"})}}
    middle = [
        msg("a1", "assistant", "", 3, tool_calls = [call]),
        msg("t1", "tool", "pears result " + "word " * 30, 4, tool_call_id = "c1", name = "lookup"),
    ] if tools else [msg("a1", "assistant", "pears " + "word " * 30, 3)]
    source = [
        msg("u0", "user", "first question about apples please", 0),
        msg("a0", "assistant", "apples are red and sweet fruit", 1),
        msg("u1", "user", "now run the tool for pears", 2),
        *middle,
        msg("a1b", "assistant", "the tool says pears are green", 5),
        msg("u2", "user", "last question about plums", 6),
        msg("a2", "assistant", "plums are purple", 7),
    ]
    rounds = tuple(i for i, m in enumerate(source) if m["role"] == "user")
    return Case("toy", "smoke", "dev", ("toy",), "sys rules", tuple(source), rounds, "what about pears")


def as_wire(messages) -> list[dict]:
    return [{k: v for k, v in m.items() if k not in ("id", "created_at")} for m in messages]


def system_wire(case: Case) -> list[dict]:
    return [{"role": "system", "content": case.system}]


def ctx_with(budget: int, cap: int = 384) -> ContextConfig:
    return ContextConfig("constrained_a", 2048, 512, budget, cap)


class FakeClient:
    """Records every Studio call; streams back scripted results (then a default)."""

    def __init__(self, results = ()):
        self.results = list(results)
        self.threads: list[str] = []
        self.puts: list[list[dict]] = []
        self.payloads: list[dict] = []

    def create_thread(self, thread_id, *, model_id, gguf_variant, title):
        self.threads.append(thread_id)
        return {"id": thread_id}

    def put_messages(self, thread_id, rows):
        self.puts.append(copy.deepcopy(rows))
        return rows

    def stream_completion(self, payload, **kw):
        self.payloads.append(copy.deepcopy(payload))
        if self.results:
            return self.results.pop(0)
        return StreamResult(text = f"generated-{len(self.payloads)}", done = True)


class ReplayTestBase(unittest.TestCase):
    def setUp(self):
        self.config = validate_config(sample_config())
        self.records: list[dict] = []

    def native(self, case, client, ctx = None, **kw):
        source, _ = prepare_case(case, ctx or ctx_with(1536), words)
        return NativeReplay(
            client, case, ctx or ctx_with(1536), self.config, self.records.append,
            source = source, thread_id = "ace-toy", **kw,
        )

    def offline(self, case, policy, budget, generate):
        ctx = ctx_with(budget)
        source, _ = prepare_case(case, ctx, words)
        return OfflineReplay(
            case, ctx, policy, count_messages, generate, self.records.append, self.config.tuning,
            source = source, count_text = words, runtime = self.config.runtime, summary_prompt = "Summarize in {allocation} tokens.",
            shorten_prompt = "Shorten to {allocation} tokens.",
        )


class PrepareCaseTests(unittest.TestCase):
    def test_prepare_case_caps_tool_results_once_and_returns_originals(self):
        case = toy_case()
        source, originals = prepare_case(case, ctx_with(1536, cap = 10), words)
        tool = next(m for m in source if m["role"] == "tool")
        self.assertLessEqual(words(tool["content"]), 10)
        self.assertTrue(originals["t1"].capped)
        self.assertEqual(case, toy_case())
        self.assertEqual([m["id"] for m in source], [m["id"] for m in case.source])

    def test_replay_tuning_takes_first_candidates(self):
        tuning = validate_config(sample_config()).tuning
        chosen = replay_tuning(tuning)
        self.assertEqual(
            (chosen.allocation, chosen.threshold, chosen.recent, chosen.k_mode),
            (256, 0.75, 1, "one_group"),
        )


class NativeReplayTests(ReplayTestBase):
    def test_native_round_sends_full_branch_and_discards_bookkeeping(self):
        case = toy_case(tools = False)
        client = FakeClient()
        replay = self.native(case, client)
        for index in range(len(case.rounds)):
            replay.observe(index)
        answer = replay.answer(case.probe)

        self.assertEqual(client.threads, ["ace-toy"])
        self.assertEqual(len(client.payloads), len(case.rounds) + 1)
        for index, payload in enumerate(client.payloads[:-1]):
            expected = system_wire(case) + as_wire(case.source[: case.rounds[index] + 1])
            self.assertEqual(payload["messages"], expected)
            self.assertEqual(payload["thread_id"], "ace-toy")
            self.assertEqual(payload["context_policy"], "checkpoint")
            self.assertEqual(payload["max_tokens"], 512)
            self.assertNotIn("studio_tool_history", payload)
            self.assertNotIn("compact_context", payload)
        for payload in client.payloads:
            self.assertNotIn("generated-", json.dumps(payload["messages"]))
        final = client.payloads[-1]
        self.assertEqual(final["messages"], system_wire(case) + as_wire(case.source) + [{"role": "user", "content": case.probe}])
        self.assertEqual(final["user_message_id"], client.puts[-1][-1]["id"])
        self.assertEqual(answer, f"generated-{len(client.payloads)}")

        # Saved rows are the scripted continuation, never the generated text.
        saved = client.puts[-1]
        self.assertNotIn("generated-", json.dumps(saved))
        self.assertEqual(saved[0]["role"], "system")
        purposes = [r["purpose"] for r in self.records]
        self.assertEqual(purposes, ["bookkeeping"] * len(case.rounds) + ["final"])
        for record in self.records:
            for key in ("round", "request", "output", "usage", "context_truncation", "error", "elapsed_s"):
                self.assertIn(key, record)
        self.assertEqual(self.records[0]["output"], "generated-1")
        self.assertEqual(self.records[0]["usage"], "unknown")
        self.assertEqual(self.records[0]["request"], client.payloads[0])

    def test_native_round_carries_epoch_when_studio_reports_none(self):
        case = toy_case(tools = False)
        fit = {"fits": True, "checkpoint_started": True, "dropped_messages": 2, "boundary_messages": 2}
        client = FakeClient([StreamResult(text = "x", context_truncation = fit), StreamResult(text = "y")])
        positions = iter(range(0, 100, 3))
        replay = self.native(case, client, capture_position = lambda: next(positions))
        replay.observe(0)
        replay.observe(1)
        rows = client.puts[-1]
        assistant = [r for r in rows if r["role"] == "assistant"]
        first, second = (a["metadata"]["custom"]["contextTruncation"] for a in assistant[:1] + assistant[-1:])
        self.assertEqual(first, fit)
        self.assertIs(second["checkpoint_started"], False)
        self.assertIs(second["fits"], True)
        self.assertEqual(second["boundary_messages"], 2)
        self.assertEqual([r["carried"] for r in self.records], [False, True])
        self.assertEqual(self.records[0]["context_truncation"], fit)
        self.assertIsNone(self.records[1]["context_truncation"])
        self.assertEqual(self.records[1]["saved_truncation"], second)
        self.assertEqual(self.records[0]["capture"], {"start": 0, "end": 3})
        self.assertEqual([r["round"] for r in replay.round_records], [0, 1])
        self.assertTrue(replay.round_records[1]["carried"])
        # The round-0 continuation was saved with its own fit and is not rewritten.
        self.assertEqual(client.puts[1][-1]["metadata"]["custom"]["contextTruncation"], fit)

    def test_native_tool_history_sets_flag_and_saves_one_tool_row(self):
        case = toy_case()
        client = FakeClient()
        replay = self.native(case, client)
        for index in range(len(case.rounds)):
            replay.observe(index)
        replay.answer(case.probe)
        flags = [p.get("studio_tool_history") for p in client.payloads]
        self.assertEqual(flags, [None, None, True, True])
        loop = [r for r in client.puts[-1] if any(p["type"] == "tool-call" for p in r["content"])]
        self.assertEqual(len(loop), 1)
        self.assertEqual(loop[0]["metadata"]["custom"]["generationStatus"], "completed")

    def test_rounds_must_be_observed_in_order_before_answer(self):
        case = toy_case(tools = False)
        replay = self.native(case, FakeClient())
        with self.assertRaises(ValueError):
            replay.observe(1)
        with self.assertRaises(ValueError):
            replay.answer(case.probe)

    def test_forced_compaction_only_in_tagged_case(self):
        case = dataclasses.replace(toy_case(tools = False), tags = ("smoke-forced",))
        client = FakeClient()
        replay = self.native(case, client)
        replay.observe(0)
        self.assertIs(client.payloads[0]["compact_context"], True)


class OfflineReplayTests(ReplayTestBase):
    def test_offline_replay_generates_only_on_answer(self):
        for policy in ("trim", "mask"):
            with self.subTest(policy = policy):
                self.records.clear()
                calls = []
                generate = lambda payload: calls.append(payload) or StreamResult(text = "final answer")
                case = toy_case()
                replay = self.offline(case, policy, 40, generate)
                for index in range(len(case.rounds)):
                    replay.observe(index)
                self.assertEqual(calls, [])
                self.assertTrue(self.records)
                self.assertEqual({r["purpose"] for r in self.records}, {"count"})
                self.assertEqual(replay.round_records[-1]["evicted_groups"], 2)
                self.assertEqual(replay.answer(case.probe), "final answer")
                self.assertEqual(len(calls), 1)
                self.assertEqual(self.records[-1]["purpose"], "final")
                self.assertEqual(calls[0]["messages"][-1], {"role": "user", "content": case.probe})
                self.assertNotIn("first question about apples", json.dumps(calls[0]))

    def test_baselines_never_send_thread_or_native_fields(self):
        sent = []
        generate = lambda payload: sent.append(payload) or StreamResult(text = "short text")
        for policy in ("trim", "mask", "summary"):
            case = toy_case()
            replay = self.offline(case, policy, 120, generate)
            for index in range(len(case.rounds)):
                replay.observe(index)
            replay.answer(case.probe)
        client = FakeClient()
        source, _ = prepare_case(toy_case(), ctx_with(1536), words)
        full = FullReplay(client, toy_case(), self.config, self.records.append, source = source)
        for index in range(len(toy_case().rounds)):
            full.observe(index)
        full.answer(toy_case().probe)
        sent += client.payloads
        self.assertTrue(any(r["purpose"] == "summary" for r in self.records))
        self.assertGreaterEqual(len(sent), 5)
        for payload in sent:
            for key in ("thread_id", "session_id", "context_policy", "compact_context", "user_message_id"):
                self.assertNotIn(key, payload)
            self.assertEqual(payload["context_overflow"], "error")
            self.assertIs(payload["enable_tools"], False)
            has_tools = any(m["role"] == "tool" for m in payload["messages"])
            self.assertEqual(payload.get("studio_tool_history", False), has_tools)
            for message in payload["messages"]:
                self.assertNotIn("id", message)
                self.assertNotIn("created_at", message)

    def test_full_sends_whole_capped_source_once(self):
        case = toy_case()
        client = FakeClient()
        source, _ = prepare_case(case, ctx_with(1536, cap = 10), words)
        full = FullReplay(client, case, self.config, self.records.append, source = source)
        for index in range(len(case.rounds)):
            full.observe(index)
        self.assertEqual(client.payloads, [])
        full.answer(case.probe)
        self.assertEqual(len(client.payloads), 1)
        payload = client.payloads[0]
        self.assertEqual(payload["messages"], system_wire(case) + as_wire(source) + [{"role": "user", "content": case.probe}])
        self.assertEqual(payload["max_tokens"], self.config.full.max_output_tokens)
        self.assertIs(payload["studio_tool_history"], True)
        self.assertEqual(self.records[-1]["purpose"], "final")


class FullContextTests(unittest.TestCase):
    def test_derive_full_context_rounds_up_with_margin(self):
        self.assertEqual(derive_full_context(9000, 512), 10240)
        self.assertEqual(full_margin(9000), 450)
        self.assertEqual(full_margin(1000), 256)
        self.assertEqual(derive_full_context(1000, 512), 2048)
        self.assertEqual(derive_full_context(256, 512), 1024)

    def test_full_result_reused_only_for_tool_free_cases(self):
        cases, _ = smoke_cases(3407)
        cells = [(case, context) for context in runner.CONSTRAINED for case in cases]
        plan = {(p["case_id"], p["context"]): p for p in plan_full_runs(cells)}
        self.assertEqual(len(plan), len(cells))
        self.assertIsNone(full_reuse_key(next(c for c in cases if c.case_id == "smoke-tool")))
        for context in runner.CONSTRAINED:
            self.assertEqual(
                plan[("smoke-tool", context)], {"case_id": "smoke-tool", "context": context, "run": True}
            )
        for case in cases:
            if case.case_id == "smoke-tool":
                continue
            self.assertEqual(
                plan[(case.case_id, "constrained_a")],
                {"case_id": case.case_id, "context": "constrained_a", "run": True},
            )
            self.assertEqual(
                plan[(case.case_id, "constrained_b")],
                {"case_id": case.case_id, "context": "constrained_b", "run": False, "reused_from": "constrained_a"},
            )


def _store_config(root: Path, durable: Path | None = None):
    raw = sample_config()
    raw["runtime_root"] = str(root / "run")
    raw["durable_root"] = str(durable) if durable else None
    return validate_config(raw)


def _record(**extra) -> dict:
    record = {
        "purpose": "final", "round": None, "request": {"messages": [{"role": "user", "content": "hi"}]},
        "output": "ok", "usage": {"prompt_tokens": 10, "completion_tokens": 3},
        "context_truncation": None, "error": None, "elapsed_s": 0.5,
    }
    record.update(extra)
    return record


class ArtifactStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config = _store_config(self.root)
        self.store = ArtifactStore(self.config.experiment_dir, None, experiment_id = "exp")
        self.hashes = {"case_hash": "c1", "config_hash": "g1"}

    def _done(self, store = None, **kw):
        store = store or self.store
        return store.is_completed("case-a", "constrained_a", "trim", **{**self.hashes, **kw})

    def test_completed_case_is_skipped_on_resume(self):
        self._finish()
        self.assertTrue(self._done())
        again = ArtifactStore(self.config.experiment_dir, None, experiment_id = "exp")
        self.assertTrue(self._done(again))

    def test_result_without_completion_manifest_is_not_completed(self):
        attempt = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        attempt.log_call(_record())
        (attempt.dir / "result.json").write_text("{}")
        self.assertFalse(self._done())

    def _finish(self, store = None):
        store = store or self.store
        attempt = store.begin("case-a", "constrained_a", "trim", **self.hashes)
        attempt.log_call(_record())
        attempt.save_state({"k": 1})
        attempt.complete({"answer": "x"})
        return attempt

    def test_tampered_file_fails_checksum_and_reruns(self):
        attempt = self._finish()
        self.assertTrue(self._done())
        with open(attempt.dir / "calls.jsonl", "a") as handle:
            handle.write("{}\n")
        self.assertFalse(self._done())
        self.assertEqual(self.store.begin("case-a", "constrained_a", "trim", **self.hashes).number, 2)

    def test_summary_attempt_made_with_another_prompt_is_not_complete(self):
        attempt = self.store.begin("case-a", "constrained_a", "summary", **self.hashes, policy_hash = "prompt-1")
        attempt.log_call(_record())
        attempt.complete({"answer": "x"})
        done = lambda **kw: self.store.is_completed("case-a", "constrained_a", "summary", **self.hashes, **kw)
        self.assertTrue(done(policy_hash = "prompt-1"))
        self.assertFalse(done(policy_hash = "prompt-2"))
        self.assertFalse(done())
        # A record from before the prompt was tracked has no policy_hash: not complete for any prompt.
        self._finish()
        self.assertTrue(self._done())
        self.assertFalse(self._done(policy_hash = "prompt-1"))

    def test_changed_case_or_config_hash_reruns(self):
        self._finish()
        self.assertFalse(self._done(case_hash = "other"))
        self.assertFalse(self._done(config_hash = "other"))

    def test_new_attempt_after_interruption_and_cost_includes_failed_attempt(self):
        first = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        first.log_call(_record())
        first.log_call(_record(usage = None, elapsed_s = 1.0))
        second = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        self.assertEqual((first.number, second.number), (1, 2))
        self.assertNotEqual(first.thread_id, second.thread_id)
        self.assertRegex(second.thread_id, r"^ace-case-a-constrained_a-a2-[0-9a-f]{8}$")
        marker = json.loads((first.dir / "interrupted.json").read_text())
        self.assertEqual(marker["attempt"], 1)
        self.assertTrue((first.dir / "calls.jsonl").exists())
        second.log_call(_record())
        cost = self.store.cell_cost("case-a", "constrained_a", "trim")
        self.assertEqual(cost["prompt_tokens"], 20)
        self.assertEqual(cost["completion_tokens"], 6)
        self.assertEqual(cost["calls"], 3)
        self.assertEqual(cost["calls_with_unknown_usage"], 1)
        self.assertAlmostEqual(cost["elapsed_s"], 2.0)
        second.complete({"answer": "x"})
        done = json.loads((second.dir / "result.json").read_text())
        self.assertEqual(done["cost"]["calls"], 3)
        self.assertFalse((second.dir / "interrupted.json").exists())

    def test_calls_log_is_append_only_and_has_no_credentials(self):
        attempt = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        request = {"headers": {"Authorization": "Bearer sk-secret"}, "messages": [], "api_key": "k1",
                   "nested": [{"HF_TOKEN": "tok-secret", "password": "p"}]}
        attempt.log_call(_record(request = request, purpose = "count"))
        first_line = (attempt.dir / "calls.jsonl").read_text()
        attempt.log_call(_record())
        text = (attempt.dir / "calls.jsonl").read_text()
        self.assertTrue(text.startswith(first_line))
        lines = [json.loads(line) for line in text.splitlines()]
        self.assertEqual([l["call_id"] for l in lines], ["c0001", "c0002"])
        self.assertNotIn("request", lines[0])
        self.assertEqual(lines[0]["case"], "case-a")
        self.assertEqual(lines[0]["attempt"], 1)
        self.assertEqual(lines[0]["policy"], "trim")
        self.assertEqual(lines[0]["context"], "constrained_a")
        self.assertEqual(lines[0]["experiment"], "exp")
        saved = (attempt.dir / lines[0]["request_path"]).read_text()
        self.assertEqual(lines[0]["request_path"], "requests/c0001.json")
        for secret in ("sk-secret", "k1", "tok-secret", '"p"'):
            self.assertNotIn(secret, text + saved)
        self.assertIn("[redacted]", saved)
        import hashlib

        self.assertEqual(lines[0]["request_sha256"], hashlib.sha256(saved.encode()).hexdigest())

    def test_redaction_keeps_count_dicts_and_redacts_secret_strings_only(self):
        attempt = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        usage = {"prompt_tokens": 10, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}
        request = {"tokens": ["sk-a", {"nested": "x"}], "access_token": "abc", "max_tokens": 5}
        attempt.log_call(_record(usage = usage, request = request))
        row = json.loads((attempt.dir / "calls.jsonl").read_text().splitlines()[0])
        self.assertEqual(row["usage"]["prompt_tokens_details"], {"cached_tokens": 4})
        saved = json.loads((attempt.dir / row["request_path"]).read_text())
        self.assertEqual(saved["tokens"], ["[redacted]", {"nested": "x"}])
        self.assertEqual(saved["access_token"], "[redacted]")
        self.assertEqual(saved["max_tokens"], 5)

    def test_unknown_usage_is_recorded_as_unknown_not_zero(self):
        attempt = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        attempt.log_call(_record(usage = None))
        attempt.log_call(_record(usage = "unknown"))
        rows = [json.loads(l) for l in (attempt.dir / "calls.jsonl").read_text().splitlines()]
        for row in rows:
            self.assertEqual(row["usage"], "unknown")
            self.assertTrue(row["usage_unknown_reason"])

    def test_an_unmounted_durable_root_stops_the_save(self):
        # check_durable_root creates durable_root; if it is gone, so is the mount, and copying
        # would create the folders on /content and look saved.
        durable = self.root / "drive"
        store = ArtifactStore(self.config.experiment_dir, durable, experiment_id = "exp")
        attempt = store.begin("case-a", "constrained_a", "trim", **self.hashes)
        attempt.log_call(_record())
        with self.assertRaises(RuntimeError):
            attempt.complete({"status": "completed"})
        with self.assertRaises(RuntimeError):
            store.save_originals("case-a", {})
        self.assertFalse(durable.exists())
        self.assertFalse((attempt.dir / "complete.json").exists())

    def test_a_symlink_in_the_attempt_is_refused_not_followed(self):
        durable = self.root / "drive"
        durable.mkdir()
        secret = self.root / "secret.txt"
        secret.write_text("api-key")
        store = ArtifactStore(self.config.experiment_dir, durable, experiment_id = "exp")
        attempt = store.begin("case-a", "constrained_a", "trim", **self.hashes)
        attempt.log_call(_record())
        (attempt.dir / "linked.txt").symlink_to(secret)
        with self.assertRaises(RuntimeError):
            attempt.complete({"status": "completed"})
        self.assertNotIn("api-key", [f.read_text() for f in durable.rglob("*") if f.is_file()])
        self.assertFalse((attempt.dir / "complete.json").exists())

    def test_durable_copy_verified_before_completion(self):
        durable = self.root / "drive"
        durable.mkdir()  # check_durable_root's folder
        store = ArtifactStore(self.config.experiment_dir, durable, experiment_id = "exp")
        attempt = self._finish(store)
        rel = attempt.dir.relative_to(self.config.experiment_dir)
        copy = durable / "exp" / rel
        self.assertTrue((copy / "complete.json").exists())
        self.assertTrue((copy / "requests" / "c0001.json").exists())
        self.assertEqual((copy / "complete.json").read_text(), (attempt.dir / "complete.json").read_text())
        # A corrupted copy must raise and leave no complete.json anywhere.
        real = runner._copy_attempt

        def corrupt(src, dst):
            real(src, dst)
            (dst / "calls.jsonl").write_text("garbage")

        second = store.begin("case-b", "constrained_a", "trim", case_hash = "c2", config_hash = "g1")
        second.log_call(_record())
        runner._copy_attempt = corrupt
        try:
            with self.assertRaises(RuntimeError):
                second.complete({"answer": "y"})
        finally:
            runner._copy_attempt = real
        self.assertFalse((second.dir / "complete.json").exists())
        self.assertFalse((durable / "exp" / second.dir.relative_to(self.config.experiment_dir) / "complete.json").exists())
        self.assertFalse(store.is_completed("case-b", "constrained_a", "trim", case_hash = "c2", config_hash = "g1"))

    def test_manifest_records_llama_cpp_tag_from_preflight(self):
        pre = self.root / "pre"
        pre.mkdir()
        (pre / "a.json").write_text(json.dumps({"status": {"llama_cpp_installed_tag": "b123"}}))
        (pre / "b.json").write_text(json.dumps({"status": {"llama_cpp_installed_tag": "b123"}}))
        _clean_environment(self.config)
        path = write_manifest(self.config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        data = json.loads(path.read_text())
        self.assertEqual(path, self.config.experiment_dir / "manifest.json")
        self.assertEqual(data["llama_cpp_installed_tag"], "b123")
        self.assertEqual(data["commits"], ["abc"])
        self.assertEqual(data["seed"], self.config.runtime.seed)
        self.assertEqual(data["cases"], {"c": "h"})
        self.assertEqual(data["config_hash"], config_hash(self.config))
        self.assertEqual(data["model"]["repo"], self.config.model.repo)
        self.assertEqual(data["full_margin_rule"], "max(256, ceil(0.05 * longest)) then round up to 1024")
        (pre / "b.json").write_text(json.dumps({"status": {"llama_cpp_installed_tag": "b999"}}))
        with self.assertRaises(ValueError):
            write_manifest(self.config, commit = "abc", preflight_dir = pre, cases = {})
        (pre / "b.json").write_text(json.dumps({"status": {}}))
        with self.assertRaises(ValueError):
            write_manifest(self.config, commit = "abc", preflight_dir = pre, cases = {})
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            write_manifest(self.config, commit = "abc", preflight_dir = empty, cases = {})

    def _durable_store(self, local: str = "run"):
        raw = sample_config()
        raw["runtime_root"] = str(self.root / local)
        raw["durable_root"] = str(self.root / "drive")
        config = validate_config(raw)
        config.durable_root.mkdir(exist_ok = True)  # check_durable_root's folder
        return config, ArtifactStore(config.experiment_dir, config.durable_root, experiment_id = "exp")

    def test_restart_with_empty_local_dir_resumes_from_durable(self):
        _, store = self._durable_store()
        self._finish(store)
        _, fresh = self._durable_store(local = "run-after-restart")
        self.assertTrue(self._done(fresh))
        self.assertEqual(fresh.begin("case-a", "constrained_a", "trim", **self.hashes).number, 2)
        self.assertEqual(fresh.cell_cost("case-a", "constrained_a", "trim")["calls"], 1)

    def test_existing_durable_attempt_dir_makes_complete_raise(self):
        config, store = self._durable_store()
        attempt = store.begin("case-a", "constrained_a", "trim", **self.hashes)
        attempt.log_call(_record())
        target = store.durable_attempt_dir(attempt.dir)
        target.mkdir(parents = True)
        with self.assertRaises(RuntimeError):
            attempt.complete({"answer": "x"})
        self.assertFalse((attempt.dir / "complete.json").exists())
        self.assertFalse((target / "complete.json").exists())

    def test_partial_usage_dict_is_counted_unknown(self):
        attempt = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        attempt.log_call(_record(usage = {"prompt_tokens": 7}))
        attempt.log_call(_record(usage = "n/a", elapsed_s = None))
        row = json.loads((attempt.dir / "calls.jsonl").read_text().splitlines()[0])
        self.assertIn("completion_tokens", row["usage_unknown_reason"])
        cost = self.store.cell_cost("case-a", "constrained_a", "trim")
        self.assertEqual(cost["calls_with_unknown_usage"], 2)
        self.assertEqual(cost["calls_with_unknown_elapsed"], 1)
        self.assertEqual(cost["prompt_tokens"], 7)

    def test_identity_collision_raises(self):
        attempt = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        with self.assertRaises(ValueError):
            attempt.log_call(_record(case = "other"))
        attempt.log_call(_record(case = "case-a"))

    def test_manifest_mismatch_raises_and_cases_extend(self):
        pre = self.root / "pre"
        pre.mkdir()
        (pre / "a.json").write_text(json.dumps({"status": {"llama_cpp_installed_tag": "b1"}}))
        config, _ = self._durable_store()
        _clean_environment(config)
        path = write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        durable = self.root / "drive" / config.experiment_id / "manifest.json"
        self.assertTrue(durable.exists())
        before = path.stat().st_mtime_ns
        write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        self.assertEqual(path.stat().st_mtime_ns, before)
        write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"d": "h2"})
        self.assertEqual(json.loads(durable.read_text())["cases"], {"c": "h", "d": "h2"})
        with self.assertRaisesRegex(ValueError, "cases.c"):
            write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "changed"})

    def test_manifest_lists_every_commit_that_resumed_the_experiment(self):
        # A resumed run may come from a later commit (Day 2: the Summary prompt fix); the
        # manifest keeps each commit once, oldest first, and still refuses any other change.
        pre = self.root / "pre"
        pre.mkdir()
        (pre / "a.json").write_text(json.dumps({"status": {"llama_cpp_installed_tag": "b1"}}))
        config, _ = self._durable_store()
        _clean_environment(config)
        write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        path = write_manifest(config, commit = "def", preflight_dir = pre, cases = {"c": "h"})
        write_manifest(config, commit = "def", preflight_dir = pre, cases = {})
        durable = self.root / "drive" / config.experiment_id / "manifest.json"
        for side in (path, durable):
            self.assertEqual(json.loads(side.read_text())["commits"], ["abc", "def"])
        with self.assertRaisesRegex(ValueError, "cases.c"):
            write_manifest(config, commit = "ghi", preflight_dir = pre, cases = {"c": "changed"})
        self.assertEqual(json.loads(durable.read_text())["commits"], ["abc", "def"])

    def test_manifest_with_a_single_commit_is_extended_on_resume(self):
        # Manifests written before the commit list kept one "commit"; a later commit extends it.
        pre = self.root / "pre"
        pre.mkdir()
        (pre / "a.json").write_text(json.dumps({"status": {"llama_cpp_installed_tag": "b1"}}))
        config, _ = self._durable_store()
        _clean_environment(config)
        path = write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        old = json.loads(path.read_text())
        old["commit"] = old.pop("commits")[0]
        durable = self.root / "drive" / config.experiment_id / "manifest.json"
        for side in (path, durable):
            side.write_text(json.dumps(old))
        write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        self.assertEqual(json.loads(durable.read_text())["commits"], ["abc"])
        write_manifest(config, commit = "def", preflight_dir = pre, cases = {"c": "h"})
        data = json.loads(durable.read_text())
        self.assertEqual(data["commits"], ["abc", "def"])
        self.assertNotIn("commit", data)

    def test_config_hash_ignores_locations(self):
        a, _ = self._durable_store("one")
        b, _ = self._durable_store("two")
        self.assertEqual(config_hash(a), config_hash(b))

    def test_originals_are_saved_outside_studio_home(self):
        from experiments.auto_compaction.policies import CappedText

        path = self.store.save_originals("case-a", {"t1": CappedText("full", True, 9, 4, 5)})
        self.assertEqual(path, self.config.experiment_dir / "originals" / "case-a.json")
        self.assertEqual(json.loads(path.read_text())["t1"]["original_tokens"], 9)


# --- smoke ------------------------------------------------------------------------------


SMOKE_REVISION = "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"


def _smoke_config(root: Path) -> runner.Config:
    raw = sample_config()
    raw["runtime_root"] = str(root / "run")
    raw["model"]["revision"] = SMOKE_REVISION
    return validate_config(raw)


class FakeStudio:
    """A Studio stand-in for the smoke command: counts words, appends a capture per
    generation like the hook does, and refuses an over-budget baseline like Studio."""

    def __init__(self, capture_log: Path, context_length: int = 2048):
        self.capture_log = capture_log
        self.context_length = context_length
        self.payloads: list[dict] = []
        self.counted: list[dict] = []
        self.threads: list[str] = []

    def status(self):
        n = self.context_length
        return {
            "is_gguf": True, "context_length": n, "requested_context_length": n, "speculative_type": "off",
            "parallel_slots": 1, "resident_on_gpu": True, "supports_tools": True, "llama_cpp_installed_tag": "b1",
        }

    def load(self, payload, **kw):
        self.context_length = payload["max_seq_length"]
        return {"status": "loaded"}

    def count_tokens(self, payload):
        self.counted.append(copy.deepcopy(payload))
        return {"input_tokens": count_messages(payload["messages"])}

    def create_thread(self, thread_id, **kw):
        self.threads.append(thread_id)

    def put_messages(self, thread_id, rows):
        return rows

    def stream_completion(self, payload, **kw):
        self.payloads.append(copy.deepcopy(payload))
        budget = studio_prompt_budget(self.context_length, payload["max_tokens"])
        if payload["context_overflow"] == "error" and count_messages(payload["messages"]) > budget:
            return StreamResult(error = {"message": "context length exceeded"}, done = True)
        with open(self.capture_log, "a", encoding = "utf-8") as handle:
            # The shape studio_server.CaptureLog writes for Studio's own generation path.
            # What llama-server receives: Studio turns enable_thinking into chat_template_kwargs.
            sent = {**payload, "chat_template_kwargs": {"enable_thinking": payload["enable_thinking"]}}
            row = {"sequence": len(self.payloads), "transport": "backend_stream",
                   "url": "http://127.0.0.1:9/v1/chat/completions", "payload": sent}
            handle.write(json.dumps(row) + "\n")
        truncation = None
        if payload.get("compact_context") and sum(m["role"] == "user" for m in payload["messages"]) > 1:
            # Studio's forced reset drops the older groups and says so (manual new epoch).
            truncation = {"checkpoint": True, "checkpoint_started": True, "manual": True,
                          "archived_messages": 2, "dropped_messages": 2, "fits": True}
        return StreamResult(text = "a short reply", usage = {"prompt_tokens": 10, "completion_tokens": 3},
                            context_truncation = truncation, done = True)


FAKE_CMDLINE = lambda n: [[
    "llama-server", "--no-context-shift", "--parallel", "1", "-c", str(n),
    "-m", f"/hf/models--unsloth--Qwen3.8-27B-GGUF/snapshots/{SMOKE_REVISION}/m.gguf",
]]


class SmokeRunTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config = _smoke_config(self.root)
        self.capture = self.root / "captured_payloads.jsonl"
        self.studio = FakeStudio(self.capture)
        preflight = self.config.experiment_dir / "preflight"  # what a clean preflight leaves
        preflight.mkdir(parents = True)
        for context in ("constrained_a", "constrained_b"):
            (preflight / f"{context}.json").write_text(json.dumps({"problems": []}))

    def smoke(self, scope = "constrained_a", **kw) -> int:
        run = runner.SmokeRun(
            self.config, self.studio, capture_log = self.capture,
            cmdlines = lambda: FAKE_CMDLINE(self.studio.context_length),
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run.execute(scope, **kw)

    def cell_dir(self, case_id, policy, context = "constrained_a") -> Path:
        return self.config.experiment_dir / "cases" / case_id / context / policy

    def smoke_with(self, scope, cmdlines) -> int:
        run = runner.SmokeRun(self.config, self.studio, capture_log = self.capture, cmdlines = cmdlines)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return run.execute(scope)

    def test_full_refuses_a_model_outside_the_pinned_snapshot(self):
        other = lambda: [FAKE_CMDLINE(self.studio.context_length)[0][:-2] + ["-m", "/hf/snapshots/0000/m.gguf"]]
        self.assertNotEqual(self.smoke_with("full", other), 0)
        load = json.loads((self.config.experiment_dir / "smoke" / "full" / "load.json").read_text())
        self.assertTrue(any("pinned snapshot" in p for p in load["problems"]), load["problems"])
        self.assertFalse(any(p.get("context_overflow") == "error" for p in self.studio.payloads))

    def test_constrained_smoke_refuses_after_a_failed_or_missing_preflight(self):
        record = self.config.experiment_dir / "preflight" / "constrained_a.json"
        record.write_text(json.dumps({"problems": ["llama-server -c is 4096, expected 2048"]}))
        self.assertNotEqual(self.smoke(), 0)
        self.assertEqual(self.studio.payloads, [])
        record.unlink()
        self.assertNotEqual(self.smoke(), 0)
        self.assertEqual(self.studio.payloads, [])
        self.assertFalse((self.config.experiment_dir / "cases").exists())

    def test_stop_after_case_leaves_next_case_untouched(self):
        first, second = runner.SMOKE_MATRIX["constrained_a"][:2]
        code = self.smoke(stop_after = 1)
        self.assertEqual(code, 0)
        self.assertTrue((self.cell_dir(*first) / "attempt-1" / "complete.json").exists())
        self.assertFalse(self.cell_dir(*second).exists())
        result = json.loads((self.cell_dir(*first) / "attempt-1" / "result.json").read_text())
        self.assertEqual(result["status"], "completed")
        self.assertIn("score", result)
        gate = json.loads((self.config.experiment_dir / "smoke" / "gate.json").read_text())
        self.assertFalse(gate["passed"])

    def test_resume_reruns_summary_cells_after_the_summary_prompt_changes(self):
        prompt = self.root / "summary_prompt.txt"
        prompt.write_text("Summarize in {allocation} tokens.", encoding = "utf-8")
        with mock.patch.object(runner, "SUMMARY_PROMPT_PATH", prompt):
            self.smoke()
            prompt.write_text("Summarize in at most {allocation} tokens, {words} words.", encoding = "utf-8")
            self.smoke(resume = True)
        for case_id, policy in runner.SMOKE_MATRIX["constrained_a"]:
            with self.subTest(case = case_id, policy = policy):
                attempts = sorted(p.name for p in self.cell_dir(case_id, policy).glob("attempt-*"))
                self.assertEqual(attempts, ["attempt-1", "attempt-2"] if policy == "summary" else ["attempt-1"])

    def test_resume_reruns_summary_cells_after_the_shorten_prompt_changes(self):
        shorten = self.root / "summary_shorten_prompt.txt"
        shorten.write_text("Shorten to {allocation} tokens.", encoding = "utf-8")
        with mock.patch.object(runner, "SUMMARY_SHORTEN_PROMPT_PATH", shorten):
            self.smoke()
            shorten.write_text("Shorten to at most {words} words.{allocation}", encoding = "utf-8")
            self.smoke(resume = True)
        for case_id, policy in runner.SMOKE_MATRIX["constrained_a"]:
            with self.subTest(case = case_id, policy = policy):
                attempts = sorted(p.name for p in self.cell_dir(case_id, policy).glob("attempt-*"))
                self.assertEqual(attempts, ["attempt-1", "attempt-2"] if policy == "summary" else ["attempt-1"])

    def test_resume_skips_completed_cells_and_refuses_without_it(self):
        self.smoke(stop_after = 1)
        first = runner.SMOKE_MATRIX["constrained_a"][0]
        self.assertEqual(self.smoke(stop_after = 1), 2)
        self.smoke(resume = True, stop_after = 1)
        self.assertEqual(sorted(p.name for p in self.cell_dir(*first).iterdir()), ["attempt-1"])
        self.assertTrue(self.cell_dir(*runner.SMOKE_MATRIX["constrained_a"][1]).exists())

    def test_full_constrained_run_records_evidence_for_every_check(self):
        self.smoke()
        gate = json.loads((self.config.experiment_dir / "smoke" / "gate.json").read_text())
        mine = {e["check"] for e in gate["entries"] if e["scope"] == "constrained_a"}
        for check in ("cells", "1_three_checkpoints", "2_recall_and_clean_baselines", "3_inert_tool_history",
                      "4_same_capped_tool_text", "5_oversized_baseline_errors", "6_summary_calls",
                      "7_captures", "8_forced_compaction", "native_checkpoint_path"):
            self.assertIn(check, mine)
        entries = {e["check"]: e for e in gate["entries"] if e["scope"] == "constrained_a"}
        self.assertTrue(entries["cells"]["passed"], entries["cells"]["detail"])
        self.assertTrue(entries["4_same_capped_tool_text"]["passed"], entries["4_same_capped_tool_text"]["detail"])
        self.assertTrue(entries["5_oversized_baseline_errors"]["passed"])
        self.assertTrue(entries["7_captures"]["passed"], entries["7_captures"]["detail"])
        self.assertTrue(entries["thinking_off"]["passed"], entries["thinking_off"]["detail"])
        self.assertIs(entries["8_forced_compaction"]["forced"], True)
        self.assertTrue(entries["8_forced_compaction"]["passed"], entries["8_forced_compaction"]["detail"])
        for entry in entries.values():
            self.assertTrue(entry["evidence"], entry["check"])
        # The fake reports no checkpoints, so the natural-reset check must fail, with counts.
        self.assertFalse(entries["1_three_checkpoints"]["passed"])
        self.assertEqual(entries["1_three_checkpoints"]["detail"]["natural_resets"], 0)
        self.assertIn("smoke-three-checkpoints", gate["fixtures"]["constrained_a"])
        self.assertFalse(gate["passed"])
        # Baselines never carried a thread; count calls priced the same fields.
        for payload in self.studio.payloads:
            if payload["context_overflow"] == "error":
                self.assertNotIn("thread_id", payload)
        self.assertTrue(all(p["enable_thinking"] is False for p in self.studio.counted))

    def test_full_scope_loads_derived_size_and_reuses_tool_free_cells(self):
        code = self.smoke("full")
        load = json.loads((self.config.experiment_dir / "smoke" / "full" / "load.json").read_text())
        self.assertEqual(load["context_length"], derive_full_context(load["longest_tokens"], 512))
        self.assertEqual(load["margin"], full_margin(load["longest_tokens"]))
        self.assertEqual(self.studio.context_length, load["context_length"])
        self.assertEqual(load["problems"], [])
        reused = json.loads(next(self.cell_dir("smoke-short", "full", "constrained_b").glob("attempt-*/result.json")).read_text())
        self.assertEqual(reused["reused_from"], "constrained_a")
        self.assertEqual(reused["status"], "completed")
        gate = json.loads((self.config.experiment_dir / "smoke" / "gate.json").read_text())
        full = {e["check"]: e for e in gate["entries"] if e["scope"] == "full"}
        self.assertTrue(full["full_load"]["passed"], full["full_load"]["detail"])
        self.assertTrue(full["cells"]["passed"], full["cells"]["detail"])
        self.assertEqual(code, 0 if all(e["passed"] for e in full.values()) else 1)

    def test_failed_first_full_cell_fails_its_reused_cells(self):
        cases, _ = smoke_cases(self.config.runtime.seed)
        run = runner.SmokeRun(self.config, self.studio, capture_log = self.capture,
                              cmdlines = lambda: FAKE_CMDLINE(self.studio.context_length))
        case = next(c for c in cases if c.case_id == "smoke-short")
        attempt = run.store.begin(
            case.case_id, "constrained_a", "full", case_hash = case_hash(case), config_hash = run.config_digest
        )
        attempt.complete({"status": "failed", "prediction": None, "score": None})
        with redirect_stdout(io.StringIO()):
            run._reuse_cell(case, "constrained_b", "constrained_a")
        result = json.loads(next(self.cell_dir("smoke-short", "full", "constrained_b").glob("attempt-*/result.json")).read_text())
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["reused_from"], "constrained_a")


class ErrorClassificationTests(unittest.TestCase):
    """Ruling R21: what a Studio error does to a cell."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.config = _smoke_config(self.root)
        self.capture = self.root / "captured_payloads.jsonl"
        self.cases = {c.case_id: c for c in smoke_cases(self.config.runtime.seed)[0]}

    def studio(self, error):
        studio = FakeStudio(self.capture)
        original = studio.stream_completion

        def stream(payload, **kw):
            failure = error(payload) if error else None
            return StreamResult(error = failure, done = True) if failure else original(payload, **kw)

        studio.stream_completion = stream
        return studio

    def run_cell(self, studio, case_id, policy):
        run = runner.SmokeRun(self.config, studio, capture_log = self.capture,
                              cmdlines = lambda: FAKE_CMDLINE(studio.context_length))
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            ok = run._run_cell(self.cases[case_id], self.config.contexts["constrained_a"], policy)
        cell = self.config.experiment_dir / "cases" / case_id / "constrained_a" / policy
        return run, ok, cell

    def status(self, cell, attempt = 1):
        return json.loads((cell / f"attempt-{attempt}" / "result.json").read_text())["status"]

    def test_classifier(self):
        baseline = {"context_overflow": "error", "messages": []}
        native = {"context_overflow": "truncate_oldest", "thread_id": "t", "messages": []}
        classify = runner.classify_studio_error
        self.assertEqual(classify({"http_status": 503, "message": "busy"}, baseline), "infrastructure")
        self.assertEqual(classify({"http_status": 500}, native), "infrastructure")
        self.assertEqual(classify({"http_status": 400, "message": "Prompt exceeds the context window"}, baseline), "cannot_fit")
        self.assertEqual(classify({"message": "context length exceeded"}, baseline), "cannot_fit")
        self.assertEqual(classify({"http_status": 422, "detail": "unknown field"}, baseline), "invalid_protocol")
        self.assertEqual(classify({"http_status": 400, "message": "context too long"}, native), "invalid_protocol")
        self.assertEqual(classify({"message": "generation stopped"}, native), "failed")

    def test_http_5xx_leaves_attempt_incomplete_and_resume_retries(self):
        studio = self.studio(lambda payload: {"http_status": 503, "message": "backend restarting"})
        run, ok, cell = self.run_cell(studio, "smoke-short", "native")
        self.assertFalse(ok)
        self.assertEqual(run.failures[0]["case"], "smoke-short")
        self.assertFalse((cell / "attempt-1" / "complete.json").exists())
        self.assertFalse((cell / "attempt-1" / "result.json").exists())
        _, ok, _ = self.run_cell(self.studio(None), "smoke-short", "native")
        self.assertTrue(ok)
        self.assertTrue((cell / "attempt-1" / "interrupted.json").exists())
        self.assertEqual(self.status(cell, 2), "completed")

    def test_baseline_context_error_is_cannot_fit(self):
        error = lambda p: {"http_status": 400, "message": "request exceeds the context length"} if p["context_overflow"] == "error" else None
        _, ok, cell = self.run_cell(self.studio(error), "smoke-short", "trim")
        self.assertTrue(ok)
        self.assertEqual(self.status(cell), "cannot_fit")

    def test_other_4xx_is_invalid_protocol(self):
        error = lambda p: {"http_status": 422, "detail": "messages.0.role: unexpected value"}
        _, ok, cell = self.run_cell(self.studio(error), "smoke-short", "trim")
        self.assertTrue(ok)
        self.assertEqual(self.status(cell), "invalid_protocol")
        _, ok, cell = self.run_cell(self.studio(error), "smoke-recall", "native")
        self.assertEqual(self.status(cell), "invalid_protocol")


class SmokeCliTests(unittest.TestCase):
    def test_smoke_cli_no_longer_says_not_implemented(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "run.json")
            with open(path, "w", encoding = "utf-8") as handle:
                json.dump(sample_config(), handle)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                # Nothing listens on the discard port: the command must try Studio and fail closed.
                code = runner.main(["smoke", "--config", path, "--base-url", "http://127.0.0.1:9", "--resume",
                                    "--stop-after-case", "1", "--context", "constrained_b"])
        self.assertNotIn("not implemented", err.getvalue())
        self.assertEqual(code, 1)
        self.assertIn("Studio", err.getvalue())


# Synthetic evidence for evaluate_gate: one dict per call, as collected from an attempt.


THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def gcall(purpose, round_index = None, *, request = None, truncation = None, captures = None, error = None):
    payloads = captures if captures is not None else [{"messages": [{"role": "user", "content": "recent"}]}]
    return {
        "purpose": purpose, "round": round_index, "request": request or {"messages": []},
        "context_truncation": truncation, "error": error, "capture": {"start": 0, "end": len(payloads)},
        "captures": [{"payload": {**THINKING_OFF, **p}} for p in payloads], "reasoning": "", "usage": {},
    }


def gcell(case_id, policy, calls = (), *, scope = "constrained_a", status = "completed", score = True, **result):
    return {
        "case": case_id, "policy": policy, "scope": scope, "context": scope,
        "dir": f"/x/{scope}/{case_id}/{policy}/attempt-1",
        "result": {"status": status, "score": score, "prediction": "ok", **result}, "calls": list(calls),
    }


def reset(round_index, *, archived = 4, forced = False, checkpoint = True, captures = None):
    truncation = {"checkpoint_started": True, "archived_messages": archived, "dropped_messages": archived, "fits": True,
                  "manual": forced}
    if checkpoint:
        truncation["checkpoint"] = {"id": f"cp{round_index}"}
    request = {"messages": [], **({"compact_context": True} if forced else {})}
    return gcall("bookkeeping", round_index, request = request, truncation = truncation, captures = captures)


def steady(round_index, *, captures = None):
    truncation = {"checkpoint": {"id": "cp"}, "checkpoint_started": False, "fits": True, "dropped_messages": 0}
    return gcall("bookkeeping", round_index, truncation = truncation, captures = captures)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.config = validate_config(sample_config())
        cases, self.answers = smoke_cases(self.config.runtime.seed)
        self.cases = {c.case_id: c for c in cases}

    def gate(self, cells, *, oversized = None, full = None, scopes = ("constrained_a",)):
        evidence = {"cells": cells, "runs": {scope: {"scope": scope, "infra_failures": []} for scope in scopes},
                    "oversized": {"constrained_a": oversized} if oversized else {}, "full": full}
        return runner.evaluate_gate(evidence, cases = self.cases, answers = self.answers, config = self.config)

    def entry(self, gate, check, scope = "constrained_a"):
        return next(e for e in gate["entries"] if e["check"] == check and e["scope"] == scope)

    def test_gate_requires_three_natural_checkpoints_excluding_forced(self):
        forced = gcell("smoke-forced", "native", [reset(0, forced = True)], forced = True)
        rounds = [reset(0), steady(1), reset(2), steady(3), reset(4, forced = True)]
        gate = self.gate([gcell("smoke-three-checkpoints", "native", rounds), forced])
        check = self.entry(gate, "1_three_checkpoints")
        self.assertFalse(check["passed"])
        self.assertEqual(check["detail"]["natural_resets"], 2)
        self.assertEqual(len(check["detail"]["rounds"]), 5)
        self.assertIs(self.entry(gate, "8_forced_compaction")["forced"], True)

        gate = self.gate([gcell("smoke-three-checkpoints", "native", rounds + [steady(5), reset(6)]), forced])
        self.assertTrue(self.entry(gate, "1_three_checkpoints")["passed"], self.entry(gate, "1_three_checkpoints"))

        # An evicted filler turn back in a between-resets payload fails, even with enough resets.
        evicted = self.cases["smoke-three-checkpoints"].source[0]["content"]
        leaked = steady(5, captures = [{"messages": [{"role": "user", "content": evicted}]}])
        gate = self.gate([gcell("smoke-three-checkpoints", "native", rounds + [leaked, reset(6)]), forced])
        check = self.entry(gate, "1_three_checkpoints")
        self.assertFalse(check["passed"])
        self.assertTrue(any("evicted" in p for p in check["detail"]["problems"]))

    def test_check_1_ignores_studio_carry_block_but_catches_evicted_turns_in_the_conversation(self):
        case = self.cases["smoke-three-checkpoints"]
        evicted = case.source[0]["content"]
        newest = lambda r: {"role": "user", "content": case.source[case.rounds[r]]["content"]}
        carried = {"role": "system", "content": f"rules\n<carried_forward>\n- {evicted}\n</carried_forward>"}
        steady_with = lambda r, extra: steady(r, captures = [{"messages": [carried, *extra, newest(r)]}])
        resets = lambda: [reset(r, captures = [{"messages": [carried, newest(r)]}]) for r in (2, 4, 6)]
        rounds = resets()
        rounds.insert(1, steady_with(3, []))
        gate = self.gate([gcell("smoke-three-checkpoints", "native", rounds)])
        check = self.entry(gate, "1_three_checkpoints")
        self.assertTrue(check["passed"], check["detail"]["problems"])
        steady_info = next(r for r in check["detail"]["rounds"] if r["round"] == 3)
        self.assertEqual(steady_info["carried_forward_items"], 1)
        self.assertGreater(steady_info["evicted_user_turns"], 0)
        # The same evicted turn back as a conversation message (here assistant role) fails.
        rounds = resets()
        rounds.insert(1, steady_with(3, [{"role": "assistant", "content": evicted}]))
        check = self.entry(self.gate([gcell("smoke-three-checkpoints", "native", rounds)]), "1_three_checkpoints")
        self.assertFalse(check["passed"])
        self.assertTrue(any("evicted" in p for p in check["detail"]["problems"]))

    def test_check_8_needs_a_forced_round_studio_reports_as_a_manual_reset(self):
        quiet = gcall("bookkeeping", 0, request = {"messages": [], "compact_context": True}, truncation = None)
        check = self.entry(self.gate([gcell("smoke-forced", "native", [quiet], forced = True)]), "8_forced_compaction")
        self.assertFalse(check["passed"])
        self.assertIn("manual", " ".join(check["detail"]["problems"]))
        unmanual = reset(1, forced = True)
        unmanual["context_truncation"]["manual"] = False
        check = self.entry(self.gate([gcell("smoke-forced", "native", [quiet, unmanual], forced = True)]), "8_forced_compaction")
        self.assertFalse(check["passed"])
        check = self.entry(self.gate([gcell("smoke-forced", "native", [quiet, reset(1, forced = True)], forced = True)]),
                           "8_forced_compaction")
        self.assertTrue(check["passed"], check["detail"])
        self.assertEqual(check["detail"]["manual_resets"], [1])

    def test_check_6_fails_a_summary_cut_at_max_tokens(self):
        cell = self.summary_cell([(0, 900, True, None), (1, 900, True, None)])
        self.assertTrue(self.entry(self.gate([cell]), "6_summary_calls")["passed"])
        cell["calls"][-1]["finish_reason"] = "length"
        check = self.entry(self.gate([cell]), "6_summary_calls")
        self.assertFalse(check["passed"])
        self.assertEqual(check["detail"]["calls"][-1]["finish_reason"], "length")

    def test_mask_must_mask_something(self):
        rounds = [{"round": 0, "masked_ids": []}, {"round": 1, "masked_ids": []}]
        check = self.entry(self.gate([gcell("smoke-tool", "mask", rounds = rounds)]), "mask_masked")
        self.assertFalse(check["passed"])
        rounds[1]["masked_ids"] = ["m002"]
        check = self.entry(self.gate([gcell("smoke-tool", "mask", rounds = rounds)]), "mask_masked")
        self.assertTrue(check["passed"])
        self.assertEqual(check["detail"]["masked_ids"], ["m002"])

    def test_gate_fails_on_dropped_notice_without_checkpoint(self):
        notice = gcall("bookkeeping", 3, truncation = {"dropped_messages": 4, "fits": True})
        rounds = [reset(0), steady(1), reset(2), steady(3), reset(4), notice]
        gate = self.gate([
            gcell("smoke-three-checkpoints", "native", rounds),
            gcell("smoke-recall", "native", [notice]),
        ])
        check = self.entry(gate, "native_checkpoint_path")
        self.assertFalse(check["passed"])
        self.assertEqual({p["case"] for p in check["detail"]["without_checkpoint"]}, {"smoke-recall", "smoke-three-checkpoints"})
        self.assertFalse(gate["passed"])
        # A reset reported without the checkpoint key is not a natural checkpoint either.
        gate = self.gate([gcell("smoke-three-checkpoints", "native", [reset(0, checkpoint = False), reset(1), reset(2)])])
        self.assertEqual(self.entry(gate, "1_three_checkpoints")["detail"]["natural_resets"], 2)

    def test_smoke_refuses_forced_compaction_outside_tagged_case(self):
        forced = gcell("smoke-forced", "native", [reset(0, forced = True)], forced = True)
        gate = self.gate([forced])
        self.assertTrue(self.entry(gate, "8_forced_compaction")["passed"])
        sneaky = gcell("smoke-recall", "native", [reset(0, forced = True)])
        gate = self.gate([forced, sneaky])
        check = self.entry(gate, "8_forced_compaction")
        self.assertFalse(check["passed"])
        self.assertEqual([v["case"] for v in check["detail"]["forced_outside_tagged_case"]], ["smoke-recall"])
        # And the replay itself never forces an untagged case.
        client = FakeStudio(Path(tempfile.gettempdir()) / "unused-capture.jsonl")
        source, _ = prepare_case(self.cases["smoke-short"], self.config.contexts["constrained_a"], words)
        replay = NativeReplay(client, self.cases["smoke-short"], self.config.contexts["constrained_a"], self.config,
                              lambda r: None, source = source, thread_id = "ace-t")
        replay.observe(0)
        self.assertNotIn("compact_context", client.payloads[0])

    def test_uncapped_middle_in_a_generation_fails_check_3_but_counting_it_does_not(self):
        middle = "check 033: subsystem cache-tier nominal"
        evidence = {"t": {"capped": True, "capped_text": "HEAD\n[cut]\nTAIL", "capped_sha256": "x",
                          "head_line": "HEAD", "tail_line": "TAIL", "omitted_middle": middle}}
        tool_request = {"messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
                                     {"role": "tool", "tool_call_id": "c1", "content": "HEAD\n[cut]\nTAIL"}],
                        "studio_tool_history": True}
        truncation = {"checkpoint": {}, "fits": True, "dropped_messages": 0}
        native = gcell("smoke-tool", "native", [
            gcall("count", request = {"messages": [{"role": "user", "content": middle}]}, captures = []),
            gcall("bookkeeping", 1, request = tool_request, truncation = truncation, captures = [tool_request]),
        ], tool_evidence = evidence)
        negative = gcell("smoke-tool-negative", "native", prediction = "That is not available.")
        check = self.entry(self.gate([native, negative]), "3_inert_tool_history")
        self.assertTrue(check["passed"], check["detail"])
        self.assertEqual(check["detail"]["first_tool_payload"], ["structured"])
        leak = gcall("final", request = {"messages": [{"role": "user", "content": middle}]})
        native["calls"].append(leak)
        check = self.entry(self.gate([native, negative]), "3_inert_tool_history")
        self.assertFalse(check["passed"])
        self.assertEqual(len(check["detail"]["uncapped_middle_leaks"]), 1)

    def test_short_control_must_show_no_checkpoint_and_nothing_dropped(self):
        quiet = {"checkpoint": {}, "checkpoint_started": False, "dropped_messages": 0, "fits": True}
        cells = [gcell("smoke-short", "native", [gcall("bookkeeping", 0, truncation = quiet), gcall("final")]),
                 gcell("smoke-short", "trim")]
        self.assertTrue(self.entry(self.gate(cells), "short_control")["passed"])
        cells[0]["calls"].append(reset(0))
        check = self.entry(self.gate(cells), "short_control")
        self.assertFalse(check["passed"])
        self.assertEqual(len(check["detail"]["problems"]), 1)

    # --- failing evidence for every check (fix round 1) ---

    def tool_cell(self, policy, content = "CAPPED", *, evidence_sha = None):
        import hashlib

        request = {"messages": [{"role": "tool", "tool_call_id": "c1", "content": content}]}
        sha = evidence_sha or hashlib.sha256(b"CAPPED").hexdigest()
        return gcell("smoke-tool", policy, [gcall("count", request = request, captures = [])],
                     tool_evidence = {"t": {"capped_sha256": sha}})

    def test_check_4_fails_on_differing_or_missing_tool_text(self):
        policies = ("native", "trim", "mask", "summary")
        good = [self.tool_cell(p) for p in policies]
        self.assertTrue(self.entry(self.gate(good), "4_same_capped_tool_text")["passed"])
        differing = [self.tool_cell(p) for p in policies[:3]] + [self.tool_cell("summary", "OTHER")]
        check = self.entry(self.gate(differing), "4_same_capped_tool_text")
        self.assertFalse(check["passed"])
        self.assertIn("differs", " ".join(check["detail"]["problems"]))
        missing = good[:3] + [gcell("smoke-tool", "summary", [gcall("count", captures = [])])]
        check = self.entry(self.gate(missing), "4_same_capped_tool_text")
        self.assertFalse(check["passed"])
        self.assertIn("summary", " ".join(check["detail"]["problems"]))

    def oversized(self, **kw):
        record = {"request": {"context_overflow": "error", "messages": []}, "output": "", "captures": [],
                  "error": {"http_status": 400, "message": "prompt exceeds the context window"},
                  "counted_tokens": 6000, "prompt_budget": 1536, "path": "/x/oversized.json"}
        record.update(kw)
        return self.entry(self.gate([], oversized = record), "5_oversized_baseline_errors")

    def test_check_5_requires_a_context_error_on_a_counted_oversized_request(self):
        self.assertTrue(self.oversized()["passed"])
        self.assertFalse(self.oversized(error = None, output = "a truncated answer")["passed"])
        self.assertFalse(self.oversized(output = "partial text")["passed"])
        self.assertFalse(self.oversized(error = {"http_status": 422, "detail": "bad field"})["passed"])
        self.assertFalse(self.oversized(error = {"http_status": 503, "message": "context busy"})["passed"])
        check = self.oversized(counted_tokens = 1000)
        self.assertFalse(check["passed"])
        self.assertIn("budget", " ".join(check["detail"]["problems"]))

    def summary_cell(self, calls):
        rows = []
        for index, tokens, matched, error in calls:
            messages = [{"role": "user", "content": f"chunk {index}"}]
            counted = messages if matched else [{"role": "user", "content": "something else"}]
            rows.append(gcall("count", request = {"messages": counted}, captures = []))
            rows[-1]["tokens"] = tokens
            rows.append(gcall("summary", index, request = {"messages": messages}, error = error))
        return gcell("smoke-recall", "summary", rows)

    def test_check_6_fails_with_few_over_budget_or_unmatched_summary_calls(self):
        check6 = lambda calls: self.entry(self.gate([self.summary_cell(calls)]), "6_summary_calls")
        self.assertTrue(check6([(0, 900, True, None), (1, 1500, True, None)])["passed"])
        self.assertFalse(check6([(0, 900, True, None)])["passed"])
        over = check6([(0, 900, True, None), (1, 1600, True, None)])
        self.assertFalse(over["passed"])
        self.assertEqual([c["ok"] for c in over["detail"]["calls"]], [True, False])
        unmatched = check6([(0, 900, True, None), (1, 900, False, None)])
        self.assertFalse(unmatched["passed"])
        self.assertIsNone(unmatched["detail"]["calls"][1]["counted_tokens"])
        self.assertFalse(check6([(0, 900, True, None), (1, 900, True, {"message": "x"})])["passed"])

    def test_check_3_negative_control_must_not_recall_the_tool_evidence(self):
        needles = self.answers["smoke-tool"].expected.split("\n")
        tool_request = {"messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
                                     {"role": "tool", "tool_call_id": "c1", "content": "HEAD\nTAIL"}],
                        "studio_tool_history": True}
        evidence = {"t": {"capped": True, "capped_text": "HEAD\nTAIL", "capped_sha256": "x",
                          "head_line": "HEAD", "tail_line": "TAIL", "omitted_middle": "MIDDLE-0000"}}
        native = gcell("smoke-tool", "native", [gcall("bookkeeping", 1, request = tool_request,
                       truncation = {"checkpoint": {}, "fits": True}, captures = [tool_request])],
                       tool_evidence = evidence)
        check3 = lambda negative: self.entry(self.gate([native, negative]), "3_inert_tool_history")
        self.assertTrue(check3(gcell("smoke-tool-negative", "native", prediction = "Not available."))["passed"])
        recalled = gcell("smoke-tool-negative", "native", score = False, prediction = f"It was {needles[0]}.")
        self.assertFalse(check3(recalled)["passed"])
        leaked = gcell("smoke-tool-negative", "native", [gcall("final", captures = [
            {"messages": [{"role": "user", "content": f"<recalled_conversation>{needles[1]}</recalled_conversation>"}]}])],
            prediction = "Not available.")
        check = check3(leaked)
        self.assertFalse(check["passed"])
        self.assertEqual(check["detail"]["negative_control"]["evidence_in_payloads"], [needles[1]])

    def test_thinking_check_fails_on_reasoning_or_a_payload_that_leaves_thinking_on(self):
        check = lambda row: self.entry(self.gate([gcell("smoke-recall", "trim", [row])]), "thinking_off")
        self.assertTrue(check(gcall("final"))["passed"], check(gcall("final")))
        self.assertFalse(check({**gcall("final"), "reasoning": "Let me think"})["passed"])
        self.assertFalse(check({**gcall("final"), "usage": {"completion_tokens_details": {"reasoning_tokens": 5}}})["passed"])
        thinking_on = gcall("final")
        thinking_on["captures"][0]["payload"]["chat_template_kwargs"] = {}
        self.assertFalse(check(thinking_on)["passed"])
        unrecorded = gcall("final")
        del unrecorded["reasoning"]
        self.assertFalse(check(unrecorded)["passed"])
        self.assertFalse(self.entry(self.gate([gcell("smoke-recall", "trim", [])]), "thinking_off")["passed"])

    def test_check_7_fails_without_a_capture_range(self):
        row = gcall("final")
        row["capture"] = {"start": None, "end": None}
        check = self.entry(self.gate([gcell("smoke-recall", "trim", [row])]), "7_captures")
        self.assertFalse(check["passed"])
        self.assertEqual(check["detail"]["mismatches"][0]["problem"], "no capture range recorded")

    def test_full_load_fails_on_wrong_size_or_problems(self):
        load = {"longest_tokens": 9000, "context_length": 10240, "problems": [], "path": "/x/load.json"}
        entry = lambda l: self.entry(self.gate([], full = l, scopes = ("full",)), "full_load", "full")
        self.assertTrue(entry(load)["passed"])
        self.assertFalse(entry({**load, "context_length": 8192})["passed"])
        self.assertFalse(entry({**load, "problems": ["-c: expected 10240, got '8192'"]})["passed"])
        self.assertFalse(entry(None)["passed"])

    def test_cells_check_fails_when_studio_rejects_what_the_harness_counted_as_fitting(self):
        rejected = gcell("smoke-short", "trim", status = "cannot_fit",
                         cannot_fit = {"reason": "studio_context_error", "error": {"message": "context"}})
        honest = gcell("smoke-recall", "trim", status = "cannot_fit", cannot_fit = {"reason": "newest_group_over_budget"})
        check = self.entry(self.gate([honest]), "cells")
        self.assertNotIn("smoke-recall/constrained_a/trim", check["detail"]["not_ok"])
        check = self.entry(self.gate([honest, rejected]), "cells")
        self.assertFalse(check["passed"])
        self.assertEqual(check["detail"]["count_disagreements"][0]["cell"], "smoke-short/constrained_a/trim")
        self.assertIn(rejected["dir"], check["detail"]["count_disagreements"][0]["evidence"])

    def test_extra_native_captures_are_listed_not_failed(self):
        native = gcell("smoke-recall", "native", [gcall("bookkeeping", 0, captures = [{"messages": []}] * 3)])
        baseline = gcell("smoke-recall", "trim", [gcall("final", captures = [{"messages": []}] * 2)])
        gate = self.gate([native])
        check = self.entry(gate, "7_captures")
        self.assertTrue(check["passed"], check)
        self.assertEqual(check["detail"]["recall_continuations"][0]["extra"], 2)
        check = self.entry(self.gate([native, baseline]), "7_captures")
        self.assertFalse(check["passed"])
        self.assertEqual(check["detail"]["mismatches"][0]["captures"], 2)

    def test_baseline_with_recall_block_or_thread_fails_check_2(self):
        dirty = gcell("smoke-recall", "trim", [gcall("final", captures = [{"messages": [
            {"role": "user", "content": "<recalled_conversation>x</recalled_conversation>"}]}])])
        threaded = gcell("smoke-recall", "summary", [gcall("final", request = {"messages": [], "thread_id": "t"})])
        check = self.entry(self.gate([gcell("smoke-recall", "native"), dirty, threaded]), "2_recall_and_clean_baselines")
        self.assertFalse(check["passed"])
        self.assertEqual(len(check["detail"]["violations"]), 2)

    NO_ROOM = "There is no room left in this context to search earlier conversation."

    def unrecalled(self, *, prompt_after = 1315, results = (NO_ROOM,)):
        """A Native recall cell whose final turn searched the archive: one search_conversation call
        per result, each answered by that result, after the planted question."""
        exchange = [{"role": "user", "content": "What is the vault code?"}]
        for n, text in enumerate(results):
            exchange += [
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"c{n}", "type": "function", "function": {"name": "search_conversation", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"c{n}", "content": text},
            ]
        truncation = {"checkpoint": {"id": "cp"}, "checkpoint_started": False, "fits": True, "dropped_messages": 54}
        if prompt_after is not None:
            truncation["prompt_tokens_after"] = prompt_after
        final = gcall("final", truncation = truncation, captures = [{"messages": exchange[:1]}, {"messages": exchange}])
        return gcell("smoke-recall", "native", [final], score = False, prediction = "That is not available.")

    def test_native_search_refused_for_room_passes_check_2_as_a_finding(self):
        # 2,048: 1,536-token prompt budget, 1,315 used; Studio's retrieval room is
        # min(1536 - 1315, 1536 // 2) = 221, under one 500-token archive chunk, so its
        # search_conversation refuses before searching. That is Studio's limit, recorded, not failed.
        gate = self.gate([self.unrecalled()])
        check = self.entry(gate, "2_recall_and_clean_baselines")
        self.assertTrue(check["passed"], check)
        finding = check["detail"]["findings"][0]
        self.assertEqual(finding["kind"], "native_search_no_room")
        self.assertEqual((finding["room_upper_bound"], finding["chunk_tokens"]), (221, 500))
        self.assertEqual((finding["prompt_budget"], finding["prompt_tokens_after"]), (1536, 1315))
        self.assertEqual(finding["tool_results"], [self.NO_ROOM])
        self.assertEqual(finding["prediction"], "That is not available.")
        self.assertEqual([(f["check"], f["scope"], f["kind"]) for f in gate["findings"]],
                         [("2_recall_and_clean_baselines", "constrained_a", "native_search_no_room")])

    def test_native_search_refused_with_room_for_a_chunk_still_fails_check_2(self):
        # 900 used leaves min(636, 768) = 636 tokens: room for a chunk, so the refusal is not
        # Studio's room rule and the miss is a failure (at 4,096 Native has to recall).
        check = self.entry(self.gate([self.unrecalled(prompt_after = 900)]), "2_recall_and_clean_baselines")
        self.assertFalse(check["passed"])
        self.assertEqual(check["detail"]["findings"], [])
        self.assertIn("636", " ".join(check["detail"]["problems"]))

    def test_gate_line_names_a_recorded_finding(self):
        entry = self.entry(self.gate([self.unrecalled()]), "2_recall_and_clean_baselines")
        line = runner.gate_line(entry)
        self.assertTrue(line.startswith("PASS 2_recall_and_clean_baselines [constrained_a]"), line)
        self.assertIn("finding native_search_no_room", line)
        self.assertIn("about 221 tokens", line)
        clean = self.entry(self.gate([gcell("smoke-recall", "native")]), "2_recall_and_clean_baselines")
        self.assertEqual(runner.gate_line(clean), "PASS 2_recall_and_clean_baselines [constrained_a]")

    def test_native_miss_without_studio_room_refusal_still_fails_check_2(self):
        cases = {
            "no search": self.unrecalled(results = ()),
            "a later search returned results": self.unrecalled(results = (self.NO_ROOM, "turn 1: the vault code is ...")),
            "no prompt size recorded": self.unrecalled(prompt_after = None),
        }
        for name, cell in cases.items():
            with self.subTest(name):
                check = self.entry(self.gate([cell]), "2_recall_and_clean_baselines")
                self.assertFalse(check["passed"], check)
                self.assertEqual(check["detail"]["findings"], [])
                self.assertIn("Native did not recall the planted fact", check["detail"]["problems"])


class LiveCounterTests(unittest.TestCase):
    def test_count_text_subtracts_empty_user_message_and_logs_counts(self):
        studio = FakeStudio(Path(tempfile.gettempdir()) / "unused.jsonl")
        logged = []
        counter = runner.LiveCounter(studio, max_tokens = 512, log = logged.append)
        self.assertEqual(counter.count_text("one two three"), 3)
        self.assertEqual(counter.count_text("four"), 1)
        self.assertEqual(len(studio.counted), 3)  # the empty message is counted once
        self.assertEqual({r["purpose"] for r in logged}, {"count"})
        tool = [{"role": "tool", "content": "x", "tool_call_id": "c"}]
        counter.count(tool)
        self.assertIs(studio.counted[-1]["studio_tool_history"], True)
        self.assertIs(studio.counted[-1]["enable_thinking"], False)
        self.assertNotIn("thread_id", studio.counted[-1])
        self.assertIs(studio.counted[-1]["enable_tools"], False)
        runner.LiveCounter(studio, max_tokens = 512, thread_id = "ace-x").count([])
        self.assertEqual(studio.counted[-1]["thread_id"], "ace-x")
        self.assertNotIn("enable_tools", studio.counted[-1])

    def busy_studio(self, busy_for):
        from experiments.auto_compaction.studio_adapter import AdapterError

        studio = FakeStudio(Path(tempfile.gettempdir()) / "unused.jsonl")
        original = studio.count_tokens
        state = {"left": busy_for}

        def count_tokens(payload):
            if state["left"] > 0:
                state["left"] -= 1
                raise AdapterError('POST /api/inference/chat/count_tokens -> HTTP 503: '
                                   '{"detail": "Cannot count tokens while a generation is in progress."}')
            return original(payload)

        studio.count_tokens = count_tokens
        return studio

    def test_count_retries_while_a_generation_is_in_progress(self):
        sleeps = []
        counter = runner.LiveCounter(self.busy_studio(4), max_tokens = 512, sleep = sleeps.append)
        self.assertEqual(counter.count([{"role": "user", "content": "a b"}]), 6)
        self.assertEqual(sleeps, [1, 2, 4, 8])
        sleeps.clear()
        counter = runner.LiveCounter(self.busy_studio(100), max_tokens = 512, sleep = sleeps.append)
        with self.assertRaisesRegex(Exception, "generation is in progress"):
            counter.count([])
        self.assertEqual(sleeps, [1, 2, 4, 8, 15, 15, 15, 15, 15, 15])
        other = FakeStudio(Path(tempfile.gettempdir()) / "unused.jsonl")
        from experiments.auto_compaction.studio_adapter import AdapterError

        def broken(payload):
            raise AdapterError("POST /api/inference/chat/count_tokens -> HTTP 503: model not loaded")

        other.count_tokens = broken
        sleeps.clear()
        with self.assertRaises(AdapterError):
            runner.LiveCounter(other, max_tokens = 512, sleep = sleeps.append).count([])
        self.assertEqual(sleeps, [])

    def test_summary_replay_refuses_a_prompt_without_its_limit(self):
        config = validate_config(sample_config())
        case = toy_case(tools = False)
        ctx = ctx_with(60)
        source, _ = prepare_case(case, ctx, words)
        for prompt in (None, "Summarize within the token allocation."):
            with self.subTest(prompt), self.assertRaises(ValueError):
                OfflineReplay(case, ctx, "summary", count_messages, lambda p: None, [].append, config.tuning,
                              source = source, count_text = words, runtime = config.runtime, summary_prompt = prompt,
                              shorten_prompt = "{allocation}")

    def test_summary_replay_refuses_a_shorten_prompt_without_its_limit(self):
        config = validate_config(sample_config())
        case = toy_case(tools = False)
        ctx = ctx_with(60)
        source, _ = prepare_case(case, ctx, words)
        for shorten in (None, "Make the summary shorter."):
            with self.subTest(shorten), self.assertRaises(ValueError):
                OfflineReplay(case, ctx, "summary", count_messages, lambda p: None, [].append, config.tuning,
                              source = source, count_text = words, runtime = config.runtime,
                              summary_prompt = "{allocation}", shorten_prompt = shorten)

    def test_an_overrun_summary_is_shortened_and_both_calls_are_logged(self):
        config = validate_config(sample_config())
        tuning = dataclasses.replace(config.tuning, summary_allocations = (4,))
        records = []

        def generate(payload):
            update = "<previous_summary>" in payload["messages"][1]["content"]
            return StreamResult(text = "a b c d e f g" if update else "x y", finish_reason = "stop")

        case = toy_case(tools = False)
        ctx = ctx_with(80)  # the toy case's middle group needs 61 with a two-word summary
        source, _ = prepare_case(case, ctx, words)
        replay = OfflineReplay(case, ctx, "summary", count_messages, generate, records.append, tuning,
                               source = source, count_text = words, runtime = config.runtime,
                               summary_prompt = "{allocation}", shorten_prompt = "Shorten {allocation}")
        for index in range(len(case.rounds)):
            replay.observe(index)
        summaries = [r for r in records if r["purpose"] == "summary"]
        self.assertEqual([r["step"] for r in summaries][:2], ["update", "shorten"])
        shorten = summaries[1]
        self.assertEqual(shorten["request"]["messages"][0]["content"], "Shorten 4")
        self.assertEqual(shorten["allocation"], 4)
        self.assertEqual(shorten["request"]["max_tokens"], ctx.max_output_tokens)
        # Check 6 matches every summary request to the count that cleared it before it went.
        counted = [r["request"]["messages"] for r in records if r["purpose"] == "count"]
        self.assertIn(shorten["request"]["messages"], counted)
        self.assertEqual(replay.state.text, "x y")

    def test_summary_calls_send_the_output_allowance_not_the_allocation(self):
        config = validate_config(sample_config())
        records, sent = [], []
        generate = lambda payload: sent.append(payload) or StreamResult(text = "s", finish_reason = "stop")
        case = toy_case(tools = False)
        ctx = ctx_with(60)
        source, _ = prepare_case(case, ctx, words)
        replay = OfflineReplay(case, ctx, "summary", count_messages, generate, records.append, config.tuning,
                               source = source, count_text = words, runtime = config.runtime, summary_prompt = "{allocation}",
                               shorten_prompt = "{allocation}")
        for index in range(len(case.rounds)):
            replay.observe(index)
        summaries = [r for r in records if r["purpose"] == "summary"]
        self.assertTrue(summaries)
        for record in summaries:
            self.assertEqual(record["request"]["max_tokens"], ctx.max_output_tokens)
            self.assertEqual(record["allocation"], 256)
            self.assertEqual(record["finish_reason"], "stop")


class RunCheckedTests(unittest.TestCase):
    """The notebook's subprocess runner: output streams through, a non-zero exit stops the run."""

    def test_streams_output_and_returns_on_success(self):
        out = io.StringIO()
        runner.run_checked([sys.executable, "-c", "print('one'); print('two')"], out = out)
        self.assertEqual(out.getvalue().splitlines(), ["one", "two"])

    def test_merges_stderr_and_raises_on_failure(self):
        out = io.StringIO()
        with self.assertRaises(runner.CommandFailed) as caught:
            runner.run_checked(
                [sys.executable, "-c", "import sys; print('FAILED here', file=sys.stderr); sys.exit(3)"], out = out
            )
        self.assertIn("FAILED here", out.getvalue())
        self.assertIn("exit 3", str(caught.exception))


class DurableRootCheckTests(unittest.TestCase):
    """The notebook's check that durable_root is really mounted Drive, not /content's own disk."""

    def config_in(self, tmp, durable = "drive/MyDrive/eval"):
        raw = sample_config()
        raw["runtime_root"] = str(Path(tmp) / "runtime")
        raw["durable_root"] = str(Path(tmp) / durable)
        return validate_config(raw)

    def test_refuses_a_destination_on_the_same_disk_as_the_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "drive" / "MyDrive").mkdir(parents = True)
            with self.assertRaises(ConfigError) as caught:
                runner.check_durable_root(self.config_in(tmp))
            self.assertIn("same disk", str(caught.exception))

    def test_accepts_another_disk_and_leaves_only_the_experiment_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            mydrive = Path(tmp) / "drive" / "MyDrive"
            mydrive.mkdir(parents = True)
            real = os.stat

            def device(path):
                if Path(path) == mydrive or mydrive in Path(path).parents:
                    return real(mydrive).st_dev + 1
                return real(path).st_dev

            target = runner.check_durable_root(self.config_in(tmp), device = device)
            self.assertEqual(target, mydrive / "eval" / "day1-gate")
            self.assertTrue(target.is_dir())
            self.assertEqual(list(target.iterdir()), [])

    def test_never_creates_missing_parents(self):
        # An unmounted Drive must fail, not quietly become a folder on /content.
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError) as caught:
                runner.check_durable_root(self.config_in(tmp), device = lambda p: 99)
            self.assertIn("mounted", str(caught.exception))
            self.assertFalse((Path(tmp) / "drive").exists())

    def test_needs_a_configured_destination(self):
        with self.assertRaises(ConfigError):
            runner.check_durable_root(validate_config(sample_config()))



class UnmountedDriveTests(unittest.TestCase):
    """check_durable_root creates durable_root, so a missing one means Drive is not mounted.
    No durable write may recreate it on /content's own disk."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = sample_config()
        raw["runtime_root"] = str(Path(tmp.name) / "run")
        raw["durable_root"] = str(Path(tmp.name) / "drive" / "auto-compaction-eval")
        self.config = validate_config(raw)

    def test_a_smoke_record_does_not_recreate_an_unmounted_drive(self):
        run = runner.SmokeRun(self.config, client = None, capture_log = None)
        with self.assertRaisesRegex(RuntimeError, "mounted"):
            run._write("cells/x.json", {"ok": True})
        self.assertFalse(self.config.durable_root.exists())

    def test_the_manifest_does_not_recreate_an_unmounted_drive(self):
        pre = self.config.experiment_dir / "preflight"
        pre.mkdir(parents = True)
        (pre / "a.json").write_text(json.dumps({"status": {"llama_cpp_installed_tag": "b1"}}))
        _clean_environment(self.config)
        with self.assertRaisesRegex(RuntimeError, "mounted"):
            write_manifest(self.config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        self.assertFalse(self.config.durable_root.exists())
        self.assertFalse((self.config.experiment_dir / "manifest.json").exists())


class NotebookTests(unittest.TestCase):
    """The Colab notebook, read as JSON: what a person running it top to bottom relies on."""

    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "colab.ipynb"
        self.cells = [("".join(c["source"]), c["cell_type"]) for c in json.loads(path.read_text(encoding = "utf-8"))["cells"]]

    def code(self, needle: str) -> str:
        return next(src for src, kind in self.cells if kind == "code" and needle in src)

    def test_every_code_cell_parses(self):
        import ast

        for src, kind in self.cells:
            if kind == "code":  # IPython lines (!cmd, %magic, x = !cmd) become plain Python
                lines = [re.sub(r"^(\s*\w+\s*=\s*)!.*$", r"\1[]", l) for l in src.splitlines()]
                ast.parse("\n".join(l for l in lines if not l.lstrip().startswith(("!", "%"))))

    def test_the_day1_cells_run_only_the_day1_tests(self):
        # Day2SmokeTests need gate.json, which only exists after the Day 2 cells.
        self.assertIn('"-k", "Day1GateTests"', self.code("LIVE_TESTS = "))

    def test_the_header_names_the_section_that_unmounts_drive(self):
        section = None
        for src, kind in self.cells:
            heading = re.match(r"## (\d+)\.", src) if kind == "markdown" else None
            section = heading.group(1) if heading else section
            if kind == "code" and "drive.flush_and_unmount()" in src:
                break
        header = self.cells[0][0]
        self.assertIn(f"as soon as section {section} finishes", header)
        self.assertIn(f"Section {section} flushes and unmounts it", header)

    def test_the_interrupt_experiment_is_new_each_session(self):
        # Drive keeps completed cells across sessions, so a fixed id would refuse on a rerun.
        self.assertIn("int(NOTEBOOK_STARTED)", self.code("int_raw = dict(raw, experiment_id="))

    def test_the_evidence_zip_includes_what_resume_reused_from_drive(self):
        code = self.code("files.download")
        self.assertIn("write_evidence_zip(", code)
        self.assertNotIn('"zip", "-qr"', code)

    def test_the_smoke_sections_resume_completed_cells(self):
        # A rerun in a new session must reuse the cells Drive already holds; without --resume the
        # smoke command refuses to score a completed cell twice.
        for scope in ("constrained_a", "constrained_b", "full"):
            with self.subTest(scope):
                self.assertIn('"--resume"', self.code(f'"smoke", "--config", RUN_CONFIG, "--context", "{scope}"'))

    # Day 3 (Task 6)

    def day3(self) -> list[tuple[int, str]]:
        start = next(i for i, (src, kind) in enumerate(self.cells) if kind == "markdown" and src.startswith("## 18. Day 3"))
        return [(i, src) for i, (src, kind) in enumerate(self.cells) if i > start and kind == "code"]

    def test_the_day3_sections_follow_the_ruled_order(self):
        # R59: launch (section 5) -> preflight A -> preflight B -> generate -> Full fit -> calibrate (Full
        # happens to be loaded; counting does not depend on it, R64) -> dev tuning -> confirmation -> projection -> R41 review -> freeze -> (held-out session)
        # preflights again -> held-out A -> B -> Full -> summary -> evidence zip -> shut down.
        needles = [
            '"--context", "constrained_a"])', '"--context", "constrained_b"])', '["generate-diagnostics", "--config"',
            '"--full-fit"', '"--calibrate"', "runner.TUNING_ORDER", '== "confirmation"', '== "projection"',
            'conf["scores"]', '["freeze", "--config"', 'for context in ("constrained_a", "constrained_b")',
            '"--context", "constrained_a", "--resume"', '"--context", "constrained_b", "--resume"',
            '"--context", "full", "--resume"', "write_heldout_summary", "write_evidence_zip", "drive.flush_and_unmount()",
        ]
        cells = self.day3()
        positions = [next(i for i, src in cells if needle in src) for needle in needles]
        self.assertEqual(positions, sorted(positions), list(zip(needles, positions)))
        self.assertEqual(len(set(positions)), len(positions))

    def test_the_day3_cells_resume_check_the_hooks_and_never_write_in_the_harness(self):
        cells = self.day3()
        joined = "\n".join(src for _, src in cells)
        for _, src in cells:
            for line in src.splitlines():
                if '"--split"' in line and "projection" not in src:
                    self.assertIn('"--resume"', line)
            for verb in ("write_text", "write_bytes", '"w"', "'w'", ".touch(", "mkdir", "!"):
                self.assertNotIn(verb, src.replace("!=", ""))
        self.assertIn("capture_hook_problems(CAPTURE_LOG)", joined)
        self.assertIn('"-k", "Day3Tests"', joined)
        self.assertIn("freeze_before_first_call", joined)
        self.assertIn('frozen["pins"]["commit"]', joined)  # the held-out session checks out the frozen commit
        # I1: the held-out session restores data/ (generate-diagnostics, a same-generation no-op) before
        # its preflights, in the cell that checks the frozen commit.
        session = next(src for _, src in cells if "assert COMMIT == frozen" in src)
        self.assertLess(session.index('["generate-diagnostics", "--config", RUN_CONFIG]'), session.index('"preflight"'))
        section = next(src for src, kind in self.cells if kind == "markdown" and src.startswith("## 29."))
        self.assertIn("then this section and sections 30 onward", section)
        accept = [l for l in joined.splitlines() if "--accept-below-min-checkpoints" in l or "--accept-invalid-protocol" in l]
        self.assertEqual(len(accept), 2)
        self.assertTrue(all(l.lstrip().startswith("#") for l in accept), accept)
        self.assertIn("DEV_SCORES_REVIEWED = False", joined)
        # R62: section 33 retries once, and gives up only on the user's explicit flag (default False).
        summary = next(src for _, src in cells if "write_heldout_summary" in src)
        self.assertIn("GIVE_UP_STUCK_CELLS = False", summary)
        self.assertNotIn("for _ in range", summary)
        self.assertEqual(summary.count('runner_exit(*HELDOUT_RUN)'), 1)
        give_up = [l for l in summary.splitlines() if '"--give-up"' in l]
        self.assertEqual(len(give_up), 1)
        lines = summary.splitlines()
        guard = lines[lines.index(give_up[0]) - 2]
        self.assertIn("and GIVE_UP_STUCK_CELLS:", guard)
        self.assertNotIn('"--give-up"', joined.replace(summary, ""))
        self.assertIn('g["4_native_checkpoints_recorded"]["failing"]', summary)
        self.assertEqual(re.search(r'^REF = "([^"]+)"', self.cells[1][0], re.M).group(1), "claude/day-3-eval")


class EvidenceZipTests(unittest.TestCase):
    """notebooks/colab.ipynb section 16: the zip holds what the gate graded, local or on Drive,
    and never a Studio home."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "drive").mkdir()  # check_durable_root's folder

    def config(self, experiment_id = "day2-smoke", durable = True):
        raw = sample_config()
        raw["experiment_id"] = experiment_id
        raw["runtime_root"] = str(self.root / "run")
        raw["durable_root"] = str(self.root / "drive") if durable else None
        return validate_config(raw)

    def put(self, path: Path, text: str = "x") -> None:
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(text, encoding = "utf-8")

    def drive(self, config) -> Path:
        return config.durable_root / config.experiment_id

    def entries(self, zip_path: Path) -> dict:
        import zipfile

        with zipfile.ZipFile(zip_path) as archive:
            return {name: archive.read(name).decode("utf-8") for name in archive.namelist()}

    def test_cells_reused_from_drive_are_zipped_and_local_copies_win(self):
        # Day 2 runs 2 and 3: the graded Summary attempts ran in an earlier session, so only Drive had them.
        config = self.config()
        local, drive = config.experiment_dir, self.drive(config)
        self.put(local / "smoke" / "gate.json", "local gate")
        self.put(local / "cases" / "c1" / "constrained_a" / "trim" / "attempt-1" / "result.json", "local")
        self.put(drive / "smoke" / "gate.json", "drive gate")
        self.put(drive / "cases" / "c1" / "constrained_a" / "trim" / "attempt-1" / "result.json", "drive")
        self.put(drive / "cases" / "c2" / "constrained_a" / "summary" / "attempt-3" / "result.json", "only on drive")
        self.put(drive / "manifest.json", "{}")
        zip_path = self.root / "evidence.zip"
        counts = runner.write_evidence_zip(zip_path, [config])
        entries = self.entries(zip_path)
        self.assertEqual(entries["day2-smoke/smoke/gate.json"], "local gate")
        self.assertEqual(entries["day2-smoke/cases/c1/constrained_a/trim/attempt-1/result.json"], "local")
        self.assertEqual(entries["day2-smoke/cases/c2/constrained_a/summary/attempt-3/result.json"], "only on drive")
        self.assertEqual(entries["day2-smoke/manifest.json"], "{}")
        self.assertEqual(counts, {"day2-smoke": {"local": 2, "drive": 2}})

    def test_every_experiment_gets_its_own_folder(self):
        main, interrupt = self.config(), self.config("day2-smoke-interrupt-1")
        self.put(main.experiment_dir / "manifest.json", "main")
        self.put(self.drive(interrupt) / "smoke" / "gate.json", "interrupt")
        zip_path = self.root / "evidence.zip"
        runner.write_evidence_zip(zip_path, [main, interrupt])
        self.assertEqual(set(self.entries(zip_path)), {"day2-smoke/manifest.json", "day2-smoke-interrupt-1/smoke/gate.json"})

    def test_the_studio_home_is_never_zipped(self):
        config = self.config()
        home = config.studio.home.relative_to(config.experiment_dir)
        self.put(config.studio.home / ".harness_credentials.json", "secret")
        self.put(config.studio.home / "auth" / ".bootstrap_password", "secret")
        self.put(self.drive(config) / home / "copied" / ".harness_credentials.json", "secret")
        self.put(config.experiment_dir / "manifest.json")
        zip_path = self.root / "evidence.zip"
        runner.write_evidence_zip(zip_path, [config])
        self.assertEqual(set(self.entries(zip_path)), {"day2-smoke/manifest.json"})

    def test_a_credential_file_outside_the_studio_home_stops_the_zip(self):
        config = self.config()
        self.put(config.experiment_dir / "copied" / ".harness_credentials.json", "secret")
        zip_path = self.root / "evidence.zip"
        with self.assertRaisesRegex(RuntimeError, "credential"):
            runner.write_evidence_zip(zip_path, [config])
        self.assertFalse(zip_path.exists())

    def test_a_symlink_is_refused_and_no_zip_is_left(self):
        config = self.config()
        self.put(self.root / "outside" / "secret.txt", "secret")
        config.experiment_dir.mkdir(parents = True)
        (config.experiment_dir / "link.txt").symlink_to(self.root / "outside" / "secret.txt")
        zip_path = self.root / "evidence.zip"
        with self.assertRaisesRegex(RuntimeError, "symlink"):
            runner.write_evidence_zip(zip_path, [config])
        self.assertFalse(zip_path.exists())

    def test_an_unmounted_drive_is_refused(self):
        config = self.config()
        self.put(config.experiment_dir / "manifest.json")
        (self.root / "drive").rmdir()
        with self.assertRaisesRegex(RuntimeError, "mounted"):
            runner.write_evidence_zip(self.root / "evidence.zip", [config])

    def test_without_drive_the_local_files_are_zipped(self):
        config = self.config(durable = False)
        self.put(config.experiment_dir / "smoke" / "gate.json", "g")
        zip_path = self.root / "evidence.zip"
        counts = runner.write_evidence_zip(zip_path, [config])
        self.assertEqual(set(self.entries(zip_path)), {"day2-smoke/smoke/gate.json"})
        self.assertEqual(counts, {"day2-smoke": {"local": 1, "drive": 0}})

    def test_an_existing_zip_is_replaced(self):
        config = self.config()
        self.put(config.experiment_dir / "manifest.json")
        zip_path = self.root / "evidence.zip"
        zip_path.write_text("stale", encoding = "utf-8")
        runner.write_evidence_zip(zip_path, [config])
        self.assertEqual(set(self.entries(zip_path)), {"day2-smoke/manifest.json"})


class SummaryPromptTests(unittest.TestCase):
    def test_the_shipped_shorten_prompt_states_the_limit(self):
        from experiments.auto_compaction.policies import shorten_request

        text = runner.SUMMARY_SHORTEN_PROMPT_PATH.read_text(encoding = "utf-8")
        rendered = shorten_request(text, "a summary", 256)[0]["content"]
        self.assertIn("256 tokens", rendered)
        self.assertIn("128 words", rendered)
        self.assertNotIn("{", rendered)

    def test_policy_hash_covers_both_summary_prompts_and_only_summary(self):
        base = runner.policy_hash("summary", "update {allocation}", "shorten {allocation}")
        self.assertNotEqual(base, runner.policy_hash("summary", "update2 {allocation}", "shorten {allocation}"))
        self.assertNotEqual(base, runner.policy_hash("summary", "update {allocation}", "shorten2 {allocation}"))
        self.assertEqual(base, runner.policy_hash("summary", "update {allocation}", "shorten {allocation}"))
        self.assertIsNone(runner.policy_hash("trim", "update {allocation}", "shorten {allocation}"))

    def test_the_shipped_summary_prompt_states_the_limit(self):
        from experiments.auto_compaction.policies import summary_request

        text = runner.SUMMARY_PROMPT_PATH.read_text(encoding = "utf-8")
        rendered = summary_request(text, "", [], 256)[0]["content"]
        self.assertIn("256 tokens", rendered)
        self.assertIn("128 words", rendered)
        self.assertNotIn("{", rendered)


class InspectNotebookTests(unittest.TestCase):
    """notebooks/inspect_drive.ipynb: reads a finished run's records from Drive on a CPU runtime,
    after the GPU session (and its /content) is gone."""

    def setUp(self):
        folder = Path(__file__).resolve().parents[1] / "notebooks"
        self.nb = json.loads((folder / "inspect_drive.ipynb").read_text(encoding = "utf-8"))
        self.main = json.loads((folder / "colab.ipynb").read_text(encoding = "utf-8"))
        self.code = ["".join(c["source"]) for c in self.nb["cells"] if c["cell_type"] == "code"]

    def test_every_code_cell_parses(self):
        import ast

        for src in self.code:
            lines = [re.sub(r"^(\s*\w+\s*=\s*)!.*$", r"\1[]", l) for l in src.splitlines()]
            ast.parse("\n".join(l for l in lines if not l.lstrip().startswith(("!", "%"))))

    def test_it_needs_no_gpu(self):
        self.assertNotIn("accelerator", self.nb["metadata"])

    def test_it_reads_the_gate_from_drive_and_checks_out_the_main_notebooks_ref(self):
        joined = "\n".join(self.code)
        self.assertIn("config.durable_root / config.experiment_id", joined)
        self.assertIn('"gate.json"', joined)
        ref = lambda nb: re.search(r'^REF = "([^"]+)"', "".join(nb["cells"][1]["source"]), re.M).group(1)
        self.assertEqual(ref(self.nb), ref(self.main))

    def test_it_shows_whether_native_was_offered_and_used_search_conversation(self):
        joined = "\n".join(self.code)
        self.assertIn('"captures.jsonl"', joined)
        self.assertIn("search_conversation", joined)
        self.assertIn("git -C unsloth-inspect pull", joined)  # a rerun picks up new cells' code

    def test_it_prints_what_search_conversation_returned(self):
        joined = "\n".join(self.code)
        self.assertIn("search_conversation returned", joined)
        self.assertIn("archived_messages", joined)

    def test_it_writes_nothing(self):
        for src in self.code:
            for verb in ("write_text", "write_bytes", '"w"', "'w'", "unlink", "rmtree", "mkdir", "rm -", "flush_and_unmount"):
                self.assertNotIn(verb, src)


def _clean_environment(config) -> None:
    """The environment record a clean preflight leaves (studio_adapter._write_environment)."""
    config.experiment_dir.mkdir(parents = True, exist_ok = True)
    pins = {"pinned_release": "b1-mix", "installed_tag": "b1", "problems": []}
    gpu = {"inventory": [{"name": "NVIDIA L4", "compute_capability": "8.9"}], "problems": []}
    (config.experiment_dir / "environment.json").write_text(json.dumps({"llama_cpp": {"constrained_a": pins}, "gpu": gpu}))


class ManifestEnvironmentTests(unittest.TestCase):
    """Preflight's environment record and the run manifest are separate files; the manifest
    keeps only the verified pins that cannot change between sessions."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = sample_config()
        raw["runtime_root"] = str(Path(tmp.name) / "run")
        self.config = validate_config(raw)
        self.pre = self.config.experiment_dir / "preflight"
        self.pre.mkdir(parents = True)
        for ctx in ("constrained_a", "constrained_b"):
            (self.pre / f"{ctx}.json").write_text(json.dumps({"status": {"llama_cpp_installed_tag": "b12858"}}))

    def environment(self, *, driver = "580.82.07", problems = ()):
        from experiments.auto_compaction import studio_adapter

        pins = {
            "pinned_release": "b12858-mix-86f7dbf", "installed_tag": "b12858", "latest_tag": "b13000",
            "prebuilt_stale": True, "prebuilt_info": None, "problems": list(problems),
        }
        gpu = {
            "inventory": [{"name": "NVIDIA L4", "compute_capability": "8.9", "memory_total": "23034 MiB", "driver_version": driver}],
            "problems": [],
        }
        studio_adapter._write_environment(self.config, {"constrained_a": pins, "constrained_b": pins}, gpu)

    def manifest(self):
        return write_manifest(self.config, commit = "abc", preflight_dir = self.pre, cases = {"c": "h"})

    def test_preflight_then_manifest_does_not_clash(self):
        self.environment()
        data = json.loads(self.manifest().read_text())
        self.assertEqual(
            data["environment"],
            {"llama_cpp_release": "b12858-mix-86f7dbf", "gpus": [{"name": "NVIDIA L4", "compute_capability": "8.9"}]},
        )
        self.assertTrue((self.config.experiment_dir / "environment.json").exists())

    def test_a_later_session_with_another_driver_still_matches(self):
        self.environment()
        self.manifest()
        self.environment(driver = "590.10")
        self.manifest()

    def test_the_manifest_needs_a_clean_preflight_environment(self):
        with self.assertRaises(ValueError):
            self.manifest()
        self.environment(problems = ["installed b12966, pinned b12858"])
        with self.assertRaises(ValueError):
            self.manifest()


if __name__ == "__main__":
    unittest.main()


class LoadCallsCaptureTests(unittest.TestCase):
    """The passthrough hook also records llama-server /tokenize posts; the gate's checks count
    and read generation payloads only, while the attempt keeps every capture."""

    def test_checks_see_only_generation_captures(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "calls.jsonl").write_text(json.dumps({"call_id": "c0001", "purpose": "answer"}) + "\n")
            rows = [
                {"call_id": "c0001", "line": 0, "url": "http://127.0.0.1:9/tokenize", "payload": {"content": "x"}},
                {"call_id": "c0001", "line": 1, "url": "http://127.0.0.1:9/v1/chat/completions", "payload": {"messages": []}},
            ]
            (directory / "captures.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            calls = runner._load_calls(directory)
            self.assertEqual([c["line"] for c in calls[0]["captures"]], [1])
            self.assertEqual(len((directory / "captures.jsonl").read_text().splitlines()), 2)


# --- Day 3: generate-diagnostics, development calibration, Full sizing ---------------------

from experiments.auto_compaction import scoring
from experiments.auto_compaction.datasets import diagnostic_cases
from experiments.auto_compaction.studio_adapter import AdapterError

_DATA_FILES = ("dev/cases.jsonl", "heldout/cases.jsonl", "answers.sealed.jsonl", "splits.json")


class DiagnosticsConfigTests(unittest.TestCase):
    def assertRejected(self, raw: dict, fragment: str):
        with self.assertRaises(ConfigError) as caught:
            validate_config(raw)
        self.assertIn(fragment, str(caught.exception))

    def test_diagnostics_section_is_validated(self):
        self.assertEqual(
            validate_config(sample_config()).diagnostics,
            runner.DiagnosticsConfig(seed = 3407, target_tokens = 13500, min_checkpoints = 3, gpu_hours_budget = 8.0),
        )
        raw = sample_config()
        del raw["diagnostics"]
        self.assertRejected(raw, "diagnostics")
        raw = sample_config()
        raw["diagnostics"]["extra"] = 1
        self.assertRejected(raw, "diagnostics: unknown key")
        for key, bad in (("seed", True), ("seed", -1), ("seed", "3407"), ("target_tokens", 13500.0),
                         ("min_checkpoints", 0), ("min_checkpoints", True), ("gpu_hours_budget", 0),
                         ("gpu_hours_budget", True), ("gpu_hours_budget", "8"), ("gpu_hours_budget", -1.5)):
            with self.subTest(key = key, bad = bad):
                raw = sample_config()
                raw["diagnostics"][key] = bad
                self.assertRejected(raw, f"diagnostics.{key}")

    def test_target_tokens_must_leave_room_for_the_checkpoints(self):
        raw = sample_config()
        raw["diagnostics"]["target_tokens"] = 9000  # below the generator's late window
        self.assertRejected(raw, "diagnostics.target_tokens")
        raw = sample_config()
        raw["diagnostics"]["min_checkpoints"] = 5  # 5 x 3,584 is past 13,500
        self.assertRejected(raw, "diagnostics.target_tokens")

    def test_config_hash_ignores_the_diagnostics_section(self):
        # The section shapes the cases, which carry their own case_hash; Day 2's completed smoke
        # cells (matched by config_hash) must stay valid now that run.yaml has the section.
        raw = sample_config()
        other = copy.deepcopy(raw)
        other["diagnostics"] = {"seed": 1, "target_tokens": 14000, "min_checkpoints": 2, "gpu_hours_budget": 3}
        self.assertEqual(config_hash(validate_config(raw)), config_hash(validate_config(other)))


class GenerateDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "drive").mkdir()

    def config(self, **diagnostics) -> runner.Config:
        raw = sample_config()
        raw["runtime_root"] = str(self.root / "run")
        raw["durable_root"] = str(self.root / "drive")
        raw["model"]["revision"] = SMOKE_REVISION
        raw["diagnostics"].update(diagnostics)
        return validate_config(raw)

    def sides(self, config) -> list[Path]:
        return [config.experiment_dir / "data", config.durable_root / config.experiment_id / "data"]

    def test_generate_writes_cases_without_answers(self):
        config = self.config()
        result = runner.generate_diagnostics(config)
        self.assertEqual(result["status"], "written")
        expected = {}
        for split in ("dev", "heldout"):
            cases, answers = diagnostic_cases(3407, split, target_tokens = 13500)
            expected[split] = (cases, answers)
        for side in self.sides(config):
            with self.subTest(side = str(side)):
                for name in _DATA_FILES:
                    self.assertTrue((side / name).is_file(), name)
                # Every listed file verifies against complete.json, which is written last.
                done = json.loads((side / "complete.json").read_text())
                self.assertEqual(done["generation"], result["generation"])
                self.assertEqual(sorted(done["files"]), sorted(_DATA_FILES))
                for name, digest in done["files"].items():
                    self.assertEqual(runner._sha256_file(side / name), digest)
                sealed = side / "answers.sealed.jsonl"
                self.assertEqual(sealed.stat().st_mode & 0o777, 0o444)
                self.assertFalse((side.parent / "cases").exists())  # outside cases/: no run reads it
                splits = json.loads((side / "splits.json").read_text())
                self.assertEqual((splits["seed"], splits["target_tokens"]), (3407, 13500))
                for split, (cases, answers) in expected.items():
                    self.assertEqual(
                        splits["splits"][split], [{"case_id": c.case_id, "case_hash": case_hash(c)} for c in cases]
                    )
                    lines = (side / split / "cases.jsonl").read_text().splitlines()
                    self.assertEqual(len(lines), len(cases))
                    for line, case in zip(lines, cases):
                        row = json.loads(line)
                        # Case fields only: no answer, checker, stale value or action leaves the seal.
                        self.assertEqual(set(row), {f.name for f in dataclasses.fields(Case)})
                        for stale in answers[case.case_id].stale:
                            if stale not in case.probe and all(stale not in str(m.get("content")) for m in case.source):
                                self.assertNotIn(stale, line)
                    # The reader rebuilds byte-identical cases, verified against splits.json.
                    read = runner.read_diagnostic_cases(config, split)
                    self.assertEqual([case_hash(c) for c in read], [case_hash(c) for c in cases])
                # The sealed file round-trips through scoring's reader (answer_record lines, R40).
                both = {**expected["dev"][1], **expected["heldout"][1]}
                self.assertEqual(scoring.read_sealed_answers(sealed), both)
        self.assertEqual(
            config.experiment_dir / "data" / "answers.sealed.jsonl", config.experiment_dir / scoring.SEALED_ANSWERS
        )

    def test_same_generation_again_is_a_no_op_and_restores_the_local_copy(self):
        config = self.config()
        first = runner.generate_diagnostics(config)
        local, durable = self.sides(config)
        before = {name: (durable / name).stat().st_mtime_ns for name in _DATA_FILES}
        again = runner.generate_diagnostics(config)
        self.assertEqual((again["status"], again["generation"]), ("unchanged", first["generation"]))
        self.assertEqual({name: (durable / name).stat().st_mtime_ns for name in _DATA_FILES}, before)
        # After a runtime restart only Drive survives: the same generation is rebuilt locally.
        shutil.rmtree(config.experiment_dir)
        restored = runner.generate_diagnostics(config)
        self.assertEqual(restored["generation"], first["generation"])
        self.assertTrue((local / "complete.json").is_file())
        self.assertEqual({name: (durable / name).stat().st_mtime_ns for name in _DATA_FILES}, before)

    def test_regenerate_with_other_hash_refuses(self):
        config = self.config()
        runner.generate_diagnostics(config)
        local, durable = self.sides(config)
        snapshot = {(side, name): (side / name).read_bytes() for side in (local, durable) for name in _DATA_FILES}
        other = self.config(target_tokens = 14000)
        with self.assertRaises(runner.GenerationMismatch):
            runner.generate_diagnostics(other)
        # Drive alone still refuses (a fresh runtime cannot replace it), and nothing changed.
        shutil.rmtree(config.experiment_dir)
        with self.assertRaises(runner.GenerationMismatch):
            runner.generate_diagnostics(other)
        self.assertFalse(local.exists())
        for (side, name), data in snapshot.items():
            if side == durable:
                self.assertEqual((side / name).read_bytes(), data)
        # So does an unfinished copy of another generation (no complete.json yet).
        (durable / "complete.json").unlink()
        with self.assertRaises(runner.GenerationMismatch):
            runner.generate_diagnostics(other)
        # The CLI reports the refusal with its own exit code.
        path = self.root / "other.json"
        raw = sample_config()
        raw.update(runtime_root = str(self.root / "run"), durable_root = str(self.root / "drive"))
        raw["diagnostics"]["target_tokens"] = 14000
        path.write_text(json.dumps(raw))
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = runner.main(["generate-diagnostics", "--config", str(path)])
        self.assertEqual(code, 2)
        self.assertIn("refus", err.getvalue())
        self.assertIn("experiment_id", err.getvalue())

    def test_a_drive_copy_cut_short_is_overwritten_from_the_complete_local_copy(self):
        # T3a: Drive lost the connection mid-copy: a truncated file and no complete.json on Drive.
        config = self.config()
        runner.generate_diagnostics(config)
        local, durable = self.sides(config)
        (durable / "complete.json").unlink()
        target = durable / "heldout" / "cases.jsonl"
        target.write_bytes(target.read_bytes()[:100])
        again = runner.generate_diagnostics(config)
        self.assertEqual(again["status"], "written")
        done = json.loads((durable / "complete.json").read_text())
        for name, digest in done["files"].items():
            self.assertEqual(runner._sha256_file(durable / name), digest)
        self.assertEqual((durable / "answers.sealed.jsonl").stat().st_mode & 0o777, 0o444)
        self.assertFalse(list(durable.rglob(".*.tmp")))

    def test_drive_copies_go_through_a_temp_name(self):
        config = self.config()
        runner.generate_diagnostics(config)
        _, durable = self.sides(config)
        shutil.rmtree(durable)
        real = shutil.copyfileobj

        def dies(reader, writer, *args):
            writer.write(reader.read(10))
            raise OSError("Drive went away")

        with mock.patch.object(runner.shutil, "copyfileobj", dies), self.assertRaises(OSError):
            runner.generate_diagnostics(config)
        finals = [p for p in durable.rglob("*") if p.is_file() and not p.name.startswith(".")]
        self.assertEqual(finals, [])  # nothing truncated under a final name
        self.assertEqual(runner.generate_diagnostics(config)["status"], "written")
        self.assertIs(shutil.copyfileobj, real)

    def test_readers_restore_data_from_drive_in_a_fresh_runtime(self):
        # I1: after freeze the held-out session starts with an empty local experiment directory.
        config = self.config()
        runner.generate_diagnostics(config)
        local, durable = self.sides(config)
        shutil.rmtree(config.experiment_dir)
        err = io.StringIO()
        with redirect_stderr(err):
            cases = runner.read_diagnostic_cases(config, "heldout")
        self.assertIn("restored data/", err.getvalue())
        self.assertEqual(len(cases), 24)
        for name in (*_DATA_FILES, "complete.json"):
            self.assertEqual((local / name).read_bytes(), (durable / name).read_bytes(), name)
        self.assertEqual((local / "answers.sealed.jsonl").stat().st_mode & 0o777, 0o444)
        for reader in (runner._generation_id, runner._freeze_data, lambda c: runner._split_cases(c, "dev")):
            shutil.rmtree(config.experiment_dir)
            with self.subTest(reader = reader), redirect_stderr(io.StringIO()):
                reader(config)
                self.assertTrue((local / "complete.json").is_file())
        # A Drive copy that does not verify is never restored from.
        shutil.rmtree(config.experiment_dir)
        os.chmod(durable / "dev" / "cases.jsonl", 0o644)
        (durable / "dev" / "cases.jsonl").write_text("{}\n")
        with self.assertRaises(ValueError):
            runner.read_diagnostic_cases(config, "dev")
        self.assertFalse((local / "complete.json").exists())

    def test_tampered_files_refuse(self):
        config = self.config()
        runner.generate_diagnostics(config)
        local, _ = self.sides(config)
        target = local / "dev" / "cases.jsonl"
        target.write_text(target.read_text().replace("diag-dev", "diag-xxx", 1))
        with self.assertRaises(runner.GenerationMismatch):
            runner.generate_diagnostics(config)
        with self.assertRaises(ValueError):
            runner.read_diagnostic_cases(config, "dev")

    def test_generate_cli_no_longer_says_not_implemented(self):
        raw = sample_config()
        raw.update(runtime_root = str(self.root / "run"), durable_root = None)
        path = self.root / "run.json"
        path.write_text(json.dumps(raw))
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = runner.main(["generate-diagnostics", "--config", str(path)])
        self.assertNotIn("not implemented", err.getvalue())
        self.assertEqual(code, 0, err.getvalue())
        self.assertTrue((self.root / "run" / "day1-gate" / "data" / "complete.json").is_file())
        self.assertIn("generation", out.getvalue())
        # The live steps try Studio and fail closed when nothing listens.
        for flag in ("--calibrate", "--full-fit"):
            with self.subTest(flag = flag):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    code = runner.main(["generate-diagnostics", "--config", str(path), flag,
                                        "--base-url", "http://127.0.0.1:9"])
                self.assertEqual(code, 1)
                self.assertIn("Studio", err.getvalue())


def _heldout_only_texts() -> set[str]:
    dev = {str(m.get("content")) for c in diagnostic_cases(3407, "dev")[0] for m in c.source}
    dev |= {c.probe for c in diagnostic_cases(3407, "dev")[0]}
    held = {str(m.get("content")) for c in diagnostic_cases(3407, "heldout")[0] for m in c.source}
    held |= {c.probe for c in diagnostic_cases(3407, "heldout")[0]}
    return {text for text in held - dev if text}


class CalibrationTests(unittest.TestCase):
    setUp = GenerateDiagnosticsTests.setUp
    config = GenerateDiagnosticsTests.config

    def counted_texts(self, studio) -> set[str]:
        return {str(m.get("content")) for body in studio.counted for m in body["messages"]}

    def test_calibration_reads_dev_only(self):
        config = self.config()
        runner.generate_diagnostics(config)
        data = config.experiment_dir / "data"
        # Calibration must not need the held-out cases or any answer: remove them locally.
        (data / "heldout" / "cases.jsonl").unlink()
        os.chmod(data / "answers.sealed.jsonl", 0o644)
        (data / "answers.sealed.jsonl").unlink()
        studio = FakeStudio(self.root / "captures.jsonl")
        with mock.patch.object(runner, "diagnostic_cases", side_effect = AssertionError("no regeneration")):
            record = runner.calibrate_diagnostics(config, studio)
        self.assertFalse(studio.payloads)  # counted only, nothing generated
        self.assertFalse(self.counted_texts(studio) & _heldout_only_texts())
        dev = [c.case_id for c in diagnostic_cases(3407, "dev")[0]]
        rows = record["cases"]
        self.assertEqual([(r["case_id"], r["context"]) for r in rows], [(c, ctx) for c in dev for ctx in runner.CONSTRAINED])
        self.assertEqual(record["split"], "dev")
        for row in rows:
            budget = config.contexts[row["context"]].prompt_budget
            self.assertEqual(row["estimated_checkpoints"], row["source_tokens"] // budget)
            self.assertEqual(row["below_min"], row["estimated_checkpoints"] < 3)
        below = [{"case_id": r["case_id"], "context": r["context"], "estimated_checkpoints": r["estimated_checkpoints"]}
                 for r in rows if r["below_min"]]
        self.assertEqual(record["below_min"], below)
        self.assertEqual(record["passed"], not below)
        self.assertEqual(record["min_checkpoints"], 3)
        self.assertIn("measured", record["measured_checkpoints"])
        for side in (config.experiment_dir, config.durable_root / config.experiment_id):
            self.assertEqual(json.loads((side / "calibration.json").read_text())["cases"], rows)

    def test_calibration_counts_the_capped_source_at_each_size(self):
        config = self.config()
        runner.generate_diagnostics(config)
        studio = FakeStudio(self.root / "captures.jsonl")
        record = runner.calibrate_diagnostics(config, studio)
        case = next(c for c in runner.read_diagnostic_cases(config, "dev") if "oversized_tool" in c.case_id)
        tokens = {r["context"]: r["source_tokens"] for r in record["cases"] if r["case_id"] == case.case_id}
        for name, ctx in config.contexts.items():
            counter = runner.LiveCounter(FakeStudio(self.root / "x.jsonl"), max_tokens = ctx.max_output_tokens)
            source, _ = prepare_case(case, ctx, counter.count_text)
            self.assertEqual(tokens[name], count_messages(runner._with_system(case, source)))
        self.assertLess(tokens["constrained_a"], tokens["constrained_b"])  # smaller tool cap

    def test_calibration_without_a_generation_refuses(self):
        with self.assertRaises(ValueError):
            runner.calibrate_diagnostics(self.config(), FakeStudio(self.root / "captures.jsonl"))


class FullFitTests(unittest.TestCase):
    setUp = GenerateDiagnosticsTests.setUp
    config = GenerateDiagnosticsTests.config

    def fit(self, config, studio, **kw):
        kw.setdefault("cmdlines", lambda: FAKE_CMDLINE(studio.context_length))
        kw.setdefault("read_memory", lambda: [17000])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return runner.full_fit(config, studio, **kw)

    def test_full_fit_counts_every_split_and_records_the_load(self):
        config = self.config()
        runner.generate_diagnostics(config)
        (config.experiment_dir / "data" / "answers.sealed.jsonl").chmod(0o000)  # never opened
        self.addCleanup((config.experiment_dir / "data" / "answers.sealed.jsonl").chmod, 0o444)
        studio = FakeStudio(self.root / "captures.jsonl")
        loads = []
        original = studio.load
        studio.load = lambda payload, **kw: loads.append(payload) or original(payload, **kw)
        record = self.fit(config, studio)
        self.assertFalse(studio.payloads)  # tokenize-only: no generation for any split
        ids = {c.case_id for split in ("dev", "heldout") for c in diagnostic_cases(3407, split)[0]}
        self.assertEqual({m["case_id"] for m in record["measures"]}, ids)
        self.assertEqual({m["context"] for m in record["measures"]}, set(runner.CONSTRAINED))
        longest = max(record["measures"], key = lambda m: m["tokens"])
        self.assertEqual(record["longest_tokens"], longest["tokens"])
        self.assertEqual(record["context_length"], derive_full_context(longest["tokens"], 512))
        self.assertEqual([p["max_seq_length"] for p in loads], [record["context_length"]])
        self.assertTrue(record["fit"], record["problems"])
        self.assertEqual(record["outcome"], {"full": "included"})
        self.assertEqual(record["peak_vram_mib"], [17000])
        self.assertEqual(record["llama_server_cmdlines"], FAKE_CMDLINE(record["context_length"]))
        self.assertTrue(record["tokenize_only"])
        durable = config.durable_root / config.experiment_id / "full_fit.json"
        self.assertEqual(json.loads(durable.read_text())["fit"], True)

    def test_every_full_fit_run_is_timed_even_one_that_raises(self):
        # R62: full_fit itself appends runs/full_fit.jsonl on success and when it raises mid-run.
        config = self.config()
        runner.generate_diagnostics(config)
        ticks = iter(range(0, 10 ** 9, 10))
        clock = mock.patch.object(runner.time, "monotonic", side_effect = lambda: float(next(ticks)))
        with clock:
            record = self.fit(config, FakeStudio(self.root / "captures.jsonl"))

        class Dying(FakeStudio):
            calls = 0

            def count_tokens(self, payload):
                Dying.calls += 1
                if Dying.calls > 5:
                    raise RuntimeError("Studio went away mid-count")
                return super().count_tokens(payload)

        with clock, self.assertRaises(RuntimeError):
            self.fit(config, Dying(self.root / "captures.jsonl"))
        history = config.durable_root / config.experiment_id / runner.FULL_FIT_RUNS_NAME
        runs = [json.loads(line) for line in history.read_text().splitlines()]
        self.assertEqual(len(runs), 2)
        self.assertEqual((runs[0]["elapsed_s"], runs[0]["fit"]), (record["elapsed_s"], True))
        self.assertNotIn("error", runs[0])
        self.assertIn("Studio went away", runs[1]["error"])
        self.assertGreater(runs[1]["elapsed_s"], 0)
        self.assertEqual(runs[1]["generation"], runner._generation_id(config))
        self.assertEqual((config.experiment_dir / runner.FULL_FIT_RUNS_NAME).read_text(), history.read_text())
        self.assertEqual(runner.day3_other_seconds(config)[0]["full_fit_s"], runs[0]["elapsed_s"] + runs[1]["elapsed_s"])
        # The failed run did not replace the successful run's full_fit.json.
        self.assertEqual(json.loads((config.experiment_dir / "full_fit.json").read_text())["elapsed_s"], record["elapsed_s"])

    def test_a_calibration_that_raises_is_timed_too(self):
        config = self.config()
        runner.generate_diagnostics(config)

        class Dying(FakeStudio):
            def count_tokens(self, payload):
                raise RuntimeError("tokenizer unavailable")

        with self.assertRaises(RuntimeError):
            runner.calibrate_diagnostics(config, Dying(self.root / "captures.jsonl"))
        runs = [json.loads(line) for line in (config.experiment_dir / runner.CALIBRATION_RUNS_NAME).read_text().splitlines()]
        self.assertEqual(len(runs), 1)
        self.assertIn("tokenizer unavailable", runs[0]["error"])
        self.assertIn("calibrate_s", runner.day3_other_seconds(config)[0])

    def test_full_that_does_not_fit_is_dropped_never_truncated(self):
        config = self.config()
        runner.generate_diagnostics(config)
        studio = FakeStudio(self.root / "captures.jsonl")
        loads = []

        def oom(payload, **kw):
            loads.append(payload["max_seq_length"])
            raise AdapterError("POST /api/inference/load -> HTTP 500: CUDA out of memory")

        studio.load = oom
        record = self.fit(config, studio)
        self.assertEqual(len(loads), 1)  # no retry at a smaller window
        self.assertFalse(record["fit"])
        self.assertIn("out of memory", record["load_error"])
        self.assertEqual(record["outcome"]["full"], "dropped")
        self.assertIn("never truncated", record["outcome"]["rule"])
        ids = sorted(c.case_id for split in ("dev", "heldout") for c in diagnostic_cases(3407, split)[0])
        self.assertEqual(record["outcome"]["affected_cases"], ids)

    def test_a_loaded_window_that_is_not_the_requested_one_does_not_fit(self):
        config = self.config()
        runner.generate_diagnostics(config)
        studio = FakeStudio(self.root / "captures.jsonl")
        record = self.fit(config, studio, cmdlines = lambda: FAKE_CMDLINE(4096))
        self.assertFalse(record["fit"])
        # T3b: a flag/window mismatch is a configuration problem, an error, never a dropped Full.
        self.assertEqual(record["outcome"]["full"], "error")
        self.assertTrue(any("-c" in p for p in record["config_problems"]), record["config_problems"])
        self.assertEqual(record["capacity_problems"], [])
        with self.assertRaises(ValueError) as caught:
            runner.full_plan(config)
        self.assertIn("configuration problem", str(caught.exception))

    def test_an_explicit_full_window_below_the_longest_input_is_an_error_without_loading(self):
        raw = sample_config()
        raw.update(runtime_root = str(self.root / "run"), durable_root = str(self.root / "drive"))
        raw["model"]["revision"] = SMOKE_REVISION
        raw["full"]["context_length"] = 4097
        config = validate_config(raw)
        runner.generate_diagnostics(config)
        studio = FakeStudio(self.root / "captures.jsonl")
        studio.load = mock.Mock(side_effect = AssertionError("must not load"))
        record = self.fit(config, studio)
        self.assertFalse(record["fit"])
        self.assertEqual(record["outcome"]["full"], "error")  # misconfiguration (T3b), not capacity
        self.assertTrue(any("below the longest input" in p for p in record["config_problems"]), record["problems"])

    def test_capacity_failures_drop_full_and_config_errors_exit_non_zero(self):
        config = self.config()
        runner.generate_diagnostics(config)

        class Spilled(FakeStudio):
            def status(self):
                return {**super().status(), "resident_on_gpu": False}

        record = self.fit(config, Spilled(self.root / "captures.jsonl"))
        self.assertEqual(record["outcome"]["full"], "dropped")
        self.assertEqual(record["config_problems"], [])
        self.assertEqual(runner.full_plan(config)[0], False)
        # The CLI: a configuration error says so and exits 1 without dropping Full.
        studio = FakeStudio(self.root / "captures.jsonl")
        err = io.StringIO()
        with mock.patch.object(runner, "_studio_client", return_value = studio), \
                mock.patch.object(runner, "running_llama_server_cmdlines", lambda: FAKE_CMDLINE(4096)), \
                mock.patch.object(runner, "read_gpu_memory_mib", lambda: [1]), \
                redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = runner.generate_diagnostics_cli(config, calibrate = False, fit_full = True, base_url = None)
        self.assertEqual(code, 1)
        self.assertIn("configuration problem, not a capacity failure", err.getvalue())
        self.assertEqual(json.loads((config.experiment_dir / "full_fit.json").read_text())["outcome"]["full"], "error")

    def test_counting_records_the_loaded_window_and_a_refused_count_names_case_and_window(self):
        # R64: no provisional load; whatever is loaded is recorded while counting.
        config = self.config()
        runner.generate_diagnostics(config)
        studio = FakeStudio(self.root / "captures.jsonl", context_length = 2048)
        loads = []
        original = studio.load
        studio.load = lambda payload, **kw: loads.append(payload["max_seq_length"]) or original(payload, **kw)
        record = self.fit(config, studio)
        self.assertEqual(record["counting_context_length"], 2048)
        self.assertEqual(loads, [record["context_length"]])  # one load: Full's, nothing provisional
        self.assertEqual(runner.calibrate_diagnostics(config, studio)["counting_context_length"], record["context_length"])

        class Refusing(FakeStudio):
            def count_tokens(self, payload):
                raise AdapterError("POST /api/inference/count_tokens -> HTTP 400: exceeds the context window")

        for step in (lambda c: self.fit(config, c), lambda c: runner.calibrate_diagnostics(config, c)):
            with self.subTest(step = step), self.assertRaises(runner.CountRefused) as caught:
                step(Refusing(self.root / "captures.jsonl", context_length = 4096))
            self.assertRegex(str(caught.exception), r"diag-dev-\S+ \[constrained_a\] with a 4096-token window loaded")


# --- Day 3 Task 4: diagnostic run and coordinate tuning on development ----------------------

FAKE_FULL_WINDOW = 32768


def _tuning_config() -> runner.TuningConfig:
    return validate_config(sample_config()).tuning


def _row(case_id, policy, context = "constrained_a", *, label = "incorrect", status = "completed") -> dict:
    return {"case_id": case_id, "policy": policy, "context": context, "label": label, "status": status,
            "reason": "", "matched": [], "attempt": 1, "prediction": "x"}


def _result_with(correct: int, attempted: int, tokens: int, value) -> dict:
    rows = [_row(f"diag-dev-c{i}", "trim", label = "correct" if i < correct else "incorrect") for i in range(attempted)]
    return runner.candidate_result(value, {"trim_k": value}, rows, {"prompt_tokens": tokens, "completion_tokens": 0,
                                                                  "calls": 1, "calls_with_unknown_usage": 0})


class ThinkingStudio(FakeStudio):
    """Returns reasoning text for one case's final answers: a thinking-off violation."""

    def __init__(self, capture_log: Path, marker: str):
        super().__init__(capture_log)
        self.marker = marker

    def stream_completion(self, payload, **kw):
        result = super().stream_completion(payload, **kw)
        text = json.dumps(payload.get("messages"))
        if self.marker in text and payload.get("context_overflow") == "error" and not result.error:
            return dataclasses.replace(result, reasoning = "Let me think about this.")
        return result


class TuningPlanTests(unittest.TestCase):
    def test_tuning_steps_follow_fixed_order_and_fix_earlier_winners(self):
        self.assertEqual(runner.TUNING_ORDER, ("trim_k", "recent_turns", "summary_allocations", "summary_thresholds"))
        tuning = _tuning_config()
        first = runner.tuning_candidates(tuning, "trim_k", {})
        self.assertEqual(first, [
            {"trim_k": "one_group", "recent_turns": 1, "summary_allocations": 256, "summary_thresholds": 0.75},
            {"trim_k": "half_evictable", "recent_turns": 1, "summary_allocations": 256, "summary_thresholds": 0.75},
        ])
        # Earlier winners stay fixed; later keys stay at their first candidate.
        second = runner.tuning_candidates(tuning, "recent_turns", {"trim_k": "half_evictable"})
        self.assertEqual([c["recent_turns"] for c in second], [1, 3])
        self.assertTrue(all(c["trim_k"] == "half_evictable" and c["summary_allocations"] == 256 for c in second))
        last = runner.tuning_candidates(
            tuning, "summary_thresholds", {"trim_k": "one_group", "recent_turns": 3, "summary_allocations": 512}
        )
        self.assertEqual([(c["recent_turns"], c["summary_allocations"], c["summary_thresholds"]) for c in last],
                         [(3, 512, 0.75), (3, 512, 0.9)])
        with self.assertRaises(ValueError):
            runner.tuning_candidates(tuning, "summary_allocations", {"trim_k": "one_group"})  # M not chosen yet
        # replay_tuning: None keeps Day 2's first candidates; a choice overrides single keys only.
        self.assertEqual(replay_tuning(tuning), replay_tuning(tuning, None))
        picked = replay_tuning(tuning, {"recent_turns": 3})
        self.assertEqual((picked.recent, picked.k_mode, picked.allocation, picked.threshold), (3, "one_group", 256, 0.75))
        for bad in ({"recent_turns": 2}, {"system_prefix_reserve": 256}):
            with self.subTest(bad = bad), self.assertRaises(ValueError):
                replay_tuning(tuning, bad)

    def test_step_reruns_only_affected_policies(self):
        config = validate_config(sample_config())
        cases = diagnostic_cases(3407, "dev")[0]
        expected = {
            "trim_k": {"trim", "mask"}, "recent_turns": {"mask", "summary"},
            "summary_allocations": {"summary"}, "summary_thresholds": {"summary"},
        }
        counts = {"trim_k": 20, "recent_turns": 20, "summary_allocations": 16, "summary_thresholds": 16}
        winners: dict = {}
        for step in runner.TUNING_ORDER:
            with self.subTest(step = step):
                groups = runner.dev_stage_plan(config, cases, winners, step, full_included = True)
                candidates = [g for g in groups if g["run"] != runner.FIXED_RUN]
                self.assertEqual([g["run"] for g in candidates],
                                 [f"{step}/{v}" for v in getattr(config.tuning, step)])
                self.assertEqual({p for g in candidates for _, _, p in g["cells"]}, expected[step])
                self.assertEqual(sum(len(g["cells"]) for g in candidates), counts[step])
                # Native and Full run once, with the first step, and are reused afterwards.
                fixed = [g for g in groups if g["run"] == runner.FIXED_RUN]
                self.assertEqual(len(fixed), 1 if step == "trim_k" else 0)
                if fixed:
                    self.assertEqual({p for _, _, p in fixed[0]["cells"]}, {"native", "full"})
                    self.assertEqual(len(fixed[0]["cells"]), 16)
            winners[step] = getattr(config.tuning, step)[0]
        confirmation = runner.dev_stage_plan(config, cases, winners, "confirmation", full_included = True)
        self.assertEqual([g["run"] for g in confirmation], [runner.CONFIRMATION_RUN])
        self.assertEqual({p for _, _, p in confirmation[0]["cells"]}, {"trim", "mask", "summary"})
        self.assertEqual(len(confirmation[0]["cells"]), 18)
        self.assertEqual(confirmation[0]["choice"], winners)

    def test_mask_runs_only_on_cases_with_a_source_tool_exchange(self):
        # R35: eligibility comes from the case's actual tool exchange, never from its "tool" tag.
        tagged, _ = toy_case(tools = False), None
        tagged = dataclasses.replace(tagged, tags = ("tool",))
        untagged = dataclasses.replace(toy_case(tools = True), tags = ())
        self.assertFalse(runner.has_tool_exchange(tagged))
        self.assertTrue(runner.has_tool_exchange(untagged))
        cases = diagnostic_cases(3407, "dev")[0]
        cells = runner.dev_cells(cases, ("mask",))
        self.assertEqual({c for c, _, _ in cells}, {"diag-dev-oversized_tool-tail-early"})
        self.assertEqual({ctx for _, ctx, _ in cells}, set(runner.CONSTRAINED))

    def test_tuning_tie_breaks_on_total_cost_then_first_candidate(self):
        # Higher dev accuracy wins even when it costs more.
        better = runner.choose([_result_with(1, 4, 100, "one_group"), _result_with(2, 4, 900, "half_evictable")])
        self.assertEqual((better["index"], better["value"], better["decided_by"]), (1, "half_evictable", "accuracy"))
        # Equal accuracy (as a fraction: 1/4 == 2/8): the lower total cost wins.
        cheaper = runner.choose([_result_with(2, 8, 500, "one_group"), _result_with(1, 4, 499, "half_evictable")])
        self.assertEqual((cheaper["index"], cheaper["decided_by"]), (1, "total_cost"))
        # Still tied: the first candidate.
        first = runner.choose([_result_with(1, 4, 500, "one_group"), _result_with(1, 4, 500, "half_evictable")])
        self.assertEqual((first["index"], first["decided_by"]), (0, "first_candidate"))

    def test_a_candidate_with_nothing_attempted_is_never_decided(self):
        for empty in (0, 1):
            results = [_result_with(1, 4, 500, "one_group"), _result_with(1, 4, 400, "half_evictable")]
            results[empty] = _result_with(0, 0, 0, results[empty]["value"])
            with self.subTest(empty = empty), self.assertRaises(runner.NoValidCells):
                runner.choose(results)

    def test_unknown_usage_never_decides_a_cost_tie(self):
        # R51: the cheaper candidate has an unpriced call, so its cost cannot be trusted.
        cheap = _result_with(1, 4, 100, "half_evictable")
        cheap["cost"]["calls_with_unknown_usage"] = 1
        picked = runner.choose([_result_with(1, 4, 500, "one_group"), cheap])
        self.assertEqual((picked["index"], picked["decided_by"]), (0, "first_candidate_unknown_usage"))
        # Accuracy still decides when it differs, whatever the usage.
        better = runner.choose([_result_with(1, 4, 500, "one_group"), dict(cheap, correct = 2)])
        self.assertEqual((better["index"], better["decided_by"]), (1, "accuracy"))

    def test_total_cost_counts_every_generation_call_and_every_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ArtifactStore(Path(tmp) / "run", None, experiment_id = "x")
            failed = store.begin("diag-dev-a", "constrained_a", "summary", case_hash = "h", config_hash = "c")
            failed.log_call({"purpose": "summary", "step": "update", "usage": {"prompt_tokens": 7, "completion_tokens": 5}})
            retry = store.begin("diag-dev-a", "constrained_a", "summary", case_hash = "h", config_hash = "c")
            for purpose, step, usage in (
                ("count", None, "unknown"),
                ("summary", "update", {"prompt_tokens": 100, "completion_tokens": 40}),
                ("summary", "shorten", {"prompt_tokens": 50, "completion_tokens": 20}),
                ("bookkeeping", None, {"prompt_tokens": 30, "completion_tokens": 3}),
                ("final", None, {"prompt_tokens": 200, "completion_tokens": 10}),
            ):
                retry.log_call({"purpose": purpose, "step": step, "usage": usage, "elapsed_s": 1.5})
            usage = runner.cell_usage(store, ("diag-dev-a", "constrained_a", "summary"))
        self.assertEqual(usage["prompt_tokens"], 7 + 100 + 50 + 30 + 200)
        self.assertEqual(usage["completion_tokens"], 5 + 40 + 20 + 3 + 10)
        self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])
        self.assertEqual(usage["calls"], 5)  # the count call is tokenize-only: timed, not priced
        self.assertEqual(usage["attempts"], 2)
        self.assertEqual(usage["by_purpose"]["count"]["calls"], 1)
        self.assertAlmostEqual(usage["elapsed_s"], 7.5)

    def test_terminal_statuses_agree_with_scoring(self):
        self.assertEqual(set(runner.TERMINAL_STATUSES), set(scoring.TERMINAL_STATUSES))


class CellValidityTests(unittest.TestCase):
    """Day 2's checks, applied to one cell (validity.json)."""

    def setUp(self):
        self.ctx = validate_config(sample_config()).contexts["constrained_a"]
        self.case = toy_case(tools = False)
        self.tuning = replay_tuning(_tuning_config())

    def check(self, cell, case = None):
        return runner.cell_validity(cell, case = case or self.case, ctx = self.ctx, tuning = self.tuning)

    def test_a_clean_baseline_cell_passes(self):
        validity = self.check(gcell("toy", "trim", [gcall("final")]))
        self.assertTrue(validity["passed"], validity)
        self.assertEqual(validity["failed"], [])
        self.assertFalse(validity["checks"]["checkpoint_path"]["applies"])

    def test_each_failing_check_is_named(self):
        thinking = gcall("final")
        thinking["reasoning"] = "hmm"
        thread = gcall("final", request = {"messages": [], "thread_id": "t"})
        recall = gcall("final", captures = [{"messages": [{"role": "user", "content": "<recalled_conversation>x</recalled_conversation>"}]}])
        uncaptured = gcall("final")
        uncaptured["capture"] = {"start": None, "end": None}
        dropped = gcall("bookkeeping", 0, truncation = {"dropped_messages": 2, "fits": True})
        for name, cell in (
            ("thinking_off", gcell("toy", "trim", [thinking])),
            ("baselines_isolated", gcell("toy", "trim", [thread])),
            ("baselines_isolated", gcell("toy", "summary", [recall])),
            ("captures_complete", gcell("toy", "trim", [uncaptured])),
            ("checkpoint_path", gcell("toy", "native", [dropped, gcall("final")])),
        ):
            with self.subTest(check = name, policy = cell["policy"]):
                validity = self.check(cell)
                self.assertFalse(validity["passed"])
                self.assertIn(name, validity["failed"])

    def test_tool_text_parity_hashes_the_generation_request_and_middle_leaks_fail(self):
        case = toy_case(tools = True)
        tool = next(m for m in case.source if m["role"] == "tool")
        capped = "head line of the report\n[... omitted ...]\ntail line of the report"
        evidence = {tool["id"]: {"capped": True, "capped_text": capped,
                                 "capped_sha256": hashlib.sha256(capped.encode("utf-8")).hexdigest(),
                                 "omitted_middle": "MIDDLE-DECOY-TEXT-0001", "head_line": "", "tail_line": ""}}

        def final_with(content):
            messages = [{"role": "assistant", "tool_calls": [{"id": tool["tool_call_id"]}]},
                        {"role": "tool", "tool_call_id": tool["tool_call_id"], "content": content}]
            return gcall("final", request = {"messages": messages}, captures = [{"messages": messages}])

        # A count request carrying the uncapped text is fine (it must see it to cap it).
        count = gcall("count", request = {"messages": [{"role": "tool", "content": "MIDDLE-DECOY-TEXT-0001"}]})
        ok = self.check(gcell("toy", "full", [count, final_with(capped)], tool_evidence = evidence), case)
        self.assertTrue(ok["passed"], ok)
        self.assertEqual(ok["checks"]["tool_text_parity"]["first_generation_tool_sha256"]["sha256"],
                         [evidence[tool["id"]]["capped_sha256"]])
        other = self.check(gcell("toy", "full", [final_with("something else")], tool_evidence = evidence), case)
        self.assertIn("tool_text_parity", other["failed"])
        leak = self.check(gcell("toy", "full", [final_with(capped + " MIDDLE-DECOY-TEXT-0001")], tool_evidence = evidence), case)
        self.assertIn("no_uncapped_middle", leak["failed"])
        # Mask's placeholder is the one other body a tool result may carry, and only for Mask.
        masked = self.check(gcell("toy", "mask", [final_with(runner.MASK_PLACEHOLDER)], tool_evidence = evidence), case)
        self.assertTrue(masked["passed"], masked)

    def test_summary_must_stay_within_its_allocation(self):
        request = [{"role": "system", "content": "summarize"}, {"role": "user", "content": "turns"}]
        summary = gcall("summary", 3, request = {"messages": request})
        summary.update(output = "word " * 300, allocation = 256, step = "update", finish_reason = "stop")
        counts = [
            gcall("count", request = {"messages": [{"role": "user", "content": ""}]}),
            gcall("count", request = {"messages": request}),
            gcall("count", request = {"messages": [{"role": "user", "content": "word " * 300}]}),
        ]
        for row, tokens in zip(counts, (4, 900, 304)):
            row["tokens"] = tokens
        over = self.check(gcell("toy", "summary", [*counts, summary, gcall("final")]))
        self.assertIn("summary_within_allocation", over["failed"])
        counts[2]["tokens"] = 200
        within = self.check(gcell("toy", "summary", [*counts, summary, gcall("final")]))
        self.assertTrue(within["passed"], within)
        cut = dict(summary, finish_reason = "length")
        self.assertTrue(self.check(gcell("toy", "summary", [*counts, cut], status = "cannot_fit"))["passed"])
        self.assertIn("summary_within_allocation", self.check(gcell("toy", "summary", [*counts, cut, gcall("final")]))["failed"])
        mismatched = dict(summary, allocation = 512)
        self.assertIn("summary_within_allocation", self.check(gcell("toy", "summary", [*counts, mismatched, gcall("final")]))["failed"])

    def test_native_search_no_room_is_a_finding_not_a_failure(self):
        refusal = [{"role": "user", "content": "q"},
                   {"role": "assistant", "tool_calls": [{"id": "s1", "function": {"name": runner.STUDIO_SEARCH_TOOL}}]},
                   {"role": "tool", "tool_call_id": "s1", "content": runner.STUDIO_NO_ROOM_TEXT}]
        final = gcall("final", truncation = {"checkpoint": {"id": "c"}, "prompt_tokens_after": 1400},
                      captures = [{"messages": refusal}])
        validity = self.check(gcell("toy", "native", [final]))
        self.assertTrue(validity["passed"], validity)
        self.assertEqual([f["kind"] for f in validity["findings"]], ["native_search_no_room"])


def _dev_environment(root: Path) -> tuple[dict, runner.Config]:
    """A generated Day 3 experiment under ``root``: clean preflight records for both sizes (R47), a
    calibration and a Full fit that fits, as the notebook leaves them before dev tuning."""
    (root / "drive").mkdir()
    raw = sample_config()
    raw["runtime_root"] = str(root / "run")
    raw["durable_root"] = str(root / "drive")
    raw["model"]["revision"] = SMOKE_REVISION
    config = validate_config(raw)
    with redirect_stdout(io.StringIO()):
        runner.generate_diagnostics(config)
        runner._write_record(config, runner.FULL_FIT_NAME, {
            "fit": True, "context_length": FAKE_FULL_WINDOW, "load_seconds": 40.0, "elapsed_s": 90.0,
            "outcome": runner.full_fit_outcome(True, []),
        })
        runner._write_record(config, runner.CALIBRATION_NAME, {"passed": True, "elapsed_s": 120.0})
    preflight = config.experiment_dir / "preflight"
    preflight.mkdir(parents = True)
    for context in runner.CONSTRAINED:
        (preflight / f"{context}.json").write_text(json.dumps({"problems": [], "load_seconds": 30.0}))
    return raw, config


class DevRunBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.raw, self.config = _dev_environment(self.root)
        self.capture = self.root / "captured_payloads.jsonl"
        self.studio = FakeStudio(self.capture)  # the notebook loads 2,048 before dev tuning (R46)

    def dev(self, *, resume = True, studio = None, config = None) -> int:
        return _dev(self, config or self.config, studio or self.studio, resume = resume)

    def result(self, run, case_id, context, policy, config = None) -> dict:
        cell = (config or self.config).experiment_dir / "dev" / run / "cases" / case_id / context / policy
        return json.loads(sorted(cell.glob("attempt-*"))[-1].joinpath("result.json").read_text())

    def record(self, name, config = None) -> dict:
        return json.loads(((config or self.config).experiment_dir / name).read_text())


def mark_hooks(capture_log: Path) -> Path:
    """What studio_server.launch writes once its capture hooks are installed, from this process."""
    path = studio_server.hook_marker_path(capture_log)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(studio_server.hook_marker_record(capture_log)))
    return path


def _dev(holder, config, studio, *, resume = True) -> int:
    # A capture log per invocation, as each notebook session starts one; the hooks are installed
    # (their marker) but nothing has been captured yet, so the log file itself does not exist.
    holder.runs = getattr(holder, "runs", 0) + 1
    studio.capture_log = Path(holder.root) / f"captured_payloads-{holder.runs}.jsonl"
    mark_hooks(studio.capture_log)
    tuning = runner.DevTuning(config, studio, capture_log = studio.capture_log,
                              cmdlines = lambda: FAKE_CMDLINE(studio.context_length))
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return tuning.execute(resume = resume)


class DevFlowTests(DevRunBase):
    """Every development stage, run once for the class on the fakes with the held-out cases
    deleted and the generator patched to raise. Tests only add records (projection.json, a stage
    line) or restore what they remove, so they share it in place (copying it costs seconds)."""

    @classmethod
    def setUpClass(cls):
        cls._class_tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._class_tmp.name) / "flow"
        cls.root.mkdir()
        cls.raw, cls.config = _dev_environment(cls.root)
        cls.studio = FakeStudio(cls.root / "unused.jsonl")
        cls.saved_heldout = Path(cls._class_tmp.name) / "heldout-cases.jsonl"
        shutil.copy(cls.config.experiment_dir / "data" / "heldout" / "cases.jsonl", cls.saved_heldout)
        for side in (cls.config.experiment_dir, cls.config.durable_root / cls.config.experiment_id):
            (side / "data" / "heldout" / "cases.jsonl").unlink()
        cls.stages, cls.codes = [], []
        refuse = mock.Mock(side_effect = AssertionError("run must read data/dev only, never generate"))
        reads = mock.Mock(wraps = runner.read_diagnostic_cases)
        with mock.patch.object(runner, "diagnostic_cases", refuse), mock.patch.object(runner, "read_diagnostic_cases", reads):
            for _ in range(len(runner.TUNING_ORDER) + 1):
                cls.stages.append(runner.next_dev_stage(cls.config))
                cls.codes.append(_dev(cls, cls.config, cls.studio))
        cls.splits_read = {c.args[1] for c in reads.call_args_list}
        cls.final_stage = runner.next_dev_stage(cls.config)

    @classmethod
    def tearDownClass(cls):
        cls._class_tmp.cleanup()

    def setUp(self):
        pass  # the class fixture is the experiment

    def restore_heldout(self) -> runner.Config:
        """The held-out cases back on both sides (the projection reads their structure)."""
        config = self.config
        for side in (config.experiment_dir, config.durable_root / config.experiment_id):
            target = side / "data" / "heldout" / "cases.jsonl"
            if not target.exists():
                shutil.copy(self.saved_heldout, target)
        return config

    def test_first_step_runs_fixed_cells_scores_dev_and_records_the_choice(self):
        self.assertEqual(self.stages, [*runner.TUNING_ORDER, "confirmation"])
        self.assertEqual(self.codes, [0] * 5)
        record = self.record("tuning/trim_k.json")
        self.assertEqual(record["key"], "trim_k")
        self.assertEqual([r["value"] for r in record["results"]], ["one_group", "half_evictable"])
        self.assertIn(record["winner"], ("one_group", "half_evictable"))
        self.assertEqual(record["choice"]["trim_k"], record["winner"])
        for result in record["results"]:
            self.assertEqual(result["cells"], 10)  # 4 trim x 2 sizes + 1 mask case x 2 sizes
        self.assertTrue((self.config.durable_root / self.config.experiment_id / "tuning" / "trim_k.json").is_file())
        native = self.result("fixed", "diag-dev-early_fact-user-early", "constrained_b", "native")
        self.assertEqual(native["status"], "completed")
        attempt = next((self.config.experiment_dir / "dev" / "fixed" / "cases" / "diag-dev-early_fact-user-early"
                        / "constrained_b" / "native").glob("attempt-*"))
        validity = json.loads((attempt / "validity.json").read_text())
        self.assertTrue(validity["passed"], validity["failed"])
        self.assertIn("validity.json", json.loads((attempt / "complete.json").read_text())["files"])
        reused = self.result("fixed", "diag-dev-early_fact-user-early", "constrained_b", "full")
        self.assertEqual(reused["reused_from"], "constrained_a")
        self.assertIsNone(self.result("trim_k/one_group", "diag-dev-correction-user-late", "constrained_a", "trim").get("score"))
        scores = self.config.experiment_dir / "dev" / "trim_k" / "one_group" / "dev" / "scores.jsonl"
        self.assertEqual(len(scores.read_text().splitlines()), 10)

    def test_later_steps_fix_the_winner_and_rerun_only_affected_policies(self):
        k = self.record("tuning/trim_k.json")["winner"]
        mask = self.result("recent_turns/3", "diag-dev-oversized_tool-tail-early", "constrained_a", "mask")
        self.assertEqual((mask["tuning"]["k_mode"], mask["tuning"]["recent"], mask["tuning"]["allocation"]), (k, 3, 256))
        m = self.record("tuning/recent_turns.json")["winner"]
        summary = self.result("summary_thresholds/0.9", "diag-dev-correction-user-late", "constrained_b", "summary")
        self.assertEqual((summary["tuning"]["recent"], summary["tuning"]["threshold"]), (m, 0.9))
        step2 = self.config.experiment_dir / "dev" / "recent_turns"
        self.assertEqual({p.name for p in step2.glob("*/cases/*/*/*")}, {"mask", "summary"})
        natives = list((self.config.experiment_dir / "dev").glob("*/cases/*/*/native/attempt-*")) + \
            list((self.config.experiment_dir / "dev").glob("*/*/cases/*/*/native/attempt-*"))
        self.assertEqual(len(natives), 8)  # 4 dev cases x 2 sizes, once

    def test_tuning_and_confirmation_never_read_heldout_and_projection_reads_structure_only(self):
        # Tuning and confirmation: held-out cases.jsonl was absent on both sides and the
        # generator raised, yet every stage completed, read only the dev split, and sent nothing held-out.
        self.assertEqual(self.codes, [0] * 5)
        self.assertEqual(self.splits_read, {"dev"})
        self.assertEqual(self.final_stage, "projection")
        held = _heldout_only_texts()
        self.assertTrue(held)
        sent = self.studio.payloads + self.studio.counted
        self.assertTrue(sent and all(p.get("messages") for p in sent))
        everything = "\n".join(runner._payload_text(p) for p in sent)  # raw strings, not JSON-escaped
        self.assertFalse([t for t in held if t in everything])
        confirmation = self.record("tuning/confirmation.json")
        self.assertEqual(confirmation["invalid_protocol"], [])
        self.assertEqual(len([r for r in confirmation["scores"] if r["run"] == "confirmation"]), 18)
        self.assertTrue(all("label" in r and "reason" in r for r in confirmation["scores"]))
        self.assertEqual(set(confirmation["native_checkpoints"]),
                         {f"{c}/{x}" for c in ("diag-dev-early_fact-user-early", "diag-dev-action_gate-non_user-late",
                                               "diag-dev-correction-user-late", "diag-dev-oversized_tool-tail-early")
                          for x in runner.CONSTRAINED})
        self.assertTrue(all(r["same_prediction"] for r in confirmation["repeats_tuning"]), confirmation["repeats_tuning"])
        parity = confirmation["tool_text_parity_across_cells"]
        self.assertEqual(set(parity["cells_by_capped_sha256"]),
                         {f"diag-dev-oversized_tool-tail-early/{x}" for x in runner.CONSTRAINED})
        self.assertEqual(parity["differs"], [])

        # Projection: reads the held-out structure (ids, tool exchange) and nothing else is done with
        # it: no Studio call (it has no client), no count, no scoring.
        config = self.restore_heldout()
        before = (len(self.studio.payloads), len(self.studio.counted))
        score_run = mock.Mock(side_effect = AssertionError("the projection never scores"))
        reads = mock.Mock(wraps = runner.read_diagnostic_cases)
        with mock.patch.object(runner.scoring, "score_run", score_run), \
                mock.patch.object(runner, "read_diagnostic_cases", reads), \
                mock.patch.object(runner, "LiveCounter", side_effect = AssertionError("the projection never counts")), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            record = runner.write_projection(config)
        self.assertEqual(before, (len(self.studio.payloads), len(self.studio.counted)))
        self.assertEqual(sorted({c.args[1] for c in reads.call_args_list}), ["dev", "heldout"])
        text = (config.experiment_dir / "projection.json").read_text()
        self.assertFalse([t for t in held if len(t) > 20 and t in text])
        self.assertNotIn("diag-heldout-", text)  # not even ids: counts only
        self.assertEqual(record["matrix"]["native/constrained_a"], 24)
        self.assertEqual(record["matrix"]["mask/constrained_b"], 8)
        self.assertEqual(record["matrix"]["full/full"], 16 + 2 * 8)
        self.assertEqual(record["ceiling_hours"], 8.0)
        self.assertTrue(record["fits"], record)
        self.assertEqual(record["cuts"], [])
        self.assertIn("Summary's candidates pooled", record["rule"])
        spent = record["spent_components"]  # R48: every GPU-attached Day 3 component
        self.assertEqual({k: spent[k] for k in ("preflight_constrained_a_s", "preflight_constrained_b_s", "calibrate_s",
                                                "full_fit_s")}, runner.day3_other_seconds(config)[0])
        self.assertGreaterEqual(spent["dev_stages_s"], record["dev_stage_time"]["total_s"])
        self.assertAlmostEqual(record["spent_s"], sum(spent.values()), places = 0)
        self.assertTrue((config.durable_root / config.experiment_id / "projection.json").is_file())
        self.assertIn(runner.next_dev_stage(config), ("done",))

    def test_interrupted_stages_and_every_day3_component_are_counted(self):
        config = self.config
        # A stage killed mid-run: its started line and last heartbeat, 500 s apart, no finished line.
        runner._append_stage(config, {"event": "started", "run_id": "killed", "stage": "trim_k", "started": 1000.0})
        runner._write_record(config, f"{runner.HEARTBEATS_DIR}/killed.json",
                             {"run_id": "killed", "stage": "trim_k", "started": 1000.0, "last_seen": 1500.0})
        dev_time = runner.dev_stage_seconds(config)
        self.assertEqual(dev_time["interrupted_s"], 500.0)
        self.assertEqual([r["run_id"] for r in dev_time["interrupted_runs"]], ["killed"])
        finished = [r for r in runner._stage_records(config) if r.get("event") == "finished"]
        self.assertGreaterEqual(len(finished), 5)
        self.assertAlmostEqual(dev_time["total_s"], 500.0 + sum(r["wall_s"] for r in finished), places = 2)
        other, missing = runner.day3_other_seconds(config)
        self.assertEqual(other, {"preflight_constrained_a_s": 30.0, "preflight_constrained_b_s": 30.0,
                                 "calibrate_s": 120.0, "full_fit_s": 90.0})
        self.assertEqual(missing, [])
        # Every started stage of the class flow also has its heartbeat on Drive.
        started = [r for r in runner._stage_records(config) if r.get("event") == "started" and r["run_id"] != "killed"]
        for line in started:
            self.assertTrue((config.durable_root / config.experiment_id / runner.HEARTBEATS_DIR / f"{line['run_id']}.json").is_file())

    def test_resume_is_required_to_skip_done_cells_and_scoring_reads_drive_after_a_restart(self):
        config = self.config
        # A runtime restart: the confirmation cells survive on Drive only, and the confirmation record
        # was lost before Drive got it. Resuming restores both.
        shutil.rmtree(config.experiment_dir / "dev" / "confirmation")
        for side in (config.experiment_dir, config.durable_root / config.experiment_id):
            (side / "tuning" / "confirmation.json").unlink()
        studio = FakeStudio(self.root / "unused.jsonl")
        self.assertEqual(_dev(self, config, studio, resume = False), 2)
        self.assertEqual(_dev(self, config, studio, resume = True), 0)
        self.assertEqual(studio.payloads, [])  # nothing ran twice: every cell came back from Drive
        self.assertTrue((config.experiment_dir / "tuning" / "confirmation.json").is_file())
        self.assertTrue((config.experiment_dir / "dev" / "confirmation" / "dev" / "scores.jsonl").is_file())


class DevRunTests(DevRunBase):
    def test_invalid_protocol_cell_is_not_scored_as_incorrect(self):
        probe = next(c.probe for c in diagnostic_cases(3407, "dev")[0] if c.case_id == "diag-dev-correction-user-late")
        studio = ThinkingStudio(self.capture, probe)
        self.assertEqual(self.dev(studio = studio), 0)
        result = self.result("trim_k/one_group", "diag-dev-correction-user-late", "constrained_a", "trim")
        self.assertEqual(result["status"], "invalid_protocol")
        self.assertEqual(result["status_before_validity"], "completed")
        self.assertIn("thinking_off", result["validity"]["failed"])
        rows = [json.loads(line) for line in
                (self.config.experiment_dir / "dev" / "trim_k" / "one_group" / "dev" / "scores.jsonl").read_text().splitlines()]
        row = next(r for r in rows if r["case_id"] == "diag-dev-correction-user-late" and r["policy"] == "trim"
                   and r["context"] == "constrained_a")
        self.assertEqual(row["label"], "not_applicable")
        first = self.record("tuning/trim_k.json")["results"][0]
        self.assertIn("diag-dev-correction-user-late/constrained_a/trim", first["invalid_protocol"])
        self.assertEqual(first["attempted"], first["cells"] - len(first["invalid_protocol"]))
        self.assertEqual(first["labels"].get("not_applicable", 0), 0)

    def test_a_step_with_an_all_invalid_candidate_records_no_winner(self):
        raw = copy.deepcopy(self.raw)
        raw["policies"] = ["native", "trim"]  # fewer cells; Trim alone decides trim_k
        config = validate_config(raw)
        studio = ThinkingStudio(self.capture, runner.diagnostic_cases(3407, "dev")[0][0].system[:40])
        self.assertEqual(self.dev(studio = studio, config = config), 1)
        self.assertFalse((config.experiment_dir / "tuning" / "trim_k.json").exists())
        self.assertEqual(runner.next_dev_stage(config), "trim_k")
        self.assertEqual(self.result("trim_k/one_group", "diag-dev-correction-user-late", "constrained_a", "trim",
                                     config)["status"], "invalid_protocol")

    def test_refuses_without_both_preflights_or_a_capture_log(self):
        record = self.config.experiment_dir / "preflight" / "constrained_b.json"
        for state in ("failed", "missing"):
            with self.subTest(preflight_b = state):
                if state == "failed":
                    record.write_text(json.dumps({"problems": ["-c: expected 4096, got '2048'"]}))
                else:
                    record.unlink()
                self.assertEqual(self.dev(), 1)
                self.assertEqual((self.studio.payloads, self.studio.counted), ([], []))
                self.assertFalse((self.config.experiment_dir / "dev" / "fixed").exists())
        record.write_text(json.dumps({"problems": []}))
        touched = self.root / "touched.jsonl"
        touched.touch()  # a capture log file alone proves nothing about the hooks (R52)
        for log in (self.root / "missing.jsonl", touched):
            with self.subTest(capture_log = log.name):
                tuning = runner.DevTuning(self.config, self.studio, capture_log = log,
                                          cmdlines = lambda: FAKE_CMDLINE(self.studio.context_length))
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    self.assertEqual(tuning.execute(resume = True), 1)
                self.assertIn("capture hooks not verified active", err.getvalue())
                self.assertIn("no capture-hook marker", err.getvalue())
                self.assertEqual(self.studio.payloads, [])

    def test_a_wrong_loaded_context_stops_before_generating(self):
        class StuckStudio(FakeStudio):
            def load(self, payload, **kw):
                return {"status": "loaded"}  # stays at 2,048 whatever is asked

        studio = StuckStudio(self.capture)
        self.assertEqual(self.dev(studio = studio), 1)
        self.assertTrue(studio.payloads)
        self.assertFalse(list((self.config.experiment_dir / "dev").glob("*/cases/*/constrained_b/*/attempt-*")) +
                         list((self.config.experiment_dir / "dev").glob("*/*/cases/*/constrained_b/*/attempt-*")))
        self.assertFalse((self.config.experiment_dir / "tuning" / "trim_k.json").exists())

    def test_reused_full_cell_keeps_cannot_fit_and_waits_for_a_missing_first(self):
        cases = {c.case_id: c for c in runner.read_diagnostic_cases(self.config, "dev")}
        run = runner.DiagnosticRun(self.config, self.studio, capture_log = self.capture,
                                   cmdlines = lambda: FAKE_CMDLINE(self.studio.context_length),
                                   run = runner.FIXED_RUN, choice = None, cases = cases)
        case = cases["diag-dev-early_fact-user-early"]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertFalse(run._reuse_cell(case, "constrained_b", "constrained_a"))  # first never ran
        self.assertFalse(run.store._attempts(case.case_id, "constrained_b", "full"))
        attempt = run.store.begin(case.case_id, "constrained_a", "full", case_hash = case_hash(case),
                                  config_hash = run.config_digest, policy_hash = run._policy_hash("full"))
        attempt.complete({"status": "cannot_fit", "prediction": None})
        with redirect_stdout(io.StringIO()):
            self.assertTrue(run._reuse_cell(case, "constrained_b", "constrained_a"))
        result = self.result("fixed", case.case_id, "constrained_b", "full")
        self.assertEqual((result["status"], result["reused_from"]), ("cannot_fit", "constrained_a"))


class CaptureLogTests(unittest.TestCase):
    def test_incremental_position_and_read_match_a_full_rescan(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.jsonl"
            log = runner.CaptureLog(path)
            self.assertEqual(log.position(), 0)
            with open(path, "a", encoding = "utf-8") as handle:
                handle.write('{"n": 0, "t": "é"}\n{"n": 1}\n')
            self.assertEqual(log.position(), 2)
            with open(path, "a", encoding = "utf-8") as handle:
                handle.write('{"n": 2}')  # a line still being written counts, as when iterating
            self.assertEqual(log.position(), 3)
            with open(path, "a", encoding = "utf-8") as handle:
                handle.write('\n{"n": 3}\n')
            self.assertEqual(log.position(), 4)
            self.assertEqual([r["n"] for r in log.read(1, 4)], [1, 2, 3])
            self.assertEqual(log.read(0, 1), [{"n": 0, "t": "é"}])
            path.write_text('{"n": 9}\n')  # replaced: rescanned from the start
            self.assertEqual((log.position(), log.read(0, 1)), (1, [{"n": 9}]))


class ProjectionTests(unittest.TestCase):
    def measured(self, seconds = 60.0):
        rows = []
        for policy in ("native", "trim", "mask", "summary"):
            for context in runner.CONSTRAINED:
                rows.append({"policy": policy, "context": context, "ran": True,
                             "by_purpose": {"final": {"calls": 1, "elapsed_s": seconds}}})
        rows.append({"policy": "full", "context": "constrained_a", "ran": True,
                     "by_purpose": {"final": {"calls": 1, "elapsed_s": seconds}}})
        rows.append({"policy": "full", "context": "constrained_b", "ran": False, "by_purpose": {}})
        return rows

    def project(self, seconds, budget = 8.0, spent = 0.0, other = None):
        heldout = [(f"h{i}", i < 8) for i in range(24)]
        loads = {"constrained_a": [30.0], "constrained_b": [30.0], "full": [60.0]}
        return runner.project_heldout(
            measured = self.measured(seconds), loads = loads, wall_s = spent, heldout = heldout,
            policies = ("native", "trim", "mask", "summary", "full"), budget_hours = budget, other_spent = other,
        )

    def test_projection_multiplies_measured_cell_time_by_the_heldout_matrix(self):
        record = self.project(10.0)
        self.assertEqual(record["matrix"], {
            "native/constrained_a": 24, "native/constrained_b": 24, "trim/constrained_a": 24,
            "trim/constrained_b": 24, "mask/constrained_a": 8, "mask/constrained_b": 8,
            "summary/constrained_a": 24, "summary/constrained_b": 24, "full/full": 32,
        })
        cells = 24 * 6 + 16 + 32
        self.assertAlmostEqual(record["projected_s"], cells * 10.0 + 30 + 30 + 60)
        self.assertTrue(record["fits"])
        self.assertEqual(record["cuts"], [])
        self.assertEqual(record["heldout_policies"], ["native", "trim", "mask", "summary", "full"])

    def test_over_budget_cuts_mask_first_and_logs_why_never_a_validity_gate(self):
        # 192 held-out cells at 150 s plus loads is 8.03 h against 7.59 h left (dev spent 1,470 s);
        # without Mask's 16 cells it is 7.37 h, which fits.
        record = self.project(150.0, budget = 8.0)
        self.assertAlmostEqual(record["spent_s"], 9 * 150.0 + 120)
        self.assertAlmostEqual(record["projected_before_cuts_s"], 192 * 150.0 + 120)
        self.assertAlmostEqual(record["projected_s"], 176 * 150.0 + 120)
        self.assertEqual([c["cut"] for c in record["cuts"]], ["mask"])
        self.assertIn("exceeds", record["cuts"][0]["reason"])
        self.assertNotIn("mask", record["heldout_policies"])
        self.assertTrue(record["fits"])
        self.assertEqual(record["validity_gates_cut"], [])
        hopeless = self.project(1000.0)
        self.assertFalse(hopeless["fits"])
        self.assertEqual([c["cut"] for c in hopeless["cuts"]], ["mask"])
        self.assertIn("stop before freeze", hopeless["next_step"])

    def test_preflight_calibration_and_full_fit_time_count_against_the_budget(self):
        # R48: at 100 s/cell (19,320 s with Mask, 17,720 s without) the held-out matrix fits uncut when
        # only dev time (1,020 s) is spent. 9,000 s of other Day 3 work leaves 18,780 s: Mask is cut
        # first and the rest fits. 14,400 s of preflights, calibration and Full fit leaves 13,380 s:
        # even without Mask it does not fit, so the run stops before freeze.
        self.assertEqual(self.project(100.0)["cuts"], [])
        other = {"preflight_constrained_a_s": 600.0, "preflight_constrained_b_s": 600.0,
                 "calibrate_s": 3600.0, "full_fit_s": 9600.0}
        record = self.project(100.0, other = other)
        self.assertEqual(record["spent_components"]["calibrate_s"], 3600.0)
        self.assertAlmostEqual(record["spent_s"], sum(other.values()) + 9 * 100.0 + 120)
        self.assertEqual([c["cut"] for c in record["cuts"]], ["mask"])
        self.assertIn("Day 3 GPU time spent", record["cuts"][0]["reason"])
        self.assertFalse(record["fits"])  # 176 cells x 100 s still over what is left
        self.assertIn("stop before freeze", record["next_step"])
        smaller = self.project(100.0, other = {"calibrate_s": 9000.0})
        self.assertEqual([c["cut"] for c in smaller["cuts"]], ["mask"])
        self.assertTrue(smaller["fits"])


class EarlyProjectionTests(DevRunBase):
    """C2 / R65: after the first tuning step the held-out matrix is projected from its measured
    cells (Mask and Summary at Trim's per-cell time, a lower bound); a projection that does not fit
    even after the Mask cut stops dev tuning before any later step runs."""

    def argv(self, raw) -> list[str]:
        path = self.root / f"run-{raw['diagnostics']['gpu_hours_budget']}.json"
        path.write_text(json.dumps(raw))
        return ["run", "--suite", "diagnostic", "--split", "dev", "--config", str(path),
                "--capture-log", str(self.capture), "--resume"]

    def cli(self, raw, execute) -> tuple[int, str]:
        mark_hooks(self.capture)
        err = io.StringIO()
        with mock.patch.object(runner, "_studio_client", return_value = self.studio), \
                mock.patch.object(runner.DevTuning, "execute", execute), \
                redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = runner.main(self.argv(raw))
        return code, err.getvalue()

    def first_step(self, config):
        """The real first step on the fakes, standing in for the patched DevTuning.execute."""
        execute = runner.DevTuning.execute

        def run(*args, **kwargs):
            self.assertEqual(runner.next_dev_stage(config), runner.TUNING_ORDER[0])
            tuning = runner.DevTuning(config, self.studio, capture_log = self.capture,
                                      cmdlines = lambda: FAKE_CMDLINE(self.studio.context_length))
            return execute(tuning, resume = True)
        return run

    def test_after_the_first_step_an_over_budget_projection_stops_before_later_steps(self):
        raw = copy.deepcopy(self.raw)
        raw["diagnostics"]["gpu_hours_budget"] = 0.01  # 36 s: less than the fakes' dev time already spent
        config = validate_config(raw)
        code, err = self.cli(raw, self.first_step(config))
        self.assertEqual(code, 1, err)
        self.assertIn("stop before spending more dev time", err)
        self.assertRegex(err, r"projected \d+\.\d+ h > -?\d+\.\d+ h left")
        early = json.loads((config.experiment_dir / runner.EARLY_PROJECTION_NAME).read_text())
        self.assertTrue((config.durable_root / config.experiment_id / runner.EARLY_PROJECTION_NAME).is_file())
        self.assertIs(early["early"], True)
        self.assertFalse(early["fits"])
        self.assertEqual([c["cut"] for c in early["cuts"]], ["mask"])  # the Mask-first cut was tried
        self.assertEqual(early["problems"], [])  # Summary projected through its Trim stand-in, not unknown
        self.assertEqual(early["proxied"]["summary/constrained_a"], "trim/constrained_a")
        self.assertIn("native/constrained_b", early["per_cell"])
        # The next invocation refuses before connecting to Studio or running the next step.
        later = mock.Mock(side_effect = AssertionError("no later step after an over-budget early projection"))
        code, err = self.cli(raw, later)
        self.assertEqual(code, 1)
        self.assertIn("stop before spending more dev time", err)
        later.assert_not_called()
        self.assertEqual(runner.next_dev_stage(config), runner.TUNING_ORDER[1])

    def test_a_fitting_early_projection_lets_tuning_go_on_and_a_new_budget_reprojects(self):
        code, err = self.cli(self.raw, self.first_step(self.config))
        self.assertEqual(code, 0, err)
        early = json.loads((self.config.experiment_dir / runner.EARLY_PROJECTION_NAME).read_text())
        self.assertTrue(early["fits"], early)
        self.assertEqual(early["ceiling_hours"], 8.0)
        later = mock.Mock(return_value = 0)
        self.assertEqual(self.cli(self.raw, later)[0], 0)
        later.assert_called_once()
        # Another budget in the config: the early projection is recomputed (old kept), here too small.
        raw = copy.deepcopy(self.raw)
        raw["diagnostics"]["gpu_hours_budget"] = 0.01
        code, err = self.cli(raw, mock.Mock(side_effect = AssertionError("must stop first")))
        self.assertEqual(code, 1)
        self.assertEqual(json.loads((self.config.experiment_dir / runner.EARLY_PROJECTION_NAME).read_text())["ceiling_hours"], 0.01)
        self.assertEqual(json.loads((self.config.experiment_dir / "projection.early.1.json").read_text())["ceiling_hours"], 8.0)

    def test_no_early_projection_before_the_first_step(self):
        self.assertIsNone(runner.early_projection_problem(self.config))
        with self.assertRaises(ValueError):
            runner.write_early_projection(self.config)
        self.assertFalse((self.config.experiment_dir / runner.EARLY_PROJECTION_NAME).exists())


class RescoreTests(DevRunBase):
    """I3: dev scores from other checkers are regraded (with a reason), and --rescore rewrites the
    stage records from the regraded scores, refusing to rewrite a winner that would change."""

    def setUp(self):
        super().setUp()
        raw = copy.deepcopy(self.raw)
        raw["policies"] = ["native", "trim", "mask", "summary"]  # no Full: fewer cells, every step has some
        self.small = validate_config(raw)
        self.path = self.root / "small.json"
        self.path.write_text(json.dumps(raw))
        for _ in range(len(runner.TUNING_ORDER) + 1):
            self.assertEqual(self.dev(config = self.small), 0)
        self.assertEqual(runner.next_dev_stage(self.small), "projection")

    def rescore(self) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = runner.main(["run", "--suite", "diagnostic", "--split", "dev", "--rescore", "--config", str(self.path)])
        return code, out.getvalue()

    def test_other_checkers_regrade_and_rescore_rewrites_records_but_never_a_changed_winner(self):
        # One fixture for the sequence (a dev flow costs seconds): score_group, then --rescore with a
        # winner that would change (refused), then --rescore that rewrites every record.
        store = runner.dev_store(self.small, "trim_k/one_group")
        cells = runner.dev_cells(list(runner.read_diagnostic_cases(self.small, "dev")), ["trim", "mask"])
        self.assertEqual(runner.score_group(self.small, store, cells), _read_scores(store.experiment_dir / "dev" / "scores.jsonl"))
        self.assertFalse(list((store.experiment_dir / "dev").glob("scores.regrade-*")))  # same checkers: reused
        self.assertEqual(runner.stale_checker_rows(self.small), [])
        trim_k = (self.small.experiment_dir / "tuning" / "trim_k.json").read_bytes()
        recorded = json.loads(trim_k)["winner_index"]
        flipped = lambda results: {"index": 1 - recorded, "value": results[1 - recorded]["value"], "decided_by": "accuracy"}
        with mock.patch.object(runner.scoring, "checker_hash", return_value = "e" * 64):
            stale = runner.stale_checker_rows(self.small)
            self.assertTrue(stale and all("checker_hash" in r for r in stale))
            rows = runner.score_group(self.small, store, cells)
            self.assertEqual({r["checker_hash"] for r in rows}, {"e" * 64})
            reason = json.loads((store.experiment_dir / "dev" / "scores.regrade-1.reason.json").read_text())
            self.assertIn("checkers changed", reason["reason"])
            self.assertTrue(store.durable_attempt_dir(store.experiment_dir / "dev" / "scores.regrade-1.jsonl").is_file())
            runner.score_group(self.small, store, cells)  # now current: no second regrade
            self.assertFalse((store.experiment_dir / "dev" / "scores.regrade-2.jsonl").exists())
            with mock.patch.object(runner, "choose", flipped):
                code, out = self.rescore()
            self.assertEqual(code, 1)
            self.assertIn("new experiment_id", out)
            self.assertIn("Regrade score files", out)
            self.assertIn("Freeze still refuses", out)
            self.assertNotIn("nothing is rewritten", out)
            self.assertEqual((self.small.experiment_dir / "tuning" / "trim_k.json").read_bytes(), trim_k)
            self.assertTrue(runner.stale_checker_rows(self.small))  # later stages: freeze still refuses
            code, out = self.rescore()
            self.assertEqual(code, 0, out)
            self.assertIn("confirmation rescored", out)
            self.assertEqual(runner.stale_checker_rows(self.small), [])
            for run in ("fixed", "trim_k/half_evictable", "recent_turns/3", "confirmation"):
                self.assertTrue((runner.dev_store(self.small, run).experiment_dir / "dev" / "scores.regrade-1.jsonl").is_file(), run)
            self.assertEqual(json.loads((self.small.experiment_dir / "tuning" / "trim_k.json").read_text())["winner_index"], recorded)
        self.assertEqual(runner.next_dev_stage(self.small), "projection")


class ReprojectTests(unittest.TestCase):
    """I4: projection.json is replaced only by --reproject or a changed budget, the old one kept."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.raw, self.config, _ = _frozen_environment(self.root)
        self.measured = mock.patch.object(runner, "_dev_measured", return_value = [
            {"policy": p, "context": c, "ran": True, "by_purpose": {"final": {"calls": 1, "elapsed_s": 5.0}}}
            for p in ("native", "trim", "mask", "summary", "full") for c in runner.CONSTRAINED])
        self.measured.start()
        self.addCleanup(self.measured.stop)

    def main(self, raw, *extra) -> tuple[int, str]:
        path = self.root / "run.json"
        path.write_text(json.dumps(raw))
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            code = runner.main(["run", "--suite", "diagnostic", "--split", "dev", "--config", str(path), *extra])
        return code, out.getvalue()

    def test_reproject_replaces_projection_and_keeps_the_previous(self):
        before = (self.config.experiment_dir / runner.PROJECTION_NAME).read_text()
        self.assertEqual(runner.next_dev_stage(self.config), "done")
        code, out = self.main(self.raw)
        self.assertEqual(code, 0)
        self.assertEqual((self.config.experiment_dir / runner.PROJECTION_NAME).read_text(), before)  # no flag: untouched
        code, out = self.main(self.raw, "--reproject")
        self.assertEqual(code, 0, out)
        self.assertIn("projection.1.json", out)
        for side in (self.config.experiment_dir, self.config.durable_root / self.config.experiment_id):
            self.assertEqual((side / "projection.1.json").read_text(), before)
            now = json.loads((side / runner.PROJECTION_NAME).read_text())
            self.assertEqual(now["replaces"], {"kept_as": "projection.1.json", "reason": "--reproject"})
            self.assertEqual(now["projected_s"], round(now["projected_s"], 1))
        self.assertEqual(self.main(self.raw, "--reproject")[0], 0)
        self.assertTrue((self.config.experiment_dir / "projection.2.json").is_file())
        code, out = self.main(self.raw, "--reproject", "--context", "full")
        self.assertEqual(code, 2)

    def test_a_changed_budget_reprojects_automatically(self):
        raw = copy.deepcopy(self.raw)
        raw["diagnostics"]["gpu_hours_budget"] = 9
        config = validate_config(raw)
        self.assertEqual(runner.next_dev_stage(config), "projection")
        code, out = self.main(raw)
        self.assertEqual(code, 0, out)
        now = json.loads((config.experiment_dir / runner.PROJECTION_NAME).read_text())
        self.assertEqual(now["ceiling_hours"], 9)
        self.assertIn("ceiling_hours 8.0 differs", now["replaces"]["reason"])
        self.assertEqual(json.loads((config.experiment_dir / "projection.1.json").read_text())["ceiling_hours"], 8.0)
        self.assertEqual(runner.next_dev_stage(config), "done")

    def test_reproject_before_the_confirmation_is_refused(self):
        for side in (self.config.experiment_dir, self.config.durable_root / self.config.experiment_id):
            (side / runner.CONFIRMATION_NAME).unlink()
        self.assertEqual(self.main(self.raw, "--reproject")[0], 2)


class RunCliTests(DevRunBase):
    def test_run_cli_dev_no_longer_says_not_implemented(self):
        path = self.root / "run.json"
        path.write_text(json.dumps(self.raw))
        argv = ["run", "--suite", "diagnostic", "--split", "dev", "--config", str(path), "--capture-log", str(self.capture)]
        err = io.StringIO()
        self.capture.touch()  # the file alone is not enough: no hook marker (R52)
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(runner.main(argv), 1)  # hooks not verified: refused before connecting
        self.assertIn("capture hooks are not verified active", err.getvalue())
        mark_hooks(self.capture)
        execute = mock.Mock(return_value = 0)
        err = io.StringIO()
        with mock.patch.object(runner, "_studio_client", return_value = self.studio), \
                mock.patch.object(runner.DevTuning, "execute", execute), \
                redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = runner.main(argv + ["--resume"])
        self.assertEqual(code, 0, err.getvalue())
        self.assertNotIn("not implemented", err.getvalue())
        execute.assert_called_once_with(resume = True)
        for argv, fragment, expected in (
            (["run", "--suite", "diagnostic", "--split", "heldout", "--config", str(path)], "no completed freeze", 1),
            (["run", "--suite", "longmemeval", "--split", "dev", "--config", str(path)], "Day 4", 2),
            (["run", "--suite", "diagnostic", "--split", "dev", "--context", "full", "--config", str(path)], "heldout only", 2),
        ):
            with self.subTest(argv = argv):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    self.assertEqual(runner.main(argv), expected)
                self.assertIn(fragment, err.getvalue())


# --- freeze (Task 5) -----------------------------------------------------------------------------

FREEZE_COMMIT = "f" * 40


def _frozen_environment(root: Path, *, split_files: int = 0) -> tuple[dict, runner.Config, list[Path]]:
    """A finished development phase on disk, as the notebook leaves it before freeze: generated
    data, every tuning step and the confirmation recorded (local and Drive), a projection that
    fits, a Full fit, clean preflight records whose llama-server ``-m`` sits in a fake Hugging Face
    snapshot of the pinned revision, and a clean environment.json."""
    raw, config = _dev_environment(root)
    winners = {step: getattr(config.tuning, step)[0] for step in runner.TUNING_ORDER}
    common = {"generation": runner._generation_id(config), "config_hash": config_hash(config)}
    for step in runner.TUNING_ORDER:
        runner._write_record(config, f"{runner.TUNING_DIR}/{step}.json", {"step": step, "winner": winners[step], **common})
    checkpoints = {f"{c.case_id}/{context}": {"observed": 3, "below_min": False}
                   for c in runner.read_diagnostic_cases(config, "dev") for context in runner.CONSTRAINED}
    runner._write_record(config, runner.CONFIRMATION_NAME, {
        "choice": winners, "native_checkpoints": checkpoints, "invalid_protocol": [], **common})
    runner._write_record(config, runner.PROJECTION_NAME, {
        "fits": True, "heldout_policies": list(config.policies),
        "matrix": runner.heldout_matrix(runner.heldout_shape(config), config.policies),
        "cuts": [], "projected_hours": 5.0, "remaining_s": 25000.0, "ceiling_hours": 8.0, **common,
    })
    snapshot = root / "hf" / "models--unsloth--Qwen3.8-27B-GGUF" / "snapshots" / SMOKE_REVISION / "UD-Q4_K_XL"
    snapshot.mkdir(parents = True)
    if split_files:
        files = [snapshot / f"m-{i:05d}-of-{split_files:05d}.gguf" for i in range(1, split_files + 1)]
    else:
        files = [snapshot / "m.gguf"]
    for index, path in enumerate(files):
        path.write_bytes(b"GGUF fake weights " + bytes([index]) * 3000)
    for context in runner.CONSTRAINED:
        size = config.contexts[context].context_length
        cmd = ["llama-server", "--no-context-shift", "--parallel", "1", "-c", str(size), "-m", str(files[0])]
        (config.experiment_dir / "preflight" / f"{context}.json").write_text(json.dumps({
            "problems": [], "load_seconds": 30.0, "status": {"llama_cpp_installed_tag": "b12858"},
            "llama_server_cmdlines": [cmd],
        }))
    pins = {"pinned_release": "b12858-mix-86f7dbf", "installed_tag": "b12858", "problems": []}
    gpu = {"inventory": [{"name": "NVIDIA L4", "compute_capability": "8.9", "driver_version": "580"}], "problems": []}
    (config.experiment_dir / "environment.json").write_text(
        json.dumps({"llama_cpp": {"constrained_a": pins, "constrained_b": pins}, "gpu": gpu}))
    return raw, config, files


class FreezeBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.raw, self.config, self.model_files = _frozen_environment(self.root)
        # The harness checkout counts as clean unless a test says otherwise (R57).
        self.git_status = mock.patch.object(runner, "_harness_porcelain", return_value = "")
        self.git_status.start()
        self.addCleanup(self.git_status.stop)

    def edit_confirmation(self, **changes):
        drive = self.config.durable_root / self.config.experiment_id
        for side in (self.config.experiment_dir, drive):
            path = side / runner.CONFIRMATION_NAME
            record = json.loads(path.read_text())
            for key, value in changes.items():
                if key == "observed":
                    for cell, count in value.items():
                        record["native_checkpoints"][cell]["observed"] = count
                else:
                    record[key] = value
            path.write_text(json.dumps(record))

    def freeze(self, config = None, **kw) -> dict:
        return runner.freeze(config or self.config, commit = kw.pop("commit", FREEZE_COMMIT), **kw)

    def sides(self, config = None) -> list[Path]:
        config = config or self.config
        return [config.experiment_dir / "freeze", config.durable_root / config.experiment_id / "freeze"]

    def frozen(self) -> dict:
        return json.loads((self.sides()[0] / "freeze.json").read_text())

    def check(self, config = None, commit = FREEZE_COMMIT) -> list[str]:
        return runner.check_freeze(config or self.config, commit = commit)


class FreezeTests(FreezeBase):
    def test_freeze_refuses_incomplete_tuning(self):
        config = self.config
        drive = config.durable_root / config.experiment_id
        cases = [
            ("a tuning step", f"{runner.TUNING_DIR}/{runner.TUNING_ORDER[-1]}.json", "both", runner.TUNING_ORDER[-1]),
            ("the confirmation pass", runner.CONFIRMATION_NAME, "both", "confirmation"),
            ("a tuning step's Drive copy", f"{runner.TUNING_DIR}/{runner.TUNING_ORDER[0]}.json", "drive", "durable"),
            ("the confirmation's Drive copy", runner.CONFIRMATION_NAME, "drive", "durable"),
            ("full_fit.json", runner.FULL_FIT_NAME, "both", runner.FULL_FIT_NAME),
            ("projection.json", runner.PROJECTION_NAME, "both", runner.PROJECTION_NAME),
        ]
        for label, name, where, fragment in cases:
            with self.subTest(missing = label):
                moved = []
                for side in ([config.experiment_dir, drive] if where == "both" else [drive]):
                    path = side / name
                    moved.append((path, path.read_bytes()))
                    path.unlink()
                with self.assertRaises(runner.FreezeRefused) as caught:
                    self.freeze()
                self.assertIn(fragment, str(caught.exception))
                for side in self.sides():
                    self.assertFalse((side / "freeze.json").exists())
                    self.assertFalse((side / "complete.json").exists())
                for path, data in moved:
                    path.write_bytes(data)

        def rewrite(name, **changes):
            for side in (config.experiment_dir, drive):
                record = json.loads((side / name).read_text())
                record.update(changes)
                (side / name).write_text(json.dumps(record))

        # A record from another generation or config, a confirmation at other winners, and (R54) a
        # projection that does not fit even after its cuts all refuse.
        refusals = [
            (f"{runner.TUNING_DIR}/{runner.TUNING_ORDER[1]}.json", {"config_hash": "0" * 64}, "config_hash"),
            (runner.CONFIRMATION_NAME, {"generation": "other"}, "generation"),
            (runner.CONFIRMATION_NAME, {"choice": {"trim_k": "half_evictable"}}, "winners"),
            (runner.PROJECTION_NAME, {"fits": False, "cuts": [{"cut": "mask", "reason": "over"}]}, "fit"),
        ]
        for name, changes, fragment in refusals:
            with self.subTest(record = name, changes = changes):
                saved = (config.experiment_dir / name).read_bytes()
                rewrite(name, **changes)
                with self.assertRaises(runner.FreezeRefused) as caught:
                    self.freeze()
                self.assertIn(fragment, str(caught.exception))
                for side in (config.experiment_dir, drive):
                    (side / name).write_bytes(saved)
        self.assertEqual(self.freeze()["status"], "written")

    def test_freeze_records_model_file_sha256(self):
        result = self.freeze()
        frozen = self.frozen()
        files = frozen["pins"]["model"]["files"]
        self.assertEqual(files, [{
            "name": "m.gguf", "bytes": self.model_files[0].stat().st_size,
            "sha256": hashlib.sha256(self.model_files[0].read_bytes()).hexdigest(),
        }])
        self.assertEqual(frozen["pins"]["model"]["revision"], SMOKE_REVISION)
        self.assertEqual(result["model_paths"], [str(self.model_files[0])])
        # Streamed in chunks: the weights are never read into memory whole.
        with mock.patch.object(Path, "read_bytes", side_effect = AssertionError("read whole")):
            self.assertEqual(runner.model_file_digests(self.model_files), files)

    def test_freeze_hashes_every_split_gguf_file_and_refuses_a_missing_part(self):
        root = self.root / "split"
        root.mkdir()
        _, config, files = _frozen_environment(root, split_files = 3)
        self.freeze(config)
        names = [f["name"] for f in json.loads((self.sides(config)[0] / "freeze.json").read_text())["pins"]["model"]["files"]]
        self.assertEqual(names, [p.name for p in files])
        files[2].unlink()
        self.assertTrue(any("pins.model" in p for p in self.check(config)))

    def test_freeze_refuses_a_model_outside_the_pinned_snapshot(self):
        for context in runner.CONSTRAINED:
            path = self.config.experiment_dir / "preflight" / f"{context}.json"
            record = json.loads(path.read_text())
            record["llama_server_cmdlines"][0][-1] = str(self.root / "elsewhere" / "m.gguf")
            path.write_text(json.dumps(record))
        with self.assertRaises(runner.FreezeRefused) as caught:
            self.freeze()
        self.assertIn("snapshot", str(caught.exception))

    def test_freeze_records_data_checkers_policies_pins_rule_and_scope(self):
        self.freeze()
        frozen = self.frozen()
        config = self.config
        data = config.experiment_dir / "data"
        self.assertEqual(frozen["data"]["seed"], 3407)
        self.assertEqual(frozen["data"]["target_tokens"], 13500)
        self.assertEqual(frozen["data"]["sealed_answers_sha256"],
                         hashlib.sha256((data / "answers.sealed.jsonl").read_bytes()).hexdigest())
        for split in ("dev", "heldout"):
            listed = json.loads((data / "splits.json").read_text())["splits"][split]
            self.assertEqual(frozen["data"]["splits"][split], listed)
        self.assertEqual(frozen["checkers"]["checker_hash"], scoring.checker_hash())
        self.assertEqual(frozen["checkers"]["validity_source_sha256"], runner.validity_source_hash())
        policies = frozen["policies"]
        self.assertEqual(policies["winners"], {s: getattr(config.tuning, s)[0] for s in runner.TUNING_ORDER})
        prompts = runner.SUMMARY_PROMPT_PATH.read_text(), runner.SUMMARY_SHORTEN_PROMPT_PATH.read_text()
        self.assertEqual(policies["summary_policy_hash"], runner.policy_hash("summary", *prompts))
        self.assertIn("tool exchange", policies["mask_eligibility"]["rule"])
        self.assertEqual(policies["full"], {"included": True, "context_length": FAKE_FULL_WINDOW})
        pins = frozen["pins"]
        self.assertEqual(pins["llama_cpp_release"], "b12858-mix-86f7dbf")
        self.assertEqual(pins["llama_cpp_installed_tag"], "b12858")
        self.assertEqual(pins["gpus"], [{"name": "NVIDIA L4", "compute_capability": "8.9"}])
        self.assertEqual(pins["commit"], FREEZE_COMMIT)
        self.assertEqual(pins["requirements_lock_sha256"], hashlib.sha256(runner.REQUIREMENTS_LOCK_PATH.read_bytes()).hexdigest())
        self.assertEqual(pins["config_hash"], config_hash(config))
        self.assertIn("every policy", frozen["exclusion_rule"])
        self.assertEqual(frozen["scope"]["policies"], list(config.policies))
        self.assertEqual(frozen["scope"]["cuts"], [])
        done = json.loads((self.sides()[0] / "complete.json").read_text())
        self.assertEqual(done["files"]["freeze.json"], hashlib.sha256((self.sides()[0] / "freeze.json").read_bytes()).hexdigest())
        self.assertIn("frozen_at", done)
        self.assertEqual(self.check(), [])

    def test_frozen_scope_is_the_post_cut_matrix_with_reasons(self):
        drive = self.config.durable_root / self.config.experiment_id
        cut = {"cut": "mask", "order": 1, "reason": "projected 9 h exceeds the 7 h left"}
        for side in (self.config.experiment_dir, drive):
            record = json.loads((side / runner.PROJECTION_NAME).read_text())
            record.update(heldout_policies = ["native", "trim", "summary"], cuts = [cut])
            (side / runner.PROJECTION_NAME).write_text(json.dumps(record))
            fit = json.loads((side / runner.FULL_FIT_NAME).read_text())
            fit.update(fit = False, outcome = runner.full_fit_outcome(False, ["c1"]))
            (side / runner.FULL_FIT_NAME).write_text(json.dumps(fit))
        self.freeze()
        scope = self.frozen()["scope"]
        self.assertEqual(scope["policies"], ["native", "trim", "summary"])
        self.assertEqual(scope["cuts"], [cut])
        self.assertTrue(any("exceeds" in r for r in scope["reasons"]))
        self.assertTrue(any("Full dropped" in r for r in scope["reasons"]))
        self.assertEqual(self.frozen()["policies"]["full"], {"included": False, "context_length": None})

    def test_freeze_is_immutable(self):
        first = self.freeze()
        self.assertEqual(first["status"], "written")
        local, drive = self.sides()
        texts = [(side / name).read_bytes() for side in (local, drive) for name in ("freeze.json", "complete.json")]
        self.assertEqual(self.freeze()["status"], "unchanged")
        self.assertEqual(texts, [(side / name).read_bytes() for side in (local, drive) for name in ("freeze.json", "complete.json")])
        # A lost local copy (a new runtime) is restored from Drive unchanged.
        shutil.rmtree(local)
        self.assertEqual(self.freeze()["status"], "restored")
        self.assertEqual(texts, [(side / name).read_bytes() for side in (local, drive) for name in ("freeze.json", "complete.json")])
        # Different content refuses on either side, naming what differs, and changes nothing.
        for side in (local, drive):
            with self.subTest(side = str(side)):
                other = [s for s in (local, drive) if s != side][0]
                saved_other = {n: (other / n).read_bytes() for n in ("freeze.json", "complete.json")}
                shutil.rmtree(other)
                with self.assertRaises(runner.FreezeMismatch) as caught:
                    self.freeze(commit = "e" * 40)
                self.assertIn("pins.commit", str(caught.exception))
                self.assertFalse(other.exists() and (other / "complete.json").exists())
                other.mkdir(parents = True, exist_ok = True)
                for n, data in saved_other.items():
                    (other / n).write_bytes(data)
        self.assertEqual(texts, [(side / name).read_bytes() for side in (local, drive) for name in ("freeze.json", "complete.json")])
        # A freeze.json edited after the fact no longer verifies, so nothing trusts it.
        (local / "freeze.json").write_text("{}")
        with self.assertRaises(runner.FreezeMismatch):
            self.freeze()
        self.assertTrue(any("checksum" in p for p in self.check()))

    def test_freeze_refuses_dev_native_cells_below_min_checkpoints_unless_accepted(self):
        cells = sorted(json.loads((self.config.experiment_dir / runner.CONFIRMATION_NAME).read_text())["native_checkpoints"])
        self.edit_confirmation(observed = {cells[0]: 2, cells[1]: None})
        with self.assertRaises(runner.FreezeRefused) as caught:
            self.freeze()
        message = str(caught.exception)
        self.assertIn(f"{cells[0]}/native (2)", message)
        self.assertIn(f"{cells[1]}/native (None)", message)
        self.assertIn("--accept-below-min-checkpoints", message)
        for blank in ("", "   "):
            with self.subTest(reason = blank), self.assertRaises(runner.FreezeRefused) as caught:
                self.freeze(accept_below_min = blank)
            self.assertIn("non-blank", str(caught.exception))
        for side in self.sides():
            self.assertFalse((side / "freeze.json").exists())
        reason = "user, 2026-12-07: 4,096 reaches 2 checkpoints at 13,500 tokens; reported, not regenerated"
        self.freeze(accept_below_min = reason)
        checkpoints = self.frozen()["checkpoints"]
        self.assertEqual(checkpoints["accepted_below_min_reason"], reason)
        self.assertEqual(checkpoints["dev_native_below_min"], [
            {"cell": f"{cells[0]}/native", "observed": 2}, {"cell": f"{cells[1]}/native", "observed": None}])
        self.assertEqual(checkpoints["min_checkpoints"], 3)
        self.assertEqual(self.check(), [])
        # Through the CLI: a blank reason is refused, the recorded one is a no-op.
        path = self.root / "run.json"
        path.write_text(json.dumps(self.raw))
        with mock.patch.object(runner, "_checkout_commit", return_value = FREEZE_COMMIT):
            for value, code in (("  ", 1), (reason, 0)):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    self.assertEqual(runner.main(["freeze", "--config", str(path), "--accept-below-min-checkpoints", value]),
                                     code, err.getvalue())

    def test_freeze_refuses_invalid_protocol_cells_unless_accepted_with_a_reason(self):
        # R66 (amends R55(b)): refused without the flag (and the min-checkpoints flag is no substitute),
        # blank reasons refused, and with a reason the cells are recorded and excluded from the evidence.
        dev = "diag-dev-early_fact-user-early"
        bad = [f"confirmation:{dev}/constrained_a/trim", f"fixed:{dev}/constrained_b/full"]
        scores = [{"run": "confirmation", "case_id": dev, "context": "constrained_a", "policy": "trim",
                   "status": "invalid_protocol", "label": "not_applicable"},
                  {"run": "confirmation", "case_id": dev, "context": "constrained_b", "policy": "trim",
                   "status": "completed", "label": "correct"},
                  {"run": "fixed", "case_id": dev, "context": "constrained_b", "policy": "full",
                   "status": "invalid_protocol", "label": "not_applicable"}]
        self.edit_confirmation(invalid_protocol = bad, scores = scores)
        for kw in ({}, {"accept_below_min": "a reason"}):
            with self.subTest(**kw), self.assertRaises(runner.FreezeRefused) as caught:
                self.freeze(**kw)
            self.assertIn("invalid_protocol", str(caught.exception))
            self.assertIn(bad[0], str(caught.exception))
            self.assertIn("--accept-invalid-protocol", str(caught.exception))
        for blank in ("", "  "):
            with self.subTest(reason = blank), self.assertRaises(runner.FreezeRefused) as caught:
                self.freeze(accept_invalid = blank)
            self.assertIn("non-blank", str(caught.exception))
        for side in self.sides():
            self.assertFalse((side / "freeze.json").exists())
        reason = "user, 2026-12-07: one Full dev cell lost its capture to a Drive hiccup; accepted, reported"
        self.freeze(accept_invalid = reason)
        evidence = self.frozen()["dev_evidence"]
        self.assertEqual(evidence["accepted_invalid_protocol_reason"], reason)
        self.assertEqual(evidence["excluded_invalid_protocol"], sorted(bad))
        self.assertEqual(evidence["confirmation_accuracy"], {
            "trim": {"cells": 1, "attempted": 1, "correct": 1, "accuracy": 1.0}})  # the invalid cells are out
        self.assertEqual(self.check(), [])
        path = self.root / "run.json"
        path.write_text(json.dumps(self.raw))
        with mock.patch.object(runner, "_checkout_commit", return_value = FREEZE_COMMIT):
            for value, code in (("  ", 1), (reason, 0)):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    self.assertEqual(runner.main(["freeze", "--config", str(path), "--accept-invalid-protocol", value]),
                                     code, err.getvalue())

    def test_freeze_after_a_vm_recycle_restores_development_records_from_drive(self):
        # C1: between dev tuning and freeze the VM was recycled; only Drive kept the records. The
        # notebook re-runs preflight (its records and environment.json come back) and generate-diagnostics.
        config = self.config
        drive = config.durable_root / config.experiment_id
        keep = self.root / "kept"
        keep.mkdir()
        shutil.copytree(config.experiment_dir / "preflight", keep / "preflight")
        shutil.copy(config.experiment_dir / "environment.json", keep / "environment.json")
        shutil.rmtree(config.experiment_dir)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(runner.generate_diagnostics(config)["status"], "written")
        shutil.copytree(keep / "preflight", config.experiment_dir / "preflight")
        shutil.copy(keep / "environment.json", config.experiment_dir / "environment.json")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(self.freeze()["status"], "written")
        names = [f"{runner.TUNING_DIR}/{step}.json" for step in runner.TUNING_ORDER] + [
            runner.CONFIRMATION_NAME, runner.FULL_FIT_NAME, runner.PROJECTION_NAME]
        for name in names:
            self.assertEqual((config.experiment_dir / name).read_bytes(), (drive / name).read_bytes(), name)
        self.assertEqual(self.check(), [])
        # I1: the held-out session is a fresh runtime too; check_freeze and the held-out run read data/
        # restored from Drive (only the preflight records and environment.json are this session's own).
        shutil.rmtree(config.experiment_dir)
        shutil.copytree(keep / "preflight", config.experiment_dir / "preflight")
        shutil.copy(keep / "environment.json", config.experiment_dir / "environment.json")
        with redirect_stderr(io.StringIO()):
            self.assertEqual(self.check(), [])
            run = runner.HeldoutRun(config, None, capture_log = None)
        self.assertEqual(len(run.cases), 24)
        self.assertEqual(run.problems(), [])
        self.assertTrue((config.experiment_dir / "data" / "complete.json").is_file())

    def test_durable_record_messages_say_which_side_is_wrong(self):
        config = self.config
        drive = config.durable_root / config.experiment_id
        name = f"{runner.TUNING_DIR}/{runner.TUNING_ORDER[0]}.json"
        (config.experiment_dir / name).unlink()
        (drive / name).unlink()
        with self.assertRaises(runner.FreezeRefused) as caught:
            runner._durable_record(config, name, "tuning step trim_k")
        self.assertIn("recorded neither locally", str(caught.exception))
        runner._write_record(config, name, {"winner": "one_group"})
        (config.experiment_dir / name).write_text(json.dumps({"winner": "half_evictable"}))
        with self.assertRaises(runner.FreezeRefused) as caught:
            runner._durable_record(config, name, "tuning step trim_k")
        self.assertIn("differ", str(caught.exception))

    def test_freeze_refuses_dev_scores_from_other_checkers(self):
        # I3: a dev score row feeding a decision, scored under other checkers than now.
        dev = "diag-dev-early_fact-user-early"
        for run in (runner.FIXED_RUN, runner.candidate_run("trim_k", "one_group")):
            with self.subTest(run = run):
                scores = runner.dev_store(self.config, run).experiment_dir / "dev" / "scores.jsonl"
                scores.parent.mkdir(parents = True, exist_ok = True)
                row = {"case_id": dev, "context": "constrained_a", "policy": "native", "attempt": 1,
                       "label": "correct", "checker_hash": "0" * 64}
                scores.write_text(json.dumps(row) + "\n")
                with self.assertRaises(runner.FreezeRefused) as caught:
                    self.freeze()
                self.assertIn("--rescore", str(caught.exception))
                self.assertIn(f"{run}:{dev}/constrained_a/native", str(caught.exception))
                scores.write_text(json.dumps({**row, "checker_hash": scoring.checker_hash()}) + "\n")
        self.assertEqual(self.freeze()["status"], "written")

    def test_freeze_refuses_a_projection_made_against_another_budget(self):
        drive = self.config.durable_root / self.config.experiment_id
        for side in (self.config.experiment_dir, drive):
            path = side / runner.PROJECTION_NAME
            path.write_text(json.dumps({**json.loads(path.read_text()), "ceiling_hours": 14.0}))
        with self.assertRaises(runner.FreezeRefused) as caught:
            self.freeze()
        self.assertIn("--reproject", str(caught.exception))
        self.assertIn("14.0", str(caught.exception))

    def test_freeze_refuses_a_full_fit_configuration_error(self):
        runner._write_record(self.config, runner.FULL_FIT_NAME, {
            "fit": False, "config_problems": ["-c: expected 32768, got '4096'"],
            "outcome": runner.full_fit_outcome(False, [], ["-c: expected 32768, got '4096'"])})
        with self.assertRaises(runner.FreezeRefused) as caught:
            self.freeze()
        self.assertIn("configuration problem", str(caught.exception))

    def test_freeze_and_check_refuse_uncommitted_harness_changes(self):
        for status, fragment in ((" M experiments/auto_compaction/runner.py\n", "uncommitted"),
                                 ("?? experiments/auto_compaction/new.py\n", "new.py"), (None, "git status")):
            with self.subTest(status = status), mock.patch.object(runner, "_harness_porcelain", return_value = status):
                with self.assertRaises(runner.FreezeRefused) as caught:
                    self.freeze()
                self.assertIn(fragment, str(caught.exception))
        self.freeze()
        with mock.patch.object(runner, "_harness_porcelain", return_value = " M experiments/auto_compaction/scoring.py\n"):
            problems = self.check()
        self.assertTrue(any(p.startswith("pins.commit") and "scoring.py" in p for p in problems), problems)
        self.assertEqual(self.check(), [])

    def test_harness_status_runs_git_on_the_harness_directory(self):
        self.git_status.stop()
        run = mock.Mock(return_value = subprocess.CompletedProcess([], 0, stdout = "", stderr = ""))
        with mock.patch("subprocess.run", run):
            self.assertEqual(runner._harness_porcelain(), "")
        self.assertEqual(run.call_args.args[0], ["git", "status", "--porcelain", "--", "experiments/auto_compaction"])
        self.git_status.start()

    def test_freeze_refuses_a_model_path_with_dotdot(self):
        snapshot = self.model_files[0].parent
        sneaky = f"{snapshot}/../UD-Q4_K_XL/m.gguf"
        for context in runner.CONSTRAINED:
            path = self.config.experiment_dir / "preflight" / f"{context}.json"
            record = json.loads(path.read_text())
            record["llama_server_cmdlines"][0][-1] = sneaky
            path.write_text(json.dumps(record))
        with self.assertRaises(runner.FreezeRefused) as caught:
            self.freeze()
        self.assertIn("'..'", str(caught.exception))

    def test_freeze_cli(self):
        path = self.root / "run.json"
        path.write_text(json.dumps(self.raw))
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(runner, "_checkout_commit", return_value = FREEZE_COMMIT), \
                redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(runner.main(["freeze", "--config", str(path)]), 0, err.getvalue())
        self.assertIn("freeze", out.getvalue())
        self.assertNotIn("freeze", runner._LATER)
        with mock.patch.object(runner, "_checkout_commit", return_value = "e" * 40), \
                redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(runner.main(["freeze", "--config", str(path)]), 2)
        self.assertIn("pins.commit", err.getvalue())


class FreezeMismatchTests(FreezeBase):
    def setUp(self):
        super().setUp()
        self.freeze()
        patcher = mock.patch.object(runner, "_checkout_commit", return_value = FREEZE_COMMIT)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.path = self.root / "run.json"
        self.path.write_text(json.dumps(self.raw))
        self.undo: list = []
        self.addCleanup(self.restore)

    def restore(self):
        while self.undo:
            self.undo.pop()()

    def heldout(self, path = None, commit = FREEZE_COMMIT) -> tuple[int, str, mock.Mock]:
        client = mock.Mock(side_effect = AssertionError("must refuse before connecting to Studio"))
        err = io.StringIO()
        with mock.patch.object(runner, "_studio_client", client), \
                mock.patch.object(runner, "_checkout_commit", return_value = commit), \
                redirect_stdout(io.StringIO()), redirect_stderr(err):
            code = runner.main(["run", "--suite", "diagnostic", "--split", "heldout", "--config", str(path or self.path)])
        return code, err.getvalue(), client

    def edit_file(self, path: Path, text: str):
        saved = path.read_bytes()
        mode = path.stat().st_mode
        os.chmod(path, 0o644)
        path.write_text(text)
        self.undo.append(lambda: (os.chmod(path, 0o644), path.write_bytes(saved), os.chmod(path, mode)))

    def test_heldout_run_refuses_on_any_freeze_mismatch(self):
        self.assertEqual(self.check(), [])
        config = self.config
        data = config.experiment_dir / "data"
        drive = config.durable_root / config.experiment_id

        def heldout_case():
            lines = (data / "heldout" / "cases.jsonl").read_text().splitlines()
            row = json.loads(lines[0])
            row["probe"] += " (edited)"
            self.edit_file(data / "heldout" / "cases.jsonl", "\n".join([json.dumps(row)] + lines[1:]) + "\n")

        def sealed():
            self.edit_file(data / "answers.sealed.jsonl", (data / "answers.sealed.jsonl").read_text() + "\n")

        def winner():
            step = runner.TUNING_ORDER[0]
            for side in (config.experiment_dir, drive):
                path = side / runner.TUNING_DIR / f"{step}.json"
                record = json.loads(path.read_text())
                record["winner"] = getattr(config.tuning, step)[1]
                self.edit_file(path, json.dumps(record))

        def projection():
            for side in (config.experiment_dir, drive):
                path = side / runner.PROJECTION_NAME
                record = json.loads(path.read_text())
                record.update(heldout_policies = ["native"], cuts = [{"cut": "mask", "reason": "later"}])
                self.edit_file(path, json.dumps(record))

        def full_window():
            for side in (config.experiment_dir, drive):
                path = side / runner.FULL_FIT_NAME
                record = json.loads(path.read_text())
                record["context_length"] = FAKE_FULL_WINDOW * 2
                self.edit_file(path, json.dumps(record))

        def environment(**gpu):
            def edit():
                path = config.experiment_dir / "environment.json"
                env = json.loads(path.read_text())
                if "release" in gpu:
                    for entry in env["llama_cpp"].values():
                        entry["pinned_release"] = gpu["release"]
                else:
                    env["gpu"]["inventory"][0].update(gpu)
                self.edit_file(path, json.dumps(env))
            return edit

        def installed_tag():
            for context in runner.CONSTRAINED:
                path = config.experiment_dir / "preflight" / f"{context}.json"
                record = json.loads(path.read_text())
                record["status"]["llama_cpp_installed_tag"] = "b13000"
                self.edit_file(path, json.dumps(record))

        def model_file():
            self.edit_file(self.model_files[0], "GGUF other weights")

        def patched(target, name, value):
            def edit():
                patcher = mock.patch.object(target, name, value)
                patcher.start()
                self.undo.append(patcher.stop)
            return edit

        def prompt_file(name):
            def edit():
                path = self.root / f"{name}.txt"
                path.write_text(getattr(runner, name).read_text() + "\nedited {allocation}")
                patched(runner, name, path)()
            return edit

        lock = self.root / "requirements.lock.txt"
        lock.write_text(runner.REQUIREMENTS_LOCK_PATH.read_text() + "extra==1.0\n")
        real_source = runner.inspect.getsource
        edited_source = lambda obj: real_source(obj) + ("\n# edited" if obj is runner.cell_validity else "")

        def other_config(section, key, value):
            raw = copy.deepcopy(self.raw)
            raw[section][key] = value
            return raw

        # (what changes, how, the freeze.json field the refusal must name, a config to run with)
        cases = [
            ("held-out case", heldout_case, "data.splits.heldout", None),
            ("data file", heldout_case, "data.files.heldout/cases.jsonl", None),
            ("sealed answers", sealed, "data.sealed_answers_sha256", None),
            ("generator target_tokens", None, "data.target_tokens", other_config("diagnostics", "target_tokens", 14000)),
            ("generator seed", None, "data.seed", other_config("diagnostics", "seed", 1)),
            ("min_checkpoints", None, "diagnostics.min_checkpoints", other_config("diagnostics", "min_checkpoints", 2)),
            ("gpu_hours_budget", None, "diagnostics.gpu_hours_budget", other_config("diagnostics", "gpu_hours_budget", 9)),
            ("checker", patched(runner.scoring, "checker_hash", lambda: "0" * 64), "checkers.checker_hash", None),
            ("validity source", patched(runner.inspect, "getsource", edited_source), "checkers.validity_source_sha256", None),
            ("summary prompt", prompt_file("SUMMARY_PROMPT_PATH"), "policies.summary_policy_hash", None),
            ("shorten prompt", prompt_file("SUMMARY_SHORTEN_PROMPT_PATH"), "policies.summary_policy_hash", None),
            ("tuning winner", winner, "policies.winners", None),
            ("Full window", full_window, "policies.full.context_length", None),
            ("scope", projection, "scope.policies", None),
            ("config", None, "pins.config_hash", other_config("studio", "port", 8899)),
            ("model file", model_file, "pins.model.files.m.gguf.sha256", None),
            ("llama.cpp release", environment(release = "b12966-mix-0000000"), "pins.llama_cpp_release", None),
            ("llama.cpp installed tag", installed_tag, "pins.llama_cpp_installed_tag", None),
            ("GPU", environment(name = "NVIDIA A100-SXM4-40GB"), "pins.gpus", None),
            ("GPU capability", environment(compute_capability = "8.0"), "pins.gpus", None),
            ("commit", patched(runner, "_checkout_commit", lambda: "e" * 40), "pins.commit", None),
            ("requirements lock", patched(runner, "REQUIREMENTS_LOCK_PATH", lock), "pins.requirements_lock_sha256", None),
        ]
        for label, edit, field, raw in cases:
            with self.subTest(changed = label):
                if edit is not None:
                    edit()
                path, run_config = self.path, self.config
                if raw is not None:
                    path = self.root / "other.json"
                    path.write_text(json.dumps(raw))
                    run_config = validate_config(raw)
                commit = runner._checkout_commit()
                problems = runner.check_freeze(run_config, commit = commit)
                self.assertTrue(any(p.startswith(field) for p in problems), (field, problems))
                code, err, client = self.heldout(path, commit = commit)
                self.assertEqual(code, 1, err)
                self.assertIn(field, err)
                self.assertIn("before loading", err)
                client.assert_not_called()
                self.restore()
                self.assertEqual(self.check(), [], f"{label} was not undone")

    def test_check_freeze_recomputes_the_model_sha256_once_per_invocation(self):
        digest = mock.Mock(wraps = runner._sha256_file)
        with mock.patch.object(runner, "_sha256_file", digest):
            self.assertEqual(self.check(), [])
        model_reads = [c for c in digest.call_args_list if Path(c.args[0]) == self.model_files[0]]
        self.assertEqual(len(model_reads), 1)

    def test_heldout_run_refuses_without_a_completed_freeze(self):
        for side in self.sides():
            (side / "complete.json").unlink()
        problems = self.check()
        self.assertTrue(any("no completed freeze" in p for p in problems), problems)
        code, err, client = self.heldout()
        self.assertEqual(code, 1)
        client.assert_not_called()

    def test_heldout_run_passes_the_check_then_refuses_unverified_capture_hooks(self):
        log = self.config.experiment_dir / "captured_payloads.jsonl"
        log.touch()  # a bare capture log file is not a verified hook (R52)
        code, err, client = self.heldout()
        self.assertEqual(code, 1, err)
        self.assertIn("freeze verified", err)
        self.assertIn("no capture-hook marker", err)
        client.assert_not_called()

    def test_validity_source_hash_changes_when_a_validity_function_changes(self):
        before = runner.validity_source_hash()
        self.assertEqual(before, runner.validity_source_hash())
        real = runner.inspect.getsource
        for function in (runner.cell_validity, runner._summary_problems, runner.DiagnosticRun._finish):
            with self.subTest(function = function.__qualname__):
                with mock.patch.object(runner.inspect, "getsource",
                                       lambda obj, f = function: real(obj) + ("#" if obj is f else "")):
                    self.assertNotEqual(runner.validity_source_hash(), before)


# --- held-out run (Task 6) -----------------------------------------------------------------------


class HeldoutMatrixTests(unittest.TestCase):
    """The registered held-out matrix, on the real generated held-out cases."""

    @classmethod
    def setUpClass(cls):
        cls.cases = diagnostic_cases(3407, "heldout")[0]
        cls.tools = sorted(c.case_id for c in cls.cases if runner.has_tool_exchange(c))

    def cells(self, policies = runner.POLICIES, mask_cases = None):
        return runner.heldout_cells(self.cases, policies = policies,
                                    mask_cases = self.tools if mask_cases is None else mask_cases)

    def test_heldout_matrix_counts(self):
        self.assertEqual(len(self.cases), 24)
        cells = self.cells()
        count = lambda policy, context = None: sum(1 for c in cells if c[2] == policy and context in (None, c[1]))
        for policy in ("native", "trim", "summary"):
            for context in runner.CONSTRAINED:
                self.assertEqual(count(policy, context), 24, (policy, context))
        self.assertEqual(sum(count(p) for p in ("native", "trim", "summary")), 144)
        self.assertEqual(count("mask"), 2 * len(self.tools))
        self.assertEqual(len(self.tools), 8)  # 4 oversized_tool + 4 tool-sourced non_user variants
        self.assertEqual(count("full"), 48)  # registered at both sizes ...
        by_id = {c.case_id: c for c in self.cases}
        plan = runner.plan_full_runs([(by_id[c[0]], c[1]) for c in cells if c[2] == "full"])
        ran = [p for p in plan if p["run"]]
        reused = [p for p in plan if not p["run"]]
        self.assertEqual(len(ran), 16 + 2 * 8)  # ... one run per tool-free case, one per size per tool case
        self.assertEqual(len(reused), 16)
        self.assertTrue(all(p["reused_from"] == "constrained_a" and p["context"] == "constrained_b" for p in reused))
        self.assertFalse({p["case_id"] for p in reused} & set(self.tools))
        self.assertEqual(len(cells), 144 + 16 + 48)
        shape = [(c.case_id, runner.has_tool_exchange(c)) for c in self.cases]
        matrix = runner.heldout_matrix(shape, runner.POLICIES)
        self.assertEqual(matrix["full/full"], len(ran))
        for key, n in matrix.items():
            if key != "full/full":
                policy, context = key.split("/")
                self.assertEqual(count(policy, context), n, key)
        without_mask = self.cells(policies = ["native", "trim", "summary", "full"])
        self.assertFalse([c for c in without_mask if c[2] == "mask"])

    def test_mask_only_on_tool_cases(self):
        cells = self.cells()
        masked = {c[0] for c in cells if c[2] == "mask"}
        self.assertEqual(masked, set(self.tools))
        oversized = {c.case_id for c in self.cases if "oversized_tool" in c.tags}
        self.assertEqual(len(oversized), 4)
        self.assertLessEqual(oversized, masked)
        # The frozen list decides, never the tags (R35): a tag alone adds nothing.
        retagged = [dataclasses.replace(c, tags = (*c.tags, "tool")) for c in self.cases]
        self.assertEqual({c[0] for c in runner.heldout_cells(retagged, policies = ["mask"], mask_cases = self.tools)},
                         set(self.tools))
        self.assertEqual(runner.heldout_cells(self.cases, policies = ["mask"], mask_cases = []), [])


def _flaky_replay(flaky: dict):
    """CellRunner._replay that raises (an infrastructure failure, after the cell's count calls)
    for the cells in ``flaky`` while their remaining failure count is positive."""
    real = runner.CellRunner._replay

    def replay(self, case, ctx, policy, *args):
        key = (case.case_id, ctx.name, policy)
        if flaky.get(key, 0) > 0:
            flaky[key] -= 1
            raise RuntimeError("Studio connection reset by peer")
        return real(self, case, ctx, policy, *args)

    return replay


class HeldoutRunTests(unittest.TestCase):
    """The whole frozen held-out matrix on the fakes, once per class: a freeze, then ``run --split
    heldout`` for constrained A, constrained B and Full, then plain --resume runs and finally one
    with --give-up (the user's decision, R62). One Native cell and one Full cell keep failing (retried
    without --give-up even past MAX_INCOMPLETE_ATTEMPTS, given up only by the --give-up run) and one
    Native cell fails once (retried as a new attempt).
    Scoring is attempted (and must refuse) while cells are pending, and only at the end succeeds."""

    PERMANENT = ("diag-heldout-correction-user-early", "constrained_b", "native")
    ONCE = ("diag-heldout-early_fact-user-late", "constrained_a", "native")
    FULL = ("diag-heldout-abstention-late-same_entity", "constrained_a", "full")  # tool-free: reused at B

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        cls.raw, cls.config, _ = _frozen_environment(cls.root)
        git = mock.patch.object(runner, "_harness_porcelain", return_value = "")
        commit = mock.patch.object(runner, "_checkout_commit", return_value = FREEZE_COMMIT)
        git.start(), commit.start()
        try:
            cls._run_fixture()
        finally:
            git.stop(), commit.stop()

    @classmethod
    def _run_fixture(cls):
        with redirect_stdout(io.StringIO()):
            cls.frozen_result = runner.freeze(cls.config, commit = FREEZE_COMMIT)
        cls.path = cls.root / "run.json"
        cls.path.write_text(json.dumps(cls.raw))
        cls.capture = cls.config.experiment_dir / "captured_payloads.jsonl"
        mark_hooks(cls.capture)
        cls.studio = FakeStudio(cls.capture)
        stuck = runner.MAX_INCOMPLETE_ATTEMPTS + 1  # fails on every visit before the --give-up run
        cls.flaky = {cls.PERMANENT: stuck, cls.ONCE: 1, cls.FULL: stuck}
        cls.registered = runner.heldout_cells(
            runner.read_diagnostic_cases(cls.config, "heldout"), policies = cls.config.policies,
            mask_cases = sorted(c.case_id for c in runner.read_diagnostic_cases(cls.config, "heldout")
                                if runner.has_tool_exchange(c)))
        cls.codes, cls.pending_scores, cls.errs = [], [], []
        never = mock.Mock(side_effect = AssertionError("run never scores or opens the sealed answers"))
        # The notebook's held-out A, B and Full cells, three plain --resume runs (the third is a 4th
        # visit of the stuck cells: still retried, never given up without the flag), then --give-up.
        invocations = [["--context", "constrained_a"], ["--context", "constrained_b"], ["--context", "full"],
                       [], [], [], ["--give-up"]]
        for extra in invocations:
            if extra == ["--give-up"]:
                cls.summary_before_give_up = json.loads(
                    (cls.config.experiment_dir / runner.HELDOUT_SUMMARY_NAME).read_text())
            err = io.StringIO()
            with mock.patch.object(runner, "_studio_client", return_value = cls.studio), \
                    mock.patch.object(runner, "running_llama_server_cmdlines",
                                      side_effect = lambda: FAKE_CMDLINE(cls.studio.context_length)), \
                    mock.patch.object(runner.CellRunner, "_replay", _flaky_replay(cls.flaky)), \
                    mock.patch.object(runner.scoring, "score_run", never), \
                    mock.patch.object(runner.scoring, "read_sealed_answers", never), \
                    mock.patch.object(runner, "check_answer", never), \
                    redirect_stdout(io.StringIO()), redirect_stderr(err):
                cls.codes.append(runner.main(["run", "--suite", "diagnostic", "--split", "heldout", "--resume",
                                              "--config", str(cls.path), "--capture-log", str(cls.capture)] + extra))
            cls.errs.append(err.getvalue())
            try:
                cls.score()
                cls.pending_scores.append(None)
            except RuntimeError as exc:
                cls.pending_scores.append(str(exc))
        cls.summary = json.loads((cls.config.experiment_dir / runner.HELDOUT_SUMMARY_NAME).read_text())

    @classmethod
    def score(cls):
        return scoring.score_run(cls.config.experiment_dir / "heldout", "heldout", cells = cls.registered,
                                 answers_path = cls.config.experiment_dir / "data" / "answers.sealed.jsonl")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def cell(self, cell) -> Path:
        return self.config.experiment_dir / "heldout" / "cases" / cell[0] / cell[1] / cell[2]

    def latest(self, cell) -> dict:
        return json.loads(sorted(self.cell(cell).glob("attempt-*"), key = lambda p: int(p.name[8:]))[-1]
                          .joinpath("result.json").read_text())

    def test_every_cell_gets_a_terminal_status(self):
        # A, B and Full each leave their flaky cell pending (exit 1). The next plain --resume retries
        # ONCE (now completes), PERMANENT and FULL (fail again); the next two fail those again, the
        # second of them at their 4th visit (no give-up without the flag); --give-up ends it: exit 0.
        self.assertEqual(self.codes, [1, 1, 1, 1, 1, 1, 0])
        self.assertEqual(len(self.registered), 144 + 16 + 48)
        for cell in self.registered:
            with self.subTest(cell = "/".join(cell)):
                attempts = sorted(self.cell(cell).glob("attempt-*"))
                self.assertTrue((attempts[-1] / "complete.json").exists())
                self.assertIn(self.latest(cell)["status"], runner.TERMINAL_STATUSES)
                validity = json.loads((attempts[-1] / runner.VALIDITY_NAME).read_text())
                self.assertTrue(validity["passed"] is True or self.latest(cell)["status"] in ("invalid_protocol", "interrupted"))
        self.assertTrue(self.summary["all_terminal"])
        self.assertEqual(self.summary["registered_cells"], len(self.registered))
        self.assertEqual(self.summary["terminal_cells"], len(self.registered))
        self.assertEqual(sum(self.summary["counts"]["by_status"].values()), len(self.registered))
        # Durable: every terminal attempt is on Drive, so a restart resumes and scores from there.
        drive = self.config.durable_root / self.config.experiment_id / "heldout" / "cases"
        self.assertEqual(len(list(drive.glob("*/*/*/attempt-*/complete.json"))),
                         len(list((self.config.experiment_dir / "heldout" / "cases").glob("*/*/*/attempt-*/complete.json"))))

    def test_a_cell_is_retried_then_given_up_as_interrupted(self):
        once = sorted(self.cell(self.ONCE).glob("attempt-*"))
        self.assertEqual([p.name for p in once], ["attempt-1", "attempt-2"])
        self.assertTrue((once[0] / "interrupted.json").exists())
        self.assertFalse((once[0] / "complete.json").exists())
        self.assertIn("connection reset", json.loads((once[0] / runner.INFRA_FAILURE_NAME).read_text())["error"])
        self.assertEqual(self.latest(self.ONCE)["status"], "completed")
        attempts = sorted(self.cell(self.PERMANENT).glob("attempt-*"))
        self.assertEqual(len(attempts), runner.MAX_INCOMPLETE_ATTEMPTS + 2)  # 4 failed visits, then the give-up
        for path in attempts[:-1]:
            self.assertFalse((path / "complete.json").exists())
            self.assertTrue((path / "interrupted.json").exists())
        result = self.latest(self.PERMANENT)
        self.assertEqual(result["status"], "interrupted")
        self.assertEqual([i["attempt"] for i in result["gave_up"]["incomplete_attempts"]], [1, 2, 3, 4])
        self.assertTrue(all("connection reset" in i["error"] for i in result["gave_up"]["incomplete_attempts"]))
        self.assertFalse((attempts[-1] / "calls.jsonl").exists())  # the give-up makes no call
        # The Full cell at B reuses the given-up A cell, so it keeps "interrupted" and says why (R32).
        reused = ("diag-heldout-abstention-late-same_entity", "constrained_b", "full")
        self.assertEqual((self.latest(reused)["status"], self.latest(reused)["reused_from"]), ("interrupted", "constrained_a"))
        interrupted = {i["cell"]: i["reason"] for i in self.summary["validity"]["interrupted"]}
        self.assertEqual(set(interrupted), {"/".join(c) for c in (self.PERMANENT, self.FULL, reused)})
        self.assertIn("given up", interrupted["/".join(self.PERMANENT)])
        self.assertIn("given up", interrupted["/".join(self.FULL)])
        self.assertIn("ended interrupted", interrupted["/".join(reused)])
        # Before the --give-up run the stuck cells were pending with their errors, eligible for it,
        # and the run printed each one's infrastructure errors.
        before = {p["cell"]: p for p in self.summary_before_give_up["pending"]}
        self.assertEqual(set(before), {"/".join(c) for c in (self.PERMANENT, self.FULL, reused)})
        stuck = before["/".join(self.PERMANENT)]
        self.assertTrue(stuck["give_up_eligible"])
        self.assertEqual(len(stuck["incomplete_attempts"]), 4)
        self.assertTrue(all("connection reset" in i["error"] for i in stuck["incomplete_attempts"]))
        self.assertIn("/".join(self.PERMANENT) + ":", self.errs[5])
        self.assertIn("connection reset", self.errs[5])
        self.assertIs(self.summary_before_give_up["gates"]["2_every_cell_terminal"]["met"], False)

    def test_score_run_waits_for_terminal_heldout(self):
        # After each of the first six runs a cell was pending, so scoring refused, naming it.
        for message in self.pending_scores[:6]:
            self.assertIsNotNone(message)
            self.assertIn("pending, not scoring", message)
        self.assertIn("/full: no attempt", self.pending_scores[1])  # B done, Full not yet run
        self.assertIn("abstention-late-same_entity/constrained_b/full: no attempt", self.pending_scores[4])
        for message in self.pending_scores[1:6]:
            self.assertIn("/".join(self.PERMANENT), message)
        for message in self.pending_scores[:3]:  # ONCE's attempt-1 alone (interrupted) is pending
            self.assertIn("/".join(self.ONCE) + ": attempt-1 has no complete.json", message)
        self.assertNotIn("/".join(self.ONCE), self.pending_scores[3])
        self.assertIsNone(self.pending_scores[6])  # every cell terminal: scoring went through
        rows = _read_scores(self.config.experiment_dir / "heldout" / "heldout" / "scores.jsonl")
        self.assertEqual(len(rows), len(self.registered))
        given_up = next(r for r in rows if (r["case_id"], r["context"], r["policy"]) == self.PERMANENT)
        self.assertEqual((given_up["label"], given_up["status"]), ("not_applicable", "interrupted"))
        with self.assertRaises(ValueError):  # the registered matrix is required for held-out (R42)
            scoring.score_run(self.config.experiment_dir / "heldout", "heldout")

    def test_mask_and_full_cells_follow_the_frozen_scope(self):
        cases = self.config.experiment_dir / "heldout" / "cases"
        frozen = json.loads((self.config.experiment_dir / "freeze" / "freeze.json").read_text())
        masked = {p.parents[1].name for p in cases.glob("*/*/mask")}
        self.assertEqual(masked, set(frozen["policies"]["mask_eligibility"]["heldout_cases"]))
        reused = self.summary["reused_full"]
        self.assertEqual(len(reused), 16)
        for key in reused:
            case_id, context, _ = key.split("/")
            self.assertEqual(context, "constrained_b")
            self.assertEqual(self.latest((case_id, context, "full"))["reused_from"], "constrained_a")
        # Tuned policies ran at the frozen winners, under the frozen attempt policy hashes.
        for policy in ("trim", "mask", "summary"):
            done = json.loads(next(cases.glob(f"*/*/{policy}/attempt-1/complete.json")).read_text())
            self.assertEqual(done["policy_hash"], frozen["policies"]["attempt_policy_hashes"][policy])

    def test_summary_records_the_task7_gate_evidence(self):
        s = self.summary
        freeze = s["freeze"]
        self.assertIsNotNone(freeze["first_call_at"])
        self.assertEqual(freeze["calls_without_timestamp"], 0)
        self.assertLess(freeze["frozen_at"], freeze["first_stage_started_at"])
        self.assertLess(freeze["frozen_at"], freeze["first_call_at"])
        self.assertIs(freeze["freeze_before_first_call"], True)
        self.assertEqual(freeze["commit"], FREEZE_COMMIT)
        natives = [c for c in self.registered if c[2] == "native"]
        self.assertEqual(set(s["native_checkpoints"]), {f"{c[0]}/{c[1]}" for c in natives})
        for cell, row in s["native_checkpoints"].items():
            self.assertEqual(row["below_min"], not isinstance(row["observed"], int) or row["observed"] < 3, cell)
        self.assertEqual(s["native_below_min"], sorted(k for k, v in s["native_checkpoints"].items() if v["below_min"]))
        self.assertIn("never regenerated", s["native_below_min_rule"])
        self.assertEqual(s["validity"]["unexplained"], [])
        self.assertEqual(s["validity"]["passed"] + len(s["validity"]["invalid_protocol"]) + len(s["validity"]["interrupted"]),
                         len(self.registered))
        for row in s["validity"]["invalid_protocol"]:
            self.assertTrue(row["failed"], row)
        for policy in ("native", "trim", "summary"):
            self.assertEqual(sum(s["counts"]["by_policy"][policy].values()), 48)
        self.assertEqual(sum(s["counts"]["by_policy"]["mask"].values()), 16)
        kinds = s["cost"]["by_call_kind"]
        self.assertIn("count", kinds)
        self.assertIn("final", kinds)
        self.assertEqual(kinds["count"]["prompt_tokens"], 0)  # tokenize-only, never priced
        self.assertEqual(s["cost"]["total"]["calls"], sum(k["calls"] for k in kinds.values()))
        self.assertEqual(s["cost"]["total"]["total_tokens"],
                         sum(k["prompt_tokens"] + k["completion_tokens"] for k in kinds.values()))
        self.assertTrue(all(f["kind"] == "native_search_no_room" for f in s["findings"]))
        self.assertIn("never scores", s["scoring"])
        drive = self.config.durable_root / self.config.experiment_id / runner.HELDOUT_SUMMARY_NAME
        self.assertEqual(json.loads(drive.read_text()), s)
        stages = _read_scores(self.config.experiment_dir / runner.HELDOUT_STAGES_NAME)
        self.assertEqual(sum(1 for r in stages if r.get("event") == "started"), 7)
        self.assertEqual(len(s["reused_full"]), 16)
        self.assertEqual(s["native_checkpoints"]["/".join(self.PERMANENT[:2])]["status"], "interrupted")
        # The Task 7 gate is not widened (R61): every cell is terminal and the freeze came first, but
        # the given-up cells fail gate 3 and the given-up Native cell fails gate 4, each with its reason.
        gates = s["gates"]
        self.assertIs(gates["1_freeze_before_first_call"]["met"], True)
        self.assertIs(gates["2_every_cell_terminal"]["met"], True)
        reused = ("diag-heldout-abstention-late-same_entity", "constrained_b", "full")
        three = {f["cell"]: f["reason"] for f in gates["3_validity_passes_or_invalid_protocol_reported"]["failing"]}
        self.assertEqual(set(three), {"/".join(c) for c in (self.PERMANENT, self.FULL, reused)})
        self.assertTrue(all(r.startswith("interrupted:") for r in three.values()), three)
        four = gates["4_native_checkpoints_recorded"]["failing"]
        self.assertEqual([f["cell"] for f in four], ["/".join(self.PERMANENT)])
        self.assertIn("status interrupted", four[0]["reason"])
        self.assertIs(s["gate_passed"], False)

    def test_without_resume_a_rerun_refuses_and_a_scope_mismatch_refuses(self):
        with mock.patch.object(runner, "_harness_porcelain", return_value = ""), \
                mock.patch.object(runner, "_checkout_commit", return_value = FREEZE_COMMIT):
            run = runner.HeldoutRun(self.config, self.studio, capture_log = self.capture,
                                    cmdlines = lambda: FAKE_CMDLINE(self.studio.context_length))
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                self.assertEqual(run.execute(only = "constrained_a", resume = False), 2)
            self.assertIn("--resume", err.getvalue())
            self.assertEqual(run.problems(), [])
            run.scope["mask_cases"] = run.scope["mask_cases"][1:]
            self.assertTrue(any("Mask-eligible" in p for p in run.problems()))


def _read_scores(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class Day3RecordTests(unittest.TestCase):
    """Ruling R52: preflight records reach Drive, and every preflight, calibration and Full-fit
    run counts against the Day 3 budget."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.raw, self.config, self.files = _frozen_environment(self.root)

    def test_preflight_records_are_durable_and_every_run_counts(self):
        config = self.config
        local = config.experiment_dir / "preflight"
        records = {name: json.loads((local / f"{name}.json").read_text()) for name in runner.CONSTRAINED}
        shutil.rmtree(local)
        for seconds in (30.0, 45.0):
            for name, record in records.items():
                runner.record_preflight(config, name, {**record, "load_seconds": seconds})
        drive = config.durable_root / config.experiment_id / "preflight"
        for name in runner.CONSTRAINED:
            self.assertEqual((drive / f"{name}.json").read_text(), (local / f"{name}.json").read_text())
        components, missing = runner.day3_other_seconds(config)
        self.assertEqual(components["preflight_constrained_a_s"], 75.0)
        self.assertEqual(components["preflight_constrained_b_s"], 75.0)
        self.assertNotIn("preflight_constrained_a", missing)
        # A runtime restart loses /content: the model path and the run history come from Drive.
        shutil.rmtree(local)
        shutil.rmtree(config.experiment_dir / "runs")
        self.assertEqual(runner.model_file_paths(config), self.files)
        self.assertEqual(runner.day3_other_seconds(config)[0]["preflight_constrained_b_s"], 75.0)

    def test_every_calibration_and_full_fit_run_counts(self):
        config = self.config
        studio = FakeStudio(self.root / "captures.jsonl")
        ticks = iter(range(0, 10 ** 9, 50))
        with mock.patch.object(runner.time, "monotonic", side_effect = lambda: float(next(ticks))):
            runner.calibrate_diagnostics(config, studio)
            runner.calibrate_diagnostics(config, studio)
        history = config.durable_root / config.experiment_id / runner.CALIBRATION_RUNS_NAME
        runs = [json.loads(line)["elapsed_s"] for line in history.read_text().splitlines()]
        self.assertEqual(len(runs), 2)
        last = json.loads((config.experiment_dir / "calibration.json").read_text())["elapsed_s"]
        self.assertEqual(runs[-1], last)
        components, _ = runner.day3_other_seconds(config)
        self.assertEqual(components["calibrate_s"], sum(runs))  # both runs, not only the last
        self.assertGreater(components["calibrate_s"], last)
        runner._append_stage(config, {"elapsed_s": 50.0}, runner.FULL_FIT_RUNS_NAME)
        runner._append_stage(config, {"elapsed_s": 70.0}, runner.FULL_FIT_RUNS_NAME)
        self.assertEqual(runner.day3_other_seconds(config)[0]["full_fit_s"], 120.0)
