"""Config validation and CLI skeleton. Pure: no Studio, model or network."""

import copy
import dataclasses
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from experiments.auto_compaction import runner
from experiments.auto_compaction.datasets import Case, smoke_cases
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

    def test_later_day_commands_exist_but_refuse_to_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_config(tmp, sample_config())
            for command in ("generate-diagnostics", "smoke", "freeze"):
                with self.subTest(command = command):
                    code, _, err = self.run_cli(command, "--config", path)
                    self.assertEqual(code, 2)
                    self.assertIn("not implemented", err)

    def test_shipped_yaml_config_validates_when_pyyaml_is_available(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML is not installed here; Colab has it")
        config = runner.load_config(REPO_ROOT / "experiments/auto_compaction/configs/run.yaml")
        self.assertEqual(config.contexts["constrained_a"].prompt_budget, 1536)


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
            source = source, count_text = words, runtime = self.config.runtime, summary_prompt = "Summarize.",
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

    def test_unknown_usage_is_recorded_as_unknown_not_zero(self):
        attempt = self.store.begin("case-a", "constrained_a", "trim", **self.hashes)
        attempt.log_call(_record(usage = None))
        attempt.log_call(_record(usage = "unknown"))
        rows = [json.loads(l) for l in (attempt.dir / "calls.jsonl").read_text().splitlines()]
        for row in rows:
            self.assertEqual(row["usage"], "unknown")
            self.assertTrue(row["usage_unknown_reason"])

    def test_durable_copy_verified_before_completion(self):
        durable = self.root / "drive"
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
        path = write_manifest(self.config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        data = json.loads(path.read_text())
        self.assertEqual(path, self.config.experiment_dir / "manifest.json")
        self.assertEqual(data["llama_cpp_installed_tag"], "b123")
        self.assertEqual(data["commit"], "abc")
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
        path = write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        durable = self.root / "drive" / config.experiment_id / "manifest.json"
        self.assertTrue(durable.exists())
        before = path.stat().st_mtime_ns
        write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "h"})
        self.assertEqual(path.stat().st_mtime_ns, before)
        write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"d": "h2"})
        self.assertEqual(json.loads(durable.read_text())["cases"], {"c": "h", "d": "h2"})
        with self.assertRaisesRegex(ValueError, "commit"):
            write_manifest(config, commit = "zzz", preflight_dir = pre, cases = {})
        with self.assertRaisesRegex(ValueError, "cases.c"):
            write_manifest(config, commit = "abc", preflight_dir = pre, cases = {"c": "changed"})

    def test_config_hash_ignores_locations(self):
        a, _ = self._durable_store("one")
        b, _ = self._durable_store("two")
        self.assertEqual(config_hash(a), config_hash(b))

    def test_originals_are_saved_outside_studio_home(self):
        from experiments.auto_compaction.policies import CappedText

        path = self.store.save_originals("case-a", {"t1": CappedText("full", True, 9, 4, 5)})
        self.assertEqual(path, self.config.experiment_dir / "originals" / "case-a.json")
        self.assertEqual(json.loads(path.read_text())["t1"]["original_tokens"], 9)


if __name__ == "__main__":
    unittest.main()
