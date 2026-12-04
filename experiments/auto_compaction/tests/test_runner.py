"""Config validation and CLI skeleton. Pure: no Studio, model or network."""

import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path, PurePosixPath

from experiments.auto_compaction import runner
from experiments.auto_compaction.runner import ConfigError, studio_prompt_budget, validate_config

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



# --- Day 2: append-only logs, atomic results and durable per-case saves -----------------

DATA_HASH = "a" * 64
CONFIG_HASH = "b" * 64
KEY = runner.CaseKey("smoke", "dev", "case-1", "trim", "constrained_a")
OTHER_KEY = runner.CaseKey("smoke", "dev", "case-2", "trim", "constrained_a")


def make_store(tmp, *, data_hash = DATA_HASH, config_hash = CONFIG_HASH, **kw):
    (Path(tmp) / "drive" / "exp").mkdir(parents = True, exist_ok = True)  # check_durable_root's folder
    return runner.CaseStore(
        Path(tmp) / "local" / "cases",
        Path(tmp) / "drive" / "exp" / "cases",
        data_hash = data_hash,
        config_hash = config_hash,
        **kw,
    )


def durable_attempt(tmp, key, number) -> Path:
    return Path(tmp) / "drive" / "exp" / "cases" / key.relpath / f"attempt-{number}"


def finish_completed(store, key = KEY):
    attempt = store.begin(key)
    attempt.log_call({"purpose": "answer", "prompt_tokens": 10})
    attempt.write_result({"status": "completed", "prediction": "x"})
    return attempt, attempt.finish("completed")


class ArtifactFileTests(unittest.TestCase):
    def test_append_jsonl_adds_one_line_per_record_and_keeps_earlier_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calls.jsonl"
            runner.append_jsonl(path, {"n": 1})
            runner.append_jsonl(path, {"n": 2, "text": "two\nlines"})
            lines = path.read_text(encoding = "utf-8").splitlines()
            self.assertEqual([json.loads(line) for line in lines], [{"n": 1}, {"n": 2, "text": "two\nlines"}])

    def test_append_jsonl_refuses_values_json_cannot_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calls.jsonl"
            with self.assertRaises(ValueError):
                runner.append_jsonl(path, {"rate": float("nan")})
            self.assertFalse(path.exists())

    def test_write_json_atomic_replaces_the_whole_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            runner.write_json_atomic(path, {"status": "running", "long": "x" * 100})
            runner.write_json_atomic(path, {"status": "completed"})
            self.assertEqual(json.loads(path.read_text(encoding = "utf-8")), {"status": "completed"})
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["result.json"])

    def test_write_json_atomic_keeps_the_old_file_when_serialization_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            runner.write_json_atomic(path, {"status": "running"})
            with self.assertRaises(TypeError):
                runner.write_json_atomic(path, {"status": {1, 2}})
            self.assertEqual(json.loads(path.read_text(encoding = "utf-8")), {"status": "running"})
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["result.json"])

    def test_sha256_json_ignores_key_order(self):
        self.assertEqual(runner.sha256_json({"a": 1, "b": [1, 2]}), runner.sha256_json({"b": [1, 2], "a": 1}))
        self.assertNotEqual(runner.sha256_json({"a": 1}), runner.sha256_json({"a": 2}))
        self.assertRegex(runner.sha256_json({}), r"^[0-9a-f]{64}$")


class CaseKeyTests(unittest.TestCase):
    def test_lays_cases_out_by_suite_split_case_policy_and_context(self):
        self.assertEqual(KEY.relpath, PurePosixPath("smoke/dev/case-1/trim/constrained_a"))

    def test_rejects_parts_that_could_escape_or_mislabel_the_layout(self):
        good = dict(suite = "smoke", split = "dev", case_id = "c1", policy = "trim", context = "full")
        for field, bad in [
            ("suite", "../x"),
            ("split", "a/b"),
            ("case_id", ""),
            ("case_id", ".hidden"),
            ("policy", "verbatim"),
            ("context", "constrained_c"),
        ]:
            with self.subTest(field = field, bad = bad), self.assertRaises(runner.ArtifactError):
                runner.CaseKey(**{**good, field: bad})


class CaseStoreTests(unittest.TestCase):
    def test_a_finished_case_is_complete_on_durable_storage_with_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            self.assertIsNone(store.completed(KEY))
            attempt, manifest = finish_completed(store)
            self.assertEqual(attempt.number, 1)
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(manifest["attempt"], 1)
            self.assertEqual((manifest["data_hash"], manifest["config_hash"]), (DATA_HASH, CONFIG_HASH))
            durable = durable_attempt(tmp, KEY, 1)
            self.assertEqual(sorted(manifest["files"]), ["attempt.json", "calls.jsonl", "result.json"])
            for name, digest in manifest["files"].items():
                self.assertEqual(runner.sha256_file(durable / name), digest)
                self.assertEqual(runner.sha256_file(attempt.local_dir / name), digest)
            self.assertEqual(json.loads((durable / "complete.json").read_text(encoding = "utf-8")), manifest)
            self.assertEqual(store.completed(KEY), manifest)
            status = json.loads((durable / "attempt.json").read_text(encoding = "utf-8"))["status"]
            self.assertEqual(status, "completed")

    def test_records_are_stamped_with_their_case_and_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt = make_store(tmp).begin(KEY)
            attempt.log_call({"purpose": "answer"})
            attempt.log_event({"type": "checkpoint"})
            call = json.loads((attempt.local_dir / "calls.jsonl").read_text(encoding = "utf-8"))
            event = json.loads((attempt.local_dir / "events.jsonl").read_text(encoding = "utf-8"))
            for record in (call, event):
                self.assertEqual(
                    {k: record[k] for k in ("suite", "split", "case_id", "policy", "context", "attempt")},
                    {"suite": "smoke", "split": "dev", "case_id": "case-1", "policy": "trim",
                     "context": "constrained_a", "attempt": 1},
                )
            with self.assertRaises(runner.ArtifactError):
                attempt.log_call({"policy": "mask"})
            with self.assertRaises(runner.ArtifactError):
                attempt.log_event({"attempt": 7})

    def test_finish_needs_a_terminal_status_that_matches_the_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            attempt = store.begin(KEY)
            with self.assertRaises(runner.ArtifactError):
                attempt.finish("completed")  # no result written yet
            attempt.write_result({"status": "cannot_fit"})
            for bad in ("running", "interrupted", "pending", "completed"):
                with self.subTest(status = bad), self.assertRaises(runner.ArtifactError):
                    attempt.finish(bad)
            self.assertIsNone(store.completed(KEY))
            self.assertEqual(attempt.finish("cannot_fit")["status"], "cannot_fit")

    def test_a_finished_attempt_takes_no_more_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            attempt, _ = finish_completed(make_store(tmp))
            for write in (
                lambda: attempt.log_call({"purpose": "late"}),
                lambda: attempt.log_event({"type": "late"}),
                lambda: attempt.write_state({"cursor": 3}),
                lambda: attempt.write_result({"status": "completed"}),
                lambda: attempt.finish("completed"),
            ):
                with self.assertRaises(runner.ArtifactError):
                    write()

    def test_a_completed_case_cannot_start_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            finish_completed(store)
            with self.assertRaises(runner.ArtifactError):
                store.begin(KEY)
            with self.assertRaises(runner.ArtifactError):
                make_store(tmp).begin(KEY)

    def test_a_conflicting_durable_file_blocks_completion(self):
        # Durable case files are immutable: a different file already there stops the save,
        # and no completion record appears.
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            attempt = store.begin(KEY)
            attempt.write_result({"status": "completed"})
            durable = durable_attempt(tmp, KEY, 1)
            durable.mkdir(parents = True)
            (durable / "result.json").write_text('{"status": "failed"}', encoding = "utf-8")
            with self.assertRaises(runner.ArtifactError):
                attempt.finish("completed")
            self.assertFalse((durable / "complete.json").exists())
            self.assertIsNone(store.completed(KEY))

    def test_an_interrupted_attempt_restarts_fresh_and_keeps_its_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = make_store(tmp).begin(KEY)
            first.log_call({"purpose": "answer", "prompt_tokens": 99})
            # The kernel stops here; the notebook is rerun with --resume.
            second = make_store(tmp).begin(KEY)
            self.assertEqual(second.number, 2)
            self.assertEqual(sorted(p.name for p in second.local_dir.iterdir()), ["attempt.json"])
            kept = durable_attempt(tmp, KEY, 1)
            self.assertFalse((kept / "complete.json").exists())
            self.assertEqual(json.loads((kept / "attempt.json").read_text(encoding = "utf-8"))["status"], "interrupted")
            self.assertEqual(json.loads((kept / "calls.jsonl").read_text(encoding = "utf-8"))["prompt_tokens"], 99)

    def test_resume_after_losing_content_trusts_only_durable_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            _, manifest = finish_completed(store)
            store.begin(OTHER_KEY).log_call({"purpose": "answer"})  # never saved: runtime dies
            shutil.rmtree(Path(tmp) / "local")
            fresh = make_store(tmp)
            self.assertEqual(fresh.completed(KEY), manifest)
            self.assertIsNone(fresh.completed(OTHER_KEY))
            self.assertEqual(fresh.begin(OTHER_KEY).number, 1)

    def test_attempt_numbers_continue_from_durable_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_store(tmp).begin(KEY)
            make_store(tmp).begin(KEY)  # keeps attempt 1 on durable storage as interrupted
            shutil.rmtree(Path(tmp) / "local")
            self.assertEqual(make_store(tmp).begin(KEY).number, 2)

    def test_a_changed_durable_file_is_reported_not_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            finish_completed(store)
            (durable_attempt(tmp, KEY, 1) / "result.json").write_text('{"status": "completed", "x": 1}')
            with self.assertRaises(runner.ArtifactError):
                store.completed(KEY)

    def test_a_save_that_never_fully_landed_is_rerun_not_skipped(self):
        # Drive uploads in the background: a VM that dies can leave complete.json up there while a
        # file it lists never arrived. That save did not succeed, so the case runs again.
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            finish_completed(store)
            (durable_attempt(tmp, KEY, 1) / "result.json").unlink()
            shutil.rmtree(Path(tmp) / "local")
            fresh = make_store(tmp)
            self.assertIsNone(fresh.completed(KEY))
            _, manifest = finish_completed(fresh)
            self.assertEqual(manifest["attempt"], 2)
            self.assertEqual(make_store(tmp).completed(KEY), manifest)

    def test_a_result_from_other_data_or_config_is_reported_not_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            finish_completed(make_store(tmp))
            for changed in (dict(data_hash = "c" * 64), dict(config_hash = "d" * 64)):
                with self.subTest(**changed), self.assertRaises(runner.ArtifactError):
                    make_store(tmp, **changed).completed(KEY)

    def test_a_moved_completion_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            finish_completed(store)
            durable_attempt(tmp, KEY, 1).rename(durable_attempt(tmp, KEY, 2))
            with self.assertRaises(runner.ArtifactError):
                store.completed(KEY)

    def test_two_completed_attempts_are_an_error_not_a_choice(self):
        # Two valid completions would mean the case was scored twice.
        with tempfile.TemporaryDirectory() as tmp:
            store = make_store(tmp)
            _, manifest = finish_completed(store)
            second = durable_attempt(tmp, KEY, 2)
            shutil.copytree(durable_attempt(tmp, KEY, 1), second)
            runner.write_json_atomic(second / "complete.json", {**manifest, "attempt": 2})
            with self.assertRaises(runner.ArtifactError) as caught:
                store.completed(KEY)
            self.assertIn("completes once", str(caught.exception))

    def test_a_symlink_in_the_attempt_is_refused_and_not_followed(self):
        # Guards the Studio home: a link to a credential file must never be copied to Drive.
        with tempfile.TemporaryDirectory() as tmp:
            secret = Path(tmp) / "secret.txt"
            secret.write_text("api-key", encoding = "utf-8")
            attempt = make_store(tmp).begin(KEY)
            attempt.write_result({"status": "completed"})
            (attempt.local_dir / "linked.txt").symlink_to(secret)
            with self.assertRaises(runner.ArtifactError):
                attempt.finish("completed")
            copied = [p.read_text() for p in (Path(tmp) / "drive").rglob("*") if p.is_file()]
            self.assertNotIn("api-key", copied)

    def test_refuses_overlapping_roots_excluded_paths_and_bad_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "local" / "cases"
            with self.assertRaises(runner.ArtifactError):
                runner.CaseStore(local, local / "drive", data_hash = DATA_HASH, config_hash = CONFIG_HASH)
            with self.assertRaises(runner.ArtifactError):
                runner.CaseStore(local / "x", local.parent, data_hash = DATA_HASH, config_hash = CONFIG_HASH)
            with self.assertRaises(runner.ArtifactError):
                make_store(tmp, exclude = [local / "studio_home"])
            with self.assertRaises(runner.ArtifactError):
                make_store(tmp, exclude = [Path(tmp) / "drive"])
            with self.assertRaises(runner.ArtifactError):
                make_store(tmp, data_hash = "not-a-hash")
            make_store(tmp, exclude = [Path(tmp) / "local" / "studio_home"])

    def test_an_unmounted_destination_stops_the_save(self):
        # Never mkdir a durable path whose experiment folder is gone: with Drive unmounted it would
        # land on /content and look saved.
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp) / "drive"
            unmounted = runner.CaseStore(
                Path(tmp) / "local" / "cases", drive / "exp" / "cases",
                data_hash = DATA_HASH, config_hash = CONFIG_HASH,
            )
            for call in (lambda: unmounted.completed(KEY), lambda: unmounted.begin(KEY)):
                with self.assertRaises(runner.ArtifactError):
                    call()
            self.assertFalse(drive.exists())
            attempt = make_store(tmp).begin(KEY)
            attempt.write_result({"status": "completed"})
            shutil.rmtree(drive)  # the mount drops mid-case
            with self.assertRaises(runner.ArtifactError):
                attempt.finish("completed")
            self.assertFalse(drive.exists())

    def test_from_config_saves_under_the_experiment_on_both_sides(self):
        raw = sample_config()
        raw["durable_root"] = "/content/drive/MyDrive/auto-compaction-eval"
        store = runner.CaseStore.from_config(validate_config(raw), data_hash = DATA_HASH, config_hash = CONFIG_HASH)
        self.assertEqual(store.local_root, Path("/content/auto-compaction-eval/day1-gate/cases"))
        self.assertEqual(store.durable_root, Path("/content/drive/MyDrive/auto-compaction-eval/day1-gate/cases"))
        with self.assertRaises(ConfigError):
            runner.CaseStore.from_config(
                validate_config(sample_config()), data_hash = DATA_HASH, config_hash = CONFIG_HASH
            )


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


if __name__ == "__main__":
    unittest.main()
