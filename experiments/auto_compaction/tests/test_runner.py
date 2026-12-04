"""Config validation and CLI skeleton. Pure: no Studio, model or network."""

import copy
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


if __name__ == "__main__":
    unittest.main()
