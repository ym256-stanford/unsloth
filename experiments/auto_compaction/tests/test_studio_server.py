"""Launcher isolation and the prompt-capture hook. Pure: never imports Studio."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments.auto_compaction.studio_server import (
    ServerError,
    install_capture_hook,
    prepare_environment,
    read_bootstrap_password,
)


class PrepareEnvironmentTests(unittest.TestCase):
    def test_sets_isolated_home_and_backend_path(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}, clear = False):
            os.environ.pop("UNSLOTH_STUDIO_HOME", None)
            home = Path(tmp) / "studio_home"
            backend = Path(tmp) / "backend"
            backend.mkdir()
            with mock.patch.object(sys, "path", list(sys.path)):
                prepare_environment(home, backend_dir = backend)
                self.assertEqual(os.environ["UNSLOTH_STUDIO_HOME"], str(home))
                self.assertTrue(home.is_dir())
                self.assertEqual(sys.path[0], str(backend))

    def test_refuses_once_studio_modules_are_loaded(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"run": object()}):
            with self.assertRaises(ServerError) as caught:
                prepare_environment(Path(tmp) / "home", backend_dir = Path(tmp))
        self.assertIn("before", str(caught.exception))

    def test_refuses_a_different_preexisting_home(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"UNSLOTH_STUDIO_HOME": "/root/.unsloth/studio"}
        ):
            with self.assertRaises(ServerError):
                prepare_environment(Path(tmp) / "home", backend_dir = Path(tmp))


class BootstrapPasswordTests(unittest.TestCase):
    def test_reads_the_single_bootstrap_password_under_home(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "auth" / ".bootstrap_password"
            target.parent.mkdir()
            target.write_text("s3cret\n", encoding = "utf-8")
            self.assertEqual(read_bootstrap_password(Path(tmp)), "s3cret")

    def test_missing_password_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ServerError):
                read_bootstrap_password(Path(tmp))


class FakeBackend:
    def __init__(self):
        self.seen = []

    def _open_stream(self, url, payload, cancel_event):
        self.seen.append((url, payload, cancel_event))
        return "stream"


class CaptureHookTests(unittest.TestCase):
    def test_records_payload_and_forwards_it_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "captured.jsonl"
            restore = install_capture_hook(FakeBackend, log)
            try:
                backend = FakeBackend()
                payload = {"messages": [{"role": "user", "content": "hi"}], "n_predict": 5}
                result = backend._open_stream("http://x/completion", payload, None)
                self.assertEqual(result, "stream")
                self.assertIs(backend.seen[0][1], payload)
                records = [json.loads(line) for line in log.read_text(encoding = "utf-8").splitlines()]
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["payload"], payload)
                self.assertEqual(records[0]["url"], "http://x/completion")
                self.assertEqual(records[0]["sequence"], 0)
            finally:
                restore()
            self.assertIs(FakeBackend._open_stream, FakeBackend.__dict__["_open_stream"])
            self.assertFalse(hasattr(FakeBackend._open_stream, "__wrapped__"))

    def test_refuses_an_unexpected_signature(self):
        class Changed:
            def _open_stream(self, url, payload):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ServerError):
                install_capture_hook(Changed, Path(tmp) / "c.jsonl")

    def test_refuses_to_wrap_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            restore = install_capture_hook(FakeBackend, Path(tmp) / "c.jsonl")
            try:
                with self.assertRaises(ServerError):
                    install_capture_hook(FakeBackend, Path(tmp) / "c.jsonl")
            finally:
                restore()


if __name__ == "__main__":
    unittest.main()
