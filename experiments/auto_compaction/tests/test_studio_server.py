"""Launcher isolation and the prompt-capture hook. Pure: never imports Studio."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments.auto_compaction.studio_server import (
    CaptureLog,
    ServerError,
    generation_records,
    install_capture_hook,
    install_upstream_capture_hook,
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
            self.assertFalse(hasattr(FakeBackend._open_stream, "_auto_compaction_capture_original"))

    def test_wraps_a_contextmanager_stream_like_studios(self):
        # Studio decorates _open_stream with @contextlib.contextmanager, which sets __wrapped__.
        import contextlib

        class DecoratedBackend:
            @contextlib.contextmanager
            def _open_stream(self, url, payload, cancel_event):
                yield ("opened", url, payload)

        original = DecoratedBackend.__dict__["_open_stream"]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "captured.jsonl"
            restore = install_capture_hook(DecoratedBackend, log)
            try:
                payload = {"messages": []}
                with DecoratedBackend()._open_stream("http://x", payload, None) as opened:
                    self.assertEqual(opened, ("opened", "http://x", payload))
                self.assertEqual(len(log.read_text(encoding = "utf-8").splitlines()), 1)
                with self.assertRaises(ServerError):
                    install_capture_hook(DecoratedBackend, log)
            finally:
                restore()
        self.assertIs(DecoratedBackend.__dict__["_open_stream"], original)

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

    def test_backend_records_are_tagged_with_their_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "c.jsonl"
            restore = install_capture_hook(FakeBackend, log)
            try:
                FakeBackend()._open_stream("http://x/v1/chat/completions", {"messages": []}, None)
            finally:
                restore()
            self.assertEqual(read_records(log)[0]["transport"], "backend_stream")


def read_records(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text(encoding = "utf-8").splitlines()]


class FakeUpstream:
    """Mirrors routes.inference._LlamaUpstream: streaming builds a request, non-streaming posts."""

    def __init__(self, base_url = "http://127.0.0.1:9000", path = "/v1/chat/completions"):
        self._base_url = base_url
        self.url = f"{base_url}{path}"
        self.built = []
        self.posted = []

    def build_request(self, client, body):
        self.built.append((client, body))
        return ("request", self.url, body)

    async def post(self, body, *, timeout, path = None):
        self.posted.append((body, timeout, path))
        return ("response", body)


class UpstreamCaptureHookTests(unittest.TestCase):
    def test_streaming_passthrough_is_recorded_and_forwarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "c.jsonl"
            restore = install_upstream_capture_hook(FakeUpstream, log)
            try:
                upstream = FakeUpstream()
                body = {"messages": [{"role": "user", "content": "hi"}]}
                built = upstream.build_request("client", body)
                self.assertEqual(built, ("request", upstream.url, body))
                self.assertIs(upstream.built[0][1], body)
            finally:
                restore()
            records = read_records(log)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["transport"], "upstream_stream")
            self.assertEqual(records[0]["url"], "http://127.0.0.1:9000/v1/chat/completions")
            self.assertEqual(records[0]["payload"], body)

    def test_non_streaming_post_records_the_effective_url(self):
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "c.jsonl"
            restore = install_upstream_capture_hook(FakeUpstream, log)
            try:
                upstream = FakeUpstream()
                body = {"messages": []}
                result = asyncio.run(upstream.post(body, timeout = 5))
                self.assertEqual(result, ("response", body))
                asyncio.run(upstream.post({"content": "x"}, timeout = 5, path = "/tokenize"))
                self.assertEqual(upstream.posted[1], ({"content": "x"}, 5, "/tokenize"))
            finally:
                restore()
            records = read_records(log)
            self.assertEqual([r["transport"] for r in records], ["upstream_post", "upstream_post"])
            self.assertEqual(records[0]["url"], "http://127.0.0.1:9000/v1/chat/completions")
            self.assertEqual(records[1]["url"], "http://127.0.0.1:9000/tokenize")

    def test_shares_one_sequence_with_the_backend_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = CaptureLog(Path(tmp) / "c.jsonl")
            restore_backend = install_capture_hook(FakeBackend, log)
            restore_upstream = install_upstream_capture_hook(FakeUpstream, log)
            try:
                FakeBackend()._open_stream("http://x/v1/chat/completions", {"messages": []}, None)
                FakeUpstream().build_request("client", {"messages": []})
                FakeBackend()._open_stream("http://x/v1/chat/completions", {"messages": []}, None)
            finally:
                restore_upstream()
                restore_backend()
            records = read_records(log.path)
            self.assertEqual([r["sequence"] for r in records], [0, 1, 2])
            self.assertEqual(
                [r["transport"] for r in records], ["backend_stream", "upstream_stream", "backend_stream"]
            )

    def test_sequence_continues_an_existing_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.jsonl"
            path.write_text('{"sequence": 0}\n{"sequence": 1}\n', encoding = "utf-8")
            restore = install_upstream_capture_hook(FakeUpstream, path)
            try:
                FakeUpstream().build_request("client", {})
            finally:
                restore()
            self.assertEqual(read_records(path)[-1]["sequence"], 2)

    def test_restore_puts_both_methods_back(self):
        original_build = FakeUpstream.__dict__["build_request"]
        original_post = FakeUpstream.__dict__["post"]
        with tempfile.TemporaryDirectory() as tmp:
            restore = install_upstream_capture_hook(FakeUpstream, Path(tmp) / "c.jsonl")
            with self.assertRaises(ServerError):
                install_upstream_capture_hook(FakeUpstream, Path(tmp) / "c.jsonl")
            restore()
        self.assertIs(FakeUpstream.__dict__["build_request"], original_build)
        self.assertIs(FakeUpstream.__dict__["post"], original_post)

    def test_refuses_an_unexpected_upstream_shape(self):
        class NoPost:
            def build_request(self, client, body):
                return None

        class ChangedPost:
            def build_request(self, client, body):
                return None

            async def post(self, body, timeout):
                return None

        class SyncPost:
            def build_request(self, client, body):
                return None

            def post(self, body, *, timeout, path = None):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            for cls in (NoPost, ChangedPost, SyncPost):
                with self.subTest(cls = cls.__name__), self.assertRaises(ServerError):
                    install_upstream_capture_hook(cls, Path(tmp) / "c.jsonl")
            self.assertFalse(hasattr(ChangedPost.build_request, "_auto_compaction_capture_original"))


class GenerationRecordTests(unittest.TestCase):
    def test_keeps_only_generation_endpoints(self):
        records = [
            {"url": "http://h:1/v1/chat/completions"},
            {"url": "http://h:1/tokenize"},
            {"url": "http://h:1/completion"},
            {"url": "http://h:1/v1/completions"},
            {"url": "http://h:1/v1/embeddings"},
            {"url": None},
        ]
        kept = [r["url"] for r in generation_records(records)]
        self.assertEqual(kept, ["http://h:1/v1/chat/completions", "http://h:1/completion", "http://h:1/v1/completions"])


class HookMarkerTests(unittest.TestCase):
    """Ruling R52: a run checks the hooks are active (the marker launch writes once they are
    installed, from a live process), never that a capture log file exists."""

    def hooked(self):
        from experiments.auto_compaction import studio_server

        backend = type("LlamaCppBackend", (FakeBackend,), {"_open_stream": FakeBackend._open_stream})
        upstream = type("_LlamaUpstream", (FakeUpstream,), {"build_request": FakeUpstream.build_request,
                                                              "post": FakeUpstream.post})
        return studio_server, backend, upstream

    def test_marker_needs_every_hook_installed_and_restore_removes_it(self):
        studio_server, backend, upstream = self.hooked()
        labels = lambda: {"LlamaCppBackend._open_stream": (backend, "_open_stream"),
                          "_LlamaUpstream.build_request": (upstream, "build_request"),
                          "_LlamaUpstream.post": (upstream, "post")}
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "captured.jsonl"
            restores = [install_capture_hook(backend, log)]
            with self.assertRaises(ServerError):  # the passthrough is not hooked yet
                studio_server.write_hook_marker(log, labels())
            self.assertFalse(studio_server.hook_marker_path(log).exists())
            restores.append(install_upstream_capture_hook(upstream, log))
            marker = studio_server.write_hook_marker(log, labels())
            self.assertEqual(marker, studio_server.hook_marker_path(log))
            self.assertFalse(log.exists())  # nothing captured yet, and that is fine
            self.assertEqual(studio_server.capture_hook_problems(log), [])
            record = json.loads(marker.read_text())
            self.assertEqual(record["pid"], os.getpid())
            self.assertEqual(record["hooks"], sorted(studio_server.HOOKED_METHODS))
            studio_server.remove_hook_marker(log)
            for undo in reversed(restores):
                undo()
            self.assertTrue(any("no capture-hook marker" in p for p in studio_server.capture_hook_problems(log)))

    def test_reinstate_rewrites_a_lost_marker_only_from_live_hooks_on_this_log(self):
        studio_server, backend, upstream = self.hooked()
        classes = dict(backend_cls = backend, upstream_cls = upstream)
        with tempfile.TemporaryDirectory() as tmp:
            log, other = Path(tmp) / "captured.jsonl", Path(tmp) / "other.jsonl"
            with self.assertRaises(ServerError):  # nothing hooked yet
                studio_server.reinstate_hook_marker(log, **classes)
            restores = [install_capture_hook(backend, log), install_upstream_capture_hook(upstream, log)]
            with self.assertRaisesRegex(ServerError, "not live for"):  # hooks write elsewhere
                studio_server.reinstate_hook_marker(other, **classes)
            self.assertFalse(studio_server.hook_marker_path(other).exists())
            self.assertTrue(studio_server.capture_hook_problems(log))  # the marker is missing
            studio_server.reinstate_hook_marker(log, **classes)
            self.assertEqual(studio_server.capture_hook_problems(log), [])
            for undo in reversed(restores):
                undo()
            with self.assertRaises(ServerError):  # restored: the hooks are gone
                studio_server.reinstate_hook_marker(log, **classes)
        with mock.patch.dict(studio_server.sys.modules, {"core.inference.llama_cpp": None}):
            with self.assertRaisesRegex(ServerError, "never launched"):
                studio_server.reinstate_hook_marker(Path("/nonexistent/x.jsonl"))

    def test_problems_for_a_bare_file_another_log_a_missing_hook_or_a_dead_process(self):
        from experiments.auto_compaction import studio_server

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "captured.jsonl"
            log.touch()
            self.assertIn("no capture-hook marker", studio_server.capture_hook_problems(log)[0])
            self.assertTrue(studio_server.capture_hook_problems(None))
            marker = studio_server.hook_marker_path(log)

            def write(**changes):
                marker.write_text(json.dumps({**studio_server.hook_marker_record(log), **changes}))
                return " ".join(studio_server.capture_hook_problems(log))

            self.assertEqual(write(), "")
            self.assertIn("not " + str(log.resolve()), write(capture_log = str(Path(tmp) / "other.jsonl")))
            self.assertIn("missing", write(hooks = ["LlamaCppBackend._open_stream"]))
            with mock.patch.object(studio_server.os, "kill", side_effect = ProcessLookupError):
                self.assertIn("is gone", write())
            self.assertIn("names no process", write(pid = None))
            current = studio_server._process_identity(os.getpid())
            if current["start_ticks"] is not None:  # Linux: a recycled pid does not pass
                self.assertIn("start_ticks differs", write(start_ticks = current["start_ticks"] + 1))
            marker.write_text("{")
            self.assertIn("unreadable", studio_server.capture_hook_problems(log)[0])


if __name__ == "__main__":
    unittest.main()
