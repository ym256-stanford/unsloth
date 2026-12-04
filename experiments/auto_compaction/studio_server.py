"""Launch an experiment-owned Studio and observe it without changing what it does.

``prepare_environment`` must run before anything imports Studio: Studio resolves its home
directory (database, auth, archive) from UNSLOTH_STUDIO_HOME at import time. ``launch`` then
starts it API-only on loopback with one llama.cpp slot and no tunnel. ``install_capture_hook``
(Studio's own path) and ``install_upstream_capture_hook`` (the client-tool passthrough) record
every final payload llama-server receives, after Studio's own compaction and recall.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

# Top-level Studio backend modules; any of them loaded means the home is already fixed.
_STUDIO_MODULES = ("run", "main", "core", "routes", "storage", "auth", "models", "utils.paths")
_EXPECTED_STREAM_PARAMS = ["self", "url", "payload", "cancel_event"]
_EXPECTED_BUILD_PARAMS = ["self", "client", "body"]
_EXPECTED_POST_PARAMS = ["self", "body", "timeout", "path"]
_GENERATION_PATHS = ("/v1/chat/completions", "/v1/completions", "/completion")
# Our own tag: Studio's @contextlib.contextmanager already sets __wrapped__ on _open_stream.
_HOOK_MARKER = "_auto_compaction_capture_original"


class ServerError(RuntimeError):
    """The experiment's Studio is not isolated or not observable as required."""


def prepare_environment(home: Path, *, backend_dir: Path) -> None:
    loaded = [name for name in _STUDIO_MODULES if name in sys.modules]
    if loaded:
        raise ServerError(
            f"Studio modules already imported ({', '.join(loaded)}); set the home before importing Studio"
        )
    home = Path(home)
    existing = os.environ.get("UNSLOTH_STUDIO_HOME")
    if existing and Path(existing) != home:
        raise ServerError(f"UNSLOTH_STUDIO_HOME already points at {existing}; refusing to share it")
    home.mkdir(parents = True, exist_ok = True)
    os.environ["UNSLOTH_STUDIO_HOME"] = str(home)
    backend = str(Path(backend_dir))
    if backend in sys.path:
        sys.path.remove(backend)
    sys.path.insert(0, backend)


def read_bootstrap_password(home: Path) -> str:
    matches = sorted(Path(home).rglob(".bootstrap_password"))
    if len(matches) != 1:
        raise ServerError(f"expected one .bootstrap_password under {home}, found {len(matches)}")
    password = matches[0].read_text(encoding = "utf-8").strip()
    if not password:
        raise ServerError("bootstrap password file is empty")
    return password


class CaptureLog:
    """One append-only JSONL of payloads sent to llama-server, shared by every hook so that
    ``sequence`` orders backend and passthrough sends together. It continues an existing file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents = True, exist_ok = True)
        self._lock = threading.Lock()
        self._next = (
            len(self.path.read_text(encoding = "utf-8").splitlines()) if self.path.exists() else 0
        )

    def write(self, *, url, payload, transport: str) -> None:
        with self._lock:
            record = {
                "sequence": self._next,
                "time": time.time(),
                "transport": transport,
                "url": url,
                "payload": payload,
            }
            self._next += 1
            with self.path.open("a", encoding = "utf-8") as handle:
                handle.write(json.dumps(record, default = str) + "\n")


def _as_log(log) -> CaptureLog:
    return log if isinstance(log, CaptureLog) else CaptureLog(log)


def _checked_method(cls: type, name: str, expected: list[str], *, coroutine: bool = False):
    original = cls.__dict__.get(name)
    if original is None:
        raise ServerError(f"{cls.__name__} has no {name}; the pinned version changed")
    if hasattr(original, _HOOK_MARKER):
        raise ServerError(f"{cls.__name__}.{name} already has the capture hook installed")
    params = list(inspect.signature(original).parameters)
    if params != expected:
        raise ServerError(f"{cls.__name__}.{name} signature is {params}, expected {expected}")
    if coroutine and not inspect.iscoroutinefunction(original):
        raise ServerError(f"{cls.__name__}.{name} is no longer a coroutine function")
    return original


def install_capture_hook(backend_cls: type, log) -> Callable[[], None]:
    """Wrap ``backend_cls._open_stream`` (Studio's own generation path) to append each payload
    to ``log``, then call the original with the very same objects. Returns a restore function."""
    original = _checked_method(backend_cls, "_open_stream", _EXPECTED_STREAM_PARAMS)
    log = _as_log(log)

    def _open_stream(self, url, payload, cancel_event):
        log.write(url = url, payload = payload, transport = "backend_stream")
        return original(self, url, payload, cancel_event)

    setattr(_open_stream, _HOOK_MARKER, original)
    setattr(backend_cls, "_open_stream", _open_stream)

    def restore() -> None:
        setattr(backend_cls, "_open_stream", original)

    return restore


def install_upstream_capture_hook(upstream_cls: type, log) -> Callable[[], None]:
    """Wrap ``routes.inference._LlamaUpstream``, the passthrough transport that posts to
    llama-server with its own httpx client and never reaches ``_open_stream``: ``build_request``
    (streaming) and ``post`` (non-streaming, also /tokenize). Each send, retries included, is one
    record; ``generation_records`` drops the non-generation ones. Returns a restore function."""
    original_build = _checked_method(upstream_cls, "build_request", _EXPECTED_BUILD_PARAMS)
    original_post = _checked_method(upstream_cls, "post", _EXPECTED_POST_PARAMS, coroutine = True)
    log = _as_log(log)

    def build_request(self, client, body):
        log.write(url = self.url, payload = body, transport = "upstream_stream")
        return original_build(self, client, body)

    async def post(self, body, *, timeout, path = None):
        url = self.url if path is None else f"{getattr(self, '_base_url', '')}{path}"
        log.write(url = url, payload = body, transport = "upstream_post")
        return await original_post(self, body, timeout = timeout, path = path)

    setattr(build_request, _HOOK_MARKER, original_build)
    setattr(post, _HOOK_MARKER, original_post)
    setattr(upstream_cls, "build_request", build_request)
    setattr(upstream_cls, "post", post)

    def restore() -> None:
        setattr(upstream_cls, "build_request", original_build)
        setattr(upstream_cls, "post", original_post)

    return restore


def generation_records(records: list[dict]) -> list[dict]:
    """Only sends that generate text, so /tokenize and friends never count as a prompt."""
    kept = []
    for record in records:
        path = urlsplit(record.get("url") or "").path
        if path.endswith(_GENERATION_PATHS):
            kept.append(record)
    return kept


def launch(repo_root: Path, home: Path, *, host: str = "127.0.0.1", port: int = 8888, capture_log: Path | None = None):
    """Start Studio inside this process (Colab only). Returns (app, bound_port, restore_hook)."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ServerError(f"refusing to bind {host}: loopback only")
    backend_dir = Path(repo_root) / "studio" / "backend"
    prepare_environment(home, backend_dir = backend_dir)

    log = CaptureLog(capture_log) if capture_log is not None else None
    restores = []
    if log is not None:
        from core.inference.llama_cpp import LlamaCppBackend

        restores.append(install_capture_hook(LlamaCppBackend, log))

    from run import run_server

    app = run_server(
        host = host,
        port = port,
        api_only = True,
        cloudflare = False,
        llama_parallel_slots = 1,
        silent = True,
    )
    if log is not None:
        # Patched after start-up so Studio imports its routes in its own order; no model is
        # loaded yet, so nothing has reached llama-server before both hooks are in place.
        from routes.inference import _LlamaUpstream

        restores.append(install_upstream_capture_hook(_LlamaUpstream, log))
    bound = getattr(getattr(app, "state", None), "server_port", None) or port

    def restore() -> None:
        for undo in reversed(restores):
            undo()

    return app, bound, (restore if restores else None)
