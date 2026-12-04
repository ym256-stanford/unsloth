"""Launch an experiment-owned Studio and observe it without changing what it does.

``prepare_environment`` must run before anything imports Studio: Studio resolves its home
directory (database, auth, archive) from UNSLOTH_STUDIO_HOME at import time. ``launch`` then
starts it API-only on loopback with one llama.cpp slot and no tunnel. ``install_capture_hook``
records every final payload llama-server receives, after Studio's own compaction and recall.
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

# Top-level Studio backend modules; any of them loaded means the home is already fixed.
_STUDIO_MODULES = ("run", "main", "core", "routes", "storage", "auth", "models", "utils.paths")
_EXPECTED_STREAM_PARAMS = ["self", "url", "payload", "cancel_event"]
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


def install_capture_hook(backend_cls: type, log_path: Path) -> Callable[[], None]:
    """Wrap ``backend_cls._open_stream`` to append each payload to ``log_path`` as JSONL, then
    call the original with the very same objects. Returns a function that restores it."""
    original = backend_cls.__dict__.get("_open_stream")
    if original is None:
        raise ServerError(f"{backend_cls.__name__} has no _open_stream; the pinned version changed")
    if hasattr(original, _HOOK_MARKER):
        raise ServerError("_open_stream already has the capture hook installed")
    params = list(inspect.signature(original).parameters)
    if params != _EXPECTED_STREAM_PARAMS:
        raise ServerError(f"_open_stream signature is {params}, expected {_EXPECTED_STREAM_PARAMS}")

    log_path = Path(log_path)
    log_path.parent.mkdir(parents = True, exist_ok = True)
    lock = threading.Lock()
    counter = {"next": 0}

    def _open_stream(self, url, payload, cancel_event):
        with lock:
            record = {
                "sequence": counter["next"],
                "time": time.time(),
                "url": url,
                "payload": payload,
            }
            counter["next"] += 1
            with log_path.open("a", encoding = "utf-8") as handle:
                handle.write(json.dumps(record, default = str) + "\n")
        return original(self, url, payload, cancel_event)

    setattr(_open_stream, _HOOK_MARKER, original)
    setattr(backend_cls, "_open_stream", _open_stream)

    def restore() -> None:
        setattr(backend_cls, "_open_stream", original)

    return restore


def launch(repo_root: Path, home: Path, *, host: str = "127.0.0.1", port: int = 8888, capture_log: Path | None = None):
    """Start Studio inside this process (Colab only). Returns (app, bound_port, restore_hook)."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ServerError(f"refusing to bind {host}: loopback only")
    backend_dir = Path(repo_root) / "studio" / "backend"
    prepare_environment(home, backend_dir = backend_dir)

    restore = None
    if capture_log is not None:
        from core.inference.llama_cpp import LlamaCppBackend

        restore = install_capture_hook(LlamaCppBackend, capture_log)

    from run import run_server

    app = run_server(
        host = host,
        port = port,
        api_only = True,
        cloudflare = False,
        llama_parallel_slots = 1,
        silent = True,
    )
    bound = getattr(getattr(app, "state", None), "server_port", None) or port
    return app, bound, restore
