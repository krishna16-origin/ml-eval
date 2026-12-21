"""Live progress plumbing shared by the LLM evaluation and benchmark services.

A long evaluation runs in a worker thread and pushes small JSON events onto a
queue. The HTTP response is newline-delimited JSON (NDJSON) that is flushed as
events arrive, so the browser can show real progress and proxies (Render,
Vercel, Cloudflare...) never see an idle connection: a heartbeat is sent every
few seconds while a slow provider call is in flight.

Event types:
    open       connection established
    status     a phase started (human readable ``message``)
    progress   one unit of work finished (``done`` / ``total`` / ``percent``)
    heartbeat  keep-alive
    result     final payload in ``data``
    error      the run failed, ``message`` explains why
"""
from __future__ import annotations

import json
import logging
import math
import queue
import threading
from typing import Any, Callable, Iterator

from app.database import SessionLocal

logger = logging.getLogger("openeval.stream")
_DONE = object()
HEARTBEAT_SECONDS = 8
_runs: dict[str, threading.Event] = {}


def cancel_run(run_id: str) -> None:
    """Stop button: flag a run (even one that has not registered yet) as cancelled."""
    _runs.setdefault(run_id, threading.Event()).set()


class Progress:
    """Thread-safe progress counter that emits events and supports cancelling."""

    def __init__(self, emit: Callable[[dict], None] | None = None, total: int = 1,
                 cancel: threading.Event | None = None):
        self._emit = emit or (lambda event: None)
        self.total = max(int(total), 1)
        self.done = 0
        self.cancel = cancel or threading.Event()
        self._lock = threading.Lock()
        self._phase_done: dict[tuple[str, str], int] = {}

    def check(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("Evaluation cancelled because the client disconnected.")

    def emit(self, event: dict) -> None:
        self._emit(event)

    def status(self, phase: str, message: str, **info: Any) -> None:
        self._emit({"type": "status", "phase": phase, "message": message, **info})

    def tick(self, phase: str, model: str, phase_total: int, **info: Any) -> None:
        with self._lock:
            self.done += 1
            key = (phase, model)
            self._phase_done[key] = self._phase_done.get(key, 0) + 1
            done, phase_done = self.done, self._phase_done[key]
        self._emit({
            "type": "progress", "phase": phase, "model": model,
            "phase_done": phase_done, "phase_total": phase_total,
            "done": done, "total": self.total,
            "percent": round(100.0 * done / self.total, 1), **info,
        })


def clean_json(value: Any) -> Any:
    """Replace NaN/Infinity (invalid JSON) with None, recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    return value


def _line(event: dict) -> bytes:
    return (json.dumps(clean_json(event), default=str, allow_nan=False) + "\n").encode()


def ndjson_stream(job: Callable[[Any, Callable[[dict], None], threading.Event], dict],
                  run_id: str | None = None) -> Iterator[bytes]:
    """Run ``job(db, emit, cancel)`` in a worker thread and yield its events."""
    events: queue.Queue = queue.Queue()
    cancel = _runs.setdefault(run_id, threading.Event()) if run_id else threading.Event()

    def worker() -> None:
        db = SessionLocal()
        try:
            result = job(db, events.put, cancel)
            events.put({"type": "result", "data": result})
        except InterruptedError:
            db.rollback()
        except (ValueError, PermissionError, ConnectionError) as exc:
            db.rollback()
            events.put({"type": "error", "message": str(exc)})
        except Exception as exc:  # noqa: BLE001 - never leave the client hanging
            db.rollback()
            logger.exception("evaluation job crashed")
            events.put({"type": "error", "message": f"Unexpected server error: {type(exc).__name__}: {exc}"})
        finally:
            db.close()
            events.put(_DONE)

    threading.Thread(target=worker, daemon=True, name="openeval-job").start()

    try:
        yield _line({"type": "open"})
        while True:
            try:
                item = events.get(timeout=HEARTBEAT_SECONDS)
            except queue.Empty:
                yield _line({"type": "heartbeat"})
                continue
            if item is _DONE:
                break
            yield _line(item)
    finally:
        cancel.set()  # client went away (or we finished): stop launching new API calls
        _runs.pop(run_id, None)
