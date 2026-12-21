"""Client-side pacing so a run stays under the limits of each API key.

History is kept in memory per (provider, key, model), so it is shared by every
run on this server and resets when the server restarts. Providers may count
tokens a little differently, so leave a small margin below the published limit.
"""
from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

DAY, MINUTE = 86400.0, 60.0
_lock = threading.Lock()
_history: dict[str, list[list[float]]] = {}  # bucket -> [[start_time, tokens], ...]


class OutOfBudget(ConnectionError):
    """The daily quota or the run's time limit leaves no room for another request."""


def bucket(provider: str, model: str, api_key: str, base_url: str | None = None) -> str:
    digest = hashlib.sha256(api_key.encode()).hexdigest()[:12]
    return f"{provider}|{base_url or ''}|{model}|{digest}"


def used_today(name: str) -> int:
    with _lock:
        now = time.monotonic()
        return sum(now - start < DAY for start, _ in _history.get(name, []))


def acquire(name: str, spec: Any, tokens: int, cancel: threading.Event | None = None,
            notify: Any = None) -> list[float]:
    """Block until one request of about ``tokens`` tokens fits inside spec's limits."""
    cancel = cancel or threading.Event()
    if spec.tpm and tokens > spec.tpm:
        raise ConnectionError(
            f"One request needs about {tokens} tokens, more than the {spec.tpm} tokens/min limit. "
            "Lower 'Max tokens' or check the limit you entered."
        )
    told = False
    while True:
        if cancel.is_set():
            raise InterruptedError("Stopped.")
        with _lock:
            now = time.monotonic()
            records = _history.setdefault(name, [])
            records[:] = [r for r in records if now - r[0] < DAY]
            if spec.rpd and len(records) >= spec.rpd:
                hours = (records[-spec.rpd][0] + DAY - now) / 3600
                raise OutOfBudget(f"Daily limit of {spec.rpd} requests reached. Next slot in about {hours:.1f} h.")
            minute = [r for r in records if now - r[0] < MINUTE]
            ready = now
            if records:  # even spacing: providers also reject short bursts
                last_start, last_tokens = records[-1]
                if spec.rpm:
                    ready = max(ready, last_start + MINUTE / spec.rpm)
                if spec.tps:
                    ready = max(ready, last_start + last_tokens / spec.tps)
            if spec.rpm and len(minute) >= spec.rpm:
                ready = max(ready, minute[-spec.rpm][0] + MINUTE)
            if spec.tpm:
                used = sum(r[1] for r in minute)
                for start, spent in minute:
                    if used + tokens <= spec.tpm:
                        break
                    used -= spent
                    ready = max(ready, start + MINUTE)
            deadline = spec._deadline
            if deadline and max(ready, now) >= deadline:
                raise OutOfBudget("Time limit reached.")
            if ready <= now:
                record = [now, float(tokens)]
                records.append(record)
                return record
        wait = ready - now
        if notify and not told and wait > 2:
            notify("waiting", f"Pausing about {wait:.0f}s to stay inside your rate limit")
            told = True
        cancel.wait(min(wait, 1.0))
