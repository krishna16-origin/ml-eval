import threading

import pytest

from app.schemas.llm import LLMModelSpec
from app.services import rate_limiter, streaming


def spec(**limits):
    return LLMModelSpec(provider="openai", model="m", **limits)


def test_rpd_blocks_extra_requests():
    s = spec(rpd=2)
    rate_limiter.acquire("t-rpd", s, 10)
    rate_limiter.acquire("t-rpd", s, 10)
    with pytest.raises(ConnectionError):
        rate_limiter.acquire("t-rpd", s, 10)


@pytest.mark.parametrize("limits", [{"rpm": 1}, {"tpm": 100}, {"tps": 0.1}])
def test_waits_and_can_be_stopped(limits):
    s, cancel = spec(**limits), threading.Event()
    rate_limiter.acquire(f"t-{limits}", s, 80, cancel)
    threading.Timer(0.2, cancel.set).start()
    with pytest.raises(InterruptedError):
        rate_limiter.acquire(f"t-{limits}", s, 80, cancel)


def test_stop_before_stream_starts_cancels_the_job():
    seen = []

    def job(db, emit, cancel):
        seen.append(cancel.is_set())
        return {}

    streaming.cancel_run("abc")
    list(streaming.ndjson_stream(job, "abc"))
    assert seen == [True]
