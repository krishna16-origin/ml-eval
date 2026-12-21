import threading

import pytest

from app.schemas.llm import LLMModelSpec
from app.services import benchmark_service, rate_limiter, streaming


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


def test_time_limit_refuses_late_requests():
    s = spec(rpm=1)
    s._deadline = rate_limiter.time.monotonic() + 5
    rate_limiter.acquire("t-deadline", s, 1)
    with pytest.raises(rate_limiter.OutOfBudget):
        rate_limiter.acquire("t-deadline", s, 1)


@pytest.mark.parametrize("bench,row", [
    ("mmlu_pro", {"question": "q", "options": list("abcdefghij"), "answer_index": 9}),
    ("openbookqa", {"question_stem": "q", "choices": {"text": ["x", "y"], "label": ["A", "B"]}, "answerKey": "B"}),
    ("sciq", {"question": "q", "correct_answer": "r", "distractor1": "a", "distractor2": "b", "distractor3": "c"}),
    ("medmcqa", {"question": "q", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 2}),
    ("race_high", {"article": "p", "question": "q", "options": list("abcd"), "answer": "C"}),
])
def test_new_dataset_rows(bench, row):
    item = benchmark_service.normalize_row(bench, 0, row, 1)
    assert item["target"] in item["letters"]


def test_code_scoring(monkeypatch):
    item = {"tests": ["assert add(1, 2) == 3"]}
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    monkeypatch.delenv("OPENEVAL_ALLOW_CODE_EXEC", raising=False)
    assert benchmark_service.score_response("code", item, good)[1] is False  # off by default
    monkeypatch.setenv("OPENEVAL_ALLOW_CODE_EXEC", "1")
    assert benchmark_service.score_response("code", item, good)[1] is True
    assert benchmark_service.score_response("code", item, "def add(a, b): return 0")[1] is False
