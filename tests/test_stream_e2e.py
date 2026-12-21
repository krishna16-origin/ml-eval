"""End-to-end check of the streaming endpoints.

Spins up a tiny local OpenAI-compatible server and a local copy of the Hugging Face
datasets-server `/rows` API, then drives the real FastAPI app through them over HTTP.
The point is to verify OUR code path (streaming, parameter adaptation, scoring, charts data),
not to fake provider output in the product.
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db


def _serve(handler):
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class FakeProvider(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeProvider.seen.append(body)
        if "explode" in body["messages"][-1]["content"]:
            return self._send(400, {"error": "boom"})
        if body.get("model") == "bad":
            return self._send(404, {"status": 404, "detail": "Function 'abc': Not found for account"})
        if "max_tokens" in body:  # behave like a newer OpenAI model
            return self._send(400, {"error": {"message": "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead."}})
        prompt = body["messages"][-1]["content"]
        if prompt.startswith("Evaluate the model response"):
            keys = re.findall(r"^- (\w+):", prompt, re.M)
            content = json.dumps({"scores": {k: 0.8 for k in keys}, "notes": "fine"})
        elif "Final answer" in prompt:
            content = "6 * 7 = 42. Final answer: 42"
        elif "Reply with only the letter" in prompt:
            content = "B"
        else:
            content = "Returns are accepted within 30 days."
        self._send(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 20, "completion_tokens": 9}})

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class FakeHF(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        def make(offset):
            if q["dataset"] == "cais/mmlu":
                return {"question": f"Question {offset}?", "subject": "college_biology" if offset % 2 else "astronomy",
                        "choices": ["w", "x", "y", "z"], "answer": 1}
            return {"question": f"What is 6*7 (#{offset})?", "answer": "6*7=42\n#### 42"}

        start = int(q["offset"])
        rows = [{"row_idx": i, "row": make(i)} for i in range(start, min(start + int(q["length"]), 500))]
        data = json.dumps({"rows": rows, "num_rows_total": 500}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def env(monkeypatch):
    provider, provider_url = _serve(FakeProvider)
    hf, hf_url = _serve(FakeHF)
    FakeProvider.seen.clear()
    from app.services import benchmark_service, streaming
    from app.main import app

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    monkeypatch.setattr(streaming, "SessionLocal", Session)
    monkeypatch.setattr(benchmark_service, "HF_ROWS_URL", f"{hf_url}/rows")

    def override():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override
    yield TestClient(app), provider_url
    app.dependency_overrides.clear()
    provider.shutdown()
    hf.shutdown()


def _events(client, path, body):
    events = []
    with client.stream("POST", path, json=body) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line:
                events.append(json.loads(line))
    return events


def test_llm_stream_reports_progress_and_adapts_parameters(env):
    client, url = env
    spec = {"provider": "custom", "model": "fake-model", "base_url": f"{url}/v1", "api_key": "k"}
    events = _events(client, "/api/v1/llm/evaluate/stream", {
        "models": [spec], "items": [{"prompt": "What is the return period?", "context": "30 days.", "reference": "30 days", "category": "policy"},
                                      {"prompt": "Second?", "category": "other"}],
        "modules": ["quality", "performance"], "concurrency": 2})
    kinds = [e["type"] for e in events]
    assert kinds[0] == "open" and kinds[-1] == "result" and "start" in kinds
    progress = [e for e in events if e["type"] == "progress"]
    assert [p["phase"] for p in progress].count("inference") == 2 and [p["phase"] for p in progress].count("judging") == 2
    assert progress[-1]["done"] == progress[-1]["total"] == 4 and progress[-1]["percent"] == 100.0
    result = events[-1]["data"]
    row = result["results"][0]["items"][0]
    assert row["response"].startswith("Returns") and row["item_score"] == pytest.approx(0.8)
    assert result["results"][0]["stats"]["n_scored"] == 2 and result["results"][0]["categories"]["policy"]["mean"] == 0.8
    # first call used max_tokens, provider rejected it, we retried with max_completion_tokens
    assert any("max_completion_tokens" in b for b in FakeProvider.seen)


def test_llm_stream_surfaces_provider_errors_per_prompt(env):
    client, url = env
    spec = {"provider": "custom", "model": "m", "base_url": f"{url}/v1", "api_key": "k"}
    events = _events(client, "/api/v1/llm/evaluate/stream", {"models": [spec], "items": [{"prompt": "explode now"}], "modules": ["performance"]})
    failed = [e for e in events if e["type"] == "progress" and not e["ok"]]
    assert failed and "HTTP 400" in failed[0]["error"]
    assert events[-1]["type"] == "result"
    assert events[-1]["data"]["results"][0]["performance"]["errors"] == 1


def test_missing_key_is_reported_as_error_event(env):
    client, _ = env
    events = _events(client, "/api/v1/llm/evaluate/stream", {"models": [{"provider": "openai", "model": "gpt-4o-mini"}],
                                                              "items": [{"prompt": "hi"}], "modules": ["performance"]})
    assert events[-1]["type"] == "error" and "No API key saved" in events[-1]["message"]


def test_benchmark_stream_scores_real_pipeline(env):
    client, url = env
    spec = {"provider": "custom", "model": "fake-model", "base_url": f"{url}/v1", "api_key": "k"}
    events = _events(client, "/api/v1/benchmarks/run/stream", {"benchmark": "mmlu", "models": [spec], "n_questions": 10, "seed": 7})
    assert events[-1]["type"] == "result", events[-1]
    res = events[-1]["data"]["results"][0]
    assert res["total"] == 10 and res["accuracy"] == 1.0  # fake model always answers "B", dataset answer index 1 == B
    assert len(res["running_accuracy"]) == 10 and set(res["subjects"]) == {"astronomy", "college_biology"}
    assert any(e["type"] == "status" and e.get("phase") == "loading" for e in events)

    events = _events(client, "/api/v1/benchmarks/run/stream", {"benchmark": "gsm8k", "models": [spec], "n_questions": 5, "seed": 1})
    assert events[-1]["data"]["results"][0]["accuracy"] == 1.0


def test_non_stream_endpoints_still_work(env):
    client, url = env
    spec = {"provider": "custom", "model": "fake-model", "base_url": f"{url}/v1", "api_key": "k"}
    r = client.post("/api/v1/llm/evaluate", json={"models": [spec], "items": [{"prompt": "x"}], "modules": ["performance"]})
    assert r.status_code == 200 and r.json()["results"][0]["items"][0]["response"]
    assert client.get("/api/v1/benchmarks").json()[0]["id"] == "mmlu"


def test_unavailable_model_fails_fast_with_clear_message(env):
    client, url = env
    spec = {"provider": "custom", "model": "bad", "base_url": f"{url}/v1", "api_key": "k"}
    events = _events(client, "/api/v1/llm/evaluate/stream", {"models": [spec], "items": [{"prompt": "hi"}] * 5, "modules": ["performance"]})
    assert events[-1]["type"] == "error"
    assert "not available to this API key" in events[-1]["message"] and "Cannot use custom/bad" in events[-1]["message"]
    assert not [e for e in events if e["type"] == "progress"]  # no wasted per-prompt calls
    events = _events(client, "/api/v1/benchmarks/run/stream", {"benchmark": "mmlu", "models": [spec], "n_questions": 5})
    assert events[-1]["type"] == "error" and "Cannot use" in events[-1]["message"]


def test_second_run_reuses_saved_answers(env):
    client, url = env
    spec = {"provider": "custom", "model": "fake-model", "base_url": f"{url}/v1", "api_key": "k"}
    body = {"benchmark": "mmlu", "models": [spec], "n_questions": 120, "seed": 3}
    first = _events(client, "/api/v1/benchmarks/run/stream", body)[-1]["data"]["results"][0]
    second = _events(client, "/api/v1/benchmarks/run/stream", body)[-1]["data"]["results"][0]
    assert first["reused"] == 0 and second["reused"] == 120
