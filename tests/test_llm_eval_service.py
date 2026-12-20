import json as json_lib

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.schemas.llm import LLMEvaluationRequest
from app.services import llm_eval_service


class MockResponse:
    def __init__(self, body, status_code=200, text=""):
        self.body = body
        self.status_code = status_code
        self.text = text

    def json(self):
        return self.body


class MockClient:
    calls = []

    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def post(self, url, headers=None, json=None):
        MockClient.calls.append((url, headers, json))
        messages = json["messages"]
        user_content = messages[-1]["content"]
        if user_content.startswith("Evaluate the model response"):
            metrics = llm_eval_service.METRIC_KEYS["quality"]
            return MockResponse({
                "choices": [{
                    "message": {
                        "content": json_lib.dumps({
                            "scores": {metric: 0.9 for metric in metrics},
                            "notes": "Supported and complete.",
                        })
                    }
                }],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20},
            })
        return MockResponse({
            "choices": [{"message": {"content": "Backups help restore lost data."}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8},
        })


def make_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def test_evaluate_calls_live_model_and_judge_and_persists_metrics(monkeypatch):
    db = make_db()
    MockClient.calls = []
    monkeypatch.setattr(llm_eval_service.httpx, "Client", MockClient)
    request = LLMEvaluationRequest.model_validate({
        "models": [{"provider": "openai", "model": "gpt-test", "api_key": "test-key"}],
        "items": [{
            "id": "prompt-1",
            "prompt": "Why are backups useful?",
            "reference": "They allow recovery after data loss.",
        }],
        "modules": ["quality"],
    })

    result = llm_eval_service.evaluate(db, request)

    assert len(MockClient.calls) == 3  # access check + model + judge
    assert all(call[0] == llm_eval_service.CHAT_URLS["openai"] for call in MockClient.calls)
    assert all(call[1]["Authorization"] == "Bearer test-key" for call in MockClient.calls)
    model_prompt = MockClient.calls[1][2]["messages"][-1]["content"]
    assert "Why are backups useful?" in model_prompt
    assert "They allow recovery after data loss." not in model_prompt
    evaluated = result["results"][0]
    assert evaluated["items"][0]["response"] == "Backups help restore lost data."
    assert evaluated["module_scores"]["quality"] == 0.9
    assert evaluated["metrics"]["answer_correctness"] == 0.9
    assert evaluated["performance"]["input_tokens"] == 12
    assert evaluated["performance"]["output_tokens"] == 8
    assert evaluated["performance"]["ttft_s_mean"] is None
    assert evaluated["run_id"] == result["run_ids"][0]
    assert db.query(llm_eval_service.Experiment).count() == 1


def test_evaluate_surfaces_live_provider_failure_without_fabricated_response(monkeypatch):
    db = make_db()

    class FailedClient(MockClient):
        def post(self, url, headers=None, json=None):
            return MockResponse(
                {"error": {"message": "invalid model"}},
                status_code=400,
                text='{"error":"invalid model"}',
            )

    monkeypatch.setattr(llm_eval_service.httpx, "Client", FailedClient)
    request = LLMEvaluationRequest.model_validate({
        "models": [{"provider": "openai", "model": "gpt-test", "api_key": "test-key"}],
        "items": [{"prompt": "Run a real request."}],
        "modules": ["performance"],
    })

    import pytest
    with pytest.raises(ConnectionError, match="Cannot use openai/gpt-test.*HTTP 400"):
        llm_eval_service.evaluate(db, request)  # fails once, up front, instead of failing every prompt
    assert db.query(llm_eval_service.Experiment).count() == 0


def test_live_evaluation_route_is_registered():
    from app.main import app

    assert any(
        route.path == "/api/v1/llm/evaluate" and "POST" in route.methods
        for route in app.routes
    )
