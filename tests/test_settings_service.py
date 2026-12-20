from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import pytest

from app.core.security import encrypt_value
from app.database import Base
from app.models.secret import ApiCredential
from app.services import settings_service


class MockResponse:
    def __init__(self, status_code=200, body=None, text=""):
        self.status_code = status_code
        self._body = body if body is not None else {}
        self.text = text

    def json(self):
        return self._body


class MockClient:
    response = MockResponse()
    last_url = None
    last_headers = None

    def __init__(self, timeout=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url, headers=None):
        MockClient.last_url = url
        MockClient.last_headers = headers
        return MockClient.response


def make_db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def test_fetch_live_models_accepts_direct_key(monkeypatch):
    db = make_db()
    MockClient.response = MockResponse(body={"data": [{"id": "gpt-4o"}, {"id": "gpt-4o-mini"}]})
    monkeypatch.setattr(settings_service.httpx, "Client", MockClient)

    result = settings_service.fetch_live_models(db, "openai", api_key="sk-test")

    assert result["count"] == 2
    assert MockClient.last_headers == {"Authorization": "Bearer sk-test"}
    assert [model["id"] for model in result["models"]] == ["gpt-4o", "gpt-4o-mini"]


def test_fetch_live_models_uses_saved_key(monkeypatch):
    db = make_db()
    db.add(ApiCredential(
        provider="groq",
        encrypted_key=encrypt_value("saved-groq-key"),
        masked_key="saved...",
    ))
    db.commit()
    MockClient.response = MockResponse(body={"data": [{"id": "llama-3.3-70b-versatile"}]})
    monkeypatch.setattr(settings_service.httpx, "Client", MockClient)

    result = settings_service.fetch_live_models(db, "groq")

    assert result["models"][0]["id"] == "llama-3.3-70b-versatile"
    assert MockClient.last_headers == {"Authorization": "Bearer saved-groq-key"}


def test_fetch_live_models_supports_custom_base_url(monkeypatch):
    db = make_db()
    MockClient.response = MockResponse(body={"data": [{"id": "local-model", "owned_by": "local"}]})
    monkeypatch.setattr(settings_service.httpx, "Client", MockClient)

    result = settings_service.fetch_live_models(
        db,
        "custom",
        api_key="optional",
        base_url="http://localhost:11434/v1/",
    )

    assert MockClient.last_url == "http://localhost:11434/v1/models"
    assert result["models"] == [{"id": "local-model", "label": "local-model", "owned_by": "local"}]


def test_custom_endpoint_can_use_a_saved_key(monkeypatch):
    db = make_db()
    settings_service.save_api_key(db, "custom", "saved-custom-key")
    MockClient.response = MockResponse(body={"data": [{"id": "local-model"}]})
    monkeypatch.setattr(settings_service.httpx, "Client", MockClient)

    settings_service.fetch_live_models(
        db, "custom", base_url="http://localhost:11434/v1"
    )

    assert MockClient.last_headers == {"Authorization": "Bearer saved-custom-key"}


@pytest.mark.parametrize(
    ("provider", "field", "valid_item"),
    [
        ("openai", "data", {"id": "gpt-4o"}),
        ("gemini", "models", {"name": "models/gemini-2.0-flash"}),
        ("mistral", "data", {"id": "mistral-small"}),
        ("openrouter", "data", {"id": "openai/gpt-4o"}),
        ("anthropic", "data", {"id": "claude-3-5-haiku"}),
        ("nvidia", "data", {"id": "meta/llama"}),
        ("groq", "data", {"id": "llama-3.3-70b"}),
    ],
)
def test_provider_parsers_ignore_malformed_model_entries(provider, field, valid_item):
    parser = settings_service.PROVIDERS[provider]["parse"]

    parsed = parser({field: [None, "not-a-model", {}, valid_item]})

    assert len(parsed) == 1
    assert parsed[0]["id"]


@pytest.mark.parametrize(
    "body",
    [None, [], "not-an-object", {"data": None}, {"data": {}}, {"models": "invalid"}],
)
def test_provider_parsers_ignore_invalid_response_shapes(body):
    for config in settings_service.PROVIDERS.values():
        assert config["parse"](body) == []


@pytest.mark.parametrize(
    "body",
    [None, [], "not-an-object", {"data": None}, {"data": {}}, {"models": "invalid"}],
)
def test_custom_parser_ignores_invalid_response_shapes(monkeypatch, body):
    db = make_db()
    MockClient.response = MockResponse(body=body)
    monkeypatch.setattr(settings_service.httpx, "Client", MockClient)

    result = settings_service.fetch_live_models(
        db, "custom", base_url="http://localhost:11434/v1"
    )

    assert result["models"] == []


def test_custom_parser_ignores_malformed_entries(monkeypatch):
    db = make_db()
    MockClient.response = MockResponse(
        body={"data": [None, "not-a-model", {}, {"id": "local-model"}]}
    )
    monkeypatch.setattr(settings_service.httpx, "Client", MockClient)

    result = settings_service.fetch_live_models(
        db, "custom", base_url="http://localhost:11434/v1"
    )

    assert result["models"] == [
        {"id": "local-model", "label": "local-model", "owned_by": None}
    ]


def test_save_api_key_survives_duplicate_submit(monkeypatch):
    """A double submit used to 500 with UNIQUE constraint failed: api_credentials.provider."""
    from sqlalchemy.exc import IntegrityError
    from app.services import settings_service as ss
    db = make_db() if "make_db" in globals() else None
    if db is None:
        import pytest; pytest.skip("no db helper")
    ss.save_api_key(db, "nvidia", "nvapi-first")
    real_first = db.query(ss.ApiCredential).filter_by(provider="nvidia").first
    state = {"n": 0}
    orig_commit = db.commit
    def flaky_commit():
        state["n"] += 1
        if state["n"] == 1:
            raise IntegrityError("x", {}, Exception("UNIQUE constraint failed"))
        return orig_commit()
    # simulate: the row did not exist at query time, then another request inserted it first
    monkeypatch.setattr(db, "commit", flaky_commit)
    row = ss.save_api_key(db, "nvidia", "nvapi-second")
    assert row.provider == "nvidia"
