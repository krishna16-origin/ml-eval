import pytest
from app.services.settings_service import is_chat_model


@pytest.mark.parametrize("model_id,ok", [
    ("meta/llama-3.1-8b-instruct", True), ("gpt-4o-mini", True), ("nvidia/llama-3.3-nemotron-super-49b-v1", True),
    ("nvidia/llama-3.1-nemoguard-8b-topic-control", False), ("nvidia/llama-3.2-nv-embedqa-1b-v2", False),
    ("nvidia/nv-rerankqa-mistral-4b-v3", False), ("text-embedding-3-small", False), ("whisper-large-v3", False),
    ("dall-e-3", False), ("llama-guard-4-12b", False),
])
def test_is_chat_model(model_id, ok):
    assert is_chat_model(model_id) is ok
