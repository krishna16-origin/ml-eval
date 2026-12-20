"""
Settings service: lets the user store an API key per model provider
(OpenAI, Anthropic, NVIDIA NIM, Groq) from the frontend's Settings panel, and fetches that
provider's *live* list of available models using the stored key.

Keys are encrypted at rest (app/core/security.py) and only ever leave this
service as a masked preview - the raw key is decrypted in-process just long
enough to call the provider and is never returned to the frontend again.
"""
from __future__ import annotations

import datetime
import re
from collections.abc import Mapping
from typing import List, Dict, Any

import httpx
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.security import encrypt_value, decrypt_value, mask_secret
from app.models.secret import ApiCredential


def _model_items(body: Any, key: str) -> list[Mapping[str, Any]]:
    """Return mapping-shaped model entries, ignoring malformed API payloads."""
    if not isinstance(body, Mapping):
        return []
    items = body.get(key, [])
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, Mapping)]


# Each provider: where to call, how to authenticate, and how to pull a
# normalized (id, label, owned_by) tuple out of whatever shape it returns.
PROVIDERS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "label": "OpenAI",
        "models_url": "https://api.openai.com/v1/models",
        "headers": lambda key: {"Authorization": f"Bearer {key}"},
        "parse": lambda body: sorted(
            (
                {"id": str(m["id"]), "label": str(m["id"]), "owned_by": m.get("owned_by")}
                for m in _model_items(body, "data")
                if m.get("id")
            ),
            key=lambda m: m["id"],
        ),
    },
    "gemini": {
        "label": "Google Gemini",
        "models_url": "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
        "headers": lambda key: {"x-goog-api-key": key},
        "parse": lambda body: sorted(
            (
                {
                    "id": str(m["name"]).split("/", 1)[-1],
                    "label": str(m.get("displayName", str(m["name"]).split("/", 1)[-1])),
                    "owned_by": "google",
                }
                for m in _model_items(body, "models")
                if m.get("name")
            ),
            key=lambda m: m["id"],
        ),
    },
    "mistral": {
        "label": "Mistral",
        "models_url": "https://api.mistral.ai/v1/models",
        "headers": lambda key: {"Authorization": f"Bearer {key}"},
        "parse": lambda body: sorted(
            (
                {"id": str(m["id"]), "label": str(m["id"]), "owned_by": m.get("owned_by", "mistral")}
                for m in _model_items(body, "data")
                if m.get("id")
            ),
            key=lambda m: m["id"],
        ),
    },
    "openrouter": {
        "label": "OpenRouter",
        "models_url": "https://openrouter.ai/api/v1/models",
        "headers": lambda key: {"Authorization": f"Bearer {key}"},
        "parse": lambda body: sorted(
            (
                {"id": str(m["id"]), "label": str(m.get("name", m["id"])), "owned_by": m.get("owned_by", "openrouter")}
                for m in _model_items(body, "data")
                if m.get("id")
            ),
            key=lambda m: m["id"],
        ),
    },
    "anthropic": {
        "label": "Anthropic",
        "models_url": "https://api.anthropic.com/v1/models?limit=1000",
        "headers": lambda key: {"x-api-key": key, "anthropic-version": "2023-06-01"},
        "parse": lambda body: [
            {"id": str(m["id"]), "label": str(m.get("display_name", m["id"])), "owned_by": "anthropic"}
            for m in _model_items(body, "data")
            if m.get("id")
        ],
    },
    "nvidia": {
        "label": "NVIDIA NIM",
        "models_url": "https://integrate.api.nvidia.com/v1/models",
        "headers": lambda key: {"Authorization": f"Bearer {key}"},
        "parse": lambda body: sorted(
            (
                {"id": str(m["id"]), "label": str(m["id"]), "owned_by": m.get("owned_by", "nvidia")}
                for m in _model_items(body, "data")
                if m.get("id")
            ),
            key=lambda m: m["id"],
        ),
    },
    "groq": {
        "label": "Groq",
        "models_url": "https://api.groq.com/openai/v1/models",
        "headers": lambda key: {"Authorization": f"Bearer {key}"},
        "parse": lambda body: sorted(
            (
                {"id": str(m["id"]), "label": str(m["id"]), "owned_by": m.get("owned_by", "groq")}
                for m in _model_items(body, "data")
                if m.get("id")
            ),
            key=lambda m: m["id"],
        ),
    },
}


def list_providers() -> List[dict]:
    return [{"id": pid, "label": cfg["label"]} for pid, cfg in PROVIDERS.items()]


_NON_CHAT = re.compile(
    r"(embed|rerank|retriev|guard|content-safety|topic-control|jailbreak|reward|moderation|whisper|tts|speech|"
    r"transcri|audio|realtime|dall-e|gpt-image|imagen|stable-diffusion|sdxl|flux|clip|ocr|parse|deplot|cosmos|"
    r"davinci|babbage|bge-|paligemma|nemoretriever|riva|maxine|fastpitch|studiovoice)",
    re.IGNORECASE,
)


def is_chat_model(model_id: str) -> bool:
    """Heuristic: hide embedding, reranker, guardrail, speech and image models from the chat model list."""
    return not _NON_CHAT.search(model_id)


def _require_provider(provider: str) -> Dict[str, Any]:
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown provider '{provider}'. Choose one of: {list(PROVIDERS.keys())}"
        )
    return PROVIDERS[provider]


def save_api_key(db: Session, provider: str, api_key: str) -> ApiCredential:
    if provider != "custom":
        _require_provider(provider)
    api_key = api_key.strip()
    if not api_key:
        raise ValueError("api_key cannot be empty")

    row = db.query(ApiCredential).filter(ApiCredential.provider == provider).first()
    encrypted = encrypt_value(api_key)
    masked = mask_secret(api_key)

    if row is None:
        row = ApiCredential(provider=provider, encrypted_key=encrypted, masked_key=masked)
        db.add(row)
    else:
        row.encrypted_key = encrypted
        row.masked_key = masked
        row.updated_at = datetime.datetime.utcnow()

    try:
        db.commit()
    except IntegrityError:
        # Two saves for the same provider raced (double click / double submit): update the winner's row.
        db.rollback()
        row = db.query(ApiCredential).filter(ApiCredential.provider == provider).first()
        if row is None:
            raise
        row.encrypted_key = encrypted
        row.masked_key = masked
        row.updated_at = datetime.datetime.utcnow()
        db.commit()
    db.refresh(row)
    return row


def list_api_keys(db: Session) -> List[ApiCredential]:
    return db.query(ApiCredential).order_by(ApiCredential.provider).all()


def delete_api_key(db: Session, provider: str) -> bool:
    row = db.query(ApiCredential).filter(ApiCredential.provider == provider).first()
    if row is None:
        return False
    db.delete(row)
    db.commit()
    return True


def fetch_live_models(
    db: Session,
    provider: str,
    api_key: str | None = None,
    base_url: str | None = None,
) -> dict:
    if provider == "custom":
        base_url = (base_url or "").strip().rstrip("/")
        if not base_url:
            raise ValueError("A base URL is required for the custom endpoint.")
        models_url = base_url if base_url.endswith("/models") else base_url + "/models"
        supplied_key = (api_key or "").strip()
        if not supplied_key:
            row = db.query(ApiCredential).filter(ApiCredential.provider == provider).first()
            if row is not None:
                supplied_key = decrypt_value(row.encrypted_key)
        headers = {"Authorization": f"Bearer {supplied_key}"} if supplied_key else {}
        def parse(body: Any) -> list[dict]:
            raw_models = _model_items(body, "data")
            if not raw_models:
                raw_models = _model_items(body, "models")
            models = []
            for item in raw_models:
                model_id = item.get("id") or item.get("name") or item.get("model")
                if model_id:
                    models.append({
                        "id": str(model_id),
                        "label": str(item.get("name") or item.get("display_name") or model_id),
                        "owned_by": item.get("owned_by"),
                    })
            return sorted(models, key=lambda model: model["id"])
        label = "Custom endpoint"
    else:
        cfg = _require_provider(provider)
        supplied_key = (api_key or "").strip()
        if supplied_key:
            resolved_key = supplied_key
        else:
            row = db.query(ApiCredential).filter(ApiCredential.provider == provider).first()
            if row is None:
                raise ValueError(
                    f"No API key saved for '{provider}' yet. Add one in Settings first."
                )
            resolved_key = decrypt_value(row.encrypted_key)
        models_url = cfg["models_url"]
        headers = cfg["headers"](resolved_key)
        parse = cfg["parse"]
        label = cfg["label"]

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(models_url, headers=headers)
    except httpx.RequestError as e:
        raise ConnectionError(f"Could not reach {label}: {e}") from e

    if resp.status_code == 401:
        raise PermissionError(f"{label} rejected this API key (401 Unauthorized).")
    if resp.status_code >= 400:
        raise ConnectionError(
            f"{label} returned HTTP {resp.status_code}: {resp.text[:200]}"
        )

    try:
        body = resp.json()
    except ValueError as exc:
        raise ConnectionError(f"{label} returned an invalid models response.") from exc
    models = [m for m in parse(body) if provider == "custom" or is_chat_model(m["id"])]
    return {
        "provider": provider,
        "fetched_at": datetime.datetime.utcnow().isoformat() + "Z",
        "count": len(models),
        "models": models,
    }
