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
from typing import List, Dict, Any

import httpx
from sqlalchemy.orm import Session

from app.core.security import encrypt_value, decrypt_value, mask_secret
from app.models.secret import ApiCredential

# Each provider: where to call, how to authenticate, and how to pull a
# normalized (id, label, owned_by) tuple out of whatever shape it returns.
PROVIDERS: Dict[str, Dict[str, Any]] = {
    "openai": {
        "label": "OpenAI",
        "models_url": "https://api.openai.com/v1/models",
        "headers": lambda key: {"Authorization": f"Bearer {key}"},
        "parse": lambda body: sorted(
            (
                {"id": m["id"], "label": m["id"], "owned_by": m.get("owned_by")}
                for m in body.get("data", [])
            ),
            key=lambda m: m["id"],
        ),
    },
    "anthropic": {
        "label": "Anthropic",
        "models_url": "https://api.anthropic.com/v1/models?limit=1000",
        "headers": lambda key: {"x-api-key": key, "anthropic-version": "2023-06-01"},
        "parse": lambda body: [
            {"id": m["id"], "label": m.get("display_name", m["id"]), "owned_by": "anthropic"}
            for m in body.get("data", [])
        ],
    },
    "nvidia": {
        "label": "NVIDIA NIM",
        "models_url": "https://integrate.api.nvidia.com/v1/models",
        "headers": lambda key: {"Authorization": f"Bearer {key}"},
        "parse": lambda body: sorted(
            (
                {"id": m["id"], "label": m["id"], "owned_by": m.get("owned_by", "nvidia")}
                for m in body.get("data", [])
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
                {"id": m["id"], "label": m["id"], "owned_by": m.get("owned_by", "groq")}
                for m in body.get("data", [])
            ),
            key=lambda m: m["id"],
        ),
    },
}


def list_providers() -> List[dict]:
    return [{"id": pid, "label": cfg["label"]} for pid, cfg in PROVIDERS.items()]


def _require_provider(provider: str) -> Dict[str, Any]:
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown provider '{provider}'. Choose one of: {list(PROVIDERS.keys())}"
        )
    return PROVIDERS[provider]


def save_api_key(db: Session, provider: str, api_key: str) -> ApiCredential:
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


def fetch_live_models(db: Session, provider: str) -> dict:
    cfg = _require_provider(provider)
    row = db.query(ApiCredential).filter(ApiCredential.provider == provider).first()
    if row is None:
        raise ValueError(
            f"No API key saved for '{provider}' yet. Add one in Settings first."
        )

    api_key = decrypt_value(row.encrypted_key)
    headers = cfg["headers"](api_key)

    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(cfg["models_url"], headers=headers)
    except httpx.RequestError as e:
        raise ConnectionError(f"Could not reach {cfg['label']}: {e}") from e

    if resp.status_code == 401:
        raise PermissionError(f"{cfg['label']} rejected this API key (401 Unauthorized).")
    if resp.status_code >= 400:
        raise ConnectionError(
            f"{cfg['label']} returned HTTP {resp.status_code}: {resp.text[:200]}"
        )

    models = cfg["parse"](resp.json())
    return {
        "provider": provider,
        "fetched_at": datetime.datetime.utcnow().isoformat() + "Z",
        "count": len(models),
        "models": models,
    }
