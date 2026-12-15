from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.settings import SaveApiKeyRequest, ApiKeyInfo, ProviderInfo, LiveModelsResponse
from app.services import settings_service

router = APIRouter(prefix="/api/v1/settings", tags=["Settings & Secrets"])


@router.get("/providers", response_model=list[ProviderInfo])
def get_providers(db: Session = Depends(get_db)):
    """Supported providers, and whether each already has a saved key."""
    configured = {row.provider for row in settings_service.list_api_keys(db)}
    return [
        {**p, "configured": p["id"] in configured} for p in settings_service.list_providers()
    ]


@router.get("/api-keys", response_model=list[ApiKeyInfo])
def get_api_keys(db: Session = Depends(get_db)):
    """List configured providers with a masked preview of each key - never the raw key."""
    return [row.to_dict() for row in settings_service.list_api_keys(db)]


@router.post("/api-keys", response_model=ApiKeyInfo, status_code=201)
def save_api_key(request: SaveApiKeyRequest, db: Session = Depends(get_db)):
    try:
        row = settings_service.save_api_key(db, request.provider, request.api_key)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return row.to_dict()


@router.delete("/api-keys/{provider}")
def delete_api_key(provider: str, db: Session = Depends(get_db)):
    deleted = settings_service.delete_api_key(db, provider)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"No saved key for '{provider}'")
    return {"deleted": True, "provider": provider}


@router.get("/models/{provider}", response_model=LiveModelsResponse)
def get_live_models(provider: str, db: Session = Depends(get_db)):
    """
    Live model list straight from the provider, using the API key saved for
    it. This is what powers the "live models" view in Settings.
    """
    try:
        return settings_service.fetch_live_models(db, provider)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e))
    except ConnectionError as e:
        raise HTTPException(status_code=502, detail=str(e))
