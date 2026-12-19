from typing import List, Optional

from pydantic import BaseModel, Field


class SaveApiKeyRequest(BaseModel):
    provider: str = Field(..., description="e.g. 'openai' | 'anthropic'")
    api_key: str = Field(..., min_length=1)


class ApiKeyInfo(BaseModel):
    provider: str
    masked_key: str
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class ProviderInfo(BaseModel):
    id: str
    label: str
    configured: bool


class ListModelsRequest(BaseModel):
    provider: str = Field(..., min_length=1)
    api_key: Optional[str] = None
    base_url: Optional[str] = None


class LiveModel(BaseModel):
    id: str
    label: Optional[str] = None
    owned_by: Optional[str] = None


class LiveModelsResponse(BaseModel):
    provider: str
    fetched_at: str
    count: int
    models: List[LiveModel]
