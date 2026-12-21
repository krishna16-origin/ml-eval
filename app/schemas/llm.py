from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, model_validator


MetricModule = Literal[
    "quality",
    "hallucination",
    "reasoning",
    "rag",
    "safety",
    "coding",
    "performance",
]


class LLMModelSpec(BaseModel):
    provider: str = Field(..., min_length=1, max_length=40)
    model: str = Field(..., min_length=1, max_length=200)
    api_key: str | None = Field(None, max_length=4096)
    base_url: str | None = Field(None, max_length=2048)
    price_in: float | None = Field(None, ge=0)
    price_out: float | None = Field(None, ge=0)
    # Limits of this API key; blank means no limit.
    rpm: int | None = Field(None, ge=1)
    rpd: int | None = Field(None, ge=1)
    tpm: int | None = Field(None, ge=1)
    tps: float | None = Field(None, gt=0)
    _cancel: Any = PrivateAttr(None)
    _notify: Any = PrivateAttr(None)
    _deadline: float | None = PrivateAttr(None)


class LLMEvaluationItem(BaseModel):
    id: str | None = Field(None, max_length=200)
    prompt: str = Field(..., min_length=1, max_length=20000)
    reference: str | None = Field(None, max_length=20000)
    context: str | None = Field(None, max_length=20000)
    category: str | None = Field(None, max_length=200)


class LLMEvaluationRequest(BaseModel):
    models: list[LLMModelSpec] = Field(..., min_length=1, max_length=6)
    judge: LLMModelSpec | None = None
    items: list[LLMEvaluationItem] = Field(..., min_length=1, max_length=500)
    modules: list[MetricModule] = Field(..., min_length=1)
    max_tokens: int = Field(512, ge=16, le=4096)
    system_prompt: str = Field("", max_length=10000)
    concurrency: int = Field(4, ge=1, le=8)

    @model_validator(mode="after")
    def require_unique_modules(self):
        if len(set(self.modules)) != len(self.modules):
            raise ValueError("modules must not contain duplicates")
        return self


class ArenaRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=20000)
    model_a: LLMModelSpec
    model_b: LLMModelSpec
    system_prompt: str = Field("", max_length=10000)
    max_tokens: int = Field(1024, ge=16, le=4096)
