from pydantic import BaseModel, Field

from app.schemas.llm import LLMModelSpec


class BenchmarkRunRequest(BaseModel):
    benchmark: str = Field(..., min_length=1, max_length=60)
    models: list[LLMModelSpec] = Field(..., min_length=1, max_length=4)
    n_questions: int = Field(30, ge=5, le=15000)
    time_limit_min: float | None = Field(None, gt=0, le=1440)
    resume: bool = True
    seed: int = Field(42, ge=0, le=2**31 - 1)
    max_tokens: int | None = Field(None, ge=16, le=4096)
    concurrency: int = Field(4, ge=1, le=8)
