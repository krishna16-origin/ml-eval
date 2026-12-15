from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class RegressionEvalRequest(BaseModel):
    y_true: List[float] = Field(..., description="Ground-truth continuous values")
    y_pred: List[float] = Field(..., description="Predicted continuous values")
    experiment_name: Optional[str] = Field(None, description="Human-readable name to store this run under")
    notes: Optional[str] = Field(None, description="Free-text notes, e.g. model/config used")

    @field_validator("y_pred")
    @classmethod
    def lengths_match(cls, v, info):
        y_true = info.data.get("y_true")
        if y_true is not None and len(v) != len(y_true):
            raise ValueError("y_true and y_pred must be the same length")
        return v


class ResidualAnalysis(BaseModel):
    residuals: List[float]
    mean_residual: float
    std_residual: float
    min_residual: float
    max_residual: float
    median_residual: float


class RegressionEvalResponse(BaseModel):
    experiment_id: str
    mae: float
    mse: float
    rmse: float
    r2: float
    residual_analysis: ResidualAnalysis
    n_samples: int
