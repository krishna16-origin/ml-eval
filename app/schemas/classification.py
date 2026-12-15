from typing import List, Optional, Union, Any, Dict

from pydantic import BaseModel, Field, field_validator

Label = Union[int, str]


class ClassificationEvalRequest(BaseModel):
    y_true: List[Label] = Field(..., description="Ground-truth labels")
    y_pred: List[Label] = Field(..., description="Predicted labels")
    y_prob: Optional[List[float]] = Field(
        None, description="Predicted probability for the positive class (binary only, enables ROC-AUC)"
    )
    labels: Optional[List[Label]] = Field(None, description="Explicit label set/order; inferred if omitted")
    experiment_name: Optional[str] = Field(None, description="Human-readable name to store this run under")
    notes: Optional[str] = Field(None, description="Free-text notes, e.g. model/config used")

    @field_validator("y_pred")
    @classmethod
    def lengths_match(cls, v, info):
        y_true = info.data.get("y_true")
        if y_true is not None and len(v) != len(y_true):
            raise ValueError("y_true and y_pred must be the same length")
        return v


class PerClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class AverageMetrics(BaseModel):
    precision: float
    recall: float
    f1: float


class ClassificationEvalResponse(BaseModel):
    experiment_id: str
    labels: List[Any]
    confusion_matrix: List[List[int]]
    accuracy: float
    per_class: Dict[str, PerClassMetrics]
    macro_avg: AverageMetrics
    weighted_avg: AverageMetrics
    roc_auc: Optional[float] = None


class CrossValidationRequest(BaseModel):
    X: List[List[float]] = Field(..., description="Feature matrix, rows = samples")
    y: List[Label] = Field(..., description="Target labels")
    model: str = Field("logistic_regression", description="logistic_regression | random_forest | svm")
    cv: int = Field(5, ge=2, le=20)
    scoring: str = Field("accuracy", description="accuracy | precision | recall | f1")
    experiment_name: Optional[str] = None


class CrossValidationResponse(BaseModel):
    experiment_id: str
    model: str
    scoring: str
    cv_folds: int
    fold_scores: List[float]
    mean_score: float
    std_score: float
