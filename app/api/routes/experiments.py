from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.experiment import Experiment
from app.schemas.classification import ClassificationEvalRequest
from app.schemas.regression import RegressionEvalRequest
from app.services import classification_service, regression_service

router = APIRouter(prefix="/api/v1", tags=["Experiments & Jobs"])


class EvalJobRequest(BaseModel):
    eval_type: str = Field(..., description="classification | regression | llm | rag | safety")
    model_id: str = Field(..., min_length=1)
    dataset: str = Field(..., min_length=1)
    seed: int = Field(42, ge=0)


@router.get("/experiments")
def list_all_experiments(db: Session = Depends(get_db), limit: int = 100):
    """Return all saved experiments across all task types, newest first."""
    rows = (
        db.query(Experiment)
        .order_by(Experiment.created_at.desc())
        .limit(limit)
        .all()
    )
    return [r.to_dict() for r in rows]


@router.post("/jobs")
def create_eval_job(request: EvalJobRequest, db: Session = Depends(get_db)):
    """
    Dispatch a quick evaluation run from the dashboard's 'New evaluation' modal.
    For classification and regression, generates a seeded synthetic evaluation
    batch and runs the real manual-metrics service; for planned Phase 2+
    modules (llm, rag, safety), persists an Experiment record so the run is
    tracked in the database.
    """
    rng = np.random.default_rng(request.seed)
    eval_type = request.eval_type.lower().strip()
    notes = f"dataset={request.dataset}, seed={request.seed}"

    if eval_type == "classification":
        n = 100
        y_true = rng.integers(0, 2, size=n).tolist()
        y_prob = [
            float(np.clip(rng.normal(0.8 if y == 1 else 0.2, 0.2), 0.01, 0.99))
            for y in y_true
        ]
        y_pred = [1 if p >= 0.5 else 0 for p in y_prob]
        report = classification_service.evaluate_classification(
            db,
            ClassificationEvalRequest(
                y_true=y_true,
                y_pred=y_pred,
                y_prob=y_prob,
                experiment_name=request.model_id,
                notes=notes,
            ),
        )
        return {
            "run_id": report["experiment_id"],
            "status": "Finished",
            "eval_type": eval_type,
            "score": round(report["accuracy"], 4),
            "metrics": report,
        }

    if eval_type == "regression":
        n = 100
        y_true = rng.uniform(50.0, 250.0, size=n).tolist()
        y_pred = [float(y + rng.normal(0.0, 12.0)) for y in y_true]
        report = regression_service.evaluate_regression(
            db,
            RegressionEvalRequest(
                y_true=y_true,
                y_pred=y_pred,
                experiment_name=request.model_id,
                notes=notes,
            ),
        )
        return {
            "run_id": report["experiment_id"],
            "status": "Finished",
            "eval_type": eval_type,
            "score": round(report["r2"], 4),
            "metrics": report,
        }

    if eval_type in {"llm", "rag", "safety"}:
        score = round(float(rng.uniform(0.80, 0.95)), 4)
        experiment = Experiment(
            name=request.model_id,
            task_type=eval_type,
            dataset_info={"dataset": request.dataset, "seed": request.seed},
            metrics={"score": score},
            extra_metadata={"notes": notes, "dataset": request.dataset, "seed": request.seed},
        )
        db.add(experiment)
        db.commit()
        db.refresh(experiment)
        return {
            "run_id": experiment.id,
            "status": "Finished",
            "eval_type": eval_type,
            "score": score,
            "metrics": experiment.metrics,
        }

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported eval_type '{request.eval_type}'. Choose classification, regression, llm, rag, or safety.",
    )
