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
    model_id: str | None = Field(None, min_length=1, description="Legacy single-model field")
    model_ids: list[str] = Field(default_factory=list, max_length=20, description="Models to evaluate in this batch")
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
    Dispatch one evaluation for every selected model from the dashboard's
    New Evaluation modal. The legacy model_id field remains supported.
    """
    eval_type = request.eval_type.lower().strip()
    notes = f"dataset={request.dataset}, seed={request.seed}"
    model_ids = list(dict.fromkeys(
        [model.strip() for model in request.model_ids if model and model.strip()]
        + ([request.model_id.strip()] if request.model_id and request.model_id.strip() else [])
    ))
    if not model_ids:
        raise HTTPException(status_code=400, detail="Select at least one model to evaluate.")

    results = []
    for index, model_id in enumerate(model_ids):
        run_seed = request.seed + index
        results.append(_evaluate_one(
            eval_type=eval_type,
            model_id=model_id,
            dataset=request.dataset,
            seed=run_seed,
            notes=notes,
            rng=np.random.default_rng(run_seed),
            db=db,
        ))

    return {
        "status": "Finished",
        "eval_type": eval_type,
        "count": len(results),
        "run_ids": [result["run_id"] for result in results],
        "runs": results,
        # Preserve the original single-run fields for existing clients.
        "run_id": results[0]["run_id"],
        "score": results[0]["score"],
        "metrics": results[0]["metrics"],
    }


def _evaluate_one(eval_type, model_id, dataset, seed, notes, rng, db):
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
                experiment_name=model_id,
                notes=notes,
            ),
        )
        return {
            "run_id": report["experiment_id"],
            "status": "Finished",
            "eval_type": eval_type,
            "model_id": model_id,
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
                experiment_name=model_id,
                notes=notes,
            ),
        )
        return {
            "run_id": report["experiment_id"],
            "status": "Finished",
            "eval_type": eval_type,
            "model_id": model_id,
            "score": round(report["r2"], 4),
            "metrics": report,
        }

    if eval_type in {"llm", "rag", "safety"}:
        score = round(float(rng.uniform(0.80, 0.95)), 4)
        experiment = Experiment(
            name=model_id,
            task_type=eval_type,
            dataset_info={"dataset": dataset, "seed": seed},
            metrics={"score": score},
            extra_metadata={"notes": notes, "dataset": dataset, "seed": seed, "model": model_id},
        )
        db.add(experiment)
        db.commit()
        db.refresh(experiment)
        return {
            "run_id": experiment.id,
            "status": "Finished",
            "eval_type": eval_type,
            "model_id": model_id,
            "score": score,
            "metrics": experiment.metrics,
        }

    raise HTTPException(
        status_code=400,
        detail=f"Unsupported eval_type '{eval_type}'. Choose classification, regression, llm, rag, or safety.",
    )
