from pydantic import BaseModel, Field
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.experiment import Experiment
from app.services import live_eval_service

router = APIRouter(prefix="/api/v1", tags=["Experiments & Jobs"])


class ModelSelection(BaseModel):
    provider: str = Field(..., min_length=1)
    model_id: str = Field(..., min_length=1)


class EvalJobRequest(BaseModel):
    eval_type: str = Field(..., description="classification | regression | llm | rag | safety | benchmark")
    model_selections: list[ModelSelection] = Field(default_factory=list, max_length=20)
    # Retained for older clients; live evaluation needs provider + model_id pairs.
    model_id: str | None = Field(None, min_length=1)
    provider: str | None = Field(None, min_length=1)
    model_ids: list[str] = Field(default_factory=list, max_length=20)
    dataset: str = Field(..., min_length=1)
    seed: int = Field(42, ge=0)


@router.get("/datasets")
def list_datasets():
    """Return the built-in datasets that can be evaluated live."""
    return live_eval_service.list_datasets()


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
    """Run the selected provider models against the selected live dataset."""
    selections = list(request.model_selections)
    if not selections and request.model_id and request.provider:
        selections = [ModelSelection(provider=request.provider, model_id=request.model_id)]
    if not selections:
        raise HTTPException(status_code=400, detail="Select models with their providers before starting an evaluation.")

    results = []
    for selection in selections:
        try:
            live = live_eval_service.evaluate_live_model(
                db=db,
                provider=selection.provider,
                model_id=selection.model_id,
                dataset_id=request.dataset,
            )
            metrics = live["metrics"]
            score = metrics.get("r2") if live["task_type"] == "regression" else metrics.get("accuracy")
            experiment = Experiment(
                name=selection.model_id,
                task_type=live["task_type"],
                dataset_info={
                    "dataset": request.dataset,
                    "provider": selection.provider,
                    "sample_count": metrics.get("total"),
                },
                metrics=metrics,
                extra_metadata={
                    "provider": selection.provider,
                    "model": selection.model_id,
                    "predictions": live["predictions"],
                    "started_at": live["started_at"],
                    "finished_at": live["finished_at"],
                },
            )
            db.add(experiment)
            db.commit()
            db.refresh(experiment)
            results.append({
                "run_id": experiment.id,
                "status": "Finished",
                "provider": selection.provider,
                "model_id": selection.model_id,
                "dataset": request.dataset,
                "task_type": live["task_type"],
                "score": score,
                "metrics": metrics,
                "predictions": live["predictions"],
            })
        except (ValueError, ConnectionError, PermissionError) as exc:
            db.rollback()
            results.append({
                "status": "Error",
                "provider": selection.provider,
                "model_id": selection.model_id,
                "dataset": request.dataset,
                "error": str(exc),
            })

    successful = [result for result in results if result["status"] == "Finished"]
    failed = [result for result in results if result["status"] == "Error"]
    return {
        "status": "Finished" if successful and not failed else ("Partial" if successful else "Error"),
        "eval_type": request.eval_type.lower().strip(),
        "dataset": request.dataset,
        "count": len(results),
        "successful": len(successful),
        "failed": len(failed),
        "run_ids": [result["run_id"] for result in successful],
        "runs": results,
    }
