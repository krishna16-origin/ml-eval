from pydantic import BaseModel, Field
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.experiment import Experiment
from app.schemas.settings import ListModelsRequest, LiveModelsResponse
from app.services import live_eval_service
from app.services import settings_service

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


@router.get("/llm/providers")
def list_llm_providers(db: Session = Depends(get_db)):
    """Provider definitions plus whether a key is saved on this server."""
    configured = {row.provider for row in settings_service.list_api_keys(db)}
    providers = settings_service.list_providers()
    providers.extend([
        {"id": "gemini", "label": "Google Gemini"},
        {"id": "mistral", "label": "Mistral"},
        {"id": "openrouter", "label": "OpenRouter"},
        {"id": "custom", "label": "Custom endpoint"},
    ])
    unique = {provider["id"]: provider for provider in providers}
    return [
        {
            "id": provider_id,
            "label": provider["label"],
            "has_saved_key": provider_id in configured,
        }
        for provider_id, provider in unique.items()
    ]


@router.get("/llm/samples")
def list_llm_samples():
    return {}


@router.post("/llm/models", response_model=LiveModelsResponse)
def list_llm_models(request: ListModelsRequest, db: Session = Depends(get_db)):
    """Discover live models for a provider or OpenAI-compatible endpoint."""
    try:
        return settings_service.fetch_live_models(
            db,
            request.provider,
            api_key=request.api_key,
            base_url=request.base_url,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except ConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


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
