from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.llm import ArenaRequest, LLMEvaluationRequest
from app.services import llm_eval_service
from app.services.streaming import cancel_run, clean_json, ndjson_stream

router = APIRouter(prefix="/api/v1/llm", tags=["LLM Evaluation"])


@router.get("/samples")
def list_llm_samples():
    return llm_eval_service.list_samples()


STREAM_HEADERS = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}


@router.post("/evaluate/stream")
def evaluate_llm_stream(request: LLMEvaluationRequest, run_id: str | None = None):
    """Same evaluation as /evaluate, but streams NDJSON progress events and ends with a `result` event."""
    return StreamingResponse(
        ndjson_stream(lambda db, emit, cancel: llm_eval_service.evaluate(db, request, emit, cancel), run_id),
        media_type="application/x-ndjson",
        headers=STREAM_HEADERS,
    )


@router.post("/evaluate")
def evaluate_llm(request: LLMEvaluationRequest, db: Session = Depends(get_db)):
    try:
        return clean_json(llm_eval_service.evaluate(db, request))
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        db.rollback()
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except ConnectionError as exc:
        db.rollback()
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/compare/stream")
def compare_stream(request: ArenaRequest, run_id: str | None = None):
    """Model Arena: stream both answers as NDJSON."""
    return StreamingResponse(
        ndjson_stream(lambda db, emit, cancel: llm_eval_service.compare(db, request, emit, cancel), run_id),
        media_type="application/x-ndjson",
        headers=STREAM_HEADERS,
    )


@router.post("/runs/{run_id}/cancel")
def cancel(run_id: str):
    """Stop button for any streaming run (evaluation, benchmark or arena)."""
    cancel_run(run_id)
    return {"cancelled": run_id}
