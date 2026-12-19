from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.llm import LLMEvaluationRequest
from app.services import llm_eval_service

router = APIRouter(prefix="/api/v1/llm", tags=["LLM Evaluation"])


@router.get("/samples")
def list_llm_samples():
    return llm_eval_service.list_samples()


@router.post("/evaluate")
def evaluate_llm(request: LLMEvaluationRequest, db: Session = Depends(get_db)):
    try:
        return llm_eval_service.evaluate(db, request)
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        db.rollback()
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except ConnectionError as exc:
        db.rollback()
        raise HTTPException(status_code=502, detail=str(exc)) from exc
