from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.experiment import Experiment
from app.schemas.classification import (
    ClassificationEvalRequest,
    ClassificationEvalResponse,
    CrossValidationRequest,
    CrossValidationResponse,
)
from app.services import classification_service

router = APIRouter(prefix="/api/v1/classification", tags=["Classification Evaluation"])


@router.post("/evaluate", response_model=ClassificationEvalResponse)
def evaluate(request: ClassificationEvalRequest, db: Session = Depends(get_db)):
    """
    Evaluate classification predictions: accuracy, precision/recall/F1
    (per-class, macro, weighted), confusion matrix, and ROC-AUC when
    y_prob is supplied for a binary task. Persists the run as an experiment.
    """
    try:
        return classification_service.evaluate_classification(db, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/cross-validate", response_model=CrossValidationResponse)
def cross_validate(request: CrossValidationRequest, db: Session = Depends(get_db)):
    """
    Run K-Fold cross-validation for a given model (logistic_regression,
    random_forest, svm) over a provided feature matrix and labels.
    """
    try:
        return classification_service.run_cross_validation(db, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db), limit: int = 50):
    rows = (
        db.query(Experiment)
        .filter(Experiment.task_type.in_(["classification", "classification_cv"]))
        .order_by(Experiment.created_at.desc())
        .limit(limit)
        .all()
    )
    return [r.to_dict() for r in rows]


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str, db: Session = Depends(get_db)):
    row = db.query(Experiment).filter(Experiment.id == experiment_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return row.to_dict()
