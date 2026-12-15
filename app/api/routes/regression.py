from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.experiment import Experiment
from app.schemas.regression import RegressionEvalRequest, RegressionEvalResponse
from app.services import regression_service

router = APIRouter(prefix="/api/v1/regression", tags=["Regression Evaluation"])


@router.post("/evaluate", response_model=RegressionEvalResponse)
def evaluate(request: RegressionEvalRequest, db: Session = Depends(get_db)):
    """
    Evaluate regression predictions: MAE, MSE, RMSE, R-squared, and a
    residual analysis bundle. Persists the run as an experiment.
    """
    try:
        return regression_service.evaluate_regression(db, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db), limit: int = 50):
    rows = (
        db.query(Experiment)
        .filter(Experiment.task_type == "regression")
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
