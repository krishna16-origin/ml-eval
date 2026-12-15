from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sqlalchemy.orm import Session

from app.core.metrics.classification_metrics import (
    full_classification_report,
    cross_validate_classifier,
)
from app.models.experiment import Experiment

_MODEL_REGISTRY = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000),
    "random_forest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    "svm": lambda: SVC(probability=True, random_state=42),
}


def evaluate_classification(db: Session, request) -> dict:
    report = full_classification_report(
        y_true=request.y_true,
        y_pred=request.y_pred,
        y_prob=request.y_prob,
        labels=request.labels,
    )

    experiment = Experiment(
        name=request.experiment_name,
        task_type="classification",
        dataset_info={"n_samples": len(request.y_true), "labels": report["labels"]},
        metrics=report,
        extra_metadata={"notes": request.notes} if request.notes else None,
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)

    report["experiment_id"] = experiment.id
    return report


def run_cross_validation(db: Session, request) -> dict:
    if request.model not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{request.model}'. Choose one of: {list(_MODEL_REGISTRY.keys())}"
        )

    estimator = _MODEL_REGISTRY[request.model]()
    result = cross_validate_classifier(
        estimator=estimator,
        X=request.X,
        y=request.y,
        cv=request.cv,
        scoring=request.scoring,
    )
    result["model"] = request.model

    experiment = Experiment(
        name=request.experiment_name,
        task_type="classification_cv",
        dataset_info={"n_samples": len(request.y), "n_features": len(request.X[0]) if request.X else 0},
        metrics=result,
        extra_metadata={"model": request.model},
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)

    result["experiment_id"] = experiment.id
    return result
