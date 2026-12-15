from sqlalchemy.orm import Session

from app.core.metrics.regression_metrics import full_regression_report
from app.models.experiment import Experiment


def evaluate_regression(db: Session, request) -> dict:
    report = full_regression_report(y_true=request.y_true, y_pred=request.y_pred)

    experiment = Experiment(
        name=request.experiment_name,
        task_type="regression",
        dataset_info={"n_samples": report["n_samples"]},
        metrics=report,
        extra_metadata={"notes": request.notes} if request.notes else None,
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)

    report["experiment_id"] = experiment.id
    return report
