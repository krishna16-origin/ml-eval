"""
Experiment model: one row per evaluation run (classification, regression,
and later LLM/RAG/benchmarking runs all reuse this same table).

Keeping this generic now avoids a schema migration when the LLM-eval and
RAG-eval modules are added in later phases - they'll just write a different
`task_type` and a different shaped `metrics` payload.
"""
import datetime
import uuid

from sqlalchemy import Column, String, DateTime, JSON

from app.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(String, primary_key=True, default=_uuid)
    name = Column(String, nullable=True, index=True)
    task_type = Column(String, nullable=False, index=True)  # "classification" | "regression"
    dataset_info = Column(JSON, nullable=True)   # e.g. n_samples, n_classes, labels
    metrics = Column(JSON, nullable=False)        # computed metric results
    extra_metadata = Column(JSON, nullable=True)  # model name, params, notes, etc.
    created_at = Column(DateTime, default=datetime.datetime.utcnow, index=True)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "task_type": self.task_type,
            "dataset_info": self.dataset_info,
            "metrics": self.metrics,
            "extra_metadata": self.extra_metadata,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
