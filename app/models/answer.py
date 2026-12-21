"""Saved benchmark answers, so a long run can resume instead of paying twice."""
from sqlalchemy import JSON, Column, String

from app.database import Base


class BenchmarkAnswer(Base):
    __tablename__ = "benchmark_answers"

    key = Column(String, primary_key=True)  # hash of model, settings and prompt
    result = Column(JSON, nullable=False)
