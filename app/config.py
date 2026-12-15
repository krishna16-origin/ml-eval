"""
Central configuration for OpenEval backend.

All settings are environment-driven so the same code runs against SQLite
locally and PostgreSQL in a real deployment, with zero code changes.
"""
import os
from functools import lru_cache


class Settings:
    # App metadata
    APP_NAME: str = "OpenEval - ML & LLM Evaluation Platform"
    APP_VERSION: str = "0.1.0-ml-eval"

    # Database: defaults to a local SQLite file, override via env var for Postgres
    # e.g. DATABASE_URL=postgresql+psycopg2://user:pass@host:5432/openeval
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./openeval.db")

    # CORS - comma separated list of allowed origins, "*" allows all (dev only)
    CORS_ORIGINS: list = os.getenv("CORS_ORIGINS", "*").split(",")

    # Cross-validation defaults
    DEFAULT_CV_FOLDS: int = int(os.getenv("DEFAULT_CV_FOLDS", "5"))
    RANDOM_STATE: int = int(os.getenv("RANDOM_STATE", "42"))


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
