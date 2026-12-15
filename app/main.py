"""
OpenEval backend - Phase 1: ML Classification + Regression Evaluation.

Run locally (no Docker needed):
    uvicorn app.main:app --reload --port 8000

Then open http://127.0.0.1:8000 for the dashboard or
http://127.0.0.1:8000/docs for interactive API docs.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import settings
from app.database import init_db
from app.api.routes import (
    classification,
    experiments,
    health,
    regression,
    settings as settings_routes,
)

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Open-source, industry-grade model evaluation platform. "
        "Phase 1 covers ML classification and regression evaluation; "
        "LLM evaluation, RAG evaluation, benchmarking, robustness/safety "
        "and experiment tracking modules plug into this same backend "
        "in later phases."
    ),
)

allow_wildcard_cors = "*" in settings.CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=not allow_wildcard_cors,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(classification.router)
app.include_router(regression.router)
app.include_router(experiments.router)
app.include_router(settings_routes.router)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/api")
def api_info():
    return {
        "message": "OpenEval backend is running",
        "docs": "/docs",
        "modules_live": ["classification", "regression", "experiments", "settings"],
        "modules_planned": [
            "llm_evaluation", "benchmarking", "rag_evaluation",
            "robustness_safety", "experiment_tracking", "statistical_evaluation",
        ],
    }


@app.get("/", include_in_schema=False)
def root():
    if FRONTEND_INDEX.is_file():
        return FileResponse(FRONTEND_INDEX)
    return api_info()
