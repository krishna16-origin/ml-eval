"""
OpenEval backend - ML Classification, Regression, and LLM Evaluation.

Run locally (no Docker needed):
    uvicorn app.main:app --reload --port 8000

Then open http://127.0.0.1:8000 for the dashboard or
http://127.0.0.1:8000/docs for interactive API docs.
"""
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import settings
from app.database import init_db
from app.api.routes import (
    benchmarks,
    classification,
    experiments,
    health,
    llm,
    regression,
    settings as settings_routes,
)

FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

# Interactive API docs stay hidden unless explicitly switched on.
_docs = os.getenv("OPENEVAL_SHOW_DOCS") == "1"

app = FastAPI(
    docs_url="/docs" if _docs else None,
    redoc_url="/redoc" if _docs else None,
    openapi_url="/openapi.json" if _docs else None,
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Open-source, industry-grade model evaluation platform. "
        "Provides ML classification, regression, and live LLM evaluation. "
        "RAG evaluation, benchmarking, robustness/safety, and experiment "
        "tracking modules can plug into this same backend."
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
app.include_router(llm.router)
app.include_router(benchmarks.router)
app.include_router(settings_routes.router)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/api")
def api_info():
    return {
        "message": "OpenEval backend is running",
        "modules_live": ["classification", "regression", "llm_evaluation", "benchmarks", "experiments", "settings"],
        "modules_planned": [
            "rag_evaluation",
            "robustness_safety", "experiment_tracking", "statistical_evaluation",
        ],
    }


@app.get("/", include_in_schema=False)
def root():
    if FRONTEND_INDEX.is_file():
        return FileResponse(FRONTEND_INDEX)
    return api_info()
