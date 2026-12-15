"""
OpenEval backend - Phase 1: ML Classification + Regression Evaluation.

Run locally (no Docker needed):
    uvicorn app.main:app --reload --port 8000

Then open http://127.0.0.1:8000/docs for interactive API docs.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.database import init_db
from app.api.routes import classification, regression, health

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

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(classification.router)
app.include_router(regression.router)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/")
def root():
    return {
        "message": "OpenEval backend is running",
        "docs": "/docs",
        "modules_live": ["classification", "regression"],
        "modules_planned": [
            "llm_evaluation", "benchmarking", "rag_evaluation",
            "robustness_safety", "experiment_tracking", "statistical_evaluation",
        ],
    }
