# OpenEval Backend — ML Classification, Regression & LLM Evaluation

An open-source, modular backend for the OpenEval model-evaluation platform.
The **ML Classification**, **ML Regression**, and **live LLM Evaluation**
modules run on a production-shaped FastAPI service — no Docker required,
with a local SQLite file out of the box.

The traditional classification and regression metrics are implemented
**from scratch with NumPy first**, then validated against scikit-learn in the
test suite (17/17 passing), per the project's "implement manually before
using libraries" requirement. LLM module scores are produced by configured
live judge models.

## What's included

- **Classification metrics (manual):** confusion matrix, accuracy,
  precision/recall/F1 (per-class, macro, micro, weighted), ROC-AUC (binary,
  via rank-based trapezoidal integration).
- **Regression metrics (manual):** MAE, MSE, RMSE, R², full residual
  analysis.
- **Cross-validation:** a from-scratch K-Fold splitter (`ManualKFold`) wired
  up to logistic regression / random forest / SVM via scikit-learn
  estimators.
- **Live LLM evaluation:** sends prompts to configured OpenAI, Anthropic,
  Gemini, Mistral, OpenRouter, NVIDIA, Groq, or custom OpenAI-compatible
  endpoints. Optional live judge calls score quality, hallucination,
  reasoning, RAG, and safety; performance metrics use observed responses.
  Model responses and scores are never generated from mock data.
- **FastAPI backend:** REST endpoints for evaluation + cross-validation,
  with Pydantic request/response validation and auto-generated docs at
  `/docs`.
- **Persistence:** every run is saved as an `Experiment` row (SQLite by
  default, swap to PostgreSQL by changing one env var — no code changes).
- **Tests:** `pytest` suite that cross-checks every manual metric against
  scikit-learn on randomized data.

## Project structure

```
openeval-backend/
├── app/
│   ├── main.py                     # FastAPI app, CORS, router registration
│   ├── config.py                   # env-driven settings
│   ├── database.py                 # SQLAlchemy engine/session
│   ├── models/experiment.py        # Experiment ORM model (generic across modules)
│   ├── schemas/
│   │   ├── classification.py       # Pydantic request/response models
│   │   ├── regression.py
│   │   └── llm.py                  # Live LLM evaluation request model
│   ├── core/metrics/
│   │   ├── classification_metrics.py   # manual metrics + ManualKFold + cross_validate
│   │   └── regression_metrics.py       # manual metrics
│   ├── services/
│   │   ├── classification_service.py   # business logic + DB writes
│   │   ├── regression_service.py
│   │   └── llm_eval_service.py     # Live inference, judge scoring, metrics
│   └── api/routes/
│       ├── classification.py       # /api/v1/classification/*
│       ├── regression.py           # /api/v1/regression/*
│       ├── llm.py                  # /api/v1/llm/evaluate and /samples
│       └── health.py               # /health
├── tests/
│   ├── test_classification_metrics.py
│   ├── test_regression_metrics.py
│   └── test_llm_eval_service.py
├── requirements.txt
├── .env.example
└── run.py
```

This structure is deliberately left open for the next phases in the
roadmap — `rag_evaluation`, `benchmarking`,
`robustness_safety`, `experiment_tracking` (MLflow), and
`statistical_evaluation` each get their own `schemas/`, `core/metrics/`,
`services/`, and `api/routes/` file, and all reuse the same `Experiment`
table (it already stores `task_type` + a free-form `metrics` JSON column).

## Setup (no Docker)

```bash
cd openeval-backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env            # defaults to SQLite, edit if you want Postgres

python run.py                   # or: uvicorn app.main:app --reload --port 8000
```

Open **http://127.0.0.1:8000/docs** for interactive Swagger docs, or
**http://127.0.0.1:8000/redoc** for ReDoc.

### Run the tests

```bash
pytest tests/ -v
```

All manual implementations are checked against scikit-learn's reference
values to float precision.

## API reference

### `POST /api/v1/classification/evaluate`
```json
{
  "y_true": [0,1,1,0,1],
  "y_pred": [0,1,0,0,1],
  "y_prob": [0.1,0.8,0.4,0.2,0.9],
  "experiment_name": "logreg_baseline"
}
```
Returns accuracy, confusion matrix, per-class/macro/weighted
precision-recall-F1, and ROC-AUC (when `y_prob` is given for a binary task).
Saves the run.

### `POST /api/v1/classification/cross-validate`
```json
{
  "X": [[1,2],[2,3], ...],
  "y": [0,1, ...],
  "model": "random_forest",
  "cv": 5,
  "scoring": "accuracy"
}
```
`model` ∈ `logistic_regression | random_forest | svm`. Runs from-scratch
K-Fold CV and returns per-fold scores + mean/std.

### `POST /api/v1/regression/evaluate`
```json
{
  "y_true": [10.0, 20.0, 30.0],
  "y_pred": [12.0, 19.0, 33.0],
  "experiment_name": "linreg_v1"
}
```
Returns MAE, MSE, RMSE, R², and full residual analysis (ready to feed a
Plotly residual plot in the frontend phase).

### `GET /api/v1/llm/samples`
Returns built-in prompt inputs for the LLM screen. These are evaluation
inputs only; every evaluated response comes from a live provider request.

### `POST /api/v1/llm/evaluate`
Runs one or more live models against prompts, then calls the selected judge
(or the first model) for requested scored modules. Provider keys can be
entered per request or saved encrypted through `POST /api/v1/settings/api-keys`.
Supported modules are `quality`, `hallucination`, `reasoning`, `rag`,
`safety`, and `performance`.

```json
{
  "models": [{"provider": "openai", "model": "gpt-4o-mini"}],
  "judge": null,
  "items": [{
    "prompt": "What is the return period?",
    "context": "Returns are available within 30 days.",
    "reference": "30 days",
    "category": "policy"
  }],
  "modules": ["quality", "performance"],
  "max_tokens": 512,
  "system_prompt": "",
  "concurrency": 4
}
```

The response contains per-prompt live output, observed token usage and
latency, judge scores, aggregate metrics, and saved experiment IDs. Errors
from individual provider or judge calls are included on the affected prompt;
they are not replaced with sample outputs. Time-to-first-token is unavailable
for the non-streaming provider calls and is returned as `null`. Cost remains
unavailable unless input/output prices per million tokens are supplied.

### `GET /api/v1/classification/experiments` / `GET /api/v1/regression/experiments`
List saved runs (most recent first). `GET .../experiments/{id}` fetches one.

### `GET /health`
Liveness check.

## Deploying without Docker

Any plain Python host works (a VM, Render, Railway, PythonAnywhere, etc.):

```bash
pip install -r requirements.txt
export DATABASE_URL=postgresql+psycopg2://user:pass@host:5432/openeval  # or leave as sqlite
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

Put `uvicorn` behind Nginx/Caddy for TLS, or use a platform that terminates
TLS for you. Switching `DATABASE_URL` to Postgres is the only change needed
to move off SQLite — no application code changes.

## Live progress and real benchmarks

- `POST /api/v1/llm/evaluate/stream` runs the same evaluation as `/evaluate` but streams NDJSON events (`start`, `status`, `progress`, `heartbeat`, `result`, `error`). The dashboard shows them as a one-line status with a progress bar; "Show details" lists every call. Heartbeats keep Render/Vercel/Cloudflare from cutting long runs.
- Provider calls retry on 429/5xx and automatically adapt to newer models (`max_completion_tokens`, no custom `temperature`, Gemini thinking budget). Reasoning models that spend the whole token budget thinking now report a clear error instead of an empty response.
- `GET /api/v1/benchmarks` and `POST /api/v1/benchmarks/run/stream` run MMLU, ARC-Challenge, HellaSwag, TruthfulQA (MC1), GSM8K and BoolQ. Questions are fetched live from the Hugging Face datasets-server (optional `HF_TOKEN` for higher rate limits), answers come from real provider calls, scoring is deterministic, and the 95% Wilson interval is reported.

## Next phases (not built yet)

In roadmap order: expanded LLM metrics (perplexity, BLEU, ROUGE, BERTScore),
**Model Benchmarking** (base vs fine-tuned, LoRA, latency/throughput/GPU),
**RAG Evaluation** (faithfulness, context
precision/recall, answer relevancy via Ragas), **Robustness & Safety**
(bias, fairness, adversarial testing, prompt injection), **Experiment
Tracking** (MLflow integration), **Statistical Evaluation** (bootstrap
confidence intervals, significance testing), then the **Plotly.js
dashboard frontend**, and finally **Docker & deployment** packaging. Say
the word and we'll build the next module on top of this same backend.
