"""Live model evaluation and small built-in benchmark datasets."""
from __future__ import annotations

import datetime
import math
import re
from typing import Any

import httpx
from sqlalchemy.orm import Session

from app.core.security import decrypt_value
from app.models.secret import ApiCredential
from app.services.settings_service import PROVIDERS


DATASETS: dict[str, dict[str, Any]] = {
    "sentiment_tiny": {
        "label": "Sentiment · Tiny",
        "task_type": "classification",
        "description": "Short positive/negative sentiment examples.",
        "labels": ["positive", "negative"],
        "samples": [
            {"input": "The support team solved my issue quickly and kindly.", "target": "positive"},
            {"input": "The package arrived damaged and the seller ignored me.", "target": "negative"},
            {"input": "This update makes the app faster and easier to use.", "target": "positive"},
            {"input": "The documentation is confusing and missing key steps.", "target": "negative"},
            {"input": "I am delighted with the quality of this product.", "target": "positive"},
            {"input": "The service was late, broken, and frustrating.", "target": "negative"},
        ],
    },
    "topic_tiny": {
        "label": "Topic · Tiny",
        "task_type": "classification",
        "description": "Classify short news snippets as technology, sports, or business.",
        "labels": ["technology", "sports", "business"],
        "samples": [
            {"input": "The startup released a new open-source database engine.", "target": "technology"},
            {"input": "The striker scored twice in the championship final.", "target": "sports"},
            {"input": "The company reported record quarterly revenue.", "target": "business"},
            {"input": "Researchers trained a smaller language model on-device.", "target": "technology"},
            {"input": "The team won the series after a dramatic overtime.", "target": "sports"},
            {"input": "Shares rose after the firm announced a dividend.", "target": "business"},
        ],
    },
    "arithmetic_regression": {
        "label": "Arithmetic · Regression",
        "task_type": "regression",
        "description": "Predict the numeric result of simple arithmetic expressions.",
        "samples": [
            {"input": "What is 12 multiplied by 3?", "target": 36.0},
            {"input": "What is 95 minus 27?", "target": 68.0},
            {"input": "What is 144 divided by 12?", "target": 12.0},
            {"input": "What is 18 plus 47?", "target": 65.0},
            {"input": "What is 7 multiplied by 11?", "target": 77.0},
            {"input": "What is 200 minus 83?", "target": 117.0},
        ],
    },
    "qa_tiny": {
        "label": "Knowledge QA · Tiny",
        "task_type": "benchmark",
        "description": "Short-answer questions scored by normalized exact match.",
        "samples": [
            {"input": "What is the capital of France?", "target": "Paris"},
            {"input": "How many days are in a leap year?", "target": "366"},
            {"input": "What planet is known as the Red Planet?", "target": "Mars"},
            {"input": "What is the chemical symbol for water?", "target": "H2O"},
            {"input": "How many sides does a triangle have?", "target": "3"},
            {"input": "What is the largest ocean on Earth?", "target": "Pacific Ocean"},
        ],
    },
    "reasoning_tiny": {
        "label": "Reasoning · Tiny",
        "task_type": "benchmark",
        "description": "Simple multi-step reasoning questions scored by answer match.",
        "samples": [
            {"input": "A box has 4 rows of 6 apples. How many apples are there?", "target": "24"},
            {"input": "Sam has 10 dollars and spends 3.50 dollars. How much remains?", "target": "6.5"},
            {"input": "There are 5 red and 7 blue marbles. How many marbles total?", "target": "12"},
            {"input": "A train travels 60 km per hour for 2 hours. How far does it travel?", "target": "120"},
            {"input": "If 3 notebooks cost 15 dollars, what is the cost of one?", "target": "5"},
        ],
    },
}

CHAT_URLS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "nvidia": "https://integrate.api.nvidia.com/v1/chat/completions",
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
}


def list_datasets() -> list[dict[str, Any]]:
    return [
        {
            "id": dataset_id,
            "label": dataset["label"],
            "task_type": dataset["task_type"],
            "description": dataset["description"],
            "count": len(dataset["samples"]),
        }
        for dataset_id, dataset in DATASETS.items()
    ]


def _api_key(db: Session, provider: str) -> str:
    if provider not in PROVIDERS:
        raise ValueError(f"Unsupported provider '{provider}'.")
    row = db.query(ApiCredential).filter(ApiCredential.provider == provider).first()
    if row is None:
        raise ValueError(f"No API key saved for '{provider}'. Add it in Settings first.")
    return decrypt_value(row.encrypted_key)


def _call_model(provider: str, model_id: str, prompt: str, api_key: str) -> str:
    if provider == "anthropic":
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        body = {
            "model": model_id,
            "max_tokens": 80,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
    else:
        headers = {"Authorization": f"Bearer {api_key}", "content-type": "application/json"}
        body = {
            "model": model_id,
            "temperature": 0,
            "max_tokens": 80,
            "messages": [{"role": "user", "content": prompt}],
        }

    try:
        with httpx.Client(timeout=45.0) as client:
            response = client.post(CHAT_URLS[provider], headers=headers, json=body)
    except httpx.RequestError as exc:
        raise ConnectionError(f"Could not reach {PROVIDERS[provider]['label']}: {exc}") from exc

    if response.status_code >= 400:
        detail = response.text[:300].replace("\n", " ")
        raise ConnectionError(f"{PROVIDERS[provider]['label']} returned HTTP {response.status_code}: {detail}")

    payload = response.json()
    if provider == "anthropic":
        parts = payload.get("content", [])
        return " ".join(part.get("text", "") for part in parts if part.get("type") == "text").strip()
    choices = payload.get("choices", [])
    return (choices[0].get("message", {}).get("content") or "").strip() if choices else ""


def _prompt(dataset: dict[str, Any], sample: dict[str, Any]) -> str:
    if dataset["task_type"] == "classification":
        labels = ", ".join(dataset["labels"])
        return (
            "You are a classification benchmark model. Return exactly one label and nothing else. "
            f"Allowed labels: {labels}.\nInput: {sample['input']}\nLabel:"
        )
    if dataset["task_type"] == "regression":
        return (
            "You are a regression benchmark model. Return only the numeric answer, with no words.\n"
            f"Problem: {sample['input']}\nNumber:"
        )
    return (
        "Answer the benchmark question. Return only the shortest direct answer, with no explanation.\n"
        f"Question: {sample['input']}\nAnswer:"
    )


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9.\-+]+", " ", text.lower()).strip()


def _number(text: str) -> float | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group()) if match else None


def evaluate_live_model(db: Session, provider: str, model_id: str, dataset_id: str) -> dict[str, Any]:
    if dataset_id not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_id}'.")
    dataset = DATASETS[dataset_id]
    api_key = _api_key(db, provider)
    started = datetime.datetime.utcnow()
    predictions = []
    for sample in dataset["samples"]:
        raw = _call_model(provider, model_id, _prompt(dataset, sample), api_key)
        if dataset["task_type"] == "regression":
            prediction = _number(raw)
            correct = prediction is not None and math.isfinite(prediction)
        else:
            prediction = raw.splitlines()[0].strip() if raw else ""
            if dataset["task_type"] == "classification":
                correct = _normalize(prediction) == _normalize(str(sample["target"]))
            else:
                normalized_prediction = _normalize(prediction)
                normalized_target = _normalize(str(sample["target"]))
                correct = normalized_prediction == normalized_target or normalized_target in normalized_prediction
        predictions.append({"input": sample["input"], "target": sample["target"], "prediction": prediction, "correct": correct})

    if dataset["task_type"] == "classification":
        score = sum(item["correct"] for item in predictions) / len(predictions)
        metrics = {"accuracy": round(score, 4), "correct": sum(item["correct"] for item in predictions), "total": len(predictions)}
    elif dataset["task_type"] == "regression":
        pairs = [(float(item["target"]), float(item["prediction"])) for item in predictions if item["prediction"] is not None]
        errors = [prediction - target for target, prediction in pairs]
        mae = sum(abs(error) for error in errors) / len(errors) if errors else None
        rmse = math.sqrt(sum(error * error for error in errors) / len(errors)) if errors else None
        mean_target = sum(target for target, _ in pairs) / len(pairs) if pairs else 0
        denominator = sum((target - mean_target) ** 2 for target, _ in pairs)
        r2 = 1 - sum(error * error for error in errors) / denominator if denominator else None
        metrics = {"mae": round(mae, 4) if mae is not None else None, "rmse": round(rmse, 4) if rmse is not None else None, "r2": round(r2, 4) if r2 is not None else None, "total": len(predictions)}
    else:
        score = sum(item["correct"] for item in predictions) / len(predictions)
        metrics = {"accuracy": round(score, 4), "correct": sum(item["correct"] for item in predictions), "total": len(predictions)}

    return {
        "provider": provider,
        "model_id": model_id,
        "dataset": dataset_id,
        "task_type": dataset["task_type"],
        "metrics": metrics,
        "predictions": predictions,
        "started_at": started.isoformat() + "Z",
        "finished_at": datetime.datetime.utcnow().isoformat() + "Z",
    }
