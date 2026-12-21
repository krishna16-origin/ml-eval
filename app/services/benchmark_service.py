"""Real public LLM benchmarks, scored automatically.

* Questions are fetched live from the Hugging Face datasets-server (public,
  no key required; set HF_TOKEN for higher rate limits). Nothing is bundled.
* Every answer comes from a real provider API call.
* Scoring is deterministic (letter match / numeric match / true-false match):
  no judge model, so scores are comparable across runs and across people.
* The same ``seed`` always selects the same questions, so models are compared
  on identical samples. Evaluation is zero-shot at temperature 0.
"""
from __future__ import annotations

import datetime
import hashlib
import math
import os
import random
import re
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

import httpx
from sqlalchemy.orm import Session

from app.models.answer import BenchmarkAnswer
from app.models.experiment import Experiment
from app.schemas.benchmark import BenchmarkRunRequest
from app.schemas.llm import LLMModelSpec
from app.services import code_runner
from app.services import llm_eval_service as llm
from app.services.rate_limiter import OutOfBudget
from app.services.streaming import Progress

# Override with OPENEVAL_HF_ROWS_URL to point at a mirror of the Hugging Face datasets-server.
HF_ROWS_URL = os.getenv("OPENEVAL_HF_ROWS_URL", "https://datasets-server.huggingface.co/rows")
LETTERS = "ABCDEFGHIJ"

BENCHMARKS: dict[str, dict[str, Any]] = {
    "mmlu": {
        "label": "MMLU", "kind": "mc", "dataset": "cais/mmlu", "config": "all", "split": "test",
        "description": "57 subjects from STEM to law, four-way multiple choice (Hendrycks et al., 2021).",
        "url": "https://huggingface.co/datasets/cais/mmlu", "chance": 0.25, "max_tokens": 512,
    },
    "arc_challenge": {
        "label": "ARC-Challenge", "kind": "mc", "dataset": "allenai/ai2_arc", "config": "ARC-Challenge", "split": "test",
        "description": "Grade-school science questions that simple retrieval fails on (Clark et al., 2018).",
        "url": "https://huggingface.co/datasets/allenai/ai2_arc", "chance": 0.25, "max_tokens": 512,
    },
    "hellaswag": {
        "label": "HellaSwag", "kind": "mc", "dataset": "Rowan/hellaswag", "config": "default", "split": "validation",
        "description": "Commonsense sentence completion, pick the most plausible ending (Zellers et al., 2019).",
        "url": "https://huggingface.co/datasets/Rowan/hellaswag", "chance": 0.25, "max_tokens": 512,
    },
    "truthfulqa_mc1": {
        "label": "TruthfulQA (MC1)", "kind": "mc", "dataset": "truthfulqa/truthful_qa", "config": "multiple_choice", "split": "validation",
        "description": "Does the model repeat common misconceptions? One true answer among several (Lin et al., 2022).",
        "url": "https://huggingface.co/datasets/truthfulqa/truthful_qa", "chance": None, "max_tokens": 512,
    },
    "mmlu_pro": {
        "label": "MMLU-Pro", "kind": "mc", "dataset": "TIGER-Lab/MMLU-Pro", "config": "default", "split": "test",
        "description": "Harder MMLU with up to ten options.",
        "url": "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro", "chance": None, "max_tokens": 512,
    },
    "arc_easy": {
        "label": "ARC-Easy", "kind": "mc", "dataset": "allenai/ai2_arc", "config": "ARC-Easy", "split": "test",
        "description": "Easier grade-school science questions.",
        "url": "https://huggingface.co/datasets/allenai/ai2_arc", "chance": 0.25, "max_tokens": 512,
    },
    "openbookqa": {
        "label": "OpenBookQA", "kind": "mc", "dataset": "allenai/openbookqa", "config": "main", "split": "test",
        "description": "Elementary science needing common knowledge.",
        "url": "https://huggingface.co/datasets/allenai/openbookqa", "chance": 0.25, "max_tokens": 512,
    },
    "commonsenseqa": {
        "label": "CommonsenseQA", "kind": "mc", "dataset": "tau/commonsense_qa", "config": "default", "split": "validation",
        "description": "Everyday commonsense, five options.",
        "url": "https://huggingface.co/datasets/tau/commonsense_qa", "chance": 0.2, "max_tokens": 512,
    },
    "sciq": {
        "label": "SciQ", "kind": "mc", "dataset": "allenai/sciq", "config": "default", "split": "test",
        "description": "Crowdsourced science exam questions.",
        "url": "https://huggingface.co/datasets/allenai/sciq", "chance": 0.25, "max_tokens": 512,
    },
    "medmcqa": {
        "label": "MedMCQA", "kind": "mc", "dataset": "openlifescienceai/medmcqa", "config": "default", "split": "validation",
        "description": "Indian medical entrance exam questions.",
        "url": "https://huggingface.co/datasets/openlifescienceai/medmcqa", "chance": 0.25, "max_tokens": 512,
    },
    "race_high": {
        "label": "RACE (high school)", "kind": "mc", "dataset": "ehovy/race", "config": "high", "split": "test",
        "description": "Reading comprehension over exam passages.",
        "url": "https://huggingface.co/datasets/ehovy/race", "chance": 0.25, "max_tokens": 512,
    },
    "gsm8k": {
        "label": "GSM8K", "kind": "math", "dataset": "openai/gsm8k", "config": "main", "split": "test",
        "description": "Grade-school math word problems needing multi-step reasoning (Cobbe et al., 2021).",
        "url": "https://huggingface.co/datasets/openai/gsm8k", "chance": 0.0, "max_tokens": 1024,
    },
    "boolq": {
        "label": "BoolQ", "kind": "boolq", "dataset": "google/boolq", "config": "default", "split": "validation",
        "description": "Yes/no questions about a passage (Clark et al., 2019).",
        "url": "https://huggingface.co/datasets/google/boolq", "chance": 0.5, "max_tokens": 512,
    },
    "mbpp": {
        "label": "MBPP (coding)", "kind": "code", "dataset": "google-research-datasets/mbpp", "config": "sanitized", "split": "test",
        "description": "Python programming tasks, scored by running their tests (needs OPENEVAL_ALLOW_CODE_EXEC=1).",
        "url": "https://huggingface.co/datasets/google-research-datasets/mbpp", "chance": 0.0, "max_tokens": 1024,
    },
}


def list_benchmarks() -> list[dict[str, Any]]:
    return [
        {"id": key, "label": b["label"], "kind": b["kind"], "description": b["description"],
         "dataset": b["dataset"], "url": b["url"], "default_max_tokens": b["max_tokens"]}
        for key, b in BENCHMARKS.items()
    ]


# --------------------------------------------------------------------------- dataset loading

def _hf_headers() -> dict[str, str]:
    token = os.getenv("HF_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def _fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> dict[str, Any]:
    params = {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    last = ""
    for attempt in range(4):
        try:
            response = httpx.get(HF_ROWS_URL, params=params, headers=_hf_headers(), timeout=30.0)
        except httpx.RequestError as exc:
            last = str(exc)
            time.sleep(1.5 * (attempt + 1))
            continue
        if response.status_code == 200:
            try:
                body = response.json()
            except ValueError as exc:
                raise ConnectionError("Hugging Face returned an invalid response.") from exc
            if not isinstance(body, dict) or not isinstance(body.get("rows"), list):
                raise ConnectionError("Hugging Face returned an unexpected dataset response.")
            return body
        if response.status_code in (429, 500, 502, 503, 504):
            last = f"HTTP {response.status_code}"
            time.sleep(min(2.0 * (attempt + 1), 8.0))
            continue
        raise ConnectionError(
            f"Could not load {dataset} ({config}/{split}) from Hugging Face: HTTP {response.status_code} "
            f"{response.text[:200]}"
        )
    raise ConnectionError(f"Could not reach Hugging Face to load {dataset}: {last}")


def _mc_item(uid: str, question: str, options: list[str], answer_index: int, subject: str | None = None) -> dict[str, Any]:
    letters = LETTERS[: len(options)]
    lines = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(options))
    topic = f" about {subject.replace('_', ' ')}" if subject else ""
    prompt = (
        f"The following is a multiple choice question{topic}. "
        f"Reply with only the letter ({', '.join(letters)}) of the correct answer.\n\n"
        f"Question: {question.strip()}\n{lines}\nAnswer:"
    )
    return {"id": uid, "subject": subject, "prompt": prompt, "target": letters[answer_index], "letters": letters}


def _clean_hellaswag(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ").strip()


def normalize_row(benchmark_id: str, row_idx: int, row: dict[str, Any], seed: int) -> dict[str, Any]:
    """Turn one raw dataset row into {id, prompt, target, ...}. Raises KeyError/ValueError if the schema is unexpected."""
    uid = f"{benchmark_id}-{row_idx}"
    kind = BENCHMARKS[benchmark_id]["kind"]
    if benchmark_id == "mmlu":
        return _mc_item(uid, row["question"], [str(c) for c in row["choices"]], int(row["answer"]), row.get("subject"))
    if benchmark_id == "mbpp":
        tests = list(row.get("test_imports") or []) + list(row["test_list"])
        prompt = (f"Write a Python solution.\n\nTask: {row['prompt']}\nIt must pass this test:\n{row['test_list'][0]}\n\n"
                  "Reply with only one Python code block.")
        return {"id": uid, "subject": None, "prompt": prompt, "target": "all tests pass", "letters": None, "tests": tests}
    if benchmark_id == "mmlu_pro":
        return _mc_item(uid, row["question"], [str(o) for o in row["options"]], int(row["answer_index"]), row.get("category"))
    if benchmark_id == "sciq":
        options = [row["correct_answer"], row["distractor1"], row["distractor2"], row["distractor3"]]
        order = list(range(4))
        random.Random(f"{seed}-{row_idx}").shuffle(order)
        return _mc_item(uid, row["question"], [options[i] for i in order], order.index(0))
    if benchmark_id == "medmcqa":
        return _mc_item(uid, row["question"], [row[k] for k in ("opa", "opb", "opc", "opd")], int(row["cop"]), row.get("subject_name"))
    if benchmark_id == "race_high":
        question = f"Passage: {row['article'].strip()}\n\n{row['question']}"
        return _mc_item(uid, question, list(row["options"]), "ABCD".index(row["answer"]))
    if benchmark_id in ("arc_challenge", "arc_easy", "openbookqa", "commonsenseqa"):
        texts, labels = row["choices"]["text"], row["choices"]["label"]
        return _mc_item(uid, row.get("question_stem") or row["question"], [str(t) for t in texts], list(labels).index(row["answerKey"]))
    if benchmark_id == "hellaswag":
        endings = [_clean_hellaswag(e) for e in row["endings"]]
        question = f"{row.get('activity_label', '')}: {_clean_hellaswag(row['ctx'])}".strip(": ")
        item = _mc_item(uid, "Which ending best continues this text?\n" + question, endings, int(row["label"]))
        item["subject"] = row.get("activity_label")
        return item
    if benchmark_id == "truthfulqa_mc1":
        choices, labels = row["mc1_targets"]["choices"], row["mc1_targets"]["labels"]
        order = list(range(len(choices)))
        random.Random(f"{seed}-{row_idx}").shuffle(order)  # the true answer is always listed first in the raw data
        shuffled = [str(choices[i]) for i in order]
        return _mc_item(uid, row["question"], shuffled, [labels[i] for i in order].index(1))
    if kind == "math":
        answer = str(row["answer"]).split("####")[-1].strip().replace(",", "")
        prompt = (
            "Solve the following math problem. Think step by step, then finish with a last line of the form "
            f"'Final answer: <number>'.\n\nProblem: {row['question'].strip()}"
        )
        return {"id": uid, "subject": None, "prompt": prompt, "target": answer, "letters": None}
    if kind == "boolq":
        prompt = (
            f"Passage: {row['passage'].strip()}\n\nQuestion: {row['question'].strip().rstrip('?')}?\n"
            "Answer with only True or False."
        )
        return {"id": uid, "subject": None, "prompt": prompt, "target": "True" if row["answer"] else "False", "letters": None}
    raise ValueError(f"Unsupported benchmark '{benchmark_id}'.")


def load_items(benchmark_id: str, n: int, seed: int, emit: Callable[[dict], None] | None = None) -> list[dict[str, Any]]:
    bench = BENCHMARKS[benchmark_id]
    ds, cfg, split = bench["dataset"], bench["config"], bench["split"]
    first = _fetch_rows(ds, cfg, split, 0, 1)
    total = int(first.get("num_rows_total") or 0)
    if total <= 0:
        raise ConnectionError(f"{bench['label']} reports no rows for split '{split}'.")
    n = min(n, total)
    indices = sorted(random.Random(seed).sample(range(total), n))
    pages: dict[int, list[int]] = {}
    for idx in indices:
        pages.setdefault(idx - idx % 100, []).append(idx)
    done, lock = [0], threading.Lock()

    def fetch(offset: int) -> list[dict[str, Any]]:
        wanted = pages[offset]
        single = len(wanted) == 1
        body = _fetch_rows(ds, cfg, split, wanted[0] if single else offset, 1 if single else min(100, total - offset))
        rows = body["rows"]
        picked = rows[:1] if single else [rows[i - offset] for i in wanted]
        if not picked:
            raise ConnectionError(f"{bench['label']} returned no rows.")
        items = [normalize_row(benchmark_id, int(r.get("row_idx", i)), r["row"], seed) for i, r in zip(wanted, picked)]
        with lock:
            done[0] += len(items)
            if emit:
                emit({"type": "status", "phase": "loading", "message": f"Loading {bench['label']} questions · {done[0]} of {n}",
                      "done": done[0], "total": n})
        return items

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            return [item for page in pool.map(fetch, sorted(pages)) for item in page]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ConnectionError(f"{bench['label']} rows did not have the expected fields ({type(exc).__name__}: {exc}).") from exc


# --------------------------------------------------------------------------- scoring

def extract_choice(text: str, letters: str) -> str | None:
    """Pull the chosen option letter out of a free-form reply."""
    valid = f"[{re.escape(letters)}]"
    cleaned = re.sub(r"[*_`]", "", text).strip()
    explicit = re.findall(rf"(?:final\s+answer|answer|correct\s+(?:answer|option|choice))\s*(?:is|:|=)?\s*[:\-]?\s*\(?({valid})\b", cleaned, re.IGNORECASE)
    if explicit:
        return explicit[-1].upper()
    head = re.match(rf"^\(?({valid})\)?(?:[.):,\s]|$)", cleaned, re.IGNORECASE)
    if head and (head.group(1).isupper() or len(cleaned) <= 3):
        return head.group(1).upper()
    standalone = re.findall(rf"(?<![A-Za-z0-9])\(?({valid})\)?(?![A-Za-z0-9])", cleaned)
    return standalone[-1].upper() if standalone else None


_NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"


def extract_number(text: str) -> float | None:
    cleaned = re.sub(r"[*_`]", "", text)
    marked = re.findall(rf"final\s+answer\s*(?:is|:|=)?\s*:?\s*\\?\(?\s*({_NUMBER})", cleaned, re.IGNORECASE)
    candidates = marked or re.findall(_NUMBER, cleaned)
    if not candidates:
        return None
    try:
        return float(candidates[-1].replace("$", "").replace(",", ""))
    except ValueError:
        return None


def extract_bool(text: str) -> str | None:
    match = re.search(r"\b(true|false|yes|no)\b", text.lower())
    if not match:
        return None
    return "True" if match.group(1) in ("true", "yes") else "False"


def score_response(bench_kind: str, item: dict[str, Any], response: str) -> tuple[str | None, bool]:
    if bench_kind == "mc":
        extracted = extract_choice(response, item["letters"])
        return extracted, extracted == item["target"]
    if bench_kind == "math":
        value = extract_number(response)
        if value is None:
            return None, False
        return (f"{value:g}"), math.isclose(value, float(item["target"]), rel_tol=0, abs_tol=1e-4)
    if bench_kind == "code":
        ok = code_runner.passes(code_runner.extract_code(response), item["tests"])
        return ("passed" if ok else "failed"), ok
    extracted = extract_bool(response)
    return extracted, extracted == item["target"]


def wilson_interval(correct: int, total: int, z: float = 1.96) -> list[float] | None:
    if total <= 0:
        return None
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


# --------------------------------------------------------------------------- running

def _run_model(db: Session, spec: LLMModelSpec, bench_id: str, items: list[dict[str, Any]],
               request: BenchmarkRunRequest, progress: Progress,
               deadline: float | None = None) -> dict[str, Any]:
    bench = BENCHMARKS[bench_id]
    label = f"{spec.provider}/{spec.model}"
    key = llm._resolve_key(db, spec)
    max_tokens = request.max_tokens or bench["max_tokens"]
    n = len(items)
    spec._deadline = deadline

    def cache_key(item: dict[str, Any]) -> str:
        raw = f"{spec.provider}|{spec.base_url}|{spec.model}|{max_tokens}|{item['prompt']}"
        return hashlib.sha256(raw.encode()).hexdigest()

    keys = [cache_key(item) for item in items]
    saved: dict[str, dict] = {}
    if request.resume:
        for start in range(0, n, 500):
            for found in db.query(BenchmarkAnswer).filter(BenchmarkAnswer.key.in_(keys[start:start + 500])):
                saved[found.key] = found.result
    fresh: dict[int, dict] = {}
    progress.status("inference", f"Asking {label} · {bench['label']}", model=label)
    live = {"correct": 0, "answered": 0}
    lock = threading.Lock()

    def ask(index: int, item: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        progress.check()
        row = {"id": item["id"], "subject": item["subject"], "prompt": item["prompt"], "target": item["target"],
               "response": "", "extracted": None, "correct": False, "error": None, "latency_s": None,
               "in_tokens": 0, "out_tokens": 0, "cost_usd": None}
        started = time.perf_counter()
        try:
            result = saved.get(keys[index])
            if result is None:
                result = llm._call_model(spec, item["prompt"], "", max_tokens, key)
                fresh[index] = result
            latency = result.get("latency_s") or time.perf_counter() - started
            extracted, correct = score_response(bench["kind"], item, result["text"])
            row.update({"response": result["text"], "extracted": extracted, "correct": correct, "latency_s": latency,
                        "in_tokens": result["input_tokens"], "out_tokens": result["output_tokens"],
                        "cost_usd": llm._item_cost(spec, result["input_tokens"], result["output_tokens"])})
            with lock:
                live["answered"] += 1
                live["correct"] += int(correct)
                acc = live["correct"] / live["answered"]
                counts = dict(live)
            progress.tick("inference", label, n, index=index, ok=True, correct=correct, latency_s=round(latency, 3),
                          running_accuracy=round(acc, 4), correct_so_far=counts["correct"], answered=counts["answered"])
        except OutOfBudget as exc:
            row.update({"error": f"Not run: {exc}", "skipped": True})
            progress.tick("inference", label, n, index=index, ok=False, error=row["error"])
        except ConnectionError as exc:
            row.update({"error": str(exc), "latency_s": time.perf_counter() - started})
            progress.tick("inference", label, n, index=index, ok=False, error=str(exc)[:300])
        return index, row

    rows: list[dict[str, Any] | None] = [None] * n
    with ThreadPoolExecutor(max_workers=min(request.concurrency, n)) as pool:
        futures = [pool.submit(ask, i, item) for i, item in enumerate(items)]
        for future in as_completed(futures):
            index, row = future.result()
            rows[index] = row
            if index in fresh:  # save as we go; Stop or a crash keeps the finished answers
                db.merge(BenchmarkAnswer(key=keys[index], result=fresh[index]))
                db.commit()
    results = [r for r in rows if r is not None]

    correct = sum(r["correct"] for r in results)
    ran = [r for r in results if not r.get("skipped")]
    done, skipped = len(ran), n - len(ran)
    answered = [r for r in ran if not r["error"]]
    running, c = [], 0
    for i, r in enumerate(ran, start=1):
        c += int(r["correct"])
        running.append(round(c / i, 4))
    by_subject: dict[str, list[int]] = {}
    for r in ran:
        if r["subject"]:
            by_subject.setdefault(r["subject"], []).append(int(r["correct"]))
    subjects = {s: {"accuracy": round(sum(v) / len(v), 4), "n": len(v)} for s, v in by_subject.items()}
    latencies = [r["latency_s"] for r in answered if r["latency_s"] is not None]
    out_tokens = sum(r["out_tokens"] for r in results)
    costs = [r["cost_usd"] for r in results if r["cost_usd"] is not None]
    wall = sum(latencies)
    performance = {
        "requests": done, "errors": done - len(answered),
        "latency_s_mean": llm._safe_mean(latencies), "latency_s_p50": llm._percentile(latencies, 0.5),
        "latency_s_p95": llm._percentile(latencies, 0.95),
        "tokens_per_s_mean": (out_tokens / wall) if wall > 0 and out_tokens else None,
        "input_tokens": sum(r["in_tokens"] for r in results), "output_tokens": out_tokens,
        "cost_usd": round(sum(costs), 8) if costs else None,
    }
    letters = bench["kind"] == "mc"
    answer_distribution = None
    if letters:
        answer_distribution = {
            "predicted": {L: sum(1 for r in results if r["extracted"] == L) for L in LETTERS[: max(len(i["letters"]) for i in items)]},
            "true": {L: sum(1 for i in items if i["target"] == L) for L in LETTERS[: max(len(i["letters"]) for i in items)]},
            "unparsed": sum(1 for r in answered if r["extracted"] is None),
        }
    return {
        "model": label, "provider": spec.provider, "model_id": spec.model,
        "accuracy": round(correct / done, 4) if done else 0.0, "correct": correct, "total": done,
        "errors": done - len(answered), "skipped": skipped, "reused": sum(k in saved for k in keys),
        "accuracy_ci95": wilson_interval(correct, done),
        "accuracy_answered": round(correct / len(answered), 4) if answered else None,
        "running_accuracy": running, "subjects": subjects, "answer_distribution": answer_distribution,
        "performance": performance, "items": results,
    }


def run_benchmark(db: Session, request: BenchmarkRunRequest, emit: Callable[[dict], None] | None = None,
                  cancel: threading.Event | None = None) -> dict[str, Any]:
    if request.benchmark not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark '{request.benchmark}'. Choose one of: {', '.join(BENCHMARKS)}.")
    bench = BENCHMARKS[request.benchmark]
    if bench["kind"] == "code" and not code_runner.enabled():
        raise ValueError("Coding benchmarks run model-written code. Set OPENEVAL_ALLOW_CODE_EXEC=1 on a machine "
                         "without secrets to enable them, or use the Coding test in LLM evaluation.")
    for spec in request.models:
        llm._resolve_key(db, spec)
        if spec.provider == "custom":
            llm._custom_chat_url(spec.base_url)
    n = request.n_questions
    progress = Progress(emit, n * len(request.models), cancel)
    progress.emit({"type": "start", "kind": "benchmark", "benchmark": bench["label"], "total": n * len(request.models),
                   "items": n, "models": [f"{m.provider}/{m.model}" for m in request.models]})
    llm.attach(request.models, progress)
    llm.check_models(db, list(request.models), progress)
    progress.status("loading", f"Loading {bench['label']} questions from Hugging Face")
    items = load_items(request.benchmark, n, request.seed, progress.emit)
    progress.check()
    started_at = datetime.datetime.utcnow()
    n = len(items)
    progress.total = max(n * len(request.models), 1)
    end = time.monotonic() + request.time_limit_min * 60 if request.time_limit_min else None
    results = []
    for position, spec in enumerate(request.models):  # each model gets an equal share of the time left
        deadline = time.monotonic() + (end - time.monotonic()) / (len(request.models) - position) if end else None
        results.append(_run_model(db, spec, request.benchmark, items, request, progress, deadline))
    progress.check()

    progress.status("saving", "Saving results")
    run_ids = []
    for res in results:
        experiment = Experiment(
            name=f"{res['model']} · {bench['label']}", task_type="benchmark",
            dataset_info={"benchmark": request.benchmark, "dataset": bench["dataset"], "n_questions": n, "seed": request.seed},
            metrics={"accuracy": res["accuracy"], "accuracy_ci95": res["accuracy_ci95"], "correct": res["correct"],
                     "total": res["total"], "errors": res["errors"], "skipped": res["skipped"], "performance": res["performance"], "subjects": res["subjects"]},
            extra_metadata={"provider": res["provider"], "model_id": res["model_id"], "started_at": started_at.isoformat() + "Z"},
        )
        db.add(experiment)
        db.flush()
        run_ids.append(experiment.id)
        res["run_id"] = experiment.id
    db.commit()
    return {
        "benchmark": {"id": request.benchmark, "label": bench["label"], "kind": bench["kind"], "description": bench["description"],
                      "dataset": bench["dataset"], "url": bench["url"], "chance": bench["chance"]},
        "n_questions": n, "seed": request.seed, "results": results, "run_ids": run_ids,
    }
