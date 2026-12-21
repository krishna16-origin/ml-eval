from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas.benchmark import BenchmarkRunRequest
from app.services import benchmark_service
from app.services.streaming import clean_json, ndjson_stream

router = APIRouter(prefix="/api/v1/benchmarks", tags=["Benchmarks"])
STREAM_HEADERS = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}


@router.get("")
def list_benchmarks():
    """Public benchmarks that can be run (questions are fetched live from Hugging Face)."""
    return benchmark_service.list_benchmarks()


@router.post("/run/stream")
def run_benchmark_stream(request: BenchmarkRunRequest, run_id: str | None = None):
    """Run a benchmark and stream NDJSON progress events, ending with a `result` event."""
    return StreamingResponse(
        ndjson_stream(lambda db, emit, cancel: benchmark_service.run_benchmark(db, request, emit, cancel), run_id),
        media_type="application/x-ndjson", headers=STREAM_HEADERS,
    )


@router.post("/run")
def run_benchmark(request: BenchmarkRunRequest, db: Session = Depends(get_db)):
    try:
        return clean_json(benchmark_service.run_benchmark(db, request))
    except ValueError as exc:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        db.rollback()
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except ConnectionError as exc:
        db.rollback()
        raise HTTPException(status_code=502, detail=str(exc)) from exc
