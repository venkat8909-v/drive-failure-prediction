"""FastAPI app: loads the model once at startup and exposes scoring/monitoring endpoints."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.schemas import (
    DriftStatusResponse,
    DriveHistoryPoint,
    DriveHistoryResponse,
    HealthResponse,
    ModelInfoResponse,
    PerformanceResponse,
    ReplacementListResponse,
    ReplacementListRow,
    ScoreRequest,
    ScoreResponse,
)
from app.api.service import ModelService
from src.features import build_feature_table
from src.score import score_snapshots, top_contributors

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

KEY_HISTORY_ATTRS = ["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw", "smart_194_raw"]

service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load_model()
    yield


app = FastAPI(
    title="Hard-Drive Failure Early-Warning API",
    description="API for scoring drives and reading monitoring results",
    version="1.0.0",
    lifespan=lifespan,
)

# Local-only CORS: this is a development demo, never exposed publicly.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response = await call_next(request)
    latency_ms = (time.time() - start) * 1000
    logger.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, latency_ms)
    return response


def _error_response(status_code: int, error: str, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": error, "detail": detail})


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    # Every error returns the same {"error": ..., "detail": ...} shape, regardless of endpoint.
    return _error_response(exc.status_code, error=exc.__class__.__name__, detail=str(exc.detail))


@app.get("/", tags=["meta"])
def root():
    return {"message": "Hard-Drive Failure Early-Warning API", "docs": "/docs", "version": "1.0.0"}


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=service.is_loaded)


@app.get("/model-info", response_model=ModelInfoResponse, tags=["meta"])
def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(**service.model_info())


@app.get("/replacement-list", response_model=ReplacementListResponse, tags=["scoring"])
def replacement_list(date: str | None = Query(default=None), top_k: int = Query(default=50, ge=1)):
    df = service.read_replacement_list(date, top_k)
    if df is None:
        raise HTTPException(status_code=404, detail="No replacement list found for the requested date")

    rows = []
    for _, row in df.iterrows():
        contributors = row.get("top_contributors", [])
        if isinstance(contributors, str):
            contributors = [c.strip(" '\"") for c in contributors.strip("[]").split(",") if c.strip()]
        rows.append(
            ReplacementListRow(
                serial_number=str(row["serial_number"]),
                model=str(row["model"]),
                date=str(row["date"]),
                risk_score=float(row["risk_score"]),
                flagged=bool(row["flagged"]),
                vault_id=str(row["vault_id"]) if "vault_id" in row and pd.notna(row["vault_id"]) else None,
                pod_id=str(row["pod_id"]) if "pod_id" in row and pd.notna(row["pod_id"]) else None,
                pod_slot_num=str(row["pod_slot_num"]) if "pod_slot_num" in row and pd.notna(row["pod_slot_num"]) else None,
                top_contributors=contributors,
            )
        )
    return ReplacementListResponse(date=date or "latest", top_k=top_k, rows=rows)


@app.get("/drives/{serial_number}/history", response_model=DriveHistoryResponse, tags=["scoring"])
def drive_history(serial_number: str, days: int = Query(default=30, ge=1)):
    df = service.read_drive_history(serial_number, days)
    if df is None:
        raise HTTPException(status_code=404, detail=f"Unknown drive serial number: {serial_number}")

    history = []
    for _, row in df.iterrows():
        point = {"date": str(row["date"])}
        for attr in KEY_HISTORY_ATTRS:
            point[attr] = float(row[attr]) if attr in row and pd.notna(row[attr]) else None
        history.append(DriveHistoryPoint(**point))

    return DriveHistoryResponse(serial_number=serial_number, days=days, history=history)


@app.get("/performance", response_model=PerformanceResponse, tags=["monitoring"])
def performance() -> PerformanceResponse:
    return PerformanceResponse(**service.read_performance())


@app.get("/drift-status", response_model=DriftStatusResponse, tags=["monitoring"])
def drift_status_endpoint() -> DriftStatusResponse:
    result = service.read_drift_status()
    if result is None:
        raise HTTPException(status_code=404, detail="No monitoring report found. Run src/monitor.py first.")
    return DriftStatusResponse(**result)


@app.post("/score", response_model=ScoreResponse, tags=["scoring"])
def score_drive(request: ScoreRequest) -> ScoreResponse:
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded. Run the threshold step first.")
    if request.model != service.cfg["active_model"]:
        raise HTTPException(
            status_code=422,
            detail=f"Drive model '{request.model}' does not match the active model '{service.cfg['active_model']}'",
        )

    snapshot_rows = []
    for snap in request.snapshots:
        row = snap.model_dump()
        row["serial_number"] = request.serial_number
        row["model"] = request.model
        snapshot_rows.append(row)
    snapshots_df = pd.DataFrame(snapshot_rows)
    snapshots_df["date"] = pd.to_datetime(snapshots_df["date"])

    # Reuses the exact same feature and scoring code as the batch job (src/features.py,
    # src/score.py) so the API can never silently diverge from batch scores (training-serving skew).
    feature_table = build_feature_table(snapshots_df)
    latest_row = feature_table.sort_values("date").tail(1)

    try:
        scored = score_snapshots(latest_row, service.bundle)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    contributors = top_contributors(service.bundle["pipeline"], latest_row[service.bundle["feature_cols"]], n=3)

    return ScoreResponse(
        serial_number=request.serial_number,
        date=str(latest_row["date"].iloc[0].date()),
        risk_score=float(scored["risk_score"].iloc[0]),
        flagged=bool(scored["flagged"].iloc[0]),
        threshold=service.bundle["threshold"],
        top_contributors=contributors,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8000, reload=True)
