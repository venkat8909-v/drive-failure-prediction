"""Pydantic request/response schemas for the FastAPI app (app/api/schemas.py)."""

from __future__ import annotations

from datetime import date as date_type
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

MIN_SNAPSHOTS = 15


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    active_drive_model: str
    train_period: str
    validation_period: str
    test_period: str
    threshold: float | None
    horizon_days: int


class ReplacementListRow(BaseModel):
    serial_number: str
    model: str
    date: str
    risk_score: float
    flagged: bool
    vault_id: str | None = None
    pod_id: str | None = None
    pod_slot_num: str | None = None
    top_contributors: list[str] = Field(default_factory=list)


class ReplacementListResponse(BaseModel):
    date: str
    top_k: int
    rows: list[ReplacementListRow]


class DriveHistoryPoint(BaseModel):
    date: str
    smart_5_raw: float | None = None
    smart_187_raw: float | None = None
    smart_197_raw: float | None = None
    smart_198_raw: float | None = None
    smart_194_raw: float | None = None


class DriveHistoryResponse(BaseModel):
    serial_number: str
    days: int
    history: list[DriveHistoryPoint]


class PerformanceResponse(BaseModel):
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any] | None = None
    validation_scores: list[dict[str, float]] | None = None
    cost_missed_failure: float
    cost_false_alarm: float
    alert_budget_k: int


class DriftStatusResponse(BaseModel):
    status: str
    reason: str
    psi_table: list[dict[str, Any]]


class ErrorResponse(BaseModel):
    error: str
    detail: str


class Snapshot(BaseModel):
    """One day's recent SMART snapshot for a drive. Extra SMART columns are accepted as-is."""

    model_config = {"extra": "allow"}

    date: date_type


class ScoreRequest(BaseModel):
    serial_number: str
    model: str
    snapshots: list[Snapshot]

    @field_validator("snapshots")
    @classmethod
    def _min_snapshots(cls, value: list[Snapshot]) -> list[Snapshot]:
        if len(value) < MIN_SNAPSHOTS:
            raise ValueError(f"At least {MIN_SNAPSHOTS} snapshots are required, got {len(value)}")
        return value

    @field_validator("snapshots")
    @classmethod
    def _no_duplicate_dates(cls, value: list[Snapshot]) -> list[Snapshot]:
        dates = [s.date for s in value]
        if len(dates) != len(set(dates)):
            raise ValueError("snapshots contain duplicate dates")
        return value

    @field_validator("snapshots")
    @classmethod
    def _sorted_dates(cls, value: list[Snapshot]) -> list[Snapshot]:
        dates = [s.date for s in value]
        if dates != sorted(dates):
            raise ValueError("snapshots must be sorted by date, oldest first")
        return value

    @model_validator(mode="after")
    def _model_matches_active(self) -> "ScoreRequest":
        # The active drive model is validated against config at request time in the endpoint,
        # since Pydantic models should not import src.config directly; see app/api/main.py.
        return self


class ScoreResponse(BaseModel):
    serial_number: str
    date: str
    risk_score: float
    flagged: bool
    threshold: float
    top_contributors: list[str]
