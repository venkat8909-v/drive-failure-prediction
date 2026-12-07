"""ModelService: loads the model bundle once and wraps report-file access (app/api/service.py)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config
from src.score import load_bundle

logger = logging.getLogger(__name__)


class ModelService:
    """Loads the config and model bundle once at startup; reads report files on demand."""

    def __init__(self, config_path: str = "config.yaml") -> None:
        self.cfg: dict[str, Any] = load_config(config_path)
        self.bundle: dict[str, Any] | None = None
        self.reports_dir = Path(self.cfg["paths"]["reports"])
        self.processed_dir = Path(self.cfg["paths"]["processed"])

    def load_model(self) -> None:
        try:
            self.bundle = load_bundle(self.cfg)
            logger.info("Model bundle loaded: %s / %s", self.bundle["model_name"], self.bundle["strategy"])
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Model bundle not available yet: %s", exc)
            self.bundle = None

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None

    def model_info(self) -> dict[str, Any]:
        quarters = self.cfg["quarters"]
        role_periods = {v["role"]: k for k, v in quarters.items()}
        return {
            "model_name": self.bundle["model_name"] if self.bundle else "not loaded",
            "active_drive_model": self.cfg["active_model"],
            "train_period": role_periods.get("train", ""),
            "validation_period": role_periods.get("validation", ""),
            "test_period": role_periods.get("test", ""),
            "threshold": self.bundle["threshold"] if self.bundle else None,
            "horizon_days": self.cfg["horizon_days"],
        }

    def latest_replacement_list_path(self, date: str | None) -> Path | None:
        if date:
            candidate = self.reports_dir / f"daily_replacement_list_{date}.csv"
            return candidate if candidate.exists() else None
        files = sorted(self.reports_dir.glob("daily_replacement_list_*.csv"))
        return files[-1] if files else None

    def read_replacement_list(self, date: str | None, top_k: int) -> pd.DataFrame | None:
        path = self.latest_replacement_list_path(date)
        if path is None:
            return None
        df = pd.read_csv(path)
        return df.head(top_k)

    def read_drive_history(self, serial_number: str, days: int) -> pd.DataFrame | None:
        features_path = self.processed_dir / "features.parquet"
        if not features_path.exists():
            return None
        df = pd.read_parquet(features_path)
        drive_df = df.loc[df["serial_number"] == serial_number].sort_values("date")
        if drive_df.empty:
            return None
        return drive_df.tail(days)

    def read_performance(self) -> dict[str, Any]:
        threshold_path = self.reports_dir / "threshold.json"
        validation_metrics = json.loads(threshold_path.read_text()) if threshold_path.exists() else {}

        test_path = self.reports_dir / "test_results.json"
        test_metrics = json.loads(test_path.read_text()) if test_path.exists() else None

        validation_scores = None
        scores_path = self.reports_dir / "validation_scores.parquet"
        if scores_path.exists():
            scores_df = pd.read_parquet(scores_path)
            validation_scores = scores_df[["label_30d", "score"]].to_dict(orient="records")

        return {
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "validation_scores": validation_scores,
            "cost_missed_failure": self.cfg["cost_missed_failure"],
            "cost_false_alarm": self.cfg["cost_false_alarm"],
            "alert_budget_k": self.cfg["alert_budget_k"],
        }

    def read_drift_status(self) -> dict[str, Any] | None:
        monitoring_path = self.reports_dir / "monitoring_report.csv"
        if not monitoring_path.exists():
            return None
        psi_table = pd.read_csv(monitoring_path)

        status_path = self.reports_dir / "drift_status.json"
        if status_path.exists():
            status_info = json.loads(status_path.read_text())
        else:
            status_info = {"status": "stable", "reason": "No drift status computed yet"}

        return {**status_info, "psi_table": psi_table.to_dict(orient="records")}
