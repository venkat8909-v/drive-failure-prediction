"""Load and validate config.yaml for the Hard-Drive Failure Early-Warning System."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Keys that must be present at the top level of config.yaml.
REQUIRED_KEYS = [
    "quarters",
    "paths",
    "horizon_days",
    "seed",
    "selected_models",
    "active_model",
    "ssd_model_patterns",
    "healthy_sample_fraction",
    "max_null_rate",
    "min_drive_days",
    "min_failures",
    "alert_budget_k",
    "cost_missed_failure",
    "cost_false_alarm",
    "psi_threshold",
    "api_url",
    "cleaning",
]

VALID_ROLES = {"train", "validation", "test", "drift"}


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    """Load config.yaml, validate its structure, and return it as a dictionary.

    Raises:
        ValueError: if required keys are missing, a quarter role is invalid,
            or the quarters do not contain exactly one train, validation and test role.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise ValueError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    missing = [key for key in REQUIRED_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing required config keys: {missing}")

    # Validate each quarter has a valid role.
    role_counts: dict[str, int] = {role: 0 for role in VALID_ROLES}
    for quarter_key, quarter_cfg in cfg["quarters"].items():
        role = quarter_cfg.get("role")
        if role not in VALID_ROLES:
            raise ValueError(
                f"Quarter '{quarter_key}' has invalid role '{role}'. "
                f"Must be one of {sorted(VALID_ROLES)}"
            )
        role_counts[role] += 1

    # Exactly one train, validation and test quarter is required (drift is optional).
    for required_role in ("train", "validation", "test"):
        if role_counts[required_role] != 1:
            raise ValueError(
                f"Expected exactly one quarter with role '{required_role}', "
                f"found {role_counts[required_role]}"
            )

    logger.info("Loaded config from %s", config_path)
    return cfg
