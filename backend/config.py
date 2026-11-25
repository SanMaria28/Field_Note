import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    backend = os.getenv("MODEL_BACKEND", config.get("MODEL_BACKEND", "stub"))
    if backend not in {"stub", "real"}:
        raise ValueError(f"Unsupported MODEL_BACKEND: {backend}")
    config["MODEL_BACKEND"] = backend
    thresholds = config.get("risk_thresholds")
    if not isinstance(thresholds, dict) or not {"low_max", "moderate_max", "label"}.issubset(thresholds):
        raise ValueError("config.json must define both risk thresholds and their placeholder label")
    low_max = float(thresholds["low_max"])
    moderate_max = float(thresholds["moderate_max"])
    if not 0 <= low_max < moderate_max <= 1:
        raise ValueError("Placeholder risk thresholds must satisfy 0 <= low_max < moderate_max <= 1")
    return config


def risk_band(probability: float, config: dict[str, Any] | None = None) -> str:
    active_config = config or load_config()
    thresholds = active_config["risk_thresholds"]
    if probability <= float(thresholds["low_max"]):
        return "Low"
    if probability <= float(thresholds["moderate_max"]):
        return "Moderate"
    return "High"
