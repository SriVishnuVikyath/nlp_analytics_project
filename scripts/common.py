"""Shared paths, labels, and evaluation helpers for Signal Desk models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
METRIC_DIR = ROOT / "results"
PREDICTION_DIR = ROOT / "results" / "predictions"
LABELS = ["cs.AI", "cs.CL", "cs.CV", "cs.LG"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}


def load_split(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run scripts/prepare_data.py first.")
    return pd.read_csv(path).fillna("")


def evaluate_split(name: str, df: pd.DataFrame, predictions: list[str], probabilities: np.ndarray) -> dict[str, Any]:
    truths = df["label"].tolist()
    report = classification_report(
        truths, predictions, labels=LABELS, output_dict=True, zero_division=0
    )
    result = {
        "macro_f1": float(f1_score(truths, predictions, labels=LABELS, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(truths, predictions)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(truths, predictions, labels=LABELS).tolist(),
    }
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    pred_df = df.copy()
    pred_df["predicted_label"] = predictions
    pred_df["correct"] = pred_df["label"] == pred_df["predicted_label"]
    pred_df["confidence"] = np.max(probabilities, axis=1)
    pred_df.to_csv(PREDICTION_DIR / f"{name}.csv", index=False)
    return result


def write_model_results(
    model_name: str,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    shifted: pd.DataFrame,
    validation_pred: list[str],
    test_pred: list[str],
    shifted_pred: list[str],
    validation_prob: np.ndarray,
    test_prob: np.ndarray,
    shifted_prob: np.ndarray,
    hyperparameters: dict[str, Any],
) -> dict[str, Any]:
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "model": model_name,
        "classes": LABELS,
        "hyperparameters": hyperparameters,
        "validation": evaluate_split(f"{model_name}_validation", validation, validation_pred, validation_prob),
        "test": evaluate_split(f"{model_name}_test", test, test_pred, test_prob),
        "shifted_test": evaluate_split(f"{model_name}_shifted_test", shifted, shifted_pred, shifted_prob),
    }
    path = METRIC_DIR / f"{model_name}_metrics.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "model": model_name,
        "validation_macro_f1": results["validation"]["macro_f1"],
        "test_macro_f1": results["test"]["macro_f1"],
        "shifted_macro_f1": results["shifted_test"]["macro_f1"],
    }, indent=2))
    return results
