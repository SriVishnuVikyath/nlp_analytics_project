"""Select the validation-best model and build comparison artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common import LABELS, METRIC_DIR, MODEL_DIR


MODELS = ("classical_tfidf", "bilstm", "distilbert")


def main() -> None:
    results = {name: json.loads((METRIC_DIR / f"{name}_metrics.json").read_text(encoding="utf-8")) for name in MODELS}
    best_name = max(MODELS, key=lambda name: results[name]["validation"]["macro_f1"])
    rows = []
    for name in MODELS:
        original = results[name]["test"]["macro_f1"]
        shifted = results[name]["shifted_test"]["macro_f1"]
        rows.append({
            "model": name,
            "validation_macro_f1": results[name]["validation"]["macro_f1"],
            "original_test_macro_f1": original,
            "shifted_test_macro_f1": shifted,
            "test_to_shifted_change": shifted - original,
            "test_to_shifted_drop": original - shifted,
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(METRIC_DIR / "model_comparison.csv", index=False)
    markdown = [
        "| Model | Validation macro-F1 | Original test macro-F1 | Shifted test macro-F1 | Test-to-shift change |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        markdown.append(
            f"| {row['model']} | {row['validation_macro_f1']:.3f} | "
            f"{row['original_test_macro_f1']:.3f} | {row['shifted_test_macro_f1']:.3f} | "
            f"{row['test_to_shifted_change']:+.3f} |"
        )
    (METRIC_DIR / "model_comparison.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    best = {
        "model": best_name,
        "selection_metric": "validation macro-F1",
        "validation_macro_f1": results[best_name]["validation"]["macro_f1"],
        "model_path": "models/classical_tfidf.joblib" if best_name == "classical_tfidf" else ("models/bilstm.pt" if best_name == "bilstm" else "models/distilbert"),
        "labels": LABELS,
    }
    (METRIC_DIR / "best_model.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Selected {best_name} by validation macro-F1 ({best['validation_macro_f1']:.4f}).")


if __name__ == "__main__":
    main()
