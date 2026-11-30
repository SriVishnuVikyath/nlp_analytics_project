"""Clean and split the collected Signal Desk data."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "arxiv_signal_desk.csv"
OUT_DIR = ROOT / "data" / "processed"
SEED = 42
LABELS = ["cs.AI", "cs.CL", "cs.CV", "cs.LG"]


def clean_text(value: object) -> str:
    """Normalize whitespace while preserving scientific symbols and casing."""
    return re.sub(r"\s+", " ", str(value)).strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_PATH).fillna("")
    before = len(df)
    df["text"] = df["text"].map(clean_text)
    df["label"] = df["label"].astype(str)
    df = df[df["text"].str.len() > 0].copy()
    df["_normalized_text"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    before_id_dedup = len(df)
    df = df.drop_duplicates(subset=["arxiv_id"], keep="first")
    after_id_dedup = len(df)
    df = df.drop_duplicates(subset=["_normalized_text"], keep="first")
    after_text_dedup = len(df)
    df = df.drop(columns=["_normalized_text"])

    expected = set(LABELS)
    actual = set(df["label"].unique())
    if actual != expected:
        raise ValueError(f"Unexpected labels. Expected {sorted(expected)}, got {sorted(actual)}")
    if df["split_hint"].value_counts().to_dict() != {"main": 2000, "shifted": 200}:
        raise ValueError("Expected 2,000 main and 200 shifted rows before splitting.")

    main = df[df["split_hint"] == "main"].copy()
    shifted = df[df["split_hint"] == "shifted"].copy()
    train, remainder = train_test_split(
        main, test_size=0.30, random_state=SEED, stratify=main["label"]
    )
    validation, test = train_test_split(
        remainder, test_size=0.50, random_state=SEED, stratify=remainder["label"]
    )
    splits = {
        "train": train.reset_index(drop=True),
        "validation": validation.reset_index(drop=True),
        "test": test.reset_index(drop=True),
        "shifted_test": shifted.reset_index(drop=True),
    }
    for name, split in splits.items():
        split.to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8")

    distribution = pd.DataFrame(
        [
            {"split": name, "label": label, "count": int((split["label"] == label).sum())}
            for name, split in splits.items()
            for label in LABELS
        ]
    )
    distribution.to_csv(OUT_DIR / "class_distribution.csv", index=False)
    report = {
        "seed": SEED,
        "cleaning": "collapse whitespace; discard empty rows; deduplicate by arXiv ID and normalized abstract",
        "rows_before_cleaning": before,
        "rows_after_empty_removal_and_id_dedup": after_id_dedup,
        "rows_after_text_dedup": after_text_dedup,
        "removed_empty_or_duplicate_ids": before_id_dedup - after_id_dedup,
        "removed_duplicate_texts": after_id_dedup - after_text_dedup,
        "split_sizes": {name: len(split) for name, split in splits.items()},
        "class_counts": {
            name: {label: int((split["label"] == label).sum()) for label in LABELS}
            for name, split in splits.items()
        },
        "shifted_source_rows_excluded_from_training": True,
    }
    (OUT_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    pivot = distribution.pivot(index="label", columns="split", values="count").reindex(LABELS)
    axis = pivot.plot(kind="bar", figsize=(10, 5), color=["#2878B5", "#9AC9DB", "#F8AC8C", "#C82423"])
    axis.set_title("Class distribution by split")
    axis.set_xlabel("arXiv primary category")
    axis.set_ylabel("Abstract count")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(title="Split")
    axis.figure.tight_layout()
    axis.figure.savefig(OUT_DIR / "class_distribution.png", dpi=160)
    plt.close(axis.figure)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
