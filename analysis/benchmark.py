"""Benchmark all registered Titanic classifiers with the package defaults.

Run from the repository root::

    python analysis/benchmark.py

Uses a stratified 80/20 train-test split (``random_state=42``) and 5-fold
cross-validation on the training split only, then writes comparison results
to ``reports/model_comparison.json`` and ``reports/model_comparison.md``.
Wall-clock fit timings are omitted from the committed artifacts so reruns
produce stable reports; they vary with hardware and load.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
REPORTS_DIR = ROOT / "reports"

from titanic import (
    MODEL_NAMES,
    load_data,
    make_train_test_split,
    split_features_target,
)
from titanic.evaluate import compare_models, format_comparison_table, save_comparison

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV = 5
JSON_PATH = REPORTS_DIR / "model_comparison.json"
MARKDOWN_PATH = REPORTS_DIR / "model_comparison.md"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def strip_fit_timings(rows: list[dict]) -> list[dict]:
    """Return copies of comparison rows without machine-dependent timings."""
    return [
        {key: value for key, value in row.items() if key != "fit_seconds"}
        for row in rows
    ]


def write_normalised_markdown(rows: list[dict], path: Path) -> None:
    """Write a deterministic Markdown table without the Fit(s) column."""
    lines = [
        "# Model Comparison",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/benchmark.py` "
        "using the package's `compare_models` helper.",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV Acc | CV Std |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        roc_auc = "N/A" if row.get("roc_auc") is None else f"{row['roc_auc']:.4f}"
        cv_mean = "N/A" if row.get("cv_mean") is None else f"{row['cv_mean']:.4f}"
        cv_std = "N/A" if row.get("cv_std") is None else f"{row['cv_std']:.4f}"
        lines.append(
            f"| {row['label']} | {row['accuracy']:.4f} | {row['precision']:.4f} | "
            f"{row['recall']:.4f} | {row['f1']:.4f} | {roc_auc} | {cv_mean} | {cv_std} |"
        )
    lines.append("")
    _write_text(path, "\n".join(lines))


def run_benchmark() -> list[dict]:
    """Load data, split with package defaults and compare every model."""
    df = load_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The `probability` parameter was deprecated",
    )
    rows = compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=list(MODEL_NAMES),
        cv=CV,
        random_state=RANDOM_STATE,
    )
    stable_rows = strip_fit_timings(rows)
    save_comparison(stable_rows, JSON_PATH, MARKDOWN_PATH)
    _write_text(JSON_PATH, json.dumps(stable_rows, indent=2, sort_keys=True) + "\n")
    write_normalised_markdown(stable_rows, MARKDOWN_PATH)
    return stable_rows


def main() -> None:
    rows = run_benchmark()
    print(format_comparison_table(rows))
    print(f"Wrote {JSON_PATH.relative_to(ROOT)} and {MARKDOWN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
