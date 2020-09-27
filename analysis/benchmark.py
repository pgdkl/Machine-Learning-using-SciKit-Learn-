"""Benchmark all registered Titanic classifiers with the package defaults.

Run from the repository root::

    python analysis/benchmark.py

Uses a stratified 80/20 train-test split (``random_state=42``) and 5-fold
cross-validation on the training split only, then writes comparison results
to ``reports/model_comparison.json`` and ``reports/model_comparison.md``.
"""

from __future__ import annotations

import sys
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
    rows = compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=list(MODEL_NAMES),
        cv=CV,
        random_state=RANDOM_STATE,
    )
    save_comparison(rows, JSON_PATH, MARKDOWN_PATH)
    return rows


def main() -> None:
    rows = run_benchmark()
    print(format_comparison_table(rows))
    print(f"Wrote {JSON_PATH.relative_to(ROOT)} and {MARKDOWN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
