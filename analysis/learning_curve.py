"""Learning curve for the Titanic random forest pipeline.

Run from the repository root::

    python analysis/learning_curve.py

Uses ``sklearn.model_selection.learning_curve`` with 5-fold stratified
cross-validation, accuracy scoring and training-set fractions
``[0.2, 0.4, 0.6, 0.8, 1.0]`` on all 891 passengers. Results are written to
``reports/learning_curve.json`` and ``reports/learning_curve.md``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
REPORTS_DIR = ROOT / "reports"

from sklearn.model_selection import StratifiedKFold, learning_curve

from titanic import (
    build_model,
    build_pipeline,
    get_model_label,
    load_data,
    split_features_target,
)

MODEL_NAME = "random_forest"
TRAIN_SIZES = [0.2, 0.4, 0.6, 0.8, 1.0]
CV = 5
RANDOM_STATE = 42
SCORING = "accuracy"
JSON_PATH = REPORTS_DIR / "learning_curve.json"
MARKDOWN_PATH = REPORTS_DIR / "learning_curve.md"


def _round_value(value: float) -> float:
    rounded = round(float(value), 4)
    return 0.0 if rounded == 0 else rounded


def compute_learning_curve() -> dict:
    """Compute training and cross-validation accuracy across training sizes."""
    df = load_data()
    X, y = split_features_target(df)
    pipeline = build_pipeline(build_model(MODEL_NAME, random_state=RANDOM_STATE))
    splitter = StratifiedKFold(n_splits=CV, shuffle=True, random_state=RANDOM_STATE)
    train_sizes_abs, train_scores, cv_scores = learning_curve(
        estimator=pipeline,
        X=X,
        y=y,
        train_sizes=TRAIN_SIZES,
        cv=splitter,
        scoring=SCORING,
        n_jobs=1,
        shuffle=False,
    )
    curve = []
    for index, rows in enumerate(train_sizes_abs):
        train_mean = float(train_scores[index].mean())
        train_std = float(train_scores[index].std())
        cv_mean = float(cv_scores[index].mean())
        cv_std = float(cv_scores[index].std())
        curve.append(
            {
                "requested_fraction": float(TRAIN_SIZES[index]),
                "train_rows": int(rows),
                "train_score_mean": _round_value(train_mean),
                "train_score_std": _round_value(train_std),
                "cv_score_mean": _round_value(cv_mean),
                "cv_score_std": _round_value(cv_std),
                "train_cv_gap": _round_value(train_mean - cv_mean),
            }
        )
    return {
        "model": MODEL_NAME,
        "label": get_model_label(MODEL_NAME),
        "total_rows": int(len(df)),
        "train_fractions": list(TRAIN_SIZES),
        "cv": CV,
        "scoring": SCORING,
        "random_state": RANDOM_STATE,
        "curve": curve,
    }


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The `probability` parameter was deprecated",
    )
    result = compute_learning_curve()
    print(
        f"Learning curve for {result['label']} ({result['scoring']}, "
        f"{result['cv']}-fold CV, {result['total_rows']} rows)"
    )
    for row in result["curve"]:
        print(
            f"fraction={row['requested_fraction']:.1f} "
            f"rows={row['train_rows']:>3} "
            f"train={row['train_score_mean']:.4f}±{row['train_score_std']:.4f} "
            f"cv={row['cv_score_mean']:.4f}±{row['cv_score_std']:.4f} "
            f"gap={row['train_cv_gap']:+.4f}"
        )


if __name__ == "__main__":
    main()
