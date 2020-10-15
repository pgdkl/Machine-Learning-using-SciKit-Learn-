"""Permutation feature importance for the Titanic random forest pipeline.

Run from the repository root::

    python analysis/feature_importance.py

The random forest is fitted on the engineered/preprocessed feature matrix and
``sklearn.inspection.permutation_importance`` (accuracy scoring, 10 repeats,
``random_state=42``) measures the accuracy drop when each transformed feature
is shuffled on the held-out test split. A raw-column permutation check through
the full pipeline is also reported. Results are written to
``reports/feature_importance.json`` and ``reports/feature_importance.md``.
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

from sklearn.inspection import permutation_importance

from titanic import (
    add_engineered_features,
    build_model,
    build_pipeline,
    build_preprocessor,
    load_data,
    make_train_test_split,
    split_features_target,
)

MODEL_NAME = "random_forest"
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_REPEATS = 10
SCORING = "accuracy"
JSON_PATH = REPORTS_DIR / "feature_importance.json"
MARKDOWN_PATH = REPORTS_DIR / "feature_importance.md"


def _round_value(value: float) -> float:
    rounded = round(float(value), 4)
    return 0.0 if rounded == 0 else rounded


def compute_transformed_importance() -> dict:
    """Fit the forest on transformed features and permute each column."""
    df = load_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(add_engineered_features(X_train))
    X_test_transformed = preprocessor.transform(add_engineered_features(X_test))
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    model = build_model(MODEL_NAME, random_state=RANDOM_STATE)
    model.fit(X_train_transformed, y_train)
    accuracy = float(model.score(X_test_transformed, y_test))
    importance = permutation_importance(
        model,
        X_test_transformed,
        y_test,
        scoring=SCORING,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    records = [
        {
            "feature": feature,
            "importance_mean": _round_value(importance.importances_mean[index]),
            "importance_std": _round_value(importance.importances_std[index]),
        }
        for index, feature in enumerate(feature_names)
    ]
    records.sort(key=lambda row: (-row["importance_mean"], row["feature"]))
    return {
        "model": MODEL_NAME,
        "holdout_accuracy": _round_value(accuracy),
        "feature_names": feature_names,
        "transformed_features": records,
    }


def compute_raw_column_importance() -> dict:
    """Fit the full pipeline and permute raw input columns on the test split."""
    df = load_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    pipeline = build_pipeline(build_model(MODEL_NAME, random_state=RANDOM_STATE))
    pipeline.fit(X_train, y_train)
    accuracy = float(pipeline.score(X_test, y_test))
    importance = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring=SCORING,
        n_repeats=N_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    records = [
        {
            "raw_column": str(column),
            "importance_mean": _round_value(importance.importances_mean[index]),
            "importance_std": _round_value(importance.importances_std[index]),
        }
        for index, column in enumerate(X_test.columns)
    ]
    records.sort(key=lambda row: (-row["importance_mean"], row["raw_column"]))
    return {
        "model": MODEL_NAME,
        "holdout_accuracy": _round_value(accuracy),
        "raw_columns": records,
    }


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The `probability` parameter was deprecated",
    )
    transformed = compute_transformed_importance()
    print(
        f"Transformed feature importance (accuracy drop, {N_REPEATS} repeats, "
        f"holdout accuracy {transformed['holdout_accuracy']:.4f})"
    )
    for row in transformed["transformed_features"]:
        print(
            f"{row['feature']:<20} {row['importance_mean']:+.4f} "
            f"± {row['importance_std']:.4f}"
        )
    raw = compute_raw_column_importance()
    print(
        f"Raw-column permutation check (accuracy drop, {N_REPEATS} repeats, "
        f"holdout accuracy {raw['holdout_accuracy']:.4f})"
    )
    for row in raw["raw_columns"]:
        print(
            f"{row['raw_column']:<10} {row['importance_mean']:+.4f} "
            f"± {row['importance_std']:.4f}"
        )


if __name__ == "__main__":
    main()
