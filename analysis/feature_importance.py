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

import json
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
    get_model_label,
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
        "label": get_model_label(MODEL_NAME),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "total_rows": int(len(df)),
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


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_importance_report(payload: dict, path: Path) -> None:
    """Write the deterministic permutation-importance Markdown report."""
    config = payload["config"]
    transformed = payload["transformed_features"]
    raw_columns = payload["raw_columns"]
    lines = [
        "# Feature Importance (Permutation)",
        "",
        f"Source: `passengerdetails.csv`, computed by `analysis/feature_importance.py` "
        f"for the {config['label']} classifier.",
        "",
        "## Setup",
        "",
        f"- Model: {config['label']} (`{config['model']}`) with package default "
        "hyperparameters (`random_state=42`).",
        f"- Data: {config['total_rows']} passengers split into "
        f"{config['train_rows']} training rows and {config['test_rows']} held-out "
        f"test rows (stratified, `test_size={config['test_size']}`, "
        f"`random_state={config['random_state']}`).",
        "- Method: `sklearn.inspection.permutation_importance` on the held-out "
        f"test split with `scoring='{config['scoring']}'`, "
        f"`n_repeats={config['n_repeats']}` and `random_state={config['random_state']}`. "
        "Importance is the mean drop in accuracy when one feature column is "
        "shuffled; the standard deviation across repeats is shown.",
        f"- Holdout accuracy of the fitted forest: {config['holdout_accuracy']:.4f}.",
        "",
        "## Transformed feature importance",
        "",
        "Features are named after the package preprocessing step: numeric "
        "features (`Age`, `Fare`, `FamilySize`, `FarePerPerson`) and one-hot "
        "encoded categories (`Pclass_*`, `Sex_*`, `Embarked_*`, `Title_*`, "
        "`IsAlone_*`).",
        "",
        "| Transformed feature | Mean accuracy drop | Std |",
        "| --- | --- | --- |",
    ]
    for row in transformed:
        lines.append(
            f"| `{row['feature']}` | {row['importance_mean']:+.4f} | "
            f"{row['importance_std']:.4f} |"
        )
    positives = [row for row in transformed if row["importance_mean"] > 0]
    top_transformed = ", ".join(
        f"`{row['feature']}` ({row['importance_mean']:+.4f})" for row in positives[:3]
    )
    lines.extend(
        [
            "",
            f"The largest positive mean accuracy drops come from {top_transformed}. "
            "Many one-hot columns show near-zero or negative mean values because "
            "shuffling a single category column leaves correlated columns (for "
            "example the other title/sex indicators) intact, so the forest can "
            "partly route around the permutation. Negative values mean the "
            "shuffled column happened to improve test accuracy slightly on this "
            "179-row split and should be read as noise rather than evidence that "
            "the feature is harmful.",
            "",
            "## Raw-column permutation check",
            "",
            "Permuting raw input columns through the full pipeline shuffles the "
            "entire source column (for example, permuting `Name` changes the "
            "derived `Title`). `Ticket` and `Cabin` are dropped by the default "
            "preprocessor and therefore have zero importance.",
            "",
            "| Raw column | Mean accuracy drop | Std |",
            "| --- | --- | --- |",
        ]
    )
    for row in raw_columns:
        lines.append(
            f"| `{row['raw_column']}` | {row['importance_mean']:+.4f} | "
            f"{row['importance_std']:.4f} |"
        )
    top_raw = ", ".join(
        f"`{row['raw_column']}` ({row['importance_mean']:+.4f})"
        for row in raw_columns[:3]
    )
    lines.extend(
        [
            "",
            f"At the raw-column level the three largest accuracy drops are "
            f"{top_raw}, led by `Sex`, consistent with the strong sex split in "
            "the exploratory analysis. Raw-column permutation preserves the "
            "joint one-hot encoding of each input feature, so it gives a cleaner "
            "group-level view than permuting individual one-hot columns.",
            "",
            "## Caveats",
            "",
            "- Importance is measured on a single 179-passenger test split, so "
            "standard deviations over repeats understate split-to-split variation.",
            "- Correlated features (sex, title, class, fare and family variables) "
            "share predictive signal, which can depress individual permutation "
            "scores.",
            "- The default random forest is used here as the tree/ensemble model "
            "of interest; absolute importances need not match a tuned or linear "
            "model.",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def run_feature_importance() -> dict:
    """Compute transformed and raw-column importance and write reports."""
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The `probability` parameter was deprecated",
    )
    transformed = compute_transformed_importance()
    raw = compute_raw_column_importance()
    payload = {
        "config": {
            "model": transformed["model"],
            "label": transformed["label"],
            "total_rows": transformed["total_rows"],
            "train_rows": transformed["train_rows"],
            "test_rows": transformed["test_rows"],
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "n_repeats": N_REPEATS,
            "scoring": SCORING,
            "holdout_accuracy": transformed["holdout_accuracy"],
        },
        "transformed_features": transformed["transformed_features"],
        "raw_columns": raw["raw_columns"],
    }
    _write_text(JSON_PATH, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_importance_report(payload, MARKDOWN_PATH)
    return payload


def main() -> None:
    payload = run_feature_importance()
    top = payload["transformed_features"][0]
    top_raw = payload["raw_columns"][0]
    print(
        f"Top transformed feature: {top['feature']} ({top['importance_mean']:+.4f}); "
        f"top raw column: {top_raw['raw_column']} ({top_raw['importance_mean']:+.4f})"
    )
    print(f"Wrote {JSON_PATH.relative_to(ROOT)} and {MARKDOWN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
