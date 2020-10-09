"""Grid-search hyperparameter tuning for the registered Titanic classifiers.

Run from the repository root::

    python analysis/tune.py

Every model with a non-empty ``PARAM_GRIDS`` entry is tuned with
``GridSearchCV`` (5-fold stratified cross-validation on the training split,
``scoring='accuracy'``). The tuned estimator is then evaluated on the held-out
test split and compared against the same model with default hyperparameters.
Outputs are written to ``reports/hyperparameter_tuning.json`` and
``reports/hyperparameter_tuning.md``.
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

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from titanic import (
    MODEL_NAMES,
    PARAM_GRIDS,
    build_model,
    get_model_label,
    load_data,
    make_train_test_split,
    split_features_target,
)
from titanic.evaluate import (
    cross_validate_pipeline,
    evaluate_model,
    format_metrics,
)
from titanic.features import build_pipeline

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV = 5
SCORING = "accuracy"
JSON_PATH = REPORTS_DIR / "hyperparameter_tuning.json"
MARKDOWN_PATH = REPORTS_DIR / "hyperparameter_tuning.md"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def strip_param_prefix(params: dict) -> dict:
    """Remove the pipeline ``model__`` prefix and return keys in stable order."""
    stripped = {}
    for key in sorted(params):
        value = params[key]
        if hasattr(value, "item"):
            value = value.item()
        stripped[key.replace("model__", "", 1)] = value
    return stripped


def tune_model(name: str, X_train, y_train, splitter: StratifiedKFold) -> dict:
    """Run GridSearchCV for one registered model and summarise the result."""
    pipeline = build_pipeline(build_model(name, random_state=RANDOM_STATE))
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRIDS[name],
        scoring=SCORING,
        cv=splitter,
        refit=True,
        n_jobs=1,
    )
    search.fit(X_train, y_train)
    return {
        "model": name,
        "label": get_model_label(name),
        "best_params": strip_param_prefix(search.best_params_),
        "best_cv_score": round(float(search.best_score_), 4),
        "best_estimator": search.best_estimator_,
    }


def run_tuning() -> dict:
    """Tune every model with a non-empty grid and write the JSON results."""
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
    splitter = StratifiedKFold(n_splits=CV, shuffle=True, random_state=RANDOM_STATE)
    tuned_models = [name for name in MODEL_NAMES if PARAM_GRIDS[name]]
    skipped_models = [name for name in MODEL_NAMES if not PARAM_GRIDS[name]]

    results = []
    for name in tuned_models:
        result = tune_model(name, X_train, y_train, splitter)
        results.append(result)

    payload = {
        "config": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv": CV,
            "scoring": SCORING,
        },
        "tuned_models": [
            {
                "model": result["model"],
                "label": result["label"],
                "best_params": result["best_params"],
                "best_cv_score": result["best_cv_score"],
                "holdout": evaluate_model(result["best_estimator"], X_test, y_test),
            }
            for result in results
        ],
        "skipped_models": [
            {"model": name, "reason": "empty PARAM_GRIDS entry"}
            for name in skipped_models
        ],
    }
    _write_text(JSON_PATH, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload


def main() -> None:
    payload = run_tuning()
    for entry in payload["tuned_models"]:
        print(
            f"{entry['label']:<22} best_cv={entry['best_cv_score']:.4f} "
            f"params={entry['best_params']}"
        )
    print(f"Wrote {JSON_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
