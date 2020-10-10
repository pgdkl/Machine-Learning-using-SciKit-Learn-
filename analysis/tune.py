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
from titanic.evaluate import cross_validate_pipeline, evaluate_model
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


def _round_delta(value: float) -> float:
    rounded = round(float(value), 4)
    return 0.0 if rounded == 0 else rounded


def _fmt_signed(value: float) -> str:
    return f"{value:+.4f}"


def strip_param_prefix(params: dict) -> dict:
    """Remove the pipeline ``model__`` prefix and return keys in stable order."""
    stripped = {}
    for key in sorted(params):
        value = params[key]
        if hasattr(value, "item"):
            value = value.item()
        stripped[key.replace("model__", "", 1)] = value
    return stripped


def format_params(params: dict) -> str:
    """Format a best-parameter mapping for Markdown tables."""
    if not params:
        return "defaults"
    return ", ".join(f"{key}={params[key]}" for key in sorted(params))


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


def evaluate_default(name: str, X_train, y_train, X_test, y_test) -> dict:
    """Evaluate a model with package default hyperparameters on CV and holdout."""
    default_cv = cross_validate_pipeline(
        build_model(name, random_state=RANDOM_STATE),
        X_train,
        y_train,
        cv=CV,
        random_state=RANDOM_STATE,
    )
    default_pipeline = build_pipeline(build_model(name, random_state=RANDOM_STATE))
    default_pipeline.fit(X_train, y_train)
    default_holdout = evaluate_model(default_pipeline, X_test, y_test)
    return {"default_cv": default_cv, "default_holdout": default_holdout}


def write_tuning_report(payload: dict, path: Path) -> None:
    """Write the deterministic hyperparameter-tuning Markdown report."""
    config = payload["config"]
    entries = payload["tuned_models"]
    skipped_labels = [
        get_model_label(entry["model"]) for entry in payload["skipped_models"]
    ]
    lines = [
        "# Hyperparameter Tuning",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/tune.py` using "
        "`GridSearchCV` over `titanic.PARAM_GRIDS`.",
        "",
        "## Setup",
        "",
        f"- Data: {config['total_rows']} passengers split into "
        f"{config['train_rows']} training rows and {config['test_rows']} held-out "
        f"test rows (stratified, `test_size={config['test_size']}`, "
        f"`random_state={config['random_state']}`), matching the benchmark split.",
        f"- Search: `GridSearchCV` with {config['cv']}-fold stratified "
        f"cross-validation on the training split only, `scoring='{config['scoring']}'`, "
        "refitting the best estimator on the full training split.",
        "- Scoring choice: accuracy is used so the tuned CV score is directly "
        "comparable with the package's `cross_validate_pipeline` accuracy for "
        "default hyperparameters; holdout precision, recall, F1 and ROC AUC are "
        "also reported.",
        "- Baseline: each model is also fitted with package default "
        "hyperparameters on the same split for a like-for-like comparison.",
    ]
    if skipped_labels:
        lines.append(
            "- Not tuned: "
            + ", ".join(skipped_labels)
            + " (empty `PARAM_GRIDS` entry)."
        )
    lines.extend(
        [
            "",
            "## Best parameters and cross-validation accuracy",
            "",
            "| Model | Best parameters | Best CV Acc | Default CV Acc | Delta CV |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for entry in entries:
        lines.append(
            f"| {entry['label']} | {format_params(entry['best_params'])} | "
            f"{entry['best_cv_score']:.4f} | {entry['default_cv']['mean']:.4f} | "
            f"{_fmt_signed(entry['delta']['cv_score'])} |"
        )
    lines.extend(
        [
            "",
            "## Tuned holdout metrics",
            "",
            "| Model | Accuracy | Precision | Recall | F1 | ROC AUC |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for entry in entries:
        holdout = entry["holdout"]
        roc_auc = "N/A" if holdout["roc_auc"] is None else f"{holdout['roc_auc']:.4f}"
        lines.append(
            f"| {entry['label']} | {holdout['accuracy']:.4f} | "
            f"{holdout['precision']:.4f} | {holdout['recall']:.4f} | "
            f"{holdout['f1']:.4f} | {roc_auc} |"
        )
    lines.extend(
        [
            "",
            "## Comparison with default hyperparameters",
            "",
            "| Model | Default holdout Acc | Tuned holdout Acc | Delta Acc | "
            "Default holdout F1 | Tuned holdout F1 | Delta F1 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for entry in entries:
        default_holdout = entry["default_holdout"]
        holdout = entry["holdout"]
        lines.append(
            f"| {entry['label']} | {default_holdout['accuracy']:.4f} | "
            f"{holdout['accuracy']:.4f} | "
            f"{_fmt_signed(entry['delta']['holdout_accuracy'])} | "
            f"{default_holdout['f1']:.4f} | {holdout['f1']:.4f} | "
            f"{_fmt_signed(entry['delta']['holdout_f1'])} |"
        )
    if entries:
        best_cv = max(
            entries, key=lambda entry: (entry["best_cv_score"], entry["model"])
        )
        best_holdout = max(
            entries,
            key=lambda entry: (entry["holdout"]["accuracy"], entry["holdout"]["f1"]),
        )
        best_gain = max(
            entries,
            key=lambda entry: (entry["delta"]["holdout_accuracy"], entry["model"]),
        )
        improved = [
            entry["label"]
            for entry in entries
            if entry["delta"]["holdout_accuracy"] > 0
        ]
        unchanged = [
            entry["label"]
            for entry in entries
            if entry["delta"]["holdout_accuracy"] == 0
        ]
        decreased = [
            entry["label"]
            for entry in entries
            if entry["delta"]["holdout_accuracy"] < 0
        ]
        lines.extend(
            [
                "",
                "## Highlights",
                "",
                f"- Highest tuned CV accuracy: {best_cv['label']} "
                f"({best_cv['best_cv_score']:.4f}).",
                f"- Best tuned holdout accuracy: {best_holdout['label']} "
                f"({best_holdout['holdout']['accuracy']:.4f}, F1 "
                f"{best_holdout['holdout']['f1']:.4f}).",
                f"- Largest holdout accuracy gain from tuning: {best_gain['label']} "
                f"({_fmt_signed(best_gain['delta']['holdout_accuracy'])}).",
                f"- Holdout accuracy improved for {len(improved)} models, was "
                f"unchanged for {len(unchanged)} and decreased for {len(decreased)} "
                "model(s) relative to their defaults.",
                "",
                "Tuning improves CV accuracy for several models but holdout "
                "changes are small (a few test passengers), so the single 179-row "
                "test split should be read alongside cross-validation results.",
                "",
            ]
        )
    _write_text(path, "\n".join(lines))


def run_tuning() -> dict:
    """Tune every model with a non-empty grid and write Markdown/JSON reports."""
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
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="'C' was deprecated in version 1.10",
    )
    splitter = StratifiedKFold(n_splits=CV, shuffle=True, random_state=RANDOM_STATE)
    tuned_models = [name for name in MODEL_NAMES if PARAM_GRIDS[name]]
    skipped_models = [name for name in MODEL_NAMES if not PARAM_GRIDS[name]]

    entries = []
    for name in tuned_models:
        result = tune_model(name, X_train, y_train, splitter)
        holdout = evaluate_model(result["best_estimator"], X_test, y_test)
        defaults = evaluate_default(name, X_train, y_train, X_test, y_test)
        entries.append(
            {
                "model": result["model"],
                "label": result["label"],
                "best_params": result["best_params"],
                "best_cv_score": result["best_cv_score"],
                "holdout": holdout,
                "default_cv": defaults["default_cv"],
                "default_holdout": defaults["default_holdout"],
                "delta": {
                    "cv_score": _round_delta(
                        result["best_cv_score"] - defaults["default_cv"]["mean"]
                    ),
                    "holdout_accuracy": _round_delta(
                        holdout["accuracy"] - defaults["default_holdout"]["accuracy"]
                    ),
                    "holdout_f1": _round_delta(
                        holdout["f1"] - defaults["default_holdout"]["f1"]
                    ),
                },
            }
        )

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
        "tuned_models": entries,
        "skipped_models": [
            {"model": name, "reason": "empty PARAM_GRIDS entry"}
            for name in skipped_models
        ],
    }
    _write_text(JSON_PATH, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_tuning_report(payload, MARKDOWN_PATH)
    return payload


def main() -> None:
    payload = run_tuning()
    for entry in payload["tuned_models"]:
        print(
            f"{entry['label']:<22} best_cv={entry['best_cv_score']:.4f} "
            f"holdout_acc={entry['holdout']['accuracy']:.4f} "
            f"delta_acc={entry['delta']['holdout_accuracy']:+.4f} "
            f"params={entry['best_params']}"
        )
    skipped = ", ".join(entry["model"] for entry in payload["skipped_models"])
    print(f"Skipped (empty grid): {skipped}")
    print(f"Wrote {JSON_PATH.relative_to(ROOT)} and {MARKDOWN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
