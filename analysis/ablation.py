"""Feature-set ablation experiment for Titanic survival models.

Run from the repository root::

    python analysis/ablation.py

Pipelines are built directly with scikit-learn estimators and transformers
while the data loading and train/test split come from the ``titanic`` package.
Each feature set is evaluated with 5-fold stratified cross-validation on the
training split plus held-out test metrics for logistic regression and random
forest. Results are written to ``reports/feature_ablation.json`` and
``reports/feature_ablation.md``.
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

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from titanic import (
    add_engineered_features,
    load_data,
    make_train_test_split,
    split_features_target,
)

TEST_SIZE = 0.2
RANDOM_STATE = 42
CV = 5
JSON_PATH = REPORTS_DIR / "feature_ablation.json"
MARKDOWN_PATH = REPORTS_DIR / "feature_ablation.md"

FULL_NUMERIC = ["Age", "Fare", "FamilySize", "FarePerPerson"]
FULL_CATEGORICAL = ["Pclass", "Sex", "Embarked", "Title", "IsAlone"]

FEATURE_SETS = [
    {
        "name": "baseline_4_features",
        "label": "Baseline (Pclass, Sex, Age, Fare)",
        "engineered": False,
        "numeric": ["Age", "Fare"],
        "categorical": ["Pclass", "Sex"],
    },
    {
        "name": "full_engineered",
        "label": "Full engineered pipeline",
        "engineered": True,
        "numeric": FULL_NUMERIC,
        "categorical": FULL_CATEGORICAL,
    },
    {
        "name": "drop_title",
        "label": "Drop Title",
        "engineered": True,
        "numeric": FULL_NUMERIC,
        "categorical": ["Pclass", "Sex", "Embarked", "IsAlone"],
    },
    {
        "name": "drop_family_size_is_alone",
        "label": "Drop FamilySize + IsAlone",
        "engineered": True,
        "numeric": ["Age", "Fare", "FarePerPerson"],
        "categorical": ["Pclass", "Sex", "Embarked", "Title"],
    },
    {
        "name": "drop_fare_per_person",
        "label": "Drop FarePerPerson",
        "engineered": True,
        "numeric": ["Age", "Fare", "FamilySize"],
        "categorical": FULL_CATEGORICAL,
    },
]

MODEL_SPECS = [
    ("logistic_regression", "Logistic Regression"),
    ("random_forest", "Random Forest"),
]


def make_estimator(name: str):
    """Return a fresh estimator matching the package default configuration."""
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported model for ablation: {name}")


def build_feature_pipeline(
    estimator,
    *,
    engineered: bool,
    numeric: list[str],
    categorical: list[str],
) -> Pipeline:
    """Build an sklearn pipeline for one feature set and estimator."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric),
            ("cat", categorical_pipeline, categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    steps = []
    if engineered:
        steps.append(
            ("features", FunctionTransformer(add_engineered_features, validate=False))
        )
    steps.extend(
        [
            ("preprocess", preprocessor),
            ("model", clone(estimator)),
        ]
    )
    return Pipeline(steps=steps)


def _round_value(value: float) -> float:
    rounded = round(float(value), 4)
    return 0.0 if rounded == 0 else rounded


def evaluate_feature_set(
    model_name: str,
    label: str,
    feature_set: dict,
    X_train,
    X_test,
    y_train,
    y_test,
    splitter: StratifiedKFold,
) -> dict:
    """Run 5-fold CV and holdout evaluation for one model/feature-set pair."""
    pipeline = build_feature_pipeline(
        make_estimator(model_name),
        engineered=feature_set["engineered"],
        numeric=feature_set["numeric"],
        categorical=feature_set["categorical"],
    )
    cv_result = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=splitter,
        scoring={"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
        n_jobs=1,
    )
    fitted = pipeline.fit(X_train, y_train)
    y_pred = fitted.predict(X_test)
    y_score = fitted.predict_proba(X_test)[:, 1]
    holdout = {
        "accuracy": _round_value(accuracy_score(y_test, y_pred)),
        "precision": _round_value(precision_score(y_test, y_pred, zero_division=0)),
        "recall": _round_value(recall_score(y_test, y_pred, zero_division=0)),
        "f1": _round_value(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": _round_value(roc_auc_score(y_test, y_score)),
    }
    return {
        "model": model_name,
        "label": label,
        "feature_set": feature_set["name"],
        "feature_set_label": feature_set["label"],
        "numeric_features": list(feature_set["numeric"]),
        "categorical_features": list(feature_set["categorical"]),
        "cv_accuracy_mean": _round_value(cv_result["test_accuracy"].mean()),
        "cv_accuracy_std": _round_value(cv_result["test_accuracy"].std()),
        "cv_f1_mean": _round_value(cv_result["test_f1"].mean()),
        "cv_f1_std": _round_value(cv_result["test_f1"].std()),
        "holdout": holdout,
    }


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _signed(value: float) -> str:
    return f"{value:+.4f}"


def _delta_row(row: dict, reference: dict) -> dict:
    return {
        "cv_accuracy": _round_value(
            row["cv_accuracy_mean"] - reference["cv_accuracy_mean"]
        ),
        "cv_f1": _round_value(row["cv_f1_mean"] - reference["cv_f1_mean"]),
        "holdout_accuracy": _round_value(
            row["holdout"]["accuracy"] - reference["holdout"]["accuracy"]
        ),
        "holdout_f1": _round_value(row["holdout"]["f1"] - reference["holdout"]["f1"]),
        "holdout_roc_auc": _round_value(
            row["holdout"]["roc_auc"] - reference["holdout"]["roc_auc"]
        ),
    }


def write_ablation_report(payload: dict, path: Path) -> None:
    """Write the deterministic feature-ablation Markdown report."""
    config = payload["config"]
    rows = payload["results"]
    lines = [
        "# Feature-Set Ablation",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/ablation.py`. "
        "Pipelines are constructed directly with scikit-learn components and "
        "estimators, while data loading and splitting use the `titanic` package.",
        "",
        "## Setup",
        "",
        f"- Data: {config['total_rows']} passengers split into "
        f"{config['train_rows']} training rows and {config['test_rows']} held-out "
        f"test rows (stratified, `test_size={config['test_size']}`, "
        f"`random_state={config['random_state']}`).",
        "- Models: Logistic Regression (`max_iter=1000`, `random_state=42`) and "
        "Random Forest (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=3`, "
        "`random_state=42`), matching the package defaults.",
        f"- Evaluation: {config['cv']}-fold stratified cross-validation on the "
        "training split (accuracy and F1) plus accuracy, precision, recall, F1 "
        "and ROC AUC on the held-out test split.",
        "",
        "### Feature sets",
        "",
    ]
    for feature_set in config["feature_sets"]:
        numeric = ", ".join(feature_set["numeric"])
        categorical = ", ".join(feature_set["categorical"])
        prefix = (
            "Engineered features (`Title`, `FamilySize`, `IsAlone`, "
            "`FarePerPerson`) are derived from raw columns before preprocessing; "
            if feature_set["engineered"]
            else "Raw columns only; "
        )
        lines.append(
            f"- **{feature_set['label']}** (`{feature_set['name']}`): {prefix}"
            f"numeric = {numeric}; categorical = {categorical}."
        )
    lines.extend(
        [
            "",
            "Numeric features are median-imputed and standardised; categorical "
            "features are mode-imputed and one-hot encoded with unknown categories "
            "ignored.",
            "",
            "## Cross-validation results",
            "",
            "| Model | Feature set | CV Acc mean | CV Acc std | CV F1 mean | CV F1 std |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['feature_set_label']} | "
            f"{row['cv_accuracy_mean']:.4f} | {row['cv_accuracy_std']:.4f} | "
            f"{row['cv_f1_mean']:.4f} | {row['cv_f1_std']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Holdout results",
            "",
            "| Model | Feature set | Accuracy | Precision | Recall | F1 | ROC AUC |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        holdout = row["holdout"]
        lines.append(
            f"| {row['label']} | {row['feature_set_label']} | "
            f"{holdout['accuracy']:.4f} | {holdout['precision']:.4f} | "
            f"{holdout['recall']:.4f} | {holdout['f1']:.4f} | "
            f"{holdout['roc_auc']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Deltas relative to the full engineered pipeline",
            "",
            "| Model | Feature set | Delta CV Acc | Delta Holdout Acc | Delta Holdout F1 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        delta = row["delta_vs_full"]
        lines.append(
            f"| {row['label']} | {row['feature_set_label']} | "
            f"{_signed(delta['cv_accuracy'])} | "
            f"{_signed(delta['holdout_accuracy'])} | "
            f"{_signed(delta['holdout_f1'])} |"
        )
    lines.extend(
        [
            "",
            "## Highlights",
            "",
        ]
    )
    for model_name, model_label in MODEL_SPECS:
        model_rows = [row for row in rows if row["model"] == model_name]
        by_set = {row["feature_set"]: row for row in model_rows}
        baseline = by_set["baseline_4_features"]
        full = by_set["full_engineered"]
        lines.append(
            f"- **{model_label}**: moving from the 4-feature baseline to the full "
            f"engineered pipeline changes CV accuracy by "
            f"{_signed(_round_value(full['cv_accuracy_mean'] - baseline['cv_accuracy_mean']))} "
            f"and holdout accuracy by "
            f"{_signed(_round_value(full['holdout']['accuracy'] - baseline['holdout']['accuracy']))} "
            f"(holdout F1 "
            f"{_signed(_round_value(full['holdout']['f1'] - baseline['holdout']['f1']))})."
        )
        drop_rows = [
            row
            for row in model_rows
            if row["feature_set"] not in ("baseline_4_features", "full_engineered")
        ]
        if drop_rows:
            lowest = min(drop_rows, key=lambda row: row["delta_vs_full"]["cv_accuracy"])
            closest = min(
                drop_rows,
                key=lambda row: (
                    abs(row["delta_vs_full"]["cv_accuracy"]),
                    row["feature_set_label"],
                ),
            )
            if lowest["delta_vs_full"]["cv_accuracy"] < 0:
                lead = (
                    "The largest CV accuracy decrease among drop-one variants is "
                    f"for **{lowest['feature_set_label']}** "
                    f"({_signed(lowest['delta_vs_full']['cv_accuracy'])} vs full);"
                )
            else:
                lead = (
                    "No drop-one variant lowers CV accuracy below the full "
                    "pipeline; the lowest CV delta is for "
                    f"**{lowest['feature_set_label']}** "
                    f"({_signed(lowest['delta_vs_full']['cv_accuracy'])} vs full);"
                )
            lines.append(
                f"  {lead} the variant closest to the full pipeline on CV accuracy "
                f"is **{closest['feature_set_label']}** "
                f"({_signed(closest['delta_vs_full']['cv_accuracy'])})."
            )
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- Differences are measured on one stratified 179-row test split, so "
            "small holdout deltas (a few passengers) are sensitive to split noise; "
            "cross-validation deltas are more stable.",
            "- Dropping `FamilySize` and `IsAlone` retains `FarePerPerson`, which is "
            "still computed from the family size; the ablation tests model inputs, "
            "not removal of the underlying arithmetic.",
            "- The full engineered set improves logistic regression clearly on "
            "both CV and holdout accuracy, whereas random forest changes are "
            "smaller and mixed between CV and the single holdout split.",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def run_ablation() -> dict:
    """Evaluate every model/feature-set combination and write reports."""
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The `probability` parameter was deprecated",
    )
    df = load_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    splitter = StratifiedKFold(n_splits=CV, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for model_name, label in MODEL_SPECS:
        model_rows = []
        for feature_set in FEATURE_SETS:
            row = evaluate_feature_set(
                model_name,
                label,
                feature_set,
                X_train,
                X_test,
                y_train,
                y_test,
                splitter,
            )
            model_rows.append(row)
        full = next(
            row for row in model_rows if row["feature_set"] == "full_engineered"
        )
        for row in model_rows:
            row["delta_vs_full"] = _delta_row(row, full)
        rows.extend(model_rows)

    payload = {
        "config": {
            "total_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "cv": CV,
            "feature_sets": [
                {
                    "name": feature_set["name"],
                    "label": feature_set["label"],
                    "engineered": feature_set["engineered"],
                    "numeric": list(feature_set["numeric"]),
                    "categorical": list(feature_set["categorical"]),
                }
                for feature_set in FEATURE_SETS
            ],
            "models": [name for name, _ in MODEL_SPECS],
        },
        "results": rows,
    }
    _write_text(JSON_PATH, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_ablation_report(payload, MARKDOWN_PATH)
    return payload


def main() -> None:
    payload = run_ablation()
    for row in payload["results"]:
        print(
            f"{row['label']:<22} {row['feature_set']:<26} "
            f"cv_acc={row['cv_accuracy_mean']:.4f} "
            f"holdout_acc={row['holdout']['accuracy']:.4f} "
            f"holdout_f1={row['holdout']['f1']:.4f}"
        )
    print(f"Wrote {JSON_PATH.relative_to(ROOT)} and {MARKDOWN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
