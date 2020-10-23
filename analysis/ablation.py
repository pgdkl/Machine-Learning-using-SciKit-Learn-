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


def main() -> None:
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
            rows.append(row)
            print(
                f"{label:<22} {feature_set['name']:<20} "
                f"cv_acc={row['cv_accuracy_mean']:.4f} "
                f"holdout_acc={row['holdout']['accuracy']:.4f} "
                f"holdout_f1={row['holdout']['f1']:.4f}"
            )
    print(f"Evaluated {len(rows)} model/feature-set combinations")


if __name__ == "__main__":
    main()
