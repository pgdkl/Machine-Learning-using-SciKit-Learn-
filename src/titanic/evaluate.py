"""Model evaluation, cross-validation and reporting helpers."""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .features import build_pipeline
from .models import MODEL_NAMES, build_model, get_model_label


def predict_scores(fitted_pipeline, X):
    """Return positive-class scores for ``X`` when the pipeline exposes them.

    Uses ``predict_proba(X)[:, 1]`` when available, otherwise falls back to
    ``decision_function(X)``. Returns ``None`` when neither is implemented.

    Parameters
    ----------
    fitted_pipeline : estimator or pipeline
        Fitted model with ``predict_proba`` or ``decision_function``.
    X : array-like or pandas.DataFrame
        Samples to score.

    Returns
    -------
    numpy.ndarray or None
        One-dimensional scores for the positive class (label ``1``).
    """
    if hasattr(fitted_pipeline, "predict_proba"):
        try:
            proba = fitted_pipeline.predict_proba(X)
        except (AttributeError, NotImplementedError):
            proba = None
        if proba is not None:
            return np.asarray(proba)[:, 1]
    if hasattr(fitted_pipeline, "decision_function"):
        try:
            return np.asarray(fitted_pipeline.decision_function(X))
        except (AttributeError, NotImplementedError):
            pass
    return None


def evaluate_predictions(y_true, y_pred, y_score=None):
    """Compute binary classification metrics for survival predictions.

    Positive class is ``1`` (survived).

    Parameters
    ----------
    y_true : array-like
        Ground-truth labels.
    y_pred : array-like
        Predicted labels.
    y_score : array-like, optional
        Continuous scores or probabilities for the positive class.

    Returns
    -------
    dict
        Rounded ``accuracy``, ``precision``, ``recall``, ``f1``,
        ``roc_auc`` (or ``None``) and ``confusion`` counts.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = round(float(accuracy_score(y_true, y_pred)), 4)
    precision = round(float(precision_score(y_true, y_pred, zero_division=0)), 4)
    recall = round(float(recall_score(y_true, y_pred, zero_division=0)), 4)
    f1 = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)

    roc_auc = None
    if y_score is not None and np.unique(y_true).size >= 2:
        try:
            value = float(roc_auc_score(y_true, y_score))
        except ValueError:
            value = float("nan")
        if np.isfinite(value):
            roc_auc = round(value, 4)

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluate_model(fitted_pipeline, X_test, y_test):
    """Evaluate a fitted pipeline on held-out data.

    Parameters
    ----------
    fitted_pipeline : estimator or pipeline
        Fitted model exposing ``predict``.
    X_test : pandas.DataFrame or array-like
        Held-out raw features.
    y_test : array-like
        Held-out true labels.

    Returns
    -------
    dict
        Output of :func:`evaluate_predictions`.
    """
    y_pred = fitted_pipeline.predict(X_test)
    y_score = predict_scores(fitted_pipeline, X_test)
    return evaluate_predictions(y_test, y_pred, y_score)


def cross_validate_pipeline(model, X, y, cv=5, random_state=42):
    """Run stratified k-fold cross-validation and summarise accuracy.

    Parameters
    ----------
    model : sklearn estimator or str
        Unfitted classifier or registered model name.
    X : pandas.DataFrame
        Raw feature frame.
    y : pandas.Series
        Binary target labels.
    cv : int, optional
        Number of stratified folds. Defaults to ``5``.
    random_state : int, optional
        Seed for fold shuffling. Defaults to ``42``.

    Returns
    -------
    dict
        ``scores`` per fold plus rounded ``mean`` and ``std``.

    Raises
    ------
    ValueError
        If ``cv`` is less than two.
    """
    if cv < 2:
        raise ValueError("cv must be at least 2")
    if isinstance(model, str):
        model = build_model(model, random_state=random_state)
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    scores = cross_val_score(
        build_pipeline(model),
        X,
        y,
        cv=splitter,
        scoring="accuracy",
    )
    return {
        "scores": [float(score) for score in scores],
        "mean": round(float(np.mean(scores)), 4),
        "std": round(float(np.std(scores)), 4),
    }


def compare_models(
    X_train,
    y_train,
    X_test,
    y_test,
    model_names=None,
    cv=5,
    random_state=42,
):
    """Fit and compare classifiers on a train/test split.

    Each model is trained on ``X_train``/``y_train``, evaluated on the test
    split, and cross-validated on the training split only.

    Parameters
    ----------
    X_train, y_train : training features and labels
        Raw passenger features and binary target.
    X_test, y_test : test features and labels
        Held-out raw passenger features and binary target.
    model_names : list of str, optional
        Registered model names to compare. Defaults to all
        :data:`MODEL_NAMES`.
    cv : int, optional
        Number of cross-validation folds on the training split. Defaults to
        ``5``. Values below two skip cross-validation.
    random_state : int, optional
        Seed for model building and cross-validation. Defaults to ``42``.

    Returns
    -------
    list of dict
        One row per model with test metrics, CV summary and fit time,
        ordered by F1 descending, then accuracy descending, then model name.
    """
    if model_names is None:
        model_names = list(MODEL_NAMES)

    rows = []
    for name in model_names:
        pipeline = build_pipeline(build_model(name, random_state=random_state))
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = round(time.perf_counter() - start, 4)
        metrics = evaluate_model(pipeline, X_test, y_test)

        if cv is not None and cv >= 2:
            cv_result = cross_validate_pipeline(
                build_model(name, random_state=random_state),
                X_train,
                y_train,
                cv=cv,
                random_state=random_state,
            )
            cv_mean = cv_result["mean"]
            cv_std = cv_result["std"]
        else:
            cv_mean = None
            cv_std = None

        rows.append(
            {
                "model": name,
                "label": get_model_label(name),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "confusion": metrics["confusion"],
                "cv_mean": cv_mean,
                "cv_std": cv_std,
                "fit_seconds": fit_seconds,
            }
        )

    rows.sort(key=lambda row: (-row["f1"], -row["accuracy"], row["model"]))
    return rows


def format_metrics(metrics, title=None):
    """Render a human-readable multi-line summary of evaluation metrics.

    Parameters
    ----------
    metrics : dict
        Metrics mapping as returned by :func:`evaluate_predictions`.
    title : str, optional
        Heading printed as the first line.

    Returns
    -------
    str
        Multi-line report suitable for the CLI.
    """
    lines = []
    if title:
        lines.append(str(title))
    lines.append(f"Accuracy:  {metrics['accuracy']:.4f}")
    lines.append(f"Precision: {metrics['precision']:.4f}")
    lines.append(f"Recall:    {metrics['recall']:.4f}")
    lines.append(f"F1:        {metrics['f1']:.4f}")
    roc_auc = metrics.get("roc_auc")
    if roc_auc is None:
        lines.append("ROC AUC:   N/A")
    else:
        lines.append(f"ROC AUC:   {roc_auc:.4f}")
    confusion = metrics.get("confusion", {})
    lines.append("Confusion matrix:")
    lines.append(f"  TN: {confusion.get('tn', 0)}  FP: {confusion.get('fp', 0)}")
    lines.append(f"  FN: {confusion.get('fn', 0)}  TP: {confusion.get('tp', 0)}")
    return "\n".join(lines)


def _format_optional(value):
    """Format an optional metric as four decimals or ``N/A``."""
    return "N/A" if value is None else f"{value:.4f}"


def format_comparison_table(rows):
    """Format model comparison rows as a fixed-width plain-text table.

    Parameters
    ----------
    rows : list of dict
        Comparison rows as returned by :func:`compare_models`.

    Returns
    -------
    str
        Table with a header line and one row per model in the given order.
    """
    headers = [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC AUC",
        "CV Acc",
        "Fit(s)",
    ]
    table_rows = []
    for row in rows:
        table_rows.append(
            [
                str(row.get("label", row.get("model", ""))),
                f"{row['accuracy']:.4f}",
                f"{row['precision']:.4f}",
                f"{row['recall']:.4f}",
                f"{row['f1']:.4f}",
                _format_optional(row.get("roc_auc")),
                _format_optional(row.get("cv_mean")),
                f"{row.get('fit_seconds', 0.0):.4f}",
            ]
        )

    widths = [len(header) for header in headers]
    for values in table_rows:
        for index, value in enumerate(values):
            widths[index] = max(widths[index], len(value))

    def render(values):
        cells = []
        for index, value in enumerate(values):
            if index < 2:
                cells.append(value.ljust(widths[index]))
            else:
                cells.append(value.rjust(widths[index]))
        return "  ".join(cells).rstrip()

    lines = [render(headers)]
    for values in table_rows:
        lines.append(render(values))
    return "\n".join(lines)


def save_comparison(rows, json_path, markdown_path=None):
    """Save model comparison rows as JSON and optionally a Markdown table.

    Parent directories are created automatically for both output files.

    Parameters
    ----------
    rows : list of dict
        Comparison rows as returned by :func:`compare_models`.
    json_path : str or pathlib.Path
        Destination for the JSON list.
    markdown_path : str or pathlib.Path, optional
        Destination for a Markdown comparison table.
    """
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    if markdown_path is not None:
        markdown_path = Path(markdown_path)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV Acc | Fit(s) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for row in rows:
            label = row.get("label", row.get("model", ""))
            lines.append(
                "| {label} | {accuracy:.4f} | {precision:.4f} | {recall:.4f} | "
                "{f1:.4f} | {roc_auc} | {cv_acc} | {fit:.4f} |".format(
                    label=label,
                    accuracy=row["accuracy"],
                    precision=row["precision"],
                    recall=row["recall"],
                    f1=row["f1"],
                    roc_auc=_format_optional(row.get("roc_auc")),
                    cv_acc=_format_optional(row.get("cv_mean")),
                    fit=row.get("fit_seconds", 0.0),
                )
            )
        markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
