"""Model evaluation, cross-validation and reporting helpers."""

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
from .models import build_model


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
    if y_score is not None:
        try:
            roc_auc = round(float(roc_auc_score(y_true, y_score)), 4)
        except ValueError:
            roc_auc = None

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
