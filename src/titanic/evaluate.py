"""Model evaluation, cross-validation and reporting helpers."""

import numpy as np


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
