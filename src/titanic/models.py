"""Model registry, factory and hyperparameter grids for Titanic classifiers."""

MODEL_NAMES = [
    "logistic_regression",
    "linear_svc",
    "svc_rbf",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "knn",
    "gaussian_nb",
]

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear SVM",
    "svc_rbf": "RBF SVM",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "knn": "K-Nearest Neighbours",
    "gaussian_nb": "Gaussian Naive Bayes",
}


class UnknownModelError(ValueError):
    """Raised when a model name is not present in the registry."""


def _unknown_model_message(name):
    return f"Unknown model '{name}'. Available models: {', '.join(MODEL_NAMES)}"


def get_model_label(name):
    """Return the human-readable label for a registered model.

    Parameters
    ----------
    name : str
        Registry model name.

    Returns
    -------
    str
        Display label such as ``'Logistic Regression'``.

    Raises
    ------
    UnknownModelError
        If ``name`` is not registered.
    """
    if name not in MODEL_LABELS:
        raise UnknownModelError(_unknown_model_message(name))
    return MODEL_LABELS[name]
