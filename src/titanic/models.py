"""Model registry, factory and hyperparameter grids for Titanic classifiers."""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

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


def build_model(name, random_state=42, **overrides):
    """Build an unfitted classifier by registry name.

    Parameters
    ----------
    name : str
        One of :data:`MODEL_NAMES`.
    random_state : int, optional
        Seed passed to estimators that accept one. Defaults to ``42``.
    **overrides
        Constructor keyword arguments that override the defaults.

    Returns
    -------
    sklearn estimator
        Unfitted classifier instance.

    Raises
    ------
    UnknownModelError
        If ``name`` is not registered.
    TypeError
        If an override is not a valid constructor argument.
    """
    if name == "logistic_regression":
        params = {"max_iter": 1000, "random_state": random_state}
        params.update(overrides)
        return LogisticRegression(**params)
    if name == "linear_svc":
        params = {"max_iter": 10000, "random_state": random_state}
        params.update(overrides)
        return LinearSVC(**params)
    if name == "svc_rbf":
        params = {"kernel": "rbf", "probability": True, "random_state": random_state}
        params.update(overrides)
        return SVC(**params)
    if name == "decision_tree":
        params = {
            "max_depth": 4,
            "min_samples_leaf": 5,
            "random_state": random_state,
        }
        params.update(overrides)
        return DecisionTreeClassifier(**params)
    raise UnknownModelError(_unknown_model_message(name))
