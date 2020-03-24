"""Model registry, factory and hyperparameter grids for Titanic classifiers."""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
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
    if name == "random_forest":
        params = {
            "n_estimators": 200,
            "max_depth": 8,
            "min_samples_leaf": 3,
            "random_state": random_state,
            "n_jobs": -1,
        }
        params.update(overrides)
        return RandomForestClassifier(**params)
    if name == "gradient_boosting":
        params = {"random_state": random_state}
        params.update(overrides)
        return GradientBoostingClassifier(**params)
    if name == "knn":
        params = {"n_neighbors": 7}
        params.update(overrides)
        return KNeighborsClassifier(**params)
    if name == "gaussian_nb":
        params = {}
        params.update(overrides)
        return GaussianNB(**params)
    raise UnknownModelError(_unknown_model_message(name))


PARAM_GRIDS = {
    "logistic_regression": {"model__C": [0.1, 1.0, 10.0]},
    "linear_svc": {"model__C": [0.01, 0.1, 1.0]},
    "svc_rbf": {"model__C": [0.5, 1.0, 5.0], "model__gamma": ["scale", 0.05]},
    "decision_tree": {"model__max_depth": [3, 5, 7, None]},
    "random_forest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [6, 10],
    },
    "gradient_boosting": {
        "model__n_estimators": [50, 100],
        "model__learning_rate": [0.05, 0.1],
    },
    "knn": {"model__n_neighbors": [3, 5, 7, 9, 11]},
    "gaussian_nb": {},
}
