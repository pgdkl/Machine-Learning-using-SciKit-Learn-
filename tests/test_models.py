"""Tests for titanic.models and package exports."""

import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from titanic import (
    MODEL_LABELS,
    MODEL_NAMES,
    PARAM_GRIDS,
    UnknownModelError,
    __version__,
    build_model,
    get_model_label,
)

EXPECTED_CLASSES = {
    "logistic_regression": LogisticRegression,
    "linear_svc": LinearSVC,
    "svc_rbf": SVC,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "knn": KNeighborsClassifier,
    "gaussian_nb": GaussianNB,
}


def test_model_names_order():
    assert MODEL_NAMES == [
        "logistic_regression",
        "linear_svc",
        "svc_rbf",
        "decision_tree",
        "random_forest",
        "gradient_boosting",
        "knn",
        "gaussian_nb",
    ]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_build_model_returns_expected_class(name):
    model = build_model(name)
    assert isinstance(model, EXPECTED_CLASSES[name])
    with pytest.raises(NotFittedError):
        check_is_fitted(model)
