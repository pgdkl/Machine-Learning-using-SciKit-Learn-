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


def test_model_labels():
    expected = {
        "logistic_regression": "Logistic Regression",
        "linear_svc": "Linear SVM",
        "svc_rbf": "RBF SVM",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
        "knn": "K-Nearest Neighbours",
        "gaussian_nb": "Gaussian Naive Bayes",
    }
    assert MODEL_LABELS == expected
    for name in MODEL_NAMES:
        assert get_model_label(name) == expected[name]


def test_unknown_model_errors():
    with pytest.raises(UnknownModelError, match="not_a_model"):
        build_model("not_a_model")
    with pytest.raises(UnknownModelError, match="not_a_model"):
        get_model_label("not_a_model")
    assert issubclass(UnknownModelError, ValueError)


def test_build_model_applies_overrides():
    forest = build_model("random_forest", n_estimators=25, max_depth=4)
    assert forest.n_estimators == 25
    assert forest.max_depth == 4
    logistic = build_model("logistic_regression", C=0.5, max_iter=200)
    assert logistic.C == 0.5
    assert logistic.max_iter == 200
    knn = build_model("knn", n_neighbors=3)
    assert knn.n_neighbors == 3
    svc = build_model("svc_rbf", C=2.0, gamma=0.1)
    assert svc.C == 2.0
    assert svc.gamma == 0.1
    assert svc.probability is True
    tree = build_model("decision_tree", max_depth=6, min_samples_leaf=2)
    assert tree.max_depth == 6
    assert tree.min_samples_leaf == 2


def test_build_model_default_hyperparameters():
    lr = build_model("logistic_regression")
    assert lr.max_iter == 1000
    assert lr.random_state == 42
    lsvc = build_model("linear_svc")
    assert lsvc.max_iter == 10000
    assert lsvc.random_state == 42
    svc = build_model("svc_rbf")
    assert svc.kernel == "rbf"
    tree = build_model("decision_tree")
    assert (tree.max_depth, tree.min_samples_leaf, tree.random_state) == (4, 5, 42)
    forest = build_model("random_forest")
    assert forest.n_estimators == 200
    assert forest.max_depth == 8
    assert forest.min_samples_leaf == 3
    assert forest.random_state == 42
    gb = build_model("gradient_boosting")
    assert gb.random_state == 42
    knn = build_model("knn")
    assert knn.n_neighbors == 7
    assert isinstance(build_model("gaussian_nb"), GaussianNB)


def test_build_model_custom_random_state_and_invalid_override():
    assert build_model("decision_tree", random_state=7).random_state == 7
    assert build_model("random_forest", random_state=123).random_state == 123
    with pytest.raises(TypeError):
        build_model("logistic_regression", not_a_parameter=1)
    with pytest.raises(TypeError):
        build_model("knn", n_estimators=10)
