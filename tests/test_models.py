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


def test_param_grids_cover_all_models():
    assert set(PARAM_GRIDS) == set(MODEL_NAMES)
    assert PARAM_GRIDS["gaussian_nb"] == {}
    for name, grid in PARAM_GRIDS.items():
        if name == "gaussian_nb":
            continue
        assert grid, f"{name} should define a grid"
        for values in grid.values():
            assert isinstance(values, list)
            assert len(values) > 0


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_param_grid_keys_are_valid_estimator_params(name):
    valid_params = build_model(name).get_params()
    for key in PARAM_GRIDS[name]:
        assert key.startswith("model__")
        param = key.split("model__", 1)[1]
        assert param in valid_params


def test_param_grid_values_match_spec():
    assert PARAM_GRIDS["logistic_regression"] == {"model__C": [0.1, 1.0, 10.0]}
    assert PARAM_GRIDS["linear_svc"] == {"model__C": [0.01, 0.1, 1.0]}
    assert PARAM_GRIDS["svc_rbf"] == {
        "model__C": [0.5, 1.0, 5.0],
        "model__gamma": ["scale", 0.05],
    }
    assert PARAM_GRIDS["decision_tree"] == {"model__max_depth": [3, 5, 7, None]}
    assert PARAM_GRIDS["random_forest"] == {
        "model__n_estimators": [100, 200],
        "model__max_depth": [6, 10],
    }
    assert PARAM_GRIDS["gradient_boosting"] == {
        "model__n_estimators": [50, 100],
        "model__learning_rate": [0.05, 0.1],
    }
    assert PARAM_GRIDS["knn"] == {"model__n_neighbors": [3, 5, 7, 9, 11]}


def test_package_exports_public_api():
    import titanic

    assert __version__ == "0.2.0"
    expected_exports = {
        "DATA_PATH",
        "EXPECTED_COLUMNS",
        "DataValidationError",
        "load_data",
        "dataset_overview",
        "validate_schema",
        "survival_by",
        "split_features_target",
        "make_train_test_split",
        "RAW_FEATURES",
        "NUMERIC_FEATURES",
        "CATEGORICAL_FEATURES",
        "extract_title",
        "add_engineered_features",
        "build_preprocessor",
        "build_pipeline",
        "MODEL_NAMES",
        "MODEL_LABELS",
        "PARAM_GRIDS",
        "UnknownModelError",
        "build_model",
        "get_model_label",
    }
    assert expected_exports.issubset(set(titanic.__all__))
    for name in expected_exports:
        assert hasattr(titanic, name)
    assert not hasattr(titanic, "predict_passenger")
