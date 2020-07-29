"""Tests for titanic.predict."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from titanic.data import RAW_FEATURES
from titanic.features import build_pipeline
from titanic.models import UnknownModelError, build_model
from titanic.predict import (
    DEFAULT_MODEL_PATH,
    EXAMPLE_PASSENGERS,
    load_model,
    predict_passenger,
    prepare_passenger,
    save_model,
    train_and_evaluate,
    train_final_model,
)


def test_default_model_path():
    assert DEFAULT_MODEL_PATH == Path("models/titanic_model.joblib")


def test_example_passengers_are_valid():
    assert len(EXAMPLE_PASSENGERS) >= 4
    expected_keys = {
        "profile",
        "Pclass",
        "Sex",
        "Age",
        "SibSp",
        "Parch",
        "Fare",
        "Embarked",
    }
    profiles = set()
    for passenger in EXAMPLE_PASSENGERS:
        assert expected_keys.issubset(passenger)
        assert passenger["profile"] not in profiles
        profiles.add(passenger["profile"])
        frame = prepare_passenger(passenger)
        assert len(frame) == 1
        assert frame.loc[0, "Pclass"] == passenger["Pclass"]


def test_prepare_passenger_required_fields_and_defaults():
    frame = prepare_passenger(
        {"Pclass": 1, "Sex": "female", "SibSp": 0, "Parch": 0, "Fare": 80.0}
    )
    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == 1
    assert list(frame.columns) == RAW_FEATURES
    row = frame.iloc[0]
    assert row["Pclass"] == 1
    assert row["Sex"] == "female"
    assert row["SibSp"] == 0
    assert row["Parch"] == 0
    assert row["Fare"] == pytest.approx(80.0)
    assert math.isnan(row["Age"])
    assert row["Embarked"] == "S"
    assert row["Name"] == ""
    assert row["Ticket"] == ""
    assert row["Cabin"] is None


def test_prepare_passenger_optional_fields():
    frame = prepare_passenger(
        {
            "Pclass": 3,
            "Name": "Doe, Mr. John",
            "Sex": "male",
            "Age": 30,
            "SibSp": 1,
            "Parch": 2,
            "Ticket": "T123",
            "Fare": 15.5,
            "Cabin": "C22",
            "Embarked": "Q",
        }
    )
    row = frame.iloc[0]
    assert row["Name"] == "Doe, Mr. John"
    assert row["Age"] == 30
    assert row["Ticket"] == "T123"
    assert row["Cabin"] == "C22"
    assert row["Embarked"] == "Q"

    empty_age = prepare_passenger(
        {
            "Pclass": 2,
            "Sex": "male",
            "SibSp": 0,
            "Parch": 0,
            "Fare": 12.0,
            "Age": "",
            "Embarked": "",
        }
    )
    assert math.isnan(empty_age.loc[0, "Age"])
    assert empty_age.loc[0, "Embarked"] == "S"

    boundary = prepare_passenger(
        {"Pclass": 1, "Sex": "male", "SibSp": 0, "Parch": 0, "Fare": 0, "Age": 120}
    )
    assert boundary.loc[0, "Age"] == 120
    assert boundary.loc[0, "Fare"] == 0.0


@pytest.mark.parametrize("passenger", [None, "passenger", 42, ["Pclass", 1]])
def test_prepare_passenger_rejects_non_dict(passenger):
    with pytest.raises(ValueError, match="dictionary"):
        prepare_passenger(passenger)


@pytest.mark.parametrize(
    "value",
    [0, 4, "first", "1", 1.5, True],
)
def test_prepare_passenger_rejects_invalid_pclass(value):
    passenger = {
        "Pclass": value,
        "Sex": "female",
        "SibSp": 0,
        "Parch": 0,
        "Fare": 10.0,
    }
    with pytest.raises(ValueError, match="Pclass"):
        prepare_passenger(passenger)


@pytest.mark.parametrize("sex", ["other", "Male", "M", "", None, 1])
def test_prepare_passenger_rejects_invalid_sex(sex):
    passenger = {"Pclass": 1, "Sex": sex, "SibSp": 0, "Parch": 0, "Fare": 10.0}
    with pytest.raises(ValueError, match="Sex"):
        prepare_passenger(passenger)


@pytest.mark.parametrize(
    "updates",
    [
        {"SibSp": -1},
        {"SibSp": 1.5},
        {"SibSp": "1"},
        {"SibSp": "two"},
        {"Parch": -2},
        {"Parch": 0.5},
        {"Parch": None},
        {"Fare": -1.0},
        {"Fare": "free"},
        {"Fare": float("nan")},
        {"Fare": float("inf")},
        {"Age": -1},
        {"Age": 121},
        {"Age": "unknown"},
        {"Age": True},
        {"Embarked": "X"},
        {"Embarked": "SX"},
        {"Embarked": "q"},
        {"Embarked": 5},
    ],
)
def test_prepare_passenger_rejects_invalid_field_values(updates):
    passenger = {
        "Pclass": 1,
        "Sex": "female",
        "SibSp": 0,
        "Parch": 0,
        "Fare": 10.0,
    }
    passenger.update(updates)
    with pytest.raises(ValueError):
        prepare_passenger(passenger)


@pytest.mark.parametrize("missing", ["Pclass", "Sex", "SibSp", "Parch", "Fare"])
def test_prepare_passenger_requires_core_fields(missing):
    passenger = {
        "Pclass": 1,
        "Sex": "female",
        "SibSp": 0,
        "Parch": 0,
        "Fare": 10.0,
    }
    del passenger[missing]
    with pytest.raises(ValueError, match=missing):
        prepare_passenger(passenger)


@pytest.fixture(scope="module")
def fitted_logistic(small_split):
    X_train, X_test, y_train, y_test = small_split
    pipeline = build_pipeline(build_model("logistic_regression", random_state=42))
    pipeline.fit(X_train, y_train)
    return pipeline


def test_predict_passenger_returns_expected_structure(fitted_logistic):
    result = predict_passenger(fitted_logistic, EXAMPLE_PASSENGERS[0])
    assert set(result) == {"prediction", "survived", "probability", "label"}
    assert isinstance(result["survived"], bool)
    assert result["prediction"] in {"survived", "did_not_survive"}
    assert result["label"] in {"Survived", "Did not survive"}
    assert (result["prediction"] == "survived") is result["survived"]
    assert (result["label"] == "Survived") is result["survived"]
    assert isinstance(result["probability"], float)
    assert 0.0 <= result["probability"] <= 1.0
    assert result["probability"] == round(result["probability"], 4)


def test_predict_passenger_matches_pipeline_predictions(fitted_logistic):
    results = [predict_passenger(fitted_logistic, p) for p in EXAMPLE_PASSENGERS]
    assert len(results) == len(EXAMPLE_PASSENGERS)
    assert results[0]["survived"] is True
    assert results[1]["survived"] is False
    for passenger, result in zip(EXAMPLE_PASSENGERS, results):
        frame = prepare_passenger(passenger)
        expected = int(fitted_logistic.predict(frame)[0])
        assert result["survived"] is bool(expected == 1)
        proba = float(fitted_logistic.predict_proba(frame)[0, 1])
        assert result["probability"] == pytest.approx(round(proba, 4))


def test_predict_passenger_without_probabilities_returns_none(small_split):
    X_train, X_test, y_train, y_test = small_split
    pipeline = build_pipeline(build_model("linear_svc"))
    pipeline.fit(X_train, y_train)
    result = predict_passenger(pipeline, EXAMPLE_PASSENGERS[0])
    assert result["probability"] is None
    assert isinstance(result["survived"], bool)
    assert result["prediction"] in {"survived", "did_not_survive"}


def test_predict_passenger_invalid_input_raises(fitted_logistic):
    with pytest.raises(ValueError):
        predict_passenger(
            fitted_logistic,
            {"Pclass": 9, "Sex": "female", "SibSp": 0, "Parch": 0, "Fare": 10.0},
        )
    with pytest.raises(ValueError):
        predict_passenger(fitted_logistic, "not a dict")


def test_train_final_model_trains_on_all_rows():
    result = train_final_model(model_name="logistic_regression", random_state=42)
    assert result["model_name"] == "logistic_regression"
    assert result["training_rows"] == 891
    assert result["features"] == RAW_FEATURES
    assert result["features"] is not RAW_FEATURES
    predictions = result["pipeline"].predict(prepare_passenger(EXAMPLE_PASSENGERS[0]))
    assert predictions.shape == (1,)
    assert int(predictions[0]) in (0, 1)


def test_train_final_model_errors(tmp_path):
    with pytest.raises(UnknownModelError):
        train_final_model(model_name="does_not_exist")
    with pytest.raises(FileNotFoundError):
        train_final_model(
            model_name="logistic_regression",
            data_path=tmp_path / "missing.csv",
        )


def test_train_and_evaluate_returns_metrics_and_cv():
    result = train_and_evaluate(model_name="logistic_regression", cv=3, random_state=42)
    assert set(result) == {"model_name", "label", "metrics", "cv", "pipeline"}
    assert result["model_name"] == "logistic_regression"
    assert result["label"] == "Logistic Regression"
    metrics = result["metrics"]
    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "confusion",
    }
    assert 0.75 <= metrics["accuracy"] <= 0.9
    assert 0.8 <= metrics["roc_auc"] <= 0.95
    cv = result["cv"]
    assert set(cv) == {"scores", "mean", "std"}
    assert len(cv["scores"]) == 3
    assert 0.75 < cv["mean"] <= 1.0
    sample = prepare_passenger(EXAMPLE_PASSENGERS[0])
    assert result["pipeline"].predict(sample).shape == (1,)


def test_train_and_evaluate_custom_test_size_and_cv():
    result = train_and_evaluate(
        model_name="decision_tree",
        test_size=0.25,
        random_state=7,
        cv=2,
    )
    assert result["label"] == "Decision Tree"
    assert sum(result["metrics"]["confusion"].values()) == 223
    assert len(result["cv"]["scores"]) == 2
    with pytest.raises(UnknownModelError):
        train_and_evaluate(model_name="missing_model")


def test_save_and_load_model_round_trip(tmp_path):
    result = train_final_model(model_name="logistic_regression", random_state=42)
    model_path = tmp_path / "nested" / "models" / "titanic.joblib"
    save_model(result["pipeline"], model_path)
    assert model_path.is_file()
    assert model_path.stat().st_size > 0
    loaded = load_model(model_path)
    sample = prepare_passenger(EXAMPLE_PASSENGERS[0])
    assert np.allclose(
        result["pipeline"].predict_proba(sample),
        loaded.predict_proba(sample),
    )
    assert (
        result["pipeline"].predict(sample).tolist()
        == loaded.predict(sample).tolist()
    )


def test_load_model_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


def test_save_model_default_path_uses_parent_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = train_final_model(model_name="logistic_regression")
    save_model(result["pipeline"])
    default_path = tmp_path / DEFAULT_MODEL_PATH
    assert default_path.is_file()
    loaded = load_model(default_path)
    sample = prepare_passenger(EXAMPLE_PASSENGERS[0])
    assert loaded.predict(sample).shape == (1,)
