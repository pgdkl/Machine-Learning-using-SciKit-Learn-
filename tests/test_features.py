"""Tests for titanic.features."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted

from titanic.data import RAW_FEATURES, DataValidationError
from titanic.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_engineered_features,
    build_pipeline,
    build_preprocessor,
    extract_title,
)


def test_extract_title_common_titles():
    names = pd.Series(
        [
            "Braund, Mr. Owen Harris",
            "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
            "Heikkinen, Miss. Laina",
            "Peter, Master. Michael J",
        ]
    )
    titles = extract_title(names)
    assert isinstance(titles, pd.Series)
    assert titles.tolist() == ["Mr", "Mrs", "Miss", "Master"]
    assert titles.name == "Title"
    assert titles.index.equals(names.index)


def test_extract_title_aliases_and_rare_titles():
    names = [
        "Masselmani, Mlle. Fatima",
        "Wells, Ms. Lizzie",
        "Aubart, Mme. Leontine Pauline",
        "Leader, Dr. Alice",
        "Panula, Rev. Erik",
        "Rothes, the Countess. of (Lucy Noel Martha Dyer-Edwards)",
        "Oliva y Ocana, Dona. Fermina",
    ]
    titles = extract_title(names)
    assert titles.tolist() == [
        "Miss",
        "Miss",
        "Mrs",
        "Rare",
        "Rare",
        "Rare",
        "Rare",
    ]


def test_extract_title_missing_and_unparsable_names():
    names = pd.Series(
        [None, np.nan, "", "NoCommaHere", "Doe, Mr."],
        index=[10, 20, 30, 40, 50],
    )
    titles = extract_title(names)
    assert titles.tolist() == ["Rare", "Rare", "Rare", "Rare", "Mr"]
    assert titles.index.tolist() == [10, 20, 30, 40, 50]


def test_extract_title_accepts_list_and_empty_input():
    titles = extract_title(["Braund, Mr. Owen Harris", "X, Ms. Y"])
    assert isinstance(titles, pd.Series)
    assert titles.tolist() == ["Mr", "Miss"]
    assert isinstance(extract_title([]), pd.Series)
    assert extract_title([]).empty
    assert extract_title(None).empty


def test_add_engineered_features_values():
    frame = pd.DataFrame(
        {
            "Name": [
                "Braund, Mr. Owen Harris",
                "Cumings, Mrs. John Bradley",
                "Peter, Master. Michael J",
            ],
            "SibSp": [1, 1, 0],
            "Parch": [0, 0, 2],
            "Fare": [7.25, 71.2833, 60.0],
        }
    )
    original = frame.copy()
    result = add_engineered_features(frame)
    assert result is not frame
    pd.testing.assert_frame_equal(frame, original)
    assert result["Title"].tolist() == ["Mr", "Mrs", "Master"]
    assert result["FamilySize"].tolist() == [2, 2, 3]
    assert result["IsAlone"].tolist() == [0, 0, 0]
    assert result["FarePerPerson"].tolist() == pytest.approx([3.625, 35.64165, 20.0])
    assert result.shape == (3, 8)


def test_add_engineered_features_single_traveller_and_nan_handling():
    frame = pd.DataFrame(
        {
            "Name": [np.nan, "Braund, Mr. Owen Harris"],
            "SibSp": [np.nan, 0],
            "Parch": [2, 0],
            "Fare": [np.nan, 8.5],
        }
    )
    result = add_engineered_features(frame)
    assert result["Title"].tolist() == ["Rare", "Mr"]
    assert result["FamilySize"].tolist() == [3, 1]
    assert result["IsAlone"].tolist() == [0, 1]
    assert np.isnan(result.loc[0, "FarePerPerson"])
    assert result.loc[1, "FarePerPerson"] == pytest.approx(8.5)
    assert "Title" not in frame.columns


def test_add_engineered_features_full_dataset(df):
    result = add_engineered_features(df[RAW_FEATURES])
    assert len(result) == 891
    for column in ("Title", "FamilySize", "IsAlone", "FarePerPerson"):
        assert column in result.columns
    assert result["FamilySize"].min() >= 1
    assert result["IsAlone"].isin([0, 1]).all()
    assert int(result["IsAlone"].sum()) == int((result["FamilySize"] == 1).sum())
    assert set(result["Title"].unique()).issubset(
        {"Mr", "Mrs", "Miss", "Master", "Rare"}
    )


def test_add_engineered_features_requires_columns():
    frame = pd.DataFrame({"Name": ["A, Mr. B"], "SibSp": [0]})
    with pytest.raises(DataValidationError, match="Parch"):
        add_engineered_features(frame)
    with pytest.raises(DataValidationError, match="Fare"):
        add_engineered_features(pd.DataFrame({"Name": [], "SibSp": [], "Parch": []}))
    with pytest.raises(DataValidationError, match="Name"):
        add_engineered_features(pd.DataFrame({"SibSp": [0], "Parch": [0], "Fare": [1.0]}))
    with pytest.raises(DataValidationError):
        add_engineered_features(None)


def test_feature_column_lists():
    assert NUMERIC_FEATURES == ["Age", "Fare", "FamilySize", "FarePerPerson"]
    assert CATEGORICAL_FEATURES == ["Pclass", "Sex", "Embarked", "Title", "IsAlone"]


def test_build_preprocessor_returns_configured_column_transformer():
    preprocessor = build_preprocessor()
    assert isinstance(preprocessor, ColumnTransformer)
    transformer_names = [name for name, _, _ in preprocessor.transformers]
    assert transformer_names == ["num", "cat"]
    columns = {name: list(cols) for name, _, cols in preprocessor.transformers}
    assert columns["num"] == NUMERIC_FEATURES
    assert columns["cat"] == CATEGORICAL_FEATURES
    assert preprocessor.remainder == "drop"
    assert preprocessor.verbose_feature_names_out is False


def test_build_preprocessor_fit_transform_is_finite(df):
    engineered = add_engineered_features(df[RAW_FEATURES])
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(engineered)
    assert transformed.shape[0] == 891
    assert transformed.shape[1] > len(NUMERIC_FEATURES)
    assert np.isfinite(transformed).all()
    names = list(preprocessor.get_feature_names_out())
    assert len(names) == transformed.shape[1]
    assert "Age" in names
    assert "Sex_male" in names
    assert "Title_Mr" in names


def test_build_preprocessor_handles_unseen_categories(df):
    engineered = add_engineered_features(df[RAW_FEATURES])
    preprocessor = build_preprocessor()
    preprocessor.fit(engineered)
    unseen = engineered.iloc[[0]].copy()
    unseen["Embarked"] = "Z"
    transformed = preprocessor.transform(unseen)
    assert transformed.shape[0] == 1
    assert np.isfinite(transformed).all()


def test_build_pipeline_structure_and_cloning(small_split):
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    pipeline = build_pipeline(estimator)
    assert list(pipeline.named_steps) == ["features", "preprocess", "model"]
    assert pipeline.named_steps["model"] is not estimator
    assert isinstance(pipeline.named_steps["model"], LogisticRegression)
    assert isinstance(pipeline.named_steps["preprocess"], ColumnTransformer)

    X_train, X_test, y_train, y_test = small_split
    pipeline.fit(X_train, y_train)
    check_is_fitted(pipeline.named_steps["model"])
    with pytest.raises(NotFittedError):
        check_is_fitted(estimator)


def test_build_pipeline_accepts_custom_preprocessor():
    custom = ColumnTransformer(
        transformers=[("num", "passthrough", ["Age", "Fare"])],
        remainder="drop",
    )
    pipeline = build_pipeline(LogisticRegression(), preprocessor=custom)
    assert pipeline.named_steps["preprocess"] is custom


def test_pipeline_logistic_regression_end_to_end(small_split):
    X_train, X_test, y_train, y_test = small_split
    pipeline = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    assert predictions.shape == (len(X_test),)
    assert set(predictions).issubset({0, 1})
    assert pipeline.score(X_test, y_test) > 0.75
    probabilities = pipeline.predict_proba(X_test)
    assert probabilities.shape == (len(X_test), 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_pipeline_decision_tree_end_to_end(small_split):
    X_train, X_test, y_train, y_test = small_split
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)
    pipeline = build_pipeline(tree)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    assert predictions.shape == (len(X_test),)
    assert set(predictions).issubset({0, 1})
    assert pipeline.score(X_test, y_test) > 0.70
    assert not hasattr(tree, "tree_")
