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
