"""Tests for titanic.data."""

import numpy as np
import pandas as pd
import pytest

from titanic.data import (
    DATA_PATH,
    EXPECTED_COLUMNS,
    RAW_FEATURES,
    DataValidationError,
    dataset_overview,
    load_data,
    make_train_test_split,
    split_features_target,
    survival_by,
    validate_schema,
)


def test_validate_schema_accepts_real_dataset(df):
    assert validate_schema(df) is True


def test_validate_schema_rejects_none():
    with pytest.raises(DataValidationError, match="None"):
        validate_schema(None)


def test_validate_schema_rejects_empty_dataframe():
    with pytest.raises(DataValidationError, match="empty"):
        validate_schema(pd.DataFrame(columns=EXPECTED_COLUMNS))


def test_validate_schema_lists_missing_columns(df):
    broken = df.drop(columns=["Age", "Cabin"])
    with pytest.raises(DataValidationError) as excinfo:
        validate_schema(broken)
    message = str(excinfo.value)
    assert "Age" in message
    assert "Cabin" in message


def test_validate_schema_rejects_non_dataframe():
    with pytest.raises(DataValidationError):
        validate_schema([1, 2, 3])
