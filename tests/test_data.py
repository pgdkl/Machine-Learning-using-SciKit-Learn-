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


def test_load_data_reads_bundled_csv():
    loaded = load_data()
    assert loaded.shape == (891, 12)
    assert list(loaded.columns) == EXPECTED_COLUMNS
    assert DATA_PATH.name == "passengerdetails.csv"
    assert DATA_PATH.exists()


def test_load_data_keeps_blank_fields_as_nan(df):
    assert df["Age"].isna().sum() == 177
    assert df["Cabin"].isna().sum() == 687
    assert df["Embarked"].isna().sum() == 2


def test_load_data_strips_column_whitespace(tmp_path):
    csv_path = tmp_path / "passengers.csv"
    rows = [
        "PassengerId, Survived ,Pclass,Name,Sex,Age,SibSp,Parch,Ticket,Fare,Cabin,Embarked",
        '1,1,1,"Test, Mrs. A",female,30,1,0,T1,50.0,C1,C',
    ]
    csv_path.write_text("\n".join(rows) + "\n")
    loaded = load_data(csv_path)
    assert list(loaded.columns) == EXPECTED_COLUMNS
    assert loaded.loc[0, "Survived"] == 1


def test_load_data_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "missing.csv")


def test_load_data_rejects_invalid_columns(tmp_path):
    csv_path = tmp_path / "broken.csv"
    csv_path.write_text("PassengerId,Survived\n1,1\n")
    with pytest.raises(DataValidationError):
        load_data(csv_path)


def test_dataset_overview_totals():
    overview = dataset_overview()
    assert overview["rows"] == 891
    assert overview["columns"] == EXPECTED_COLUMNS
    assert overview["survived"] == 342
    assert overview["died"] == 549
    assert overview["survival_rate"] == pytest.approx(0.3838, abs=1e-4)
    assert overview["survived"] + overview["died"] == overview["rows"]


def test_dataset_overview_categories(df):
    overview = dataset_overview(df)
    assert overview["class_counts"] == {1: 216, 2: 184, 3: 491}
    assert overview["sex_counts"] == {"male": 577, "female": 314}
    assert overview["embarked_counts"] == {"S": 644, "C": 168, "Q": 77}
    assert all(isinstance(key, int) for key in overview["class_counts"])
    assert "nan" not in overview["embarked_counts"]
    assert int(df["Embarked"].isna().sum()) == 2


def test_dataset_overview_rejects_bad_dataframe():
    with pytest.raises(DataValidationError):
        dataset_overview(pd.DataFrame({"Survived": [0, 1]}))


def test_dataset_overview_missing_counts():
    overview = dataset_overview()
    counts = overview["missing_counts"]
    assert set(counts) == set(EXPECTED_COLUMNS)
    assert counts["Age"] == 177
    assert counts["Cabin"] == 687
    assert counts["Embarked"] == 2
    assert counts["PassengerId"] == 0
    assert sum(counts.values()) == 177 + 687 + 2
    assert all(isinstance(value, int) for value in counts.values())


def test_dataset_overview_missing_percentages():
    overview = dataset_overview()
    pct = overview["missing_percent"]
    assert pct["Age"] == pytest.approx(19.87, abs=0.01)
    assert pct["Cabin"] == pytest.approx(77.1, abs=0.01)
    assert pct["Embarked"] == pytest.approx(0.22, abs=0.01)
    assert pct["Name"] == 0.0
    assert all(isinstance(value, float) for value in pct.values())


def test_survival_by_sex(df):
    result = survival_by(df, "Sex")
    assert list(result.columns) == ["Sex", "count", "survived", "survival_rate"]
    assert result["count"].sum() == 891
    rates = dict(zip(result["Sex"], result["survival_rate"]))
    assert rates["female"] == pytest.approx(0.742, abs=0.002)
    assert rates["male"] == pytest.approx(0.1889, abs=0.002)
    assert result["survival_rate"].is_monotonic_decreasing


def test_survival_by_class(df):
    result = survival_by(df, "Pclass")
    assert result["Pclass"].tolist() == [1, 2, 3]
    rates = dict(zip(result["Pclass"], result["survival_rate"]))
    assert rates[1] == pytest.approx(0.6296, abs=0.002)
    assert rates[2] == pytest.approx(0.4728, abs=0.002)
    assert rates[3] == pytest.approx(0.2424, abs=0.002)
    assert result["survived"].tolist() == [136, 87, 119]


def test_survival_by_keeps_missing_group(df):
    result = survival_by(df, "Embarked")
    assert len(result) == 4
    assert result["count"].sum() == 891
    missing_rows = result[result["Embarked"].isna()]
    assert missing_rows["count"].iloc[0] == 2
    assert missing_rows["survived"].iloc[0] == 2


def test_survival_by_missing_column(df):
    with pytest.raises(DataValidationError, match="NoSuchColumn"):
        survival_by(df, "NoSuchColumn")


def test_survival_by_invalid_dataframe():
    with pytest.raises(DataValidationError):
        survival_by(None, "Sex")


def test_split_features_target_defaults(df):
    X, y = split_features_target(df)
    assert isinstance(X, pd.DataFrame)
    assert isinstance(y, pd.Series)
    assert X.shape == (891, len(RAW_FEATURES))
    assert list(X.columns) == RAW_FEATURES
    assert len(y) == 891
    assert y.name == "Survived"
    assert pd.api.types.is_integer_dtype(y)
    assert set(y.unique()) == {0, 1}
    assert int(y.sum()) == 342


def test_split_features_target_custom_features(df):
    X, y = split_features_target(df, features=["Pclass", "Sex"], target="Survived")
    assert list(X.columns) == ["Pclass", "Sex"]
    assert len(y) == 891


def test_split_features_target_missing_columns(df):
    with pytest.raises(DataValidationError, match="NotAColumn"):
        split_features_target(df, features=["Pclass", "NotAColumn"])
    with pytest.raises(DataValidationError, match="MissingTarget"):
        split_features_target(df, target="MissingTarget")
    with pytest.raises(DataValidationError):
        split_features_target(None)


def test_make_train_test_split_shapes(X_y):
    X, y = X_y
    X_train, X_test, y_train, y_test = make_train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    assert len(X_train) == 712
    assert len(X_test) == 179
    assert len(y_train) == 712
    assert len(y_test) == 179
    assert list(X_train.columns) == RAW_FEATURES


def test_make_train_test_split_stratified(X_y):
    X, y = X_y
    X_train, X_test, y_train, y_test = make_train_test_split(
        X, y, random_state=42, stratify=True
    )
    assert y_train.mean() == pytest.approx(y.mean(), abs=0.01)
    assert y_test.mean() == pytest.approx(y.mean(), abs=0.02)
    assert set(X_train.index).isdisjoint(X_test.index)


def test_make_train_test_split_without_stratify(X_y):
    X, y = X_y
    split = make_train_test_split(X, y, test_size=0.25, random_state=1, stratify=False)
    assert len(split[0]) == 668
    assert len(split[1]) == 223


def test_make_train_test_split_deterministic(X_y):
    X, y = X_y
    first = make_train_test_split(X, y, random_state=7)
    second = make_train_test_split(X, y, random_state=7)
    other = make_train_test_split(X, y, random_state=13)
    assert first[0].index.tolist() == second[0].index.tolist()
    assert first[2].index.tolist() == second[2].index.tolist()
    assert first[1].index.tolist() == second[1].index.tolist()
    assert first[0].index.tolist() != other[0].index.tolist()
