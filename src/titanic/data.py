"""Data loading, validation and summary helpers for the Titanic dataset."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[2] / "passengerdetails.csv"

EXPECTED_COLUMNS = [
    "PassengerId",
    "Survived",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]

RAW_FEATURES = [
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]


class DataValidationError(ValueError):
    """Raised when a DataFrame does not match the expected Titanic schema."""


def validate_schema(df):
    """Validate that ``df`` is a non-empty DataFrame with all expected columns.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset to validate.

    Returns
    -------
    bool
        ``True`` when the DataFrame is valid.

    Raises
    ------
    DataValidationError
        If ``df`` is ``None``, not a DataFrame, empty, or missing required
        columns. The message lists every missing column.
    """
    if df is None:
        raise DataValidationError("DataFrame is None; expected Titanic passenger data")
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}"
        )
    if df.empty:
        raise DataValidationError("DataFrame is empty; expected Titanic passenger data")

    missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing:
        raise DataValidationError("Missing required columns: " + ", ".join(missing))
    return True


def load_data(path=DATA_PATH):
    """Load the passenger CSV and validate its schema.

    Blank fields are read as ``NaN`` (pandas default) to mirror the raw file.
    Column names are stripped of surrounding whitespace before validation.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Location of the CSV file. Defaults to ``DATA_PATH``.

    Returns
    -------
    pandas.DataFrame
        Loaded passenger data.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    DataValidationError
        If the loaded data does not match the expected schema.
    """
    df = pd.read_csv(path)
    df.columns = [str(column).strip() for column in df.columns]
    validate_schema(df)
    return df


def dataset_overview(df=None):
    """Summarise the Titanic dataset.

    Parameters
    ----------
    df : pandas.DataFrame, optional
        Passenger data. When omitted the bundled dataset is loaded.

    Returns
    -------
    dict
        Summary statistics including row counts, survival totals and rate.
    """
    if df is None:
        df = load_data()
    validate_schema(df)

    rows = int(len(df))
    survived = int(df["Survived"].sum())
    died = rows - survived
    survival_rate = round(float(df["Survived"].mean()), 4)

    missing_counts = {}
    missing_percent = {}
    for column in EXPECTED_COLUMNS:
        missing = int(df[column].isna().sum())
        missing_counts[column] = missing
        missing_percent[column] = round(missing / rows * 100, 2) if rows else 0.0

    class_counts = {
        int(pclass): int(count)
        for pclass, count in df["Pclass"].dropna().value_counts().sort_index().items()
    }
    sex_counts = {
        str(sex): int(count) for sex, count in df["Sex"].dropna().value_counts().items()
    }
    embarked_counts = {
        str(port): int(count)
        for port, count in df["Embarked"].dropna().value_counts().items()
    }

    return {
        "rows": rows,
        "columns": list(df.columns),
        "survived": survived,
        "died": died,
        "survival_rate": survival_rate,
        "missing_counts": missing_counts,
        "missing_percent": missing_percent,
        "class_counts": class_counts,
        "sex_counts": sex_counts,
        "embarked_counts": embarked_counts,
    }


def survival_by(df, column):
    """Compute survival counts and rates grouped by ``column``.

    Parameters
    ----------
    df : pandas.DataFrame
        Passenger data containing ``Survived`` and ``column``.
    column : str
        Column to group by. Missing values are kept as their own group.

    Returns
    -------
    pandas.DataFrame
        Columns ``[column, 'count', 'survived', 'survival_rate']`` sorted by
        survival rate descending, then by the grouping column.

    Raises
    ------
    DataValidationError
        If ``df`` is invalid or ``column`` is not present.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataValidationError("Expected a pandas DataFrame with survival data")
    if column not in df.columns:
        raise DataValidationError(f"Column '{column}' not found in dataset")
    if "Survived" not in df.columns:
        raise DataValidationError("Missing required columns: Survived")

    grouped = (
        df.groupby(column, dropna=False)
        .agg(
            count=("Survived", "size"),
            survived=("Survived", "sum"),
            survival_rate=("Survived", "mean"),
        )
        .reset_index()
    )
    grouped["count"] = grouped["count"].astype(int)
    grouped["survived"] = grouped["survived"].fillna(0).astype(int)
    grouped["survival_rate"] = grouped["survival_rate"].round(4)
    grouped = grouped.sort_values(
        by=["survival_rate", column],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return grouped[[column, "count", "survived", "survival_rate"]]


def split_features_target(df, target="Survived", features=None):
    """Separate raw passenger features from the survival target.

    Parameters
    ----------
    df : pandas.DataFrame
        Passenger dataset.
    target : str, optional
        Name of the target column. Defaults to ``'Survived'``.
    features : list of str, optional
        Feature columns to keep. Defaults to ``RAW_FEATURES``.

    Returns
    -------
    tuple of (pandas.DataFrame, pandas.Series)
        Feature frame ``X`` and integer target series ``y``.

    Raises
    ------
    DataValidationError
        If ``df`` is invalid or any requested column is missing.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataValidationError("Expected a pandas DataFrame")
    if features is None:
        features = list(RAW_FEATURES)
    elif isinstance(features, str):
        features = [features]
    else:
        features = list(features)

    required = list(features)
    if target not in required:
        required.append(target)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise DataValidationError("Missing required columns: " + ", ".join(missing))

    X = df[features].copy()
    y = df[target].astype(int).copy()
    return X, y
def make_train_test_split(X, y, test_size=0.2, random_state=42, stratify=True):
    """Split features and target into stratified train and test sets.

    Parameters
    ----------
    X : pandas.DataFrame
        Feature matrix.
    y : pandas.Series
        Target labels.
    test_size : float, optional
        Fraction of rows reserved for testing. Defaults to ``0.2``.
    random_state : int, optional
        Seed for reproducible shuffling. Defaults to ``42``.
    stratify : bool, optional
        When ``True`` (default), preserve the target class proportions.

    Returns
    -------
    tuple
        ``X_train, X_test, y_train, y_test`` from
        :func:`sklearn.model_selection.train_test_split`.
    """
    stratify_values = y if stratify else None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )
