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

    return {
        "rows": rows,
        "columns": list(df.columns),
        "survived": survived,
        "died": died,
        "survival_rate": survival_rate,
        "missing_counts": missing_counts,
        "missing_percent": missing_percent,
    }
