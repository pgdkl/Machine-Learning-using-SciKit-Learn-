"""Data loading, validation and summary helpers for the Titanic dataset."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[2] / 'passengerdetails.csv'

EXPECTED_COLUMNS = [
    'PassengerId',
    'Survived',
    'Pclass',
    'Name',
    'Sex',
    'Age',
    'SibSp',
    'Parch',
    'Ticket',
    'Fare',
    'Cabin',
    'Embarked',
]

RAW_FEATURES = [
    'Pclass',
    'Name',
    'Sex',
    'Age',
    'SibSp',
    'Parch',
    'Ticket',
    'Fare',
    'Cabin',
    'Embarked',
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
        raise DataValidationError('DataFrame is None; expected Titanic passenger data')
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(
            f'Expected a pandas DataFrame, got {type(df).__name__}'
        )
    if df.empty:
        raise DataValidationError('DataFrame is empty; expected Titanic passenger data')

    missing = [column for column in EXPECTED_COLUMNS if column not in df.columns]
    if missing:
        raise DataValidationError(
            'Missing required columns: ' + ', '.join(missing)
        )
    return True
