"""Feature engineering and preprocessing pipelines for Titanic passengers."""

import re

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import DataValidationError

NUMERIC_FEATURES = ["Age", "Fare", "FamilySize", "FarePerPerson"]
CATEGORICAL_FEATURES = ["Pclass", "Sex", "Embarked", "Title", "IsAlone"]

_TITLE_PATTERN = re.compile(r"^\s*[^,]+,\s*([^.]+)\.")
_COMMON_TITLES = {"Mr", "Mrs", "Miss", "Master"}
_TITLE_ALIASES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}


def extract_title(names):
    """Extract and normalise passenger titles from the ``Name`` field.

    Common titles (``Mr``, ``Mrs``, ``Miss``, ``Master``) are kept, while all
    other titles and unparsable or missing names map to ``'Rare'``.

    Parameters
    ----------
    names : pandas.Series or list
        Passenger names such as ``"Braund, Mr. Owen Harris"``.

    Returns
    -------
    pandas.Series
        Series of titles aligned with the input.
    """
    if isinstance(names, pd.Series):
        index = names.index
        values = names.tolist()
    else:
        index = None
        values = list(names) if names is not None else []

    titles = []
    for name in values:
        if name is None or pd.isna(name):
            titles.append("Rare")
            continue
        match = _TITLE_PATTERN.match(str(name))
        if not match:
            titles.append("Rare")
            continue
        title = match.group(1).strip()
        title = _TITLE_ALIASES.get(title, title)
        titles.append(title if title in _COMMON_TITLES else "Rare")

    return pd.Series(titles, index=index, name="Title", dtype=object)


_ENGINEERING_REQUIRED = ["Name", "SibSp", "Parch", "Fare"]


def add_engineered_features(df):
    """Return a copy of ``df`` with engineered passenger features added.

    The input frame is never mutated. New columns are:

    - ``Title``: normalised title parsed from ``Name``.
    - ``FamilySize``: ``SibSp + Parch + 1`` (missing counts treated as zero).
    - ``IsAlone``: ``1`` when travelling alone (``FamilySize == 1``), else ``0``.
    - ``FarePerPerson``: ``Fare / FamilySize``.

    Parameters
    ----------
    df : pandas.DataFrame
        Passenger data containing at least ``Name``, ``SibSp``, ``Parch``
        and ``Fare``.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with the engineered columns appended.

    Raises
    ------
    DataValidationError
        If ``df`` is invalid or required columns are missing.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise DataValidationError("Expected a pandas DataFrame for feature engineering")

    missing = [column for column in _ENGINEERING_REQUIRED if column not in df.columns]
    if missing:
        raise DataValidationError(
            "Missing required columns for feature engineering: " + ", ".join(missing)
        )

    engineered = df.copy()
    engineered["Title"] = extract_title(engineered["Name"]).to_numpy()
    sibsp = pd.to_numeric(engineered["SibSp"], errors="coerce").fillna(0)
    parch = pd.to_numeric(engineered["Parch"], errors="coerce").fillna(0)
    engineered["FamilySize"] = (sibsp + parch + 1).astype(int)
    fare = pd.to_numeric(engineered["Fare"], errors="coerce")
    engineered["IsAlone"] = (engineered["FamilySize"] == 1).astype(int)
    engineered["FarePerPerson"] = fare / engineered["FamilySize"]
    return engineered


def build_preprocessor():
    """Build the column transformer for numeric and categorical features.

    Numeric features are median-imputed and standardised; categorical features
    are mode-imputed and one-hot encoded with unknown categories ignored.

    Returns
    -------
    sklearn.compose.ColumnTransformer
        Unfitted preprocessor operating on engineered feature columns.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_pipeline(model, *, preprocessor=None):
    """Wrap a classifier in the standard feature-engineering pipeline.

    Parameters
    ----------
    model : sklearn estimator
        Unfitted classifier. It is cloned so the original is not fitted.
    preprocessor : sklearn transformer, optional
        Custom preprocessor. Defaults to :func:`build_preprocessor`.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Pipeline with ``features``, ``preprocess`` and ``model`` steps.
    """
    if preprocessor is None:
        preprocessor = build_preprocessor()
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(add_engineered_features, validate=False)),
            ("preprocess", preprocessor),
            ("model", clone(model)),
        ]
    )
