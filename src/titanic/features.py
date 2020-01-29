"""Feature engineering and preprocessing pipelines for Titanic passengers."""

import re

import pandas as pd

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
