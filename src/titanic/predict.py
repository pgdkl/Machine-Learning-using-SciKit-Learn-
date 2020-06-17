"""Passenger preparation, prediction and model persistence helpers."""

import math
from pathlib import Path

import joblib
import pandas as pd

from .data import (
    DATA_PATH,
    RAW_FEATURES,
    load_data,
    make_train_test_split,
    split_features_target,
)
from .evaluate import cross_validate_pipeline, evaluate_model
from .features import build_pipeline
from .models import build_model, get_model_label

DEFAULT_MODEL_PATH = Path("models/titanic_model.joblib")

EXAMPLE_PASSENGERS = [
    {
        "profile": "First-class woman",
        "Pclass": 1,
        "Sex": "female",
        "Age": 28,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 80.0,
        "Embarked": "C",
    },
    {
        "profile": "Third-class man",
        "Pclass": 3,
        "Sex": "male",
        "Age": 24,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 8.5,
        "Embarked": "S",
    },
    {
        "profile": "Second-class child",
        "Pclass": 2,
        "Sex": "male",
        "Age": 6,
        "SibSp": 1,
        "Parch": 1,
        "Fare": 26.0,
        "Embarked": "S",
    },
    {
        "profile": "First-class older man",
        "Pclass": 1,
        "Sex": "male",
        "Age": 60,
        "SibSp": 0,
        "Parch": 1,
        "Fare": 75.0,
        "Embarked": "C",
    },
]


def _validate_int(value, field, minimum=None):
    """Coerce a whole number and optionally enforce a lower bound."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{field} must be an integer")
        number = int(value)
    elif isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        number = int(value.strip())
    else:
        raise ValueError(f"{field} must be an integer")
    if minimum is not None and number < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return number


def _validate_number(value, field, minimum=None, maximum=None):
    """Coerce a finite number and optionally enforce value bounds."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be a number") from None
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    if minimum is not None and number < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{field} must be at most {maximum}")
    return number


def prepare_passenger(passenger):
    """Validate a passenger mapping and return a one-row feature frame.

    Required fields are ``Pclass`` (1, 2 or 3), ``Sex`` (``male`` or
    ``female``), non-negative integers ``SibSp`` and ``Parch`` and a
    non-negative ``Fare``. ``Age`` is optional (``None`` or ``""`` becomes
    ``NaN``, otherwise 0-120). ``Embarked`` defaults to ``"S"`` and must be
    one of ``S``, ``C`` or ``Q``. ``Name`` defaults to an empty string.

    Parameters
    ----------
    passenger : dict
        Passenger attributes.

    Returns
    -------
    pandas.DataFrame
        One-row DataFrame with columns :data:`RAW_FEATURES`.

    Raises
    ------
    ValueError
        If ``passenger`` is not a dict or any field is invalid.
    """
    if not isinstance(passenger, dict):
        raise ValueError("Passenger must be a dictionary")

    if "Pclass" not in passenger:
        raise ValueError("Missing required field: Pclass")
    pclass = _validate_int(passenger["Pclass"], "Pclass")
    if pclass not in (1, 2, 3):
        raise ValueError(f"Pclass must be one of 1, 2, 3 (got {passenger['Pclass']!r})")

    if "Sex" not in passenger:
        raise ValueError("Missing required field: Sex")
    sex_value = passenger["Sex"]
    if not isinstance(sex_value, str):
        raise ValueError("Sex must be 'male' or 'female'")
    sex = sex_value.strip().lower()
    if sex not in ("male", "female"):
        raise ValueError(f"Sex must be 'male' or 'female' (got {sex_value!r})")

    if "SibSp" not in passenger:
        raise ValueError("Missing required field: SibSp")
    sibsp = _validate_int(passenger["SibSp"], "SibSp", minimum=0)

    if "Parch" not in passenger:
        raise ValueError("Missing required field: Parch")
    parch = _validate_int(passenger["Parch"], "Parch", minimum=0)

    if "Fare" not in passenger:
        raise ValueError("Missing required field: Fare")
    fare = _validate_number(passenger["Fare"], "Fare", minimum=0)

    age_raw = passenger.get("Age")
    if age_raw is None or (isinstance(age_raw, str) and age_raw.strip() == ""):
        age = float("nan")
    else:
        age = _validate_number(age_raw, "Age", minimum=0, maximum=120)

    embarked_raw = passenger.get("Embarked")
    if embarked_raw is None or (
        isinstance(embarked_raw, str) and embarked_raw.strip() == ""
    ):
        embarked = "S"
    else:
        if not isinstance(embarked_raw, str):
            raise ValueError("Embarked must be one of S, C, Q")
        embarked = embarked_raw.strip().upper()
        if embarked not in ("S", "C", "Q"):
            raise ValueError(
                f"Embarked must be one of S, C, Q (got {embarked_raw!r})"
            )

    name_raw = passenger.get("Name")
    name = "" if name_raw is None else str(name_raw)
    ticket_raw = passenger.get("Ticket")
    ticket = "" if ticket_raw is None else str(ticket_raw)
    cabin = passenger.get("Cabin")

    row = {
        "Pclass": pclass,
        "Name": name,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Ticket": ticket,
        "Fare": fare,
        "Cabin": cabin,
        "Embarked": embarked,
    }
    return pd.DataFrame([row], columns=RAW_FEATURES)


def predict_passenger(fitted_pipeline, passenger):
    """Predict survival for a single passenger dictionary.

    Parameters
    ----------
    fitted_pipeline : estimator or pipeline
        Fitted model accepting raw passenger features.
    passenger : dict
        Passenger attributes validated by :func:`prepare_passenger`.

    Returns
    -------
    dict
        ``prediction`` (``'survived'``/``'did_not_survive'``), boolean
        ``survived``, ``probability`` (rounded to 4 decimals or ``None``)
        and display ``label``.
    """
    features = prepare_passenger(passenger)
    prediction = int(fitted_pipeline.predict(features)[0])
    survived = bool(prediction == 1)

    probability = None
    if hasattr(fitted_pipeline, "predict_proba"):
        try:
            proba = fitted_pipeline.predict_proba(features)
            probability = round(float(proba[0, 1]), 4)
        except (AttributeError, NotImplementedError):
            probability = None

    return {
        "prediction": "survived" if survived else "did_not_survive",
        "survived": survived,
        "probability": probability,
        "label": "Survived" if survived else "Did not survive",
    }


def train_final_model(model_name="random_forest", data_path=DATA_PATH, random_state=42):
    """Train the selected model pipeline on all available passenger rows.

    Parameters
    ----------
    model_name : str, optional
        Registered model name. Defaults to ``'random_forest'``.
    data_path : str or pathlib.Path, optional
        CSV file location. Defaults to :data:`DATA_PATH`.
    random_state : int, optional
        Seed for reproducible estimators. Defaults to ``42``.

    Returns
    -------
    dict
        ``model_name``, fitted ``pipeline``, ``training_rows`` and a copy of
        ``features`` (raw feature column names).
    """
    estimator = build_model(model_name, random_state=random_state)
    df = load_data(data_path)
    X, y = split_features_target(df)
    pipeline = build_pipeline(estimator)
    pipeline.fit(X, y)
    return {
        "model_name": model_name,
        "pipeline": pipeline,
        "training_rows": int(len(df)),
        "features": list(RAW_FEATURES),
    }


def train_and_evaluate(
    model_name="random_forest",
    data_path=DATA_PATH,
    test_size=0.2,
    random_state=42,
    cv=5,
):
    """Train on a train/test split, evaluate and cross-validate a model.

    Parameters
    ----------
    model_name : str, optional
        Registered model name. Defaults to ``'random_forest'``.
    data_path : str or pathlib.Path, optional
        CSV file location. Defaults to :data:`DATA_PATH`.
    test_size : float, optional
        Held-out fraction of the data. Defaults to ``0.2``.
    random_state : int, optional
        Seed for splitting, model building and CV. Defaults to ``42``.
    cv : int, optional
        Number of cross-validation folds on the training split. Defaults to
        ``5``.

    Returns
    -------
    dict
        ``model_name``, ``label``, ``metrics``, ``cv`` summary and the fitted
        ``pipeline``.
    """
    estimator = build_model(model_name, random_state=random_state)
    df = load_data(data_path)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    pipeline = build_pipeline(estimator)
    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test)

    if cv is not None and cv >= 2:
        cv_result = cross_validate_pipeline(
            build_model(model_name, random_state=random_state),
            X_train,
            y_train,
            cv=cv,
            random_state=random_state,
        )
    else:
        cv_result = {"scores": [], "mean": None, "std": None}

    return {
        "model_name": model_name,
        "label": get_model_label(model_name),
        "metrics": metrics,
        "cv": cv_result,
        "pipeline": pipeline,
    }


def save_model(pipeline, path=DEFAULT_MODEL_PATH):
    """Persist a fitted pipeline with joblib, creating parent directories.

    Parameters
    ----------
    pipeline : sklearn estimator or pipeline
        Fitted model to persist.
    path : str or pathlib.Path, optional
        Destination file. Defaults to :data:`DEFAULT_MODEL_PATH`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_model(path=DEFAULT_MODEL_PATH):
    """Load a persisted pipeline with joblib.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Model file. Defaults to :data:`DEFAULT_MODEL_PATH`.

    Returns
    -------
    sklearn estimator or pipeline
        Loaded fitted model.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)
