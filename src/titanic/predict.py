"""Passenger preparation, prediction and model persistence helpers."""

from pathlib import Path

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
