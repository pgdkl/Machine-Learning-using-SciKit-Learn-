"""Predict survival for built-in and extra example passenger profiles.

Run from the repository root::

    python analysis/predict_examples.py

Trains a deterministic final Random Forest pipeline on all 891 passengers
(``random_state=42``) through the package's ``train_final_model`` helper, then
predicts ``EXAMPLE_PASSENGERS`` plus a few extra realistic profiles using
``predict_passenger``. Outputs are written to ``reports/example_predictions.md``
and ``reports/example_predictions.json``.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
REPORTS_DIR = ROOT / "reports"

from titanic import get_model_label
from titanic.predict import (
    EXAMPLE_PASSENGERS,
    predict_passenger,
    train_final_model,
)

MODEL_NAME = "random_forest"
RANDOM_STATE = 42
JSON_PATH = REPORTS_DIR / "example_predictions.json"
MARKDOWN_PATH = REPORTS_DIR / "example_predictions.md"

EXTRA_PASSENGERS = [
    {
        "profile": "Second-class woman",
        "Pclass": 2,
        "Sex": "female",
        "Age": 30,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 13.0,
        "Embarked": "S",
    },
    {
        "profile": "Third-class girl with family",
        "Pclass": 3,
        "Sex": "female",
        "Age": 7,
        "SibSp": 1,
        "Parch": 1,
        "Fare": 15.75,
        "Embarked": "S",
    },
    {
        "profile": "Third-class young man",
        "Pclass": 3,
        "Sex": "male",
        "Age": 20,
        "SibSp": 0,
        "Parch": 0,
        "Fare": 7.25,
        "Embarked": "S",
    },
    {
        "profile": "First-class boy with parents",
        "Pclass": 1,
        "Sex": "male",
        "Age": 7,
        "SibSp": 1,
        "Parch": 1,
        "Fare": 120.0,
        "Embarked": "C",
        "Name": "Allison, Master. Hudson",
    },
]


def predict_profiles() -> tuple[dict, list[dict]]:
    """Train the final model and predict built-in and extra profiles."""
    training = train_final_model(model_name=MODEL_NAME, random_state=RANDOM_STATE)
    pipeline = training["pipeline"]
    records = []
    sources = [
        (passenger, "EXAMPLE_PASSENGERS") for passenger in EXAMPLE_PASSENGERS
    ] + [(passenger, "extra_profiles") for passenger in EXTRA_PASSENGERS]
    for passenger, source in sources:
        result = predict_passenger(pipeline, passenger)
        records.append(
            {
                "profile": passenger["profile"],
                "source": source,
                "Pclass": int(passenger["Pclass"]),
                "Sex": passenger["Sex"],
                "Age": passenger["Age"],
                "SibSp": int(passenger["SibSp"]),
                "Parch": int(passenger["Parch"]),
                "Fare": float(passenger["Fare"]),
                "Embarked": passenger["Embarked"],
                "Name": passenger.get("Name", ""),
                "prediction": result["prediction"],
                "label": result["label"],
                "probability": result["probability"],
            }
        )
    metadata = {
        "model": training["model_name"],
        "label": get_model_label(training["model_name"]),
        "training_rows": training["training_rows"],
        "features": training["features"],
        "random_state": RANDOM_STATE,
    }
    return metadata, records


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The `probability` parameter was deprecated",
    )
    metadata, records = predict_profiles()
    print(
        f"{metadata['label']} trained on {metadata['training_rows']} rows "
        f"(random_state={metadata['random_state']})"
    )
    for record in records:
        probability = record["probability"]
        prob_text = "N/A" if probability is None else f"{probability:.4f}"
        print(
            f"{record['profile']:<26} {record['label']:<16} "
            f"survival_probability={prob_text}"
        )


if __name__ == "__main__":
    main()
