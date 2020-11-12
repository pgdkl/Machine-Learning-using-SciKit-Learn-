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

import json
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


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fmt_age(age: object) -> str:
    if isinstance(age, float) and age.is_integer():
        return str(int(age))
    return str(age)


def write_predictions_report(payload: dict, path: Path) -> None:
    """Write the deterministic example-predictions Markdown report."""
    config = payload["config"]
    records = payload["predictions"]
    source_labels = {
        "EXAMPLE_PASSENGERS": "Built-in example",
        "extra_profiles": "Extra profile",
    }
    lines = [
        "# Example Predictions",
        "",
        "Source: `analysis/predict_examples.py`, computed from a deterministic "
        "final Random Forest model trained on `passengerdetails.csv`.",
        "",
        "## Final model",
        "",
        f"- Model: {config['label']} (`{config['model']}`) with package default "
        f"hyperparameters and `random_state={config['random_state']}`.",
        f"- Trained on all {config['training_rows']} passengers via the package's "
        "`train_final_model` helper.",
        "- Inputs: "
        + ", ".join(f"`{feature}`" for feature in config["features"])
        + "; the pipeline derives `Title`, `FamilySize`, `IsAlone` and "
        "`FarePerPerson` internally.",
        "- Probabilities are positive-class `predict_proba` scores rounded to "
        "four decimals. This final model is refit on every row for illustrative "
        "predictions and is not evaluated on a holdout split here.",
        "",
        "## Predictions",
        "",
        "| Profile | Source | Pclass | Sex | Age | SibSp | Parch | Fare | Embarked | "
        "Prediction | Survival probability |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in records:
        probability = record["probability"]
        prob_text = "N/A" if probability is None else f"{probability:.4f}"
        lines.append(
            f"| {record['profile']} | "
            f"{source_labels.get(record['source'], record['source'])} | "
            f"{record['Pclass']} | {record['Sex']} | {_fmt_age(record['Age'])} | "
            f"{record['SibSp']} | {record['Parch']} | {record['Fare']:.2f} | "
            f"{record['Embarked']} | {record['label']} | {prob_text} |"
        )
    scored = [record for record in records if record["probability"] is not None]
    lines.extend(["", "## Reading the predictions", ""])
    if scored:
        highest = max(scored, key=lambda record: record["probability"])
        lowest = min(scored, key=lambda record: record["probability"])
        lines.append(
            f"- The highest predicted survival probability is for "
            f"**{highest['profile']}** ({highest['probability']:.4f}); the lowest "
            f"is for **{lowest['profile']}** ({lowest['probability']:.4f})."
        )
        borderline = [
            record for record in scored if 0.45 <= record["probability"] <= 0.55
        ]
        if borderline:
            names = ", ".join(
                f"{record['profile']} ({record['probability']:.4f})"
                for record in borderline
            )
            lines.append(
                f"- Profiles close to the 0.5 threshold are {names}; their "
                "predicted labels are less certain than the extreme profiles."
            )
    lines.extend(
        [
            "- Built-in profiles come from `titanic.predict.EXAMPLE_PASSENGERS`. "
            "The four extra profiles add a second-class woman, a third-class girl "
            "with family, a third-class young man, and a first-class boy "
            "travelling with parents (the supplied `Name` gives him the `Master` "
            "title).",
            "- Predictions are illustrative model scores for synthetic passenger "
            "profiles and reflect historical associations in the 891-row dataset, "
            "not causal effects or calibrated real-world survival rates.",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def run_examples() -> dict:
    """Train the final model, predict profiles and write Markdown/JSON reports."""
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The `probability` parameter was deprecated",
    )
    metadata, records = predict_profiles()
    payload = {
        "config": {
            "model": metadata["model"],
            "label": metadata["label"],
            "training_rows": metadata["training_rows"],
            "features": metadata["features"],
            "random_state": metadata["random_state"],
        },
        "predictions": records,
    }
    _write_text(JSON_PATH, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_predictions_report(payload, MARKDOWN_PATH)
    return payload


def main() -> None:
    payload = run_examples()
    config = payload["config"]
    print(
        f"{config['label']} trained on {config['training_rows']} rows "
        f"(random_state={config['random_state']})"
    )
    for record in payload["predictions"]:
        probability = record["probability"]
        prob_text = "N/A" if probability is None else f"{probability:.4f}"
        print(
            f"{record['profile']:<30} {record['label']:<16} "
            f"survival_probability={prob_text}"
        )
    print(f"Wrote {JSON_PATH.relative_to(ROOT)} and {MARKDOWN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
