"""Learning curve for the Titanic random forest pipeline.

Run from the repository root::

    python analysis/learning_curve.py

Uses ``sklearn.model_selection.learning_curve`` with 5-fold stratified
cross-validation, accuracy scoring and training-set fractions
``[0.2, 0.4, 0.6, 0.8, 1.0]`` on all 891 passengers. Results are written to
``reports/learning_curve.json`` and ``reports/learning_curve.md``.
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

from sklearn.model_selection import StratifiedKFold, learning_curve

from titanic import (
    build_model,
    build_pipeline,
    get_model_label,
    load_data,
    split_features_target,
)

MODEL_NAME = "random_forest"
TRAIN_SIZES = [0.2, 0.4, 0.6, 0.8, 1.0]
CV = 5
RANDOM_STATE = 42
SCORING = "accuracy"
JSON_PATH = REPORTS_DIR / "learning_curve.json"
MARKDOWN_PATH = REPORTS_DIR / "learning_curve.md"


def _round_value(value: float) -> float:
    rounded = round(float(value), 4)
    return 0.0 if rounded == 0 else rounded


def compute_learning_curve() -> dict:
    """Compute training and cross-validation accuracy across training sizes."""
    df = load_data()
    X, y = split_features_target(df)
    pipeline = build_pipeline(build_model(MODEL_NAME, random_state=RANDOM_STATE))
    splitter = StratifiedKFold(n_splits=CV, shuffle=True, random_state=RANDOM_STATE)
    train_sizes_abs, train_scores, cv_scores = learning_curve(
        estimator=pipeline,
        X=X,
        y=y,
        train_sizes=TRAIN_SIZES,
        cv=splitter,
        scoring=SCORING,
        n_jobs=1,
        shuffle=False,
    )
    curve = []
    for index, rows in enumerate(train_sizes_abs):
        train_mean = float(train_scores[index].mean())
        train_std = float(train_scores[index].std())
        cv_mean = float(cv_scores[index].mean())
        cv_std = float(cv_scores[index].std())
        curve.append(
            {
                "requested_fraction": float(TRAIN_SIZES[index]),
                "train_rows": int(rows),
                "train_score_mean": _round_value(train_mean),
                "train_score_std": _round_value(train_std),
                "cv_score_mean": _round_value(cv_mean),
                "cv_score_std": _round_value(cv_std),
                "train_cv_gap": _round_value(train_mean - cv_mean),
            }
        )
    return {
        "model": MODEL_NAME,
        "label": get_model_label(MODEL_NAME),
        "total_rows": int(len(df)),
        "train_fractions": list(TRAIN_SIZES),
        "cv": CV,
        "scoring": SCORING,
        "random_state": RANDOM_STATE,
        "curve": curve,
    }


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _signed(value: float) -> str:
    return f"{value:+.4f}"


def write_learning_curve_report(payload: dict, path: Path) -> None:
    """Write the deterministic learning-curve Markdown report."""
    config = payload["config"]
    curve = payload["curve"]
    first = curve[0]
    last = curve[-1]
    cv_change = _round_value(last["cv_score_mean"] - first["cv_score_mean"])
    last_step_gain = (
        _round_value(last["cv_score_mean"] - curve[-2]["cv_score_mean"])
        if len(curve) > 1
        else 0.0
    )
    train_change = _round_value(last["train_score_mean"] - first["train_score_mean"])
    size_list = ", ".join(str(row["train_rows"]) for row in curve)
    lines = [
        "# Learning Curve (Random Forest)",
        "",
        f"Source: `passengerdetails.csv`, computed by `analysis/learning_curve.py` "
        f"using `sklearn.model_selection.learning_curve` for the {config['label']} "
        "classifier.",
        "",
        "## Setup",
        "",
        f"- Model: {config['label']} (`{config['model']}`) with package default "
        "hyperparameters (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=3`, "
        "`random_state=42`).",
        f"- Data: all {config['total_rows']} passengers, using the package "
        "feature-engineering and preprocessing pipeline.",
        f"- Validation: {config['cv']}-fold `StratifiedKFold(shuffle=True, "
        f"random_state={config['random_state']})` on all rows, "
        f"`scoring='{config['scoring']}'`.",
        f"- Training sizes requested as fractions "
        f"{config['train_fractions']} of each fold's training partition, "
        f"returned by sklearn as {size_list} rows.",
        "- Note: because the curve uses all 891 rows, the largest fraction trains "
        "on 712 rows per fold and holds out about 179; these CV scores are "
        "therefore not directly comparable with the benchmark CV computed on "
        "the 712-row training split only.",
        "",
        "## Results",
        "",
        "| Requested fraction | Train rows | Train Acc mean | Train Acc std | "
        "CV Acc mean | CV Acc std | Train-CV gap |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in curve:
        lines.append(
            f"| {row['requested_fraction']:.1f} | {row['train_rows']} | "
            f"{row['train_score_mean']:.4f} | {row['train_score_std']:.4f} | "
            f"{row['cv_score_mean']:.4f} | {row['cv_score_std']:.4f} | "
            f"{row['train_cv_gap']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Mean CV accuracy moves from {first['cv_score_mean']:.4f} at "
            f"{first['train_rows']} training rows to {last['cv_score_mean']:.4f} "
            f"at {last['train_rows']} rows ({_signed(cv_change)}); the final step "
            f"adds {_signed(last_step_gain)} CV accuracy.",
            f"- Mean training accuracy moves from {first['train_score_mean']:.4f} "
            f"to {last['train_score_mean']:.4f} ({_signed(train_change)}), while "
            f"the train-minus-CV gap narrows from {first['train_cv_gap']:+.4f} to "
            f"{last['train_cv_gap']:+.4f}. This is consistent with higher variance "
            "at small sample sizes and a persistent in-sample advantage for the "
            "forest at the full available training size.",
            f"- CV fold-to-fold variability at the largest size is "
            f"{last['cv_score_std']:.4f} standard deviation, so differences of a "
            "few tenths of a percentage point are not meaningful.",
            "",
            "## Caveats",
            "",
            "- The curve measures accuracy only; the same splits could rank models "
            "differently on F1 or ROC AUC.",
            "- With 891 total passengers, the largest training set available per "
            "5-fold split is 712 rows, which limits how far the curve can show "
            "data-scaling gains.",
            "- The random forest is used as the tree/ensemble model of interest "
            "for this diagnostic; it is not the top-ranked model on the benchmark "
            "holdout F1 table.",
            "",
        ]
    )
    _write_text(path, "\n".join(lines))


def run_learning_curve() -> dict:
    """Compute the learning curve and write Markdown/JSON reports."""
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        message="The `probability` parameter was deprecated",
    )
    result = compute_learning_curve()
    payload = {
        "config": {
            "total_rows": result["total_rows"],
            "model": result["model"],
            "label": result["label"],
            "train_fractions": result["train_fractions"],
            "cv": result["cv"],
            "scoring": result["scoring"],
            "random_state": result["random_state"],
        },
        "curve": result["curve"],
    }
    _write_text(JSON_PATH, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_learning_curve_report(payload, MARKDOWN_PATH)
    return payload


def main() -> None:
    payload = run_learning_curve()
    for row in payload["curve"]:
        print(
            f"fraction={row['requested_fraction']:.1f} "
            f"rows={row['train_rows']:>3} "
            f"train={row['train_score_mean']:.4f}±{row['train_score_std']:.4f} "
            f"cv={row['cv_score_mean']:.4f}±{row['cv_score_std']:.4f} "
            f"gap={row['train_cv_gap']:+.4f}"
        )
    print(f"Wrote {JSON_PATH.relative_to(ROOT)} and {MARKDOWN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
