"""Exploratory data analysis for the Titanic passenger dataset.

Run from the repository root::

    python analysis/eda.py

The script computes summary statistics directly from ``passengerdetails.csv``
and writes ``reports/eda_metrics.json`` plus topic reports under ``reports/``.
All outputs are deterministic and use rounded values for stable diffs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
REPORTS_DIR = ROOT / "reports"

import pandas as pd

from titanic import add_engineered_features, dataset_overview, load_data, survival_by


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: dict) -> None:
    _write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _md_table(headers: list[str], rows: list[list[object]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100:.2f}%"


def build_overview_metrics(df: pd.DataFrame) -> dict:
    """Return the dataset shape, target balance and category counts."""
    overview = dataset_overview(df)
    return {
        "rows": overview["rows"],
        "columns": overview["columns"],
        "survived": overview["survived"],
        "died": overview["died"],
        "survival_rate": overview["survival_rate"],
        "class_counts": {
            str(key): value for key, value in overview["class_counts"].items()
        },
        "sex_counts": overview["sex_counts"],
        "embarked_counts": overview["embarked_counts"],
    }


def build_missing_metrics(df: pd.DataFrame) -> dict:
    """Return missing-value counts and percentages for every expected column."""
    overview = dataset_overview(df)
    return {
        "counts": overview["missing_counts"],
        "percent": overview["missing_percent"],
    }


def write_overview_report(metrics: dict) -> None:
    """Write the dataset overview and missing-data Markdown report."""
    overview = metrics["dataset"]
    lines = [
        "# Dataset Overview",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/eda.py`.",
        "",
        "## Shape and target",
        "",
        f"- Passengers (rows): {overview['rows']}",
        f"- Columns ({len(overview['columns'])}): "
        + ", ".join(f"`{column}`" for column in overview["columns"]),
        f"- Survived: {overview['survived']} ({_fmt_pct(overview['survival_rate'])})",
        f"- Died: {overview['died']} ({_fmt_pct(overview['died'] / overview['rows'])})",
        "",
        "## Class, sex and embarkation counts",
        "",
        "### Passenger class",
        "",
    ]
    lines.extend(
        _md_table(
            ["Pclass", "Passengers", "Share"],
            [
                [
                    pclass,
                    count,
                    _fmt_pct(count / overview["rows"]),
                ]
                for pclass, count in overview["class_counts"].items()
            ],
        )
    )
    lines.extend(["", "### Sex", ""])
    lines.extend(
        _md_table(
            ["Sex", "Passengers", "Share"],
            [
                [sex, count, _fmt_pct(count / overview["rows"])]
                for sex, count in overview["sex_counts"].items()
            ],
        )
    )
    lines.extend(["", "### Embarkation port", ""])
    lines.extend(
        _md_table(
            ["Embarked", "Passengers", "Share"],
            [
                [port, count, _fmt_pct(count / overview["rows"])]
                for port, count in overview["embarked_counts"].items()
            ],
        )
    )
    missing = metrics["missing"]
    affected = [column for column, count in missing["counts"].items() if count > 0]
    complete = len(missing["counts"]) - len(affected)
    lines.extend(
        [
            "",
            "## Missing data",
            "",
            f"{len(affected)} of {len(missing['counts'])} columns contain missing "
            f"values; the other {complete} columns are complete.",
            "",
        ]
    )
    lines.extend(
        _md_table(
            ["Column", "Missing", "Percent"],
            [
                [
                    column,
                    missing["counts"][column],
                    f"{missing['percent'][column]:.2f}%",
                ]
                for column in affected
            ],
        )
    )
    lines.extend(
        [
            "",
            "Notes: `Age` is median-imputed in the modelling pipeline, `Embarked` "
            "is mode-imputed, and `Cabin` (dropped by the default preprocessor) "
            "is the only column with majority missingness.",
            "",
        ]
    )
    _write_text(REPORTS_DIR / "eda_overview.md", "\n".join(lines))


def _clean_group_value(value: object) -> object:
    """Convert pandas/numpy scalars to JSON-friendly values."""
    if pd.isna(value):
        return "Missing"
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _survival_rows(df: pd.DataFrame, column: str, key_name: str) -> list[dict]:
    """Convert ``survival_by`` output to JSON-friendly records."""
    table = survival_by(df, column)
    rows = []
    for _, row in table.iterrows():
        value = _clean_group_value(row[column])
        rows.append(
            {
                key_name: value,
                "count": int(row["count"]),
                "survived": int(row["survived"]),
                "survival_rate": round(float(row["survival_rate"]), 4),
            }
        )
    return rows


def build_sex_metrics(df: pd.DataFrame) -> list[dict]:
    """Return survival counts and rates grouped by sex."""
    return _survival_rows(df, "Sex", "sex")


def write_sex_report(metrics: dict) -> None:
    """Write the survival-by-sex Markdown report."""
    rows = metrics["survival_by_sex"]
    by_sex = {row["sex"]: row for row in rows}
    lines = [
        "# Survival by Sex",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/eda.py`.",
        "",
    ]
    lines.extend(
        _md_table(
            ["Sex", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["sex"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in rows
            ],
        )
    )
    female = by_sex.get("female")
    male = by_sex.get("male")
    if female and male:
        gap = (female["survival_rate"] - male["survival_rate"]) * 100
        lines.extend(
            [
                "",
                f"Female passengers survived at {_fmt_pct(female['survival_rate'])} "
                f"({female['survived']} of {female['count']}) compared with "
                f"{_fmt_pct(male['survival_rate'])} ({male['survived']} of "
                f"{male['count']}) for male passengers, a gap of {gap:.2f} "
                "percentage points. Sex is the strongest single categorical "
                "split in the dataset.",
                "",
            ]
        )
    _write_text(REPORTS_DIR / "eda_survival_by_sex.md", "\n".join(lines))


def build_class_metrics(df: pd.DataFrame) -> dict:
    """Return overall and sex-specific survival rates grouped by passenger class."""
    by_class = _survival_rows(df, "Pclass", "pclass")
    grouped = (
        df.groupby(["Pclass", "Sex"], dropna=False)
        .agg(
            count=("Survived", "size"),
            survived=("Survived", "sum"),
            survival_rate=("Survived", "mean"),
        )
        .reset_index()
    )
    grouped = grouped.sort_values(
        ["Pclass", "survival_rate", "Sex"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    by_class_sex = []
    for _, row in grouped.iterrows():
        by_class_sex.append(
            {
                "pclass": int(row["Pclass"]),
                "sex": str(row["Sex"]),
                "count": int(row["count"]),
                "survived": int(row["survived"]),
                "survival_rate": round(float(row["survival_rate"]), 4),
            }
        )
    return {"survival_by_class": by_class, "class_by_sex": by_class_sex}


def write_class_report(metrics: dict) -> None:
    """Write the survival-by-passenger-class Markdown report."""
    rows = metrics["survival_by_class"]
    by_class = {row["pclass"]: row for row in rows}
    lines = [
        "# Survival by Passenger Class",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/eda.py`.",
        "",
    ]
    lines.extend(
        _md_table(
            ["Pclass", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["pclass"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in sorted(rows, key=lambda item: item["pclass"])
            ],
        )
    )
    first = by_class.get(1)
    third = by_class.get(3)
    if first and third:
        gap = (first["survival_rate"] - third["survival_rate"]) * 100
        lines.extend(
            [
                "",
                f"First-class passengers survived at {_fmt_pct(first['survival_rate'])} "
                f"({first['survived']} of {first['count']}) compared with "
                f"{_fmt_pct(third['survival_rate'])} ({third['survived']} of "
                f"{third['count']}) in third class, a gap of {gap:.2f} percentage "
                "points. Survival falls monotonically as passenger class decreases.",
            ]
        )
    lines.extend(
        [
            "",
            "## Survival by class and sex",
            "",
            "The female survival advantage holds within every passenger class, "
            "but its size shrinks in third class.",
            "",
        ]
    )
    lines.extend(
        _md_table(
            ["Pclass", "Sex", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["pclass"],
                    row["sex"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in metrics["class_by_sex"]
            ],
        )
    )
    lines.append("")
    _write_text(REPORTS_DIR / "eda_survival_by_class.md", "\n".join(lines))


AGE_BIN_EDGES = [0, 12, 18, 30, 40, 50, 60, 120]
AGE_BAND_LABELS = ["0-11", "12-17", "18-29", "30-39", "40-49", "50-59", "60+"]


def _survival_records(
    working: pd.DataFrame, column: str, key_name: str, order: list
) -> list[dict]:
    """Aggregate survival by ``column`` in a caller-supplied order."""
    grouped = (
        working.groupby(column, dropna=False)
        .agg(
            count=("Survived", "size"),
            survived=("Survived", "sum"),
            survival_rate=("Survived", "mean"),
        )
        .reset_index()
    )
    order_index = {label: index for index, label in enumerate(order)}
    grouped["_order"] = grouped[column].map(order_index)
    grouped = grouped.sort_values("_order", kind="mergesort")
    records = []
    for _, row in grouped.iterrows():
        records.append(
            {
                key_name: _clean_group_value(row[column]),
                "count": int(row["count"]),
                "survived": int(row["survived"]),
                "survival_rate": round(float(row["survival_rate"]), 4),
            }
        )
    return records


def build_age_metrics(df: pd.DataFrame) -> dict:
    """Return age summary statistics and survival rates by age band."""
    ages = pd.to_numeric(df["Age"], errors="coerce")
    bands = pd.cut(ages, bins=AGE_BIN_EDGES, right=False, labels=AGE_BAND_LABELS)
    band_labels = pd.Series(
        bands.astype(object).where(bands.notna(), "Missing"), index=df.index
    )
    bands_table = _survival_records(
        df.assign(AgeBand=band_labels),
        "AgeBand",
        "age_band",
        AGE_BAND_LABELS + ["Missing"],
    )
    summary = {
        "known_age_passengers": int(ages.notna().sum()),
        "missing_age_passengers": int(ages.isna().sum()),
        "min_age": round(float(ages.min()), 2),
        "median_age": round(float(ages.median()), 2),
        "mean_age": round(float(ages.mean()), 2),
        "max_age": round(float(ages.max()), 2),
    }
    return {"age_summary": summary, "age_bands": bands_table}


def build_family_metrics(df: pd.DataFrame) -> dict:
    """Return family-size and travelling-alone survival summaries."""
    engineered = add_engineered_features(df)
    family_sizes = sorted(int(value) for value in engineered["FamilySize"].unique())
    family_rows = _survival_records(
        engineered, "FamilySize", "family_size", family_sizes
    )
    alone_rows = _survival_records(engineered, "IsAlone", "is_alone", [0, 1])
    summary = {
        "max_family_size": int(engineered["FamilySize"].max()),
        "solo_passengers": int((engineered["IsAlone"] == 1).sum()),
        "passengers_family_5_plus": int((engineered["FamilySize"] >= 5).sum()),
    }
    return {
        "family_summary": summary,
        "family_size": family_rows,
        "is_alone": alone_rows,
    }


def write_age_family_report(metrics: dict) -> None:
    """Write the age-band and family-size Markdown report."""
    age_summary = metrics["age_summary"]
    known_bands = [row for row in metrics["age_bands"] if row["age_band"] != "Missing"]
    top_band = max(known_bands, key=lambda row: row["survival_rate"])
    low_band = min(known_bands, key=lambda row: row["survival_rate"])
    lines = [
        "# Age Bands and Family Size",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/eda.py` "
        "(`FamilySize = SibSp + Parch + 1`, `IsAlone = 1` when `FamilySize == 1`).",
        "",
        "## Age summary",
        "",
        f"- Passengers with recorded age: {age_summary['known_age_passengers']}",
        f"- Passengers with missing age: {age_summary['missing_age_passengers']}",
        f"- Minimum age: {age_summary['min_age']}",
        f"- Median age: {age_summary['median_age']}",
        f"- Mean age: {age_summary['mean_age']}",
        f"- Maximum age: {age_summary['max_age']}",
        "",
        "### Survival by age band",
        "",
    ]
    lines.extend(
        _md_table(
            ["Age band", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["age_band"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in metrics["age_bands"]
            ],
        )
    )
    lines.extend(
        [
            "",
            f"Among passengers with recorded ages, the highest survival rate is in "
            f"the {top_band['age_band']} band ({_fmt_pct(top_band['survival_rate'])}, "
            f"{top_band['survived']}/{top_band['count']}) and the lowest is in the "
            f"{low_band['age_band']} band ({_fmt_pct(low_band['survival_rate'])}, "
            f"{low_band['survived']}/{low_band['count']}). Missing ages are shown "
            "separately and are imputed with the training-fold median in models.",
            "",
            "## Family size",
            "",
        ]
    )
    lines.extend(
        _md_table(
            ["FamilySize", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["family_size"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in metrics["family_size"]
            ],
        )
    )
    alone_rows = {row["is_alone"]: row for row in metrics["is_alone"]}
    solo = alone_rows.get(1)
    with_family = alone_rows.get(0)
    lines.extend(
        [
            "",
            "### Travelling alone",
            "",
        ]
    )
    lines.extend(
        _md_table(
            ["IsAlone", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["is_alone"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in metrics["is_alone"]
            ],
        )
    )
    if solo and with_family:
        lines.extend(
            [
                "",
                f"Solo travellers ({solo['count']} passengers) survived at "
                f"{_fmt_pct(solo['survival_rate'])} versus "
                f"{_fmt_pct(with_family['survival_rate'])} for passengers with at "
                f"least one family member on board. The largest family party has "
                f"{metrics['family_summary']['max_family_size']} members; "
                f"{metrics['family_summary']['passengers_family_5_plus']} passengers "
                "were in families of five or more.",
                "",
            ]
        )
    _write_text(REPORTS_DIR / "eda_age_family.md", "\n".join(lines))


def build_embarkation_metrics(df: pd.DataFrame) -> dict:
    """Return survival summaries by embarkation port and port-by-class."""
    by_port = _survival_rows(df, "Embarked", "embarked")
    working = df.assign(EmbarkedLabel=df["Embarked"].fillna("Missing").astype(str))
    grouped = (
        working.groupby(["EmbarkedLabel", "Pclass"], dropna=False)
        .agg(
            count=("Survived", "size"),
            survived=("Survived", "sum"),
            survival_rate=("Survived", "mean"),
        )
        .reset_index()
        .sort_values(["EmbarkedLabel", "Pclass"], kind="mergesort")
    )
    by_port_class = []
    for _, row in grouped.iterrows():
        by_port_class.append(
            {
                "embarked": str(row["EmbarkedLabel"]),
                "pclass": int(row["Pclass"]),
                "count": int(row["count"]),
                "survived": int(row["survived"]),
                "survival_rate": round(float(row["survival_rate"]), 4),
            }
        )
    known = [row for row in by_port if row["embarked"] != "Missing"]
    largest = max(known, key=lambda row: row["count"])
    summary = {
        "known_port_passengers": int(df["Embarked"].notna().sum()),
        "missing_port_passengers": int(df["Embarked"].isna().sum()),
        "largest_port": largest["embarked"],
        "largest_port_share": round(largest["count"] / len(df), 4),
    }
    return {
        "embarkation_summary": summary,
        "embarkation_by_port": by_port,
        "embarkation_by_port_class": by_port_class,
    }


def main() -> None:
    df = load_data()
    metrics = {
        "dataset": build_overview_metrics(df),
        "missing": build_missing_metrics(df),
        "survival_by_sex": build_sex_metrics(df),
    }
    metrics.update(build_class_metrics(df))
    metrics.update(build_age_metrics(df))
    metrics.update(build_family_metrics(df))
    metrics.update(build_embarkation_metrics(df))
    write_overview_report(metrics)
    write_sex_report(metrics)
    write_class_report(metrics)
    write_age_family_report(metrics)
    _write_json(REPORTS_DIR / "eda_metrics.json", metrics)
    print(f"EDA reports written for {metrics['dataset']['rows']} passengers")


if __name__ == "__main__":
    main()
