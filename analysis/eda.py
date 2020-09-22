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


FARE_BIN_EDGES = [0, 10, 25, 50, 100, 1000]
FARE_BAND_LABELS = ["0-9.99", "10-24.99", "25-49.99", "50-99.99", "100+"]


def _round_or_none(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def build_fare_metrics(df: pd.DataFrame) -> dict:
    """Return fare distributions and survival rates by fare band."""
    fares = pd.to_numeric(df["Fare"], errors="coerce")
    bands = pd.cut(fares, bins=FARE_BIN_EDGES, right=False, labels=FARE_BAND_LABELS)
    band_labels = pd.Series(
        bands.astype(object).where(bands.notna(), "Missing"), index=df.index
    )
    fare_bands = _survival_records(
        df.assign(FareBand=band_labels),
        "FareBand",
        "fare_band",
        FARE_BAND_LABELS + ["Missing"],
    )

    summary = {
        "passengers": int(fares.notna().sum()),
        "missing_fare": int(fares.isna().sum()),
        "min": _round_or_none(fares.min()),
        "median": _round_or_none(fares.median()),
        "mean": _round_or_none(fares.mean()),
        "max": _round_or_none(fares.max()),
        "zero_fare_passengers": int((fares == 0).sum()),
    }

    class_table = (
        df.assign(FareValue=fares)
        .groupby("Pclass", dropna=False)
        .agg(
            count=("FareValue", "size"),
            min_fare=("FareValue", "min"),
            median_fare=("FareValue", "median"),
            mean_fare=("FareValue", "mean"),
            max_fare=("FareValue", "max"),
            survival_rate=("Survived", "mean"),
        )
        .reset_index()
        .sort_values("Pclass", kind="mergesort")
    )
    fare_by_class = [
        {
            "pclass": int(row["Pclass"]),
            "count": int(row["count"]),
            "min_fare": _round_or_none(row["min_fare"]),
            "median_fare": _round_or_none(row["median_fare"]),
            "mean_fare": _round_or_none(row["mean_fare"]),
            "max_fare": _round_or_none(row["max_fare"]),
            "survival_rate": _round_or_none(row["survival_rate"]),
        }
        for _, row in class_table.iterrows()
    ]

    survived_table = (
        df.assign(FareValue=fares)
        .groupby("Survived", dropna=False)
        .agg(
            count=("FareValue", "size"),
            median_fare=("FareValue", "median"),
            mean_fare=("FareValue", "mean"),
            min_fare=("FareValue", "min"),
            max_fare=("FareValue", "max"),
        )
        .reset_index()
        .sort_values("Survived", kind="mergesort")
    )
    fare_by_survived = [
        {
            "survived": int(row["Survived"]),
            "count": int(row["count"]),
            "min_fare": _round_or_none(row["min_fare"]),
            "median_fare": _round_or_none(row["median_fare"]),
            "mean_fare": _round_or_none(row["mean_fare"]),
            "max_fare": _round_or_none(row["max_fare"]),
        }
        for _, row in survived_table.iterrows()
    ]

    return {
        "fare_summary": summary,
        "fare_bands": fare_bands,
        "fare_by_class": fare_by_class,
        "fare_by_survived": fare_by_survived,
    }


def write_embarkation_fare_report(metrics: dict) -> None:
    """Write the embarkation and fare Markdown report."""
    summary = metrics["embarkation_summary"]
    port_rows = metrics["embarkation_by_port"]
    known_ports = sorted(
        (row for row in port_rows if row["embarked"] != "Missing"),
        key=lambda row: (-row["count"], row["embarked"]),
    )
    missing_ports = [row for row in port_rows if row["embarked"] == "Missing"]
    lines = [
        "# Embarkation and Fare",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/eda.py`.",
        "",
        "## Embarkation port",
        "",
        f"- Passengers with a recorded port: {summary['known_port_passengers']}",
        f"- Passengers with a missing port: {summary['missing_port_passengers']}",
        f"- Largest port: {summary['largest_port']} "
        f"({_fmt_pct(summary['largest_port_share'])} of all passengers)",
        "",
    ]
    lines.extend(
        _md_table(
            ["Embarked", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["embarked"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in known_ports + missing_ports
            ],
        )
    )
    if len(known_ports) >= 2:
        top = max(known_ports, key=lambda row: row["survival_rate"])
        low = min(known_ports, key=lambda row: row["survival_rate"])
        lines.extend(
            [
                "",
                f"Among recorded ports, {top['embarked']} has the highest survival "
                f"rate ({_fmt_pct(top['survival_rate'])}) and {low['embarked']} the "
                f"lowest ({_fmt_pct(low['survival_rate'])}). Port differences partly "
                "reflect passenger class: the class-by-port breakdown below shows "
                "first-class passengers dominate the Cherbourg group.",
            ]
        )
    if missing_ports:
        missing = missing_ports[0]
        lines.extend(
            [
                "",
                f"The {missing['count']} passengers with a missing port both "
                f"survived ({missing['survived']}/{missing['count']}, "
                f"{_fmt_pct(missing['survival_rate'])}).",
            ]
        )
    port_order = {
        row["embarked"]: index for index, row in enumerate(known_ports + missing_ports)
    }
    class_rows = sorted(
        metrics["embarkation_by_port_class"],
        key=lambda row: (
            port_order.get(row["embarked"], len(port_order)),
            row["pclass"],
        ),
    )
    lines.extend(
        [
            "",
            "### Survival by port and passenger class",
            "",
        ]
    )
    lines.extend(
        _md_table(
            ["Embarked", "Pclass", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["embarked"],
                    row["pclass"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in class_rows
            ],
        )
    )

    fare_summary = metrics["fare_summary"]
    lines.extend(
        [
            "",
            "## Fare",
            "",
            f"- Passengers with a recorded fare: {fare_summary['passengers']} "
            f"(missing: {fare_summary['missing_fare']})",
            f"- Minimum fare: £{fare_summary['min']:.2f}",
            f"- Median fare: £{fare_summary['median']:.2f}",
            f"- Mean fare: £{fare_summary['mean']:.2f}",
            f"- Maximum fare: £{fare_summary['max']:.2f}",
            f"- Passengers with a zero fare: {fare_summary['zero_fare_passengers']}",
            "",
            "### Fare by passenger class",
            "",
        ]
    )
    lines.extend(
        _md_table(
            [
                "Pclass",
                "Passengers",
                "Min fare",
                "Median fare",
                "Mean fare",
                "Max fare",
                "Survival rate",
            ],
            [
                [
                    row["pclass"],
                    row["count"],
                    f"£{row['min_fare']:.2f}",
                    f"£{row['median_fare']:.2f}",
                    f"£{row['mean_fare']:.2f}",
                    f"£{row['max_fare']:.2f}",
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in metrics["fare_by_class"]
            ],
        )
    )
    survived_rows = {row["survived"]: row for row in metrics["fare_by_survived"]}
    if 0 in survived_rows and 1 in survived_rows:
        died_row = survived_rows[0]
        lived_row = survived_rows[1]
        lines.extend(
            [
                "",
                f"Passengers who survived paid a median fare of "
                f"£{lived_row['median_fare']:.2f} (mean £{lived_row['mean_fare']:.2f}) "
                f"compared with £{died_row['median_fare']:.2f} "
                f"(mean £{died_row['mean_fare']:.2f}) for passengers who died.",
            ]
        )
    lines.extend(["", "### Fare by outcome", ""])
    lines.extend(
        _md_table(
            [
                "Survived",
                "Passengers",
                "Min fare",
                "Median fare",
                "Mean fare",
                "Max fare",
            ],
            [
                [
                    "Survived" if row["survived"] == 1 else "Died",
                    row["count"],
                    f"£{row['min_fare']:.2f}",
                    f"£{row['median_fare']:.2f}",
                    f"£{row['mean_fare']:.2f}",
                    f"£{row['max_fare']:.2f}",
                ]
                for row in metrics["fare_by_survived"]
            ],
        )
    )
    lines.extend(["", "### Survival by fare band", ""])
    lines.extend(
        _md_table(
            ["Fare band (£)", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["fare_band"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in metrics["fare_bands"]
            ],
        )
    )
    lines.append("")
    _write_text(REPORTS_DIR / "eda_embarkation_fare.md", "\n".join(lines))


def build_title_metrics(df: pd.DataFrame) -> dict:
    """Return counts and survival rates for normalised passenger titles."""
    engineered = add_engineered_features(df)
    grouped = (
        engineered.groupby("Title", dropna=False)
        .agg(
            count=("Survived", "size"),
            survived=("Survived", "sum"),
            survival_rate=("Survived", "mean"),
        )
        .reset_index()
        .sort_values(["count", "Title"], ascending=[False, True], kind="mergesort")
    )
    titles = [
        {
            "title": str(row["Title"]),
            "count": int(row["count"]),
            "survived": int(row["survived"]),
            "survival_rate": _round_or_none(row["survival_rate"]),
        }
        for _, row in grouped.iterrows()
    ]
    return {"titles": titles}


CORRELATION_FEATURES = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "FarePerPerson",
    "IsAlone",
]


def build_correlation_metrics(df: pd.DataFrame) -> dict:
    """Return Pearson and Spearman correlations of numeric features with survival."""
    engineered = add_engineered_features(df)
    working = pd.DataFrame(
        {
            feature: pd.to_numeric(engineered[feature], errors="coerce")
            for feature in CORRELATION_FEATURES
        }
    )
    working["Survived"] = engineered["Survived"].astype(float)
    pearson = working[CORRELATION_FEATURES + ["Survived"]].corr(method="pearson")[
        "Survived"
    ]
    spearman = working[CORRELATION_FEATURES + ["Survived"]].corr(method="spearman")[
        "Survived"
    ]
    return {
        "correlations": {
            "pearson": {
                feature: _round_or_none(pearson[feature])
                for feature in CORRELATION_FEATURES
            },
            "spearman": {
                feature: _round_or_none(spearman[feature])
                for feature in CORRELATION_FEATURES
            },
        }
    }


def write_titles_correlations_report(metrics: dict) -> None:
    """Write the titles and correlations Markdown report."""
    titles = metrics["titles"]
    lines = [
        "# Titles and Correlations",
        "",
        "Source: `passengerdetails.csv`, computed by `analysis/eda.py`.",
        "",
        "## Normalised titles",
        "",
        "Titles are parsed from `Name`; `Mlle`/`Ms` map to `Miss`, `Mme` maps to "
        "`Mrs`, and all other uncommon or unparsable titles map to `Rare`.",
        "",
    ]
    lines.extend(
        _md_table(
            ["Title", "Passengers", "Survived", "Survival rate"],
            [
                [
                    row["title"],
                    row["count"],
                    row["survived"],
                    _fmt_pct(row["survival_rate"]),
                ]
                for row in titles
            ],
        )
    )
    top_title = max(titles, key=lambda row: row["survival_rate"])
    low_title = min(titles, key=lambda row: row["survival_rate"])
    lines.extend(
        [
            "",
            f"The highest title survival rate is {top_title['title']} "
            f"({_fmt_pct(top_title['survival_rate'])}, "
            f"{top_title['survived']}/{top_title['count']}) and the lowest is "
            f"{low_title['title']} ({_fmt_pct(low_title['survival_rate'])}, "
            f"{low_title['survived']}/{low_title['count']}). Title is largely a "
            "refinement of sex and age (for example `Master` identifies boys).",
            "",
            "## Correlations with survival",
            "",
            "Pearson and Spearman correlations of numeric and engineered features "
            "with the binary `Survived` target. `Pclass` is treated as an ordinal "
            "number (1, 2, 3), so a negative correlation means lower-numbered "
            "(higher) classes are associated with survival.",
            "",
        ]
    )
    pearson = metrics["correlations"]["pearson"]
    spearman = metrics["correlations"]["spearman"]
    lines.extend(
        _md_table(
            ["Feature", "Pearson r", "Spearman rho"],
            [
                [feature, f"{pearson[feature]:.4f}", f"{spearman[feature]:.4f}"]
                for feature in CORRELATION_FEATURES
            ],
        )
    )
    strongest_pos = max(CORRELATION_FEATURES, key=lambda feature: pearson[feature])
    strongest_neg = min(CORRELATION_FEATURES, key=lambda feature: pearson[feature])
    lines.extend(
        [
            "",
            f"The strongest positive Pearson correlation is with "
            f"`{strongest_pos}` (r = {pearson[strongest_pos]:.4f}); the strongest "
            f"negative correlation is with `{strongest_neg}` "
            f"(r = {pearson[strongest_neg]:.4f}). Age correlations use the "
            f"{metrics['age_summary']['known_age_passengers']} passengers with a "
            f"recorded age (pairwise complete); the other correlations use all "
            f"{metrics['dataset']['rows']} rows.",
            "",
        ]
    )
    _write_text(REPORTS_DIR / "eda_titles_correlations.md", "\n".join(lines))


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
    metrics.update(build_fare_metrics(df))
    metrics.update(build_title_metrics(df))
    metrics.update(build_correlation_metrics(df))
    write_overview_report(metrics)
    write_sex_report(metrics)
    write_class_report(metrics)
    write_age_family_report(metrics)
    write_embarkation_fare_report(metrics)
    write_titles_correlations_report(metrics)
    _write_json(REPORTS_DIR / "eda_metrics.json", metrics)
    print(f"EDA reports written for {metrics['dataset']['rows']} passengers")


if __name__ == "__main__":
    main()
