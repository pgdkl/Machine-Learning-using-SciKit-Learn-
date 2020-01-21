"""Integrity tests for the bundled dataset and original repository files."""

import json
from pathlib import Path

import pandas as pd

from titanic.data import DATA_PATH, EXPECTED_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_bundled_csv_has_891_data_rows():
    frame = pd.read_csv(DATA_PATH)
    assert len(frame) == 891
    assert list(frame.columns) == EXPECTED_COLUMNS
    lines = [
        line
        for line in DATA_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 892


def test_bundled_csv_survival_facts():
    frame = pd.read_csv(DATA_PATH)
    assert int(frame["Survived"].sum()) == 342
    assert int((frame["Survived"] == 0).sum()) == 549
    assert frame["Sex"].value_counts().to_dict() == {"male": 577, "female": 314}
    assert frame["Pclass"].value_counts().sort_index().to_dict() == {
        1: 216,
        2: 184,
        3: 491,
    }
    assert int(frame["Age"].isna().sum()) == 177
    assert int(frame["Cabin"].isna().sum()) == 687
    assert int(frame["Embarked"].isna().sum()) == 2


def test_original_notebook_is_valid_json_with_50_cells():
    notebook_path = REPO_ROOT / "CS2500Project.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) == 50


def test_original_repository_files_present():
    for name in ("passengerdetails.csv", "CS2500Project.ipynb", "README.md"):
        path = REPO_ROOT / name
        assert path.is_file(), f"missing {name}"
        assert path.stat().st_size > 0
