"""Tests for titanic.cli."""

import json

import pytest

import titanic.cli as cli
from titanic import __version__
from titanic.predict import EXAMPLE_PASSENGERS, load_model, prepare_passenger


def test_overview_command(capsys):
    exit_code = cli.main(["overview"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    output = captured.out
    assert "Rows: 891" in output
    assert "Survived: 342" in output
    assert "Died: 549" in output
    assert "38.38%" in output
    assert "Age: 177" in output
    assert "Cabin: 687" in output
    assert "Embarked: 2" in output
    assert "male: 577" in output
    assert "female: 314" in output
    assert "S: 644" in output
    assert "Class counts:" in output
    assert "Sex counts:" in output
    assert "Embarked counts:" in output


def test_evaluate_command(capsys):
    exit_code = cli.main(["evaluate", "--model", "logistic_regression", "--cv", "3"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    output = captured.out
    assert "Logistic Regression" in output
    assert "Accuracy:" in output
    assert "Precision:" in output
    assert "Recall:" in output
    assert "F1:" in output
    assert "ROC AUC:" in output
    assert "Confusion matrix:" in output
    assert "Cross-validation accuracy:" in output
    assert "(3 folds)" in output


def test_evaluate_command_custom_options(capsys):
    exit_code = cli.main(
        [
            "evaluate",
            "--model",
            "decision_tree",
            "--test-size",
            "0.25",
            "--random-state",
            "7",
            "--cv",
            "2",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Decision Tree" in captured.out
    assert "(2 folds)" in captured.out
