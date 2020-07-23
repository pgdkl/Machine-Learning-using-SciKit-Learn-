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


def test_compare_command_prints_table(monkeypatch, capsys):
    calls = {}
    real_compare = cli.compare_models

    def spy(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=None,
        cv=5,
        random_state=42,
    ):
        calls["cv"] = cv
        calls["rows"] = (len(X_train), len(X_test))
        return real_compare(
            X_train,
            y_train,
            X_test,
            y_test,
            model_names=["logistic_regression", "decision_tree"],
            cv=2,
            random_state=random_state,
        )

    monkeypatch.setattr(cli, "compare_models", spy)
    exit_code = cli.main(["compare", "--cv", "2", "--random-state", "7"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert calls["cv"] == 2
    assert calls["rows"] == (712, 179)
    output = captured.out
    assert "Model" in output
    assert "Accuracy" in output
    assert "F1" in output
    assert "CV Acc" in output
    assert "Fit(s)" in output
    assert "Logistic Regression" in output or "Decision Tree" in output
    lines = [line for line in output.strip().splitlines() if line.strip()]
    assert len(lines) == 3


@pytest.fixture
def fast_compare(monkeypatch):
    real_compare = cli.compare_models

    def limited_compare(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=None,
        cv=5,
        random_state=42,
    ):
        return real_compare(
            X_train,
            y_train,
            X_test,
            y_test,
            model_names=["logistic_regression", "decision_tree", "gaussian_nb"],
            cv=2,
            random_state=random_state,
        )

    monkeypatch.setattr(cli, "compare_models", limited_compare)
    return limited_compare


def test_compare_command_writes_json_and_markdown(tmp_path, fast_compare, capsys):
    json_path = tmp_path / "out" / "comparison.json"
    markdown_path = tmp_path / "out" / "comparison.md"
    exit_code = cli.main(
        [
            "compare",
            "--cv",
            "2",
            "--output",
            str(json_path),
            "--markdown",
            str(markdown_path),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert json_path.is_file()
    assert markdown_path.is_file()
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(rows) == 3
    assert {"model", "label", "accuracy", "f1", "confusion", "cv_mean"} <= set(rows[0])
    markdown = markdown_path.read_text(encoding="utf-8")
    assert markdown.startswith("| Model | Accuracy |")
    assert "Gaussian Naive Bayes" in markdown
    assert "Saved comparison:" in captured.out


def test_compare_command_markdown_only_creates_json(tmp_path, fast_compare, capsys):
    markdown_path = tmp_path / "only" / "comparison.md"
    exit_code = cli.main(["compare", "--cv", "2", "--markdown", str(markdown_path)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert markdown_path.is_file()
    assert (tmp_path / "only" / "comparison.json").is_file()
    assert "Saved comparison:" in captured.out


def test_train_command_writes_model(tmp_path, capsys):
    model_path = tmp_path / "artifacts" / "model.joblib"
    exit_code = cli.main(
        [
            "train",
            "--model",
            "logistic_regression",
            "--output",
            str(model_path),
            "--random-state",
            "42",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert model_path.is_file()
    assert "Logistic Regression" in captured.out
    assert "Training rows: 891" in captured.out
    assert str(model_path) in captured.out
    pipeline = load_model(model_path)
    sample = prepare_passenger(EXAMPLE_PASSENGERS[0])
    assert pipeline.predict(sample).shape == (1,)


def test_train_command_default_model_path(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    exit_code = cli.main(["train"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Random Forest" in captured.out
    assert "891" in captured.out
    default_path = tmp_path / "models" / "titanic_model.joblib"
    assert default_path.is_file()
    assert load_model(default_path).predict(
        prepare_passenger(EXAMPLE_PASSENGERS[0])
    ).shape == (1,)
