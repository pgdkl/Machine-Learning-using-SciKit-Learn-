"""Tests for titanic.evaluate."""

import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score as sklearn_roc_auc_score

from titanic.evaluate import (
    compare_models,
    cross_validate_pipeline,
    evaluate_model,
    evaluate_predictions,
    format_comparison_table,
    format_metrics,
    predict_scores,
    save_comparison,
)
from titanic.features import build_pipeline
from titanic.models import UnknownModelError, build_model, get_model_label


def test_evaluate_predictions_perfect():
    metrics = evaluate_predictions(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        [0.05, 0.2, 0.8, 0.95],
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["confusion"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "confusion",
    }


def test_evaluate_predictions_imperfect():
    y_true = [0, 0, 1, 1, 0, 1]
    y_pred = [0, 1, 1, 0, 0, 1]
    y_score = [0.1, 0.65, 0.7, 0.4, 0.2, 0.9]
    metrics = evaluate_predictions(y_true, y_pred, y_score)
    assert metrics["accuracy"] == 0.6667
    assert metrics["precision"] == 0.6667
    assert metrics["recall"] == 0.6667
    assert metrics["f1"] == 0.6667
    assert metrics["confusion"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    expected_auc = round(float(sklearn_roc_auc_score(y_true, y_score)), 4)
    assert metrics["roc_auc"] == pytest.approx(expected_auc)


def test_evaluate_predictions_without_scores():
    metrics = evaluate_predictions([0, 1, 0, 1], [0, 1, 1, 1])
    assert metrics["roc_auc"] is None
    assert metrics["accuracy"] == 0.75
    assert metrics["confusion"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}


def test_evaluate_predictions_undefined_roc_auc_single_class():
    metrics = evaluate_predictions([0, 0, 0], [0, 0, 0], y_score=[0.1, 0.2, 0.3])
    assert metrics["roc_auc"] is None
    assert metrics["accuracy"] == 1.0


def test_evaluate_predictions_zero_division_is_zero():
    metrics = evaluate_predictions([0, 0, 1, 1], [0, 1, 0, 1])
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5

    no_positive_pred = evaluate_predictions([0, 1, 1], [0, 0, 0])
    assert no_positive_pred["precision"] == 0.0
    assert no_positive_pred["recall"] == 0.0
    assert no_positive_pred["f1"] == 0.0
    assert no_positive_pred["confusion"] == {"tn": 1, "fp": 0, "fn": 2, "tp": 0}


class _ProbaOnly:
    def predict_proba(self, X):
        positive = np.linspace(0.4, 0.1, len(X))
        negative = np.linspace(0.6, 0.9, len(X))
        return np.column_stack([negative, positive])


class _DecisionOnly:
    def decision_function(self, X):
        return np.linspace(-1.0, 1.0, len(X))


class _PredictOnly:
    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def test_predict_scores_prefers_predict_proba():
    scores = predict_scores(_ProbaOnly(), np.zeros((3, 2)))
    assert isinstance(scores, np.ndarray)
    assert scores.tolist() == pytest.approx([0.4, 0.25, 0.1])


def test_predict_scores_falls_back_to_decision_function():
    scores = predict_scores(_DecisionOnly(), np.zeros((5, 1)))
    assert scores.tolist() == pytest.approx([-1.0, -0.5, 0.0, 0.5, 1.0])


def test_predict_scores_returns_none_without_scores():
    assert predict_scores(_PredictOnly(), np.zeros((2, 1))) is None


def test_predict_scores_on_fitted_pipelines(small_split):
    X_train, X_test, y_train, y_test = small_split
    logistic = build_pipeline(build_model("logistic_regression"))
    logistic.fit(X_train, y_train)
    proba = predict_scores(logistic, X_test)
    assert proba.shape == (len(X_test),)
    assert ((proba >= 0) & (proba <= 1)).all()

    linear = build_pipeline(build_model("linear_svc"))
    linear.fit(X_train, y_train)
    decision = predict_scores(linear, X_test)
    assert decision.shape == (len(X_test),)
    assert np.isfinite(decision).all()


def test_evaluate_model_on_fitted_pipeline(small_split):
    X_train, X_test, y_train, y_test = small_split
    pipeline = build_pipeline(build_model("logistic_regression"))
    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test)
    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "confusion",
    }
    assert 0.75 <= metrics["accuracy"] <= 0.9
    assert metrics["roc_auc"] is not None
    assert 0.8 <= metrics["roc_auc"] <= 0.95
    confusion = metrics["confusion"]
    assert sum(confusion.values()) == len(y_test)
    assert confusion["tp"] + confusion["fn"] == int(y_test.sum())


def test_evaluate_model_linear_svc_uses_decision_function(small_split):
    X_train, X_test, y_train, y_test = small_split
    pipeline = build_pipeline(build_model("linear_svc"))
    pipeline.fit(X_train, y_train)
    metrics = evaluate_model(pipeline, X_test, y_test)
    assert metrics["accuracy"] > 0.75
    assert metrics["roc_auc"] is not None


def test_evaluate_model_predict_only_pipeline(small_split):
    X_train, X_test, y_train, y_test = small_split
    predictions = np.full(len(y_test), 1)

    class _FixedPipeline:
        def predict(self, X):
            return predictions

    metrics = evaluate_model(_FixedPipeline(), X_test, y_test)
    assert metrics["roc_auc"] is None
    assert metrics["accuracy"] == round(float(y_test.mean()), 4)
    assert metrics["confusion"]["tp"] == int(y_test.sum())
    assert metrics["confusion"]["fp"] == int((y_test == 0).sum())


def test_cross_validate_pipeline_returns_expected_summary(small_split):
    X_train, X_test, y_train, y_test = small_split
    result = cross_validate_pipeline(
        build_model("logistic_regression"),
        X_train,
        y_train,
        cv=3,
        random_state=42,
    )
    assert set(result) == {"scores", "mean", "std"}
    assert len(result["scores"]) == 3
    assert all(isinstance(score, float) for score in result["scores"])
    assert result["mean"] == pytest.approx(round(float(np.mean(result["scores"])), 4))
    assert result["std"] == pytest.approx(round(float(np.std(result["scores"])), 4))
    assert 0.75 < result["mean"] <= 1.0
    assert 0.0 <= result["std"] <= 0.1


def test_cross_validate_pipeline_is_deterministic(small_split):
    X_train, X_test, y_train, y_test = small_split
    first = cross_validate_pipeline(
        build_model("decision_tree"), X_train, y_train, cv=3, random_state=7
    )
    second = cross_validate_pipeline(
        build_model("decision_tree"), X_train, y_train, cv=3, random_state=7
    )
    assert first == second


def test_cross_validate_pipeline_accepts_model_name(small_split):
    X_train, X_test, y_train, y_test = small_split
    by_name = cross_validate_pipeline("gaussian_nb", X_train, y_train, cv=2)
    by_model = cross_validate_pipeline(build_model("gaussian_nb"), X_train, y_train, cv=2)
    assert by_name == by_model


def test_cross_validate_pipeline_rejects_invalid_cv(small_split):
    X_train, X_test, y_train, y_test = small_split
    with pytest.raises(ValueError):
        cross_validate_pipeline(
            build_model("logistic_regression"), X_train, y_train, cv=1
        )


FAST_MODELS = ["logistic_regression", "decision_tree", "gaussian_nb"]


@pytest.fixture(scope="module")
def comparison_rows(small_split):
    X_train, X_test, y_train, y_test = small_split
    return compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=FAST_MODELS,
        cv=2,
        random_state=42,
    )


def test_compare_models_returns_rows_for_requested_models(comparison_rows):
    assert len(comparison_rows) == len(FAST_MODELS)
    assert {row["model"] for row in comparison_rows} == set(FAST_MODELS)
    expected_keys = {
        "model",
        "label",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "confusion",
        "cv_mean",
        "cv_std",
        "fit_seconds",
    }
    for row in comparison_rows:
        assert set(row) == expected_keys
        assert row["label"] == get_model_label(row["model"])
        assert 0.7 <= row["accuracy"] <= 0.9
        assert 0.0 <= row["f1"] <= 1.0
        assert row["roc_auc"] is not None
        assert row["cv_mean"] is not None
        assert row["cv_std"] is not None
        assert row["fit_seconds"] >= 0.0
        assert sum(row["confusion"].values()) == 179


def test_compare_models_sorted_by_f1_accuracy_name(comparison_rows):
    keys = [(-row["f1"], -row["accuracy"], row["model"]) for row in comparison_rows]
    assert keys == sorted(keys)


def test_compare_models_cv_uses_training_rows_only(small_split, monkeypatch):
    X_train, X_test, y_train, y_test = small_split
    import titanic.evaluate as evaluate_module

    original = evaluate_module.cross_validate_pipeline
    seen = []

    def spy(model, X, y, cv=5, random_state=42):
        seen.append((len(X), len(y)))
        return original(model, X, y, cv=cv, random_state=random_state)

    monkeypatch.setattr(evaluate_module, "cross_validate_pipeline", spy)
    rows = compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=["gaussian_nb"],
        cv=2,
    )
    assert len(rows) == 1
    assert seen == [(len(X_train), len(y_train))]


def test_compare_models_skips_cv_when_disabled(small_split):
    X_train, X_test, y_train, y_test = small_split
    rows = compare_models(
        X_train,
        y_train,
        X_test,
        y_test,
        model_names=["gaussian_nb"],
        cv=1,
    )
    assert len(rows) == 1
    assert rows[0]["cv_mean"] is None
    assert rows[0]["cv_std"] is None


def test_compare_models_unknown_model_raises(small_split):
    X_train, X_test, y_train, y_test = small_split
    with pytest.raises(UnknownModelError):
        compare_models(
            X_train,
            y_train,
            X_test,
            y_test,
            model_names=["missing_model"],
            cv=2,
        )


def test_format_metrics_with_title():
    metrics = {
        "accuracy": 0.8123,
        "precision": 0.75,
        "recall": 0.7,
        "f1": 0.7241,
        "roc_auc": 0.85,
        "confusion": {"tn": 100, "fp": 12, "fn": 15, "tp": 30},
    }
    text = format_metrics(metrics, title="Logistic Regression")
    assert text.splitlines()[0] == "Logistic Regression"
    assert "Accuracy:  0.8123" in text
    assert "Precision: 0.7500" in text
    assert "Recall:    0.7000" in text
    assert "F1:        0.7241" in text
    assert "ROC AUC:   0.8500" in text
    assert "TN: 100" in text and "FP: 12" in text
    assert "FN: 15" in text and "TP: 30" in text


def test_format_metrics_handles_missing_roc_auc():
    metrics = {
        "accuracy": 0.5,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "roc_auc": None,
        "confusion": {"tn": 1, "fp": 0, "fn": 1, "tp": 0},
    }
    text = format_metrics(metrics)
    assert not text.startswith("None")
    assert "ROC AUC:   N/A" in text
    assert "Accuracy:  0.5000" in text


def test_format_comparison_table(comparison_rows):
    lines = format_comparison_table(comparison_rows).splitlines()
    assert len(lines) == len(comparison_rows) + 1
    header = lines[0]
    for column in (
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC AUC",
        "CV Acc",
        "Fit(s)",
    ):
        assert column in header
    for row, line in zip(comparison_rows, lines[1:]):
        assert line.startswith(row["label"])
        assert f"{row['f1']:.4f}" in line
        assert f"{row['cv_mean']:.4f}" in line


def test_format_comparison_table_preserves_given_order(comparison_rows):
    reversed_rows = list(reversed(comparison_rows))
    lines = format_comparison_table(reversed_rows).splitlines()
    labels = [row["label"] for row in reversed_rows]
    assert [line.split("  ")[0].strip() for line in lines[1:]] == labels


def test_format_comparison_table_handles_empty_and_missing_values():
    rows = [
        {
            "model": "dummy",
            "label": "Dummy",
            "accuracy": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "roc_auc": None,
            "cv_mean": None,
            "fit_seconds": 0.01,
        }
    ]
    table = format_comparison_table(rows)
    assert "N/A" in table
    assert "Dummy" in table
    assert format_comparison_table([]).splitlines()[0].startswith("Model")


def test_save_comparison_writes_json(tmp_path, comparison_rows):
    json_path = tmp_path / "nested" / "comparison.json"
    result = save_comparison(comparison_rows, json_path)
    assert result is None
    assert json_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded == comparison_rows
    assert not (tmp_path / "nested" / "comparison.md").exists()


def test_save_comparison_writes_markdown(tmp_path, comparison_rows):
    json_path = tmp_path / "out" / "comparison.json"
    markdown_path = tmp_path / "out" / "docs" / "comparison.md"
    save_comparison(comparison_rows, json_path, markdown_path)
    assert json_path.is_file()
    assert markdown_path.is_file()
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("| Model | Accuracy |")
    assert set(lines[1].replace("|", " ").split()) == {"---"}
    assert len(lines) == len(comparison_rows) + 2
    text = "\n".join(lines)
    for row in comparison_rows:
        assert f"| {row['label']} |" in text
        assert f"{row['accuracy']:.4f}" in text
    assert "N/A" not in text


def test_save_comparison_markdown_handles_missing_values(tmp_path):
    rows = [
        {
            "model": "dummy",
            "label": "Dummy",
            "accuracy": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "roc_auc": None,
            "cv_mean": None,
            "fit_seconds": 0.01,
        }
    ]
    json_path = tmp_path / "comparison.json"
    markdown_path = tmp_path / "comparison.md"
    save_comparison(rows, json_path, markdown_path)
    text = markdown_path.read_text(encoding="utf-8")
    assert "N/A" in text
    assert "| Dummy |" in text
