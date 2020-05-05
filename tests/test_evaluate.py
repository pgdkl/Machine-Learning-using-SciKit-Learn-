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
