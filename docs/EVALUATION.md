# Evaluation

This page defines every metric the package reports, explains how cross-validation and model comparison work, and gives Titanic-specific examples of how to read the numbers.

## Positive class

`Survived = 1` ("survived") is the positive class everywhere. A **true positive (TP)** is a passenger who survived and was predicted to survive; a **false positive (FP)** is a passenger predicted to survive who actually died; a **false negative (FN)** is a survivor predicted to have died; a **true negative (TN)** is a passenger who died and was predicted to die.

## Metric definitions

All package metrics are implemented in `src/titanic/evaluate.py` and rounded to 4 decimals.

| Metric | Formula | Range | Intuition |
| ------ | ------- | ----- | --------- |
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` | 0–1 | Share of all passengers classified correctly. |
| Precision | `TP / (TP + FP)` | 0–1 | When the model says "survived", how often it is right. |
| Recall (sensitivity) | `TP / (TP + FN)` | 0–1 | Of all actual survivors, what share the model catches. |
| F1 score | `2 * precision * recall / (precision + recall)` | 0–1 | Harmonic mean of precision and recall; rewards models that are good at both. |
| ROC AUC | area under the receiver operating characteristic curve (true positive rate vs. false positive rate across thresholds) | 0.5 (random) – 1.0 (perfect) | How well the model **ranks** survivors above non-survivors regardless of any single decision threshold. |
| Confusion matrix | counts `tn`, `fp`, `fn`, `tp` | non-negative integers | Breakdown of errors behind the four rates. |

If precision or recall would divide by zero (no positive predictions, or no actual positives), the value is set to `0` (`zero_division=0`). ROC AUC is `None` when no continuous score is supplied or `y_true` contains only one class.

### How ROC AUC gets its score

`predict_scores()` returns:

1. `predict_proba(X)[:, 1]` — estimated probability of survival — if the estimator provides `predict_proba`;
2. otherwise `decision_function(X)` — signed distance from the decision boundary — e.g. for `LinearSVC`;
3. otherwise `None`, in which case ROC AUC is reported as `N/A`.

`LinearSVC` has no `predict_proba`, so its ROC AUC uses hyperplane distances. Those distances rank passengers well but are not probabilities; `predict_passenger()` accordingly returns `"probability": null` for `linear_svc`.

## Reading metrics on an imbalanced target

Only **38.38%** of passengers survived (342 of 891); **61.62%** died (549). A trivial model that always predicts "did not survive" would score:

- **Accuracy:** 61.62% (0.6162)
- **Recall on survivors:** 0.0000 (it never predicts survival)
- **Precision:** 0 by convention (no positive predictions)
- **F1:** 0.0000

So an accuracy in the low 80s is meaningfully better than the majority-class baseline, but accuracy alone cannot tell whether a model is finding survivors or mostly predicting deaths. Precision, recall and F1 focus on the positive (survived) class, and ROC AUC evaluates ranking across all thresholds. For example, a model with high accuracy but recall around 0.64–0.70 is missing roughly a third of actual survivors; a model with lower accuracy but recall near 0.80 catches more survivors at the cost of more false alarms.

### Worked example: the 2018 notebook's single LinearSVC model

With the default `test_size=0.2`, `random_state=42` and stratification, the test split has 179 passengers (69 survived, 110 died) and the training split has 712. Take the logistic regression result on that split, with confusion counts `TN=98, FP=12, FN=17, TP=52`:

- Accuracy = (98 + 52) / 179 = 150 / 179 ≈ 0.8380
- Precision = 52 / (52 + 12) = 52 / 64 ≈ 0.8125
- Recall = 52 / (52 + 17) = 52 / 69 ≈ 0.7536
- F1 = 2 × 0.8125 × 0.7536 / (0.8125 + 0.7536) ≈ 0.7820

Of the 69 actual survivors the model caught 52 (17 missed), and of 64 "survived" predictions 52 were correct (12 false alarms). Accuracy, precision, recall and F1 all come from the same four counts. Current numbers for every model are in `reports/model_comparison.md` and `reports/key_findings.md` (see [EXPERIMENTS.md](EXPERIMENTS.md)); exact values can shift slightly with scikit-learn versions.

## Confusion matrix layout

`evaluate_predictions()` returns `confusion` as `{"tn": int, "fp": int, "fn": int, "tp": int}`. `format_metrics()` prints it as:

```
Confusion matrix:
  TN: <tn>  FP: <fp>
  FN: <fn>  TP: <tp>
```

`fn` (missed survivors) and `fp` (false alarms) are different kinds of mistakes; which matters more depends on the use case, which is why threshold choice (see [ROADMAP.md](ROADMAP.md)) is left explicit rather than hidden.

## Cross-validation

`cross_validate_pipeline(model, X, y, cv=5, random_state=42)` uses `StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)` with `cross_val_score(..., scoring="accuracy")`.

- Each fold trains a fresh pipeline on `(k-1)/k` of the rows and scores accuracy on the remaining fold, so preprocessing is refitted inside every fold.
- Returns `{"scores": [...], "mean": float, "std": float}`, with mean and (population) standard deviation rounded to 4 decimals.
- `cv` must be `>= 2`; otherwise a `ValueError` is raised.
- The spread across folds (`cv_std`, typically around 0.01–0.03 on this dataset) is a useful sanity check: a model that is only good on one lucky split will show a high standard deviation.

## Model comparison

`compare_models()` (CLI `compare`) runs every requested model through the same stratified train/test split and the same 5-fold stratified CV on the training split. Each row contains:

`model`, `label`, `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `confusion`, `cv_mean`, `cv_std`, `fit_seconds`.

**Sorting:** rows are ordered by **F1 descending**, then **accuracy descending**, then **registered model name ascending** (e.g. `logistic_regression` before `random_forest`). F1 is the primary key because it balances precision and recall on the minority (survived) class. The comparison table prints `Model`, `Accuracy`, `Precision`, `Recall`, `F1`, `ROC AUC`, `CV Acc` (the CV mean) and `Fit(s)`; `format_comparison_table()` preserves whatever order it is given, while `save_comparison()` writes the rows as JSON and optionally as a Markdown table.

Small differences (a few thousandths in accuracy or F1) are within the noise of a 179-row test set — one passenger more or less is about 0.56 percentage points of accuracy — so models with near-identical scores should be treated as comparable rather than definitively ranked.

## Interpreting results responsibly

- A model's accuracy, coefficients or feature importances describe **associations in a historical dataset of 891 passengers**, not causal effects. Changing a feature value in a hypothetical passenger does not mean that intervention would have changed a real person's fate.
- Metrics on the built-in test split are optimistic for "real" deployment because the split and models were explored repeatedly by the project authors. CV helps, but the data are small; see [LIMITATIONS_AND_ETHICS.md](LIMITATIONS_AND_ETHICS.md).
- Do not use these models or numbers for medical, insurance, safety or other real-world decisions.

## Related documentation

- [METHODOLOGY.md](METHODOLOGY.md) — split, CV and comparison protocol
- [EXPERIMENTS.md](EXPERIMENTS.md) — recorded comparison, tuning and ablation results
- [GLOSSARY.md](GLOSSARY.md) — short definitions of the terms used here
