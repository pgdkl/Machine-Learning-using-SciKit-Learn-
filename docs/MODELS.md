# Models

`src/titanic/models.py` is the single model registry used by the CLI, the analysis scripts, the notebooks and the tests. It provides:

- `MODEL_NAMES` — the eight registered keys, in canonical display order.
- `MODEL_LABELS` / `get_model_label(name)` — human-readable names; unknown names raise `UnknownModelError`.
- `build_model(name, random_state=42, **overrides)` — returns a new, unfitted scikit-learn estimator with project defaults. Any constructor keyword can be overridden, e.g. `build_model("random_forest", n_estimators=50)`; invalid override keys raise `TypeError` from the estimator.
- `PARAM_GRIDS` — default `GridSearchCV` grids keyed as `model__<parameter>` for use with `build_pipeline()`.

`random_state` is passed to every estimator that accepts one so runs are repeatable.

## Registered models and defaults

| Registry name | Label | Estimator and default hyperparameters | Typical role |
| ------------- | ----- | ------------------------------------- | ------------ |
| `logistic_regression` | Logistic Regression | `LogisticRegression(max_iter=1000, random_state=42)` | Strong, fast, interpretable linear baseline; the default for `evaluate`. |
| `linear_svc` | Linear SVM | `LinearSVC(max_iter=10000, random_state=42)` | Linear max-margin classifier; the direct descendant of the original 2018 notebook model. |
| `svc_rbf` | RBF SVM | `SVC(kernel="rbf", probability=True, random_state=42)` | Non-linear kernel SVM; captures smooth interactions on scaled features. |
| `decision_tree` | Decision Tree | `DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)` | Simple non-linear model with shallow depth and leaf minimum to limit overfitting; useful for explaining splits. |
| `random_forest` | Random Forest | `RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=3, random_state=42, n_jobs=-1)` | Bagged tree ensemble; the default for `train` and `predict`, and for final saved models. |
| `gradient_boosting` | Gradient Boosting | `GradientBoostingClassifier(random_state=42)` | Boosted shallow trees with scikit-learn defaults; usually accurate but slower to fit. |
| `knn` | K-Nearest Neighbours | `KNeighborsClassifier(n_neighbors=7)` | Distance-based non-parametric baseline that relies on standardised features. |
| `gaussian_nb` | Gaussian Naive Bayes | `GaussianNB()` | Very fast probabilistic baseline assuming independent Gaussian features. |

The defaults were chosen for speed and reasonable accuracy on an 891-row dataset, not through an exhaustive search.

## Hyperparameter grids (`PARAM_GRIDS`)

Grids refer to the pipeline's final step (`model`), so they work directly with `GridSearchCV(build_pipeline(build_model(name)), PARAM_GRIDS[name], ...)`.

| Model | Grid |
| ----- | ---- |
| `logistic_regression` | `model__C`: `[0.1, 1.0, 10.0]` |
| `linear_svc` | `model__C`: `[0.01, 0.1, 1.0]` |
| `svc_rbf` | `model__C`: `[0.5, 1.0, 5.0]`; `model__gamma`: `["scale", 0.05]` |
| `decision_tree` | `model__max_depth`: `[3, 5, 7, None]` |
| `random_forest` | `model__n_estimators`: `[100, 200]`; `model__max_depth`: `[6, 10]` |
| `gradient_boosting` | `model__n_estimators`: `[50, 100]`; `model__learning_rate`: `[0.05, 0.1]` |
| `knn` | `model__n_neighbors`: `[3, 5, 7, 9, 11]` |
| `gaussian_nb` | `{}` (empty — no hyperparameters are tuned; `GridSearchCV` with this grid simply evaluates the default model) |

Grid sizes are deliberately small (each non-empty grid has 3–6 candidate combinations: 3 for logistic regression and linear SVM, 6 for RBF SVM, 4 each for decision tree, random forest and gradient boosting, and 5 for KNN; `gaussian_nb` has none) so tuning stays fast and reproducible on CPU. The grids are validated in `tests/test_models.py` against each estimator's `get_params()`.

## Where each model is used

- **CLI `evaluate`** — any registered name via `--model`; default `logistic_regression`.
- **CLI `compare`** / `compare_models()` — all eight models by default.
- **CLI `train`** / `predict` (`train_final_model`) — configurable via `--model`; default `random_forest`.
- **Analysis scripts** — the full registry for model comparison, tuning, feature importance, ablation, learning curves and example predictions (see [EXPERIMENTS.md](EXPERIMENTS.md)).
- **Saved models** — `python -m titanic.cli train --model random_forest --output models/titanic_model.joblib` stores the complete fitted pipeline (feature engineering + preprocessing + estimator) so prediction needs only raw passenger fields.

## Notes on scores and probabilities

- **`predict_scores()` prefers `predict_proba(X)[:, 1]`**, falls back to `decision_function(X)` and otherwise returns `None`. ROC AUC is computed from these scores.
- **Linear SVM has no `predict_proba`.** `LinearSVC` exposes `decision_function` (signed distance from the separating hyperplane), which serves as the ranking score for ROC AUC. `predict_passenger()` therefore returns `"probability": null` for `linear_svc`, because a raw hyperplane distance is not a calibrated probability. The same applies to predictions if a fitted estimator exposes neither method.
- **RBF SVM probability estimates.** `svc_rbf` is built with `probability=True`, so it has `predict_proba`. Internally scikit-learn uses Platt scaling fitted by an extra internal 5-fold CV, which makes it slower and slightly stochastic (seeded by `random_state=42`). Its probabilities are approximate, not perfectly calibrated — this is an SVM calibration limitation, not a bug.
- **RBF SVM `probability` deprecation warning.** In scikit-learn 1.10, `SVC(probability=True)` emits a `FutureWarning` saying the `probability` parameter was deprecated and suggests `CalibratedClassifierCV(SVC(), ensemble=False)`. The project pins `scikit-learn>=1.2` and currently keeps `probability=True` for compatibility with the 2020-era code and tests; the warning is harmless, and migrating to `CalibratedClassifierCV` is on the [ROADMAP.md](ROADMAP.md).
- **Gaussian Naive Bayes probabilities are not calibrated** either (they assume conditionally independent Gaussian features), so they are useful for ranking but should not be read as exact survival chances.
- **Fit times vary by machine.** Tree ensembles (`random_forest`, `gradient_boosting`) are the slowest to fit; logistic regression, linear SVM, KNN and Gaussian Naive Bayes fit in milliseconds on 891 rows. `compare_models()` records `fit_seconds` for each model; the comparison table prints CV accuracy on the training split only.

## Adding or changing a model

1. Add the estimator import and construction branch in `build_model()`.
2. Add its name to `MODEL_NAMES`, a label to `MODEL_LABELS`, and a grid (possibly `{}`) to `PARAM_GRIDS`.
3. Update `tests/test_models.py` expectations and the docs tables here and in the README.
4. Re-run the tests and regenerate the reports under `reports/` so reported numbers stay in sync.

## Related documentation

- [EVALUATION.md](EVALUATION.md) — metrics and comparison protocol
- [FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md) — the shared preprocessing pipeline
- [EXPERIMENTS.md](EXPERIMENTS.md) — tuning and comparison results
- [GLOSSARY.md](GLOSSARY.md) — ML terminology
