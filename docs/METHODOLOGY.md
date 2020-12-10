# Methodology

This document explains how the project frames the Titanic problem, splits data, preprocesses features, evaluates models and keeps results reproducible.

## Problem framing

- **Task:** binary classification. Each row describes one passenger; the target `Survived` is `1` (survived) or `0` (did not survive). The positive class for all metrics is `1` = survived.
- **Inputs:** the ten raw feature columns in `RAW_FEATURES`, transformed inside the model pipeline (see [FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md)).
- **Outputs:** a hard label (`survived` / `did_not_survive`) and, when the estimator supports it, a score or probability for the positive class.
- **Goal:** a clean, reproducible educational baseline and a comparison of standard classifiers — not a deployable risk model. The dataset is historical and observational, so results are associative, not causal (see [LIMITATIONS_AND_ETHICS.md](LIMITATIONS_AND_ETHICS.md)).

## Data loading and validation

`load_data()` reads `passengerdetails.csv` with pandas, strips column-name whitespace and calls `validate_schema()`, which requires a non-empty DataFrame containing all twelve `EXPECTED_COLUMNS` (`PassengerId` plus `Survived` plus the ten features). Invalid input raises `DataValidationError` with the missing column names. `split_features_target(df)` returns `X` (default `RAW_FEATURES`) and `y` (`Survived` as int). The CSV is never modified.

## Train/test split

`make_train_test_split(X, y, test_size=0.2, random_state=42, stratify=True)` wraps `sklearn.model_selection.train_test_split`:

| Setting | Default | Rationale |
| ------- | ------- | --------- |
| Test size | `0.2` (20%: 179 test passengers, 712 train with the default seed) | Leaves enough held-out rows for meaningful test metrics while keeping 80% to train. |
| `random_state` | `42` | Makes the split identical on every run and every machine. |
| `stratify` | `True` on `y` | Preserves the ~38% survived / ~62% died ratio in both train and test sets. Without stratification, small test sets could drift noticeably in class balance. |

The split happens **before** any fitting. No preprocessing statistics are computed on the full dataset before splitting in model fitting or evaluation; the only whole-dataset fits are the explicitly labelled final models refit on all 891 rows for saving and example predictions (`train_final_model`), which are not reported as held-out scores.

## Preprocessing inside pipelines

Every model is wrapped by `build_pipeline(model)`, a scikit-learn `Pipeline` with three steps:

1. `features` — `FunctionTransformer(add_engineered_features)` creates `Title`, `FamilySize`, `IsAlone` and `FarePerPerson`. This step is stateless.
2. `preprocess` — a `ColumnTransformer` that median-imputes and standardises numeric features, and mode-imputes and one-hot encodes categorical features. This step is **stateful**: it learns medians, the modal category, means/standard deviations and category levels during `.fit()`.
3. `model` — a cloned estimator.

Because steps 2 and 3 are fitted only on the rows passed to `pipeline.fit()`, the following are guaranteed:

- **No test-set leakage:** the imputer medians, scaler statistics and encoder categories come from the training split only; the test split is only transformed with `.predict()` / `.score()`.
- **No CV leakage:** in cross-validation, `cross_val_score` refits the entire pipeline (including preprocessing) on each training fold and evaluates on the held-out fold.
- **No in-place estimator reuse:** `build_pipeline()` clones the estimator, so passing the same model object twice never shares fitted state.

The 2018 notebook imputed `Age` before splitting and label-encoded `Sex` by hand; the package moved these steps inside the pipeline to fix that subtle leakage and keep training and prediction identical.

## Cross-validation

`cross_validate_pipeline(model, X, y, cv=5, random_state=42)` runs **stratified 5-fold cross-validation** using `StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)` and `cross_val_score(..., scoring="accuracy")` on the supplied `X` and `y`.

- **Within `compare_models()` and `train_and_evaluate()`**, CV is run on the **training split only** (`X_train`, `y_train`), never on the test split. The reported `cv_mean` / `cv_std` summarise accuracy across the five folds (population standard deviation, rounded to 4 decimals).
- **Tuning and experiments** may cross-validate over the full dataset where explicitly described (e.g. learning curves or repeated experiments that report CV on all rows); in those cases the protocol is stated with the experiment and the held-out test split is reported separately whenever test metrics are quoted.
- `cv` must be at least 2 for `cross_validate_pipeline()`; in `compare_models()` and `train_and_evaluate()`, a `cv` below 2 skips CV and leaves `cv_mean`/`cv_std` as `None`.
- Stratification plus shuffling with a fixed seed means fold membership is reproducible and each fold keeps the class ratio.

## Metrics

`evaluate_predictions(y_true, y_pred, y_score=None)` computes, for positive class `1` (survived) and rounding to 4 decimals:

| Metric | Definition | Why it is reported |
| ------ | ---------- | ------------------ |
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` | Overall fraction correct; intuitive, but optimistic-looking on an imbalanced target (~62% died, so always predicting "died" scores ~61.6% accuracy). |
| Precision | `TP / (TP + FP)` | Of passengers predicted to survive, how many actually did. |
| Recall | `TP / (TP + FN)` | Of passengers who actually survived, how many the model found. |
| F1 | harmonic mean of precision and recall | Single balanced summary of the positive class; the primary sort key for model comparison. |
| ROC AUC | area under the TPR-vs-FPR curve over all score thresholds | Threshold-free ranking quality. Uses `predict_proba(X)[:, 1]` when available, else `decision_function(X)`, else `None`. |
| Confusion matrix | counts `tn`, `fp`, `fn`, `tp` | Shows the kinds of errors behind the aggregate numbers. |

Zero division in precision/recall/F1 yields `0` (`zero_division=0`). ROC AUC is `None` when no score is available or only one class is present in `y_true`. Detailed metric definitions and worked Titanic examples are in [EVALUATION.md](EVALUATION.md).

## Model comparison protocol

`compare_models(X_train, y_train, X_test, y_test, model_names=None, cv=5, random_state=42)` (CLI: `compare`) evaluates the eight registered models under identical conditions:

1. Build a fresh `build_pipeline(build_model(name, random_state=random_state))` for each model.
2. Fit on `X_train`/`y_train` and time the fit with `time.perf_counter()` (`fit_seconds`).
3. Evaluate once on the held-out `X_test`/`y_test` (accuracy, precision, recall, F1, ROC AUC, confusion counts).
4. Cross-validate the model on the training split with `StratifiedKFold(5, shuffle=True, random_state=42)` for `cv_mean`/`cv_std`.
5. Sort rows by **F1 descending, then accuracy descending, then model name ascending**, so ties are deterministic.
6. Return one dictionary per model with keys `model`, `label`, `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `confusion`, `cv_mean`, `cv_std`, `fit_seconds`. The CLI can save these rows as JSON and Markdown via `save_comparison()`.

All eight models see the same split, same engineered features, same preprocessing recipe and same seed, so differences reflect the estimators rather than data preparation.

## Hyperparameter tuning

`PARAM_GRIDS` in `src/titanic/models.py` provide small grids for `GridSearchCV` over the pipeline. Tuning in the analysis scripts uses `StratifiedKFold(5, shuffle=True, random_state=42)` and selects hyperparameters by **cross-validation accuracy on the training data**. The held-out test set is used only to report final performance of the selected configuration — it is never the selection criterion. Best parameters and CV scores from tuning are written to `reports/` (see [EXPERIMENTS.md](EXPERIMENTS.md)).

## Reproducibility

- **Fixed seeds everywhere:** `random_state=42` for the train/test split, `StratifiedKFold`, `build_model()`, `train_final_model()`, `train_and_evaluate()` and `compare_models()`. Analysis scripts pass explicit seeds too.
- **Deterministic ordering:** `MODEL_NAMES` order, sorted comparison rows and stable report tables.
- **Exact dependency bounds** in `requirements.txt` / `requirements-dev.txt` (`pandas>=1.5`, `numpy>=1.23`, `scikit-learn>=1.2`, `joblib>=1.2`; dev: `pytest>=7.0`, `nbformat>=5.0`) and project metadata in `pyproject.toml`. The verification environment used scikit-learn 1.10.0, pandas 3.1.2 and numpy 2.5.5; exact floating-point fit times and the third decimal of some scores can vary slightly across versions and machines.
- **Untouched raw data:** `passengerdetails.csv` and `CS2500Project.ipynb` are preserved exactly and guarded by `tests/test_dataset.py`.
- **Regenerable reports:** every number quoted in the README and docs comes from a report under `reports/` produced by a script under `analysis/`; running the scripts again reproduces them (up to timing noise).

## What this methodology deliberately does not do

- No hyperparameter tuning using the test set.
- No target encoding, external data or semi-supervised tricks on the test split.
- No causal modelling: coefficients and importances describe associations in an observational historical dataset, not the effect of changing a passenger's sex, class or fare.
- No claims of real-world or medical applicability.

## Related documentation

- [EVALUATION.md](EVALUATION.md) — metric definitions and interpretation
- [FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md) — pipeline details
- [EXPERIMENTS.md](EXPERIMENTS.md) — tuning, ablation and learning-curve protocol
- [LIMITATIONS_AND_ETHICS.md](LIMITATIONS_AND_ETHICS.md) — responsible-use caveats
