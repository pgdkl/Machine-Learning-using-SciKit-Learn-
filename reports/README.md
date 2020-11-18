# Reports Index

All reports in this directory are generated from `passengerdetails.csv` by the
scripts under `analysis/`. Numbers are computed from the real dataset rather
than typed by hand, and outputs use fixed rounding and sorted JSON keys so reruns
produce stable diffs.

## Report files

| File | One-line description |
| --- | --- |
| [`eda_overview.md`](eda_overview.md) | Dataset shape, target balance, category counts and missing-value summary. |
| [`eda_survival_by_sex.md`](eda_survival_by_sex.md) | Survival counts and rates by sex. |
| [`eda_survival_by_class.md`](eda_survival_by_class.md) | Survival by passenger class plus the class-by-sex breakdown. |
| [`eda_age_family.md`](eda_age_family.md) | Age summary, age-band survival, family size and travelling-alone results. |
| [`eda_embarkation_fare.md`](eda_embarkation_fare.md) | Survival by embarkation port/class and fare distributions by class, outcome and fare band. |
| [`eda_titles_correlations.md`](eda_titles_correlations.md) | Normalised title survival and Pearson/Spearman correlations with survival. |
| [`eda_metrics.json`](eda_metrics.json) | Machine-readable consolidated EDA metrics covering all six topics. |
| [`model_comparison.md`](model_comparison.md) | Benchmark of all eight registered models with default hyperparameters (stratified 80/20 split and 5-fold CV). |
| [`model_comparison.json`](model_comparison.json) | Machine-readable model comparison metrics and confusion counts. |
| [`hyperparameter_tuning.md`](hyperparameter_tuning.md) | GridSearchCV results over `PARAM_GRIDS` (5-fold CV, accuracy scoring), holdout metrics and comparison with default hyperparameters. |
| [`hyperparameter_tuning.json`](hyperparameter_tuning.json) | Machine-readable best parameters, CV scores, holdout metrics and deltas from defaults. |
| [`feature_importance.md`](feature_importance.md) | Permutation importance study for the Random Forest model with transformed and raw-column views. |
| [`feature_importance.json`](feature_importance.json) | Machine-readable mean/std permutation importances and study configuration. |
| [`feature_ablation.md`](feature_ablation.md) | Feature-set ablation comparing the 4-feature baseline, full engineered pipeline and drop-one variants for logistic regression and random forest. |
| [`feature_ablation.json`](feature_ablation.json) | Machine-readable CV and holdout ablation metrics with deltas versus the full engineered pipeline. |
| [`learning_curve.md`](learning_curve.md) | Random Forest learning curve across training fractions 0.2–1.0 with 5-fold CV on all 891 passengers. |
| [`learning_curve.json`](learning_curve.json) | Machine-readable learning-curve train/CV scores, standard deviations and gaps. |
| [`example_predictions.md`](example_predictions.md) | Predictions and survival probabilities for the built-in example passengers and four extra realistic profiles. |
| [`example_predictions.json`](example_predictions.json) | Machine-readable final-model metadata and per-profile prediction records. |
| [`key_findings.md`](key_findings.md) | Concise summary of EDA, model comparison and tuning, best model, feature importance, learning curve and limitations. |

## Scripts and regeneration

Each script is standalone, creates parent directories as needed, and adds
`src/` to the import path itself. Run commands from the repository root using
the project virtual environment (for example `ml-venv/bin/python` or an
activated environment):

| Script | Outputs | Notes |
| --- | --- | --- |
| `python analysis/eda.py` | `eda_overview.md`, `eda_survival_by_sex.md`, `eda_survival_by_class.md`, `eda_age_family.md`, `eda_embarkation_fare.md`, `eda_titles_correlations.md`, `eda_metrics.json` | Uses the package's `load_data`, `dataset_overview`, `survival_by` and `add_engineered_features`. |
| `python analysis/benchmark.py` | `model_comparison.md`, `model_comparison.json` | Uses `test_size=0.2`, `random_state=42`, `cv=5`; calls the package's `compare_models` and `save_comparison`. |
| `python analysis/tune.py` | `hyperparameter_tuning.md`, `hyperparameter_tuning.json` | `GridSearchCV` over `PARAM_GRIDS`, 5-fold CV, `scoring='accuracy'`; Gaussian Naive Bayes has an empty grid and is skipped. |
| `python analysis/feature_importance.py` | `feature_importance.md`, `feature_importance.json` | `permutation_importance` with `n_repeats=10`, `random_state=42`, `scoring='accuracy'` for Random Forest. |
| `python analysis/ablation.py` | `feature_ablation.md`, `feature_ablation.json` | Pipelines built directly with scikit-learn; data loading and split from the package; two models, 5-fold CV plus holdout. |
| `python analysis/learning_curve.py` | `learning_curve.md`, `learning_curve.json` | `sklearn.model_selection.learning_curve`, 5-fold CV, `scoring='accuracy'`, training fractions `[0.2, 0.4, 0.6, 0.8, 1.0]`. |
| `python analysis/predict_examples.py` | `example_predictions.md`, `example_predictions.json` | Trains the final Random Forest on all 891 rows via `train_final_model(random_state=42)` and predicts built-in plus extra profiles. |

## Reproducibility notes

- Shared settings: `test_size=0.2`, `random_state=42`, and 5-fold stratified
  cross-validation unless a report states otherwise.
- `model_comparison.md` and `model_comparison.json` omit wall-clock
  `fit_seconds` values: the package's `compare_models` records timings, but they
  vary by machine and load, so the script strips them before writing committed
  outputs. All other metrics are deterministic on the fixed data and seeds.
- JSON files use sorted keys, two-space indentation, and trailing newlines;
  Markdown tables use fixed decimal formatting so repeated runs are
  byte-identical.
- `analysis/tune.py` documents its scoring choice in the report: accuracy is
  used for `GridSearchCV` so the tuned CV score is comparable with the package's
  `cross_validate_pipeline` accuracy for default hyperparameters, while holdout
  precision, recall, F1 and ROC AUC are also reported.
- The notebooks under `notebooks/` are unexecuted reading copies that import the
  `titanic` package; regenerate the report files with the scripts above.
