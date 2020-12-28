# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the project uses semantic versioning (`MAJOR.MINOR.PATCH`) for the `titanic-ml` package (currently version `0.2.0`). Entries use the year of the original project timeline.

## [Unreleased]

### Planned

- Packaging and install support (build backend, console entry point, package-data handling) — see [ROADMAP.md](ROADMAP.md).
- CI workflow running the test suite and report regeneration.
- Model calibration and threshold analysis; evaluate `CalibratedClassifierCV` as a replacement for `SVC(probability=True)`.
- Fairness/bias audit by subgroup with uncertainty estimates.
- Notebook execution automation for the reading copies under `notebooks/`.
- Lightweight experiment tracking and run metadata alongside `reports/`.

## [0.2.0] - 2020

The coursework notebook is refactored into a reproducible, tested Python package with a CLI, a live analysis/report pipeline, fresh notebooks and documentation. The original dataset CSV and 2018 notebook are preserved untouched, and the package is verified as `titanic-ml` version `0.2.0`.

### Added

- **Reusable package** under `src/titanic/`:
  - `data.py` — `DATA_PATH`, `EXPECTED_COLUMNS`, `RAW_FEATURES`, `DataValidationError`, `validate_schema()`, `load_data()`, `dataset_overview()`, `survival_by()`, `split_features_target()`, `make_train_test_split()` (stratified 80/20 default, `random_state=42`).
  - `features.py` — `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `extract_title()`, `add_engineered_features()` (`Title`, `FamilySize`, `IsAlone`, `FarePerPerson`), `build_preprocessor()` (median/mode imputation, `StandardScaler`, `OneHotEncoder`), `build_pipeline()` (clones estimator, adds feature + preprocess + model steps).
  - `models.py` — registry of eight classifiers (`logistic_regression`, `linear_svc`, `svc_rbf`, `decision_tree`, `random_forest`, `gradient_boosting`, `knn`, `gaussian_nb`), human labels, `build_model()` with defaults and overrides, `PARAM_GRIDS`, `UnknownModelError`.
  - `evaluate.py` — `predict_scores()`, `evaluate_predictions()` (accuracy, precision, recall, F1, ROC AUC, confusion counts), `evaluate_model()`, `cross_validate_pipeline()` (5-fold stratified CV), `compare_models()` (train-only CV, F1-first sorting), `format_metrics()`, `format_comparison_table()`, `save_comparison()`.
  - `predict.py` — `EXAMPLE_PASSENGERS`, `prepare_passenger()`, `predict_passenger()`, `train_final_model()`, `train_and_evaluate()`, `save_model()`, `load_model()`, `DEFAULT_MODEL_PATH`.
  - `cli.py` — `python -m titanic.cli` with `overview`, `evaluate`, `compare`, `train`, `predict` subcommands, `--version`, consistent error handling and exit codes.
- **Tests** under `tests/` (177 tests at release) covering data validation, dataset facts and untouched originals, feature engineering, model registry, evaluation/comparison, prediction/persistence and CLI commands; `conftest.py` fixtures; original CSV (891 rows) and notebook (50 cells) guard tests.
- **Project metadata and dependencies** — `requirements.txt` (`pandas>=1.5`, `numpy>=1.23`, `scikit-learn>=1.2`, `joblib>=1.2`), `requirements-dev.txt` (`pytest>=7.0`, `nbformat>=5.0`), `pyproject.toml` (`titanic-ml` 0.2.0, Python `>=3.10`, pytest configuration).
- **Analysis scripts** under `analysis/` producing reproducible reports for exploratory data analysis, model comparison, hyperparameter tuning, feature importance, feature ablation, learning curves and example predictions.
- **Generated reports** under `reports/` — EDA overview and breakdowns, model comparison tables/JSON, tuning results, feature importance, feature ablation, learning curve and example predictions — indexed by `reports/README.md`, plus the curated summary `reports/key_findings.md` (see [EXPERIMENTS.md](EXPERIMENTS.md) for the full index).
- **New notebooks** — `notebooks/01_data_exploration.ipynb` and `notebooks/02_modeling_and_evaluation.ipynb` as clean, unexecuted reading copies alongside the original `CS2500Project.ipynb`.
- **Documentation** — replacement `README.md` (retaining the original two-sentence introduction), `CONTRIBUTING.md`, `NOTICE`, and `docs/` pages: architecture, data dictionary, methodology, feature engineering, models, evaluation, experiments, usage, notebook guide, testing, limitations and ethics, roadmap, changelog and glossary.

### Changed

- **README** expanded from a two-sentence description into a project overview with quick start, package layout, results summary, key findings, notebook/report indexes and responsible-ML disclaimer; original introduction sentences retained at the top.
- **Age imputation and Sex encoding** moved from the ad-hoc pre-split notebook cells into a scikit-learn pipeline fitted on training data only, removing the 2018 notebook's imputation-before-split leakage and manual integer encoding.
- **Model inputs** expanded from `Age`, `Pclass`, `Sex`, `Fare` to ten raw features plus engineered `Title`, `FamilySize`, `IsAlone` and `FarePerPerson`, with `Embarked` included.
- **Model evaluation** moved from a single unseeded `LinearSVC` test-set score (which changed between runs) to fixed-seed stratified splitting, multiple models, multiple metrics (precision, recall, F1, ROC AUC, confusion matrix) and 5-fold stratified cross-validation on training data.
- **README credit** — original author and course context (Prasanga Dhakal, CS2500 project, 2018) acknowledged explicitly in the README and NOTICE.

### Deprecated

- None at this release. Note: `SVC(probability=True)` emits a `FutureWarning` under newer scikit-learn releases; migration to `CalibratedClassifierCV` is planned (see [ROADMAP.md](ROADMAP.md)).

### Removed

- Nothing from the original repository: `passengerdetails.csv`, `CS2500Project.ipynb` and the original README wording are retained (the README text is carried forward in the expanded README).

### Fixed

- **Non-deterministic model scores** in the 2018 notebook: `LinearSVC()` is now built with `random_state=42` via `build_model()` and trained on a reproducible stratified split.
- **Test-set leakage risk** from imputing `Age` with the full-dataset median before splitting: all statistics are now learned inside the pipeline on training rows/folds.
- **Inconsistent preprocessing between training and prediction:** one `build_pipeline()` path now handles both, and persisted pipelines accept raw passenger fields.

### Security / Data

- No changes to data provenance: the 891-row `passengerdetails.csv` is unchanged; see [NOTICE](../NOTICE) for licensing caveats and verify original source terms before redistribution.

## [0.1.0] - 2018

Initial coursework upload for the CS2500 project by Prasanga Dhakal.

### Added

- `CS2500Project.ipynb` — exploratory analysis of the Titanic passenger data (survival distribution, age, class, sex, family and embarkation charts) followed by a basic `LinearSVC` survival classifier trained on `Age`, `Pclass`, `Sex` and `Fare` with a 67/33 train/test split (`random_state=42` for the split, unseeded `LinearSVC`) after median-imputing `Age` and mapping `Sex` to 0/1. Closing note observes that "the score differs every time we run the notebook."
- `passengerdetails.csv` — 891-row, 12-column Titanic passenger dataset with columns `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`.
- `README.md` — two-sentence description of the data analysis and scikit-learn survival prediction.

### Notes

- Original repository: `pgdkl/Machine-Learning-using-SciKit-Learn-`. No licence file for the data was included; no tests, package, dependency pins or CLI existed at this stage.
