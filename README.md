# Titanic Survival Prediction

A data analysis of the passengers of RMS Titanic using pandas and Jupyter Notebook. It predicts whether an individual passenger survived based on the analysis using machine learning in scikit-learn.

> **Original project (2018):** This repository began as the CS2500 course project *"Data analysis on passengers of RMS Titanic"* by **Prasanga Dhakal** (`pgdkl/Machine-Learning-using-SciKit-Learn-`). The original notebook `CS2500Project.ipynb` and dataset `passengerdetails.csv` are kept untouched; the two-sentence introduction above is carried over from the original README with light edits for clarity.

## Overview

Between 2018 and 2020 the coursework notebook evolved into a small, reproducible Python package and analysis workflow (`titanic-ml` version `0.2.0`):

- **Reusable package** under `src/titanic/` — data loading and schema validation, engineered features inside scikit-learn pipelines, a registry of eight classifiers, evaluation helpers, prediction/persistence helpers and a CLI.
- **Single preprocessing path** — median/mode imputation, standard scaling and one-hot encoding are fitted inside the pipeline on training rows (or CV folds) only, never before splitting.
- **Command-line interface** — `python -m titanic.cli` with `overview`, `evaluate`, `compare`, `train` and `predict`.
- **Model comparison and tuning** — eight models evaluated on the same stratified 80/20 split, with 5-fold stratified cross-validation on training rows and small `PARAM_GRIDS` for `GridSearchCV`.
- **Tests** — a fast pytest suite of **177 tests** (~2 seconds) covering data, features, models, evaluation, prediction and the CLI.
- **Reproducible experiments** — scripts under `analysis/` generate Markdown/JSON reports in `reports/` (EDA, model comparison, tuning, feature importance, ablation, learning curve, example predictions), summarised in `reports/key_findings.md`.
- **Notebooks** — the original notebook is preserved, plus two clean reading-copy notebooks under `notebooks/`.
- **Responsible ML framing** — this is a small historical dataset used for education. Results are not medical or real-world advice, and associations are not causal claims.

## What changed since 2018

| Area | 2018 notebook (`CS2500Project.ipynb`) | Now (`0.2.0`) |
| ---- | ------------------------------------- | ------------- |
| Organisation | One notebook mixing charts, preprocessing and model code | `src/titanic/` package, CLI, `analysis/` scripts, `reports/`, `notebooks/`, `tests/`, `docs/` |
| Features | `Age`, `Pclass`, `Sex`, `Fare` | Ten raw features plus engineered `Title`, `FamilySize`, `IsAlone`, `FarePerPerson`; `Pclass`, `Sex`, `Embarked`, `Title`, `IsAlone` one-hot encoded |
| Preprocessing | Median-filled `Age` and hand-mapped `Sex` (0/1) on the full data before splitting | Median/mode imputation, `StandardScaler` and `OneHotEncoder` fitted inside pipelines on training rows/folds only |
| Data split | Unstratified 67/33 split (`random_state=42`) | Stratified 80/20 split (`random_state=42`): 712 train / 179 test passengers |
| Models | One default, unseeded `LinearSVC()` | Eight registered classifiers with documented defaults and `PARAM_GRIDS`; `logistic_regression` is the `evaluate` default, `random_forest` the `train`/`predict` default |
| Evaluation | Single test-set accuracy (`clf.score`) that changed every run | Accuracy, precision, recall, F1, ROC AUC, confusion matrix; 5-fold stratified CV on training rows; F1-ranked comparison |
| Reproducibility | Unseeded `LinearSVC`; "score differs every time we run the notebook" | `random_state=42` for splits, CV and models; deterministic scripts and reports; original notebook/CSV guarded by tests |
| Testing | None | 177 pytest tests (data, dataset guards, features, models, evaluate, predict, CLI) |
| Documentation | Two-sentence README | Expanded README, `CONTRIBUTING.md`, `NOTICE`, and `docs/` pages covering architecture, methodology, usage, experiments, limitations and more |

## Dataset

`passengerdetails.csv` is a public educational Titanic passenger dataset with **891 rows and 12 columns** (`PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`).

- **Target `Survived`:** `1` = survived (**342**, 38.38%), `0` = did not survive (**549**, 61.62%).
- **Missing values:** `Age` 177 (19.87%), `Cabin` 687 (77.10%), `Embarked` 2 (0.22%); all other columns are complete.
- **Descriptive patterns:** women survived at 74.20% vs. 18.89% for men; first-class passengers at 62.96% vs. 24.24% in third class. These are historical associations shaped by class and evacuation practice, not causal effects.
- **Provenance:** the original 2018 repository included no licence file for the CSV. Verify the original source terms before redistributing; see [NOTICE](NOTICE) and [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt        # runtime deps + pytest + nbformat
pytest -q                                  # 177 tests, about 2 seconds
export PYTHONPATH=src                      # Windows PowerShell: $env:PYTHONPATH="src"

python -m titanic.cli overview
python -m titanic.cli evaluate --model logistic_regression
python -m titanic.cli compare
python -m titanic.cli train --model random_forest --output models/titanic_model.joblib
python -m titanic.cli predict --model-path models/titanic_model.joblib --examples
```

- `pip install -r requirements.txt` installs only the runtime dependencies (`pandas`, `numpy`, `scikit-learn`, `joblib`).
- Registered model names: `logistic_regression`, `linear_svc`, `svc_rbf`, `decision_tree`, `random_forest`, `gradient_boosting`, `knn`, `gaussian_nb`.
- `predict --examples` also works without `--model-path` (it trains a model in memory); `predict` can also read a JSON file (`--input`) or single-passenger flags (`--pclass`, `--sex`, ...). Full reference: [docs/USAGE.md](docs/USAGE.md).
- Verified with pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, joblib 1.6.0, pytest 9.2.0 and nbformat 5.11.1. `scikit-learn` 1.10 prints a harmless `FutureWarning` about `SVC(probability=True)` when comparing all models; see [docs/MODELS.md](docs/MODELS.md).

## Package layout

| Path | Contents |
| ---- | -------- |
| `src/titanic/data.py` | `load_data`, `validate_schema`, `dataset_overview`, `survival_by`, `split_features_target`, `make_train_test_split`, `DataValidationError` |
| `src/titanic/features.py` | `extract_title`, `add_engineered_features`, `build_preprocessor`, `build_pipeline`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES` |
| `src/titanic/models.py` | `MODEL_NAMES`, `MODEL_LABELS`, `PARAM_GRIDS`, `build_model`, `get_model_label`, `UnknownModelError` |
| `src/titanic/evaluate.py` | `predict_scores`, `evaluate_predictions`, `evaluate_model`, `cross_validate_pipeline`, `compare_models`, `format_metrics`, `format_comparison_table`, `save_comparison` |
| `src/titanic/predict.py` | `prepare_passenger`, `predict_passenger`, `train_final_model`, `train_and_evaluate`, `save_model`, `load_model`, `EXAMPLE_PASSENGERS` |
| `src/titanic/cli.py` | `python -m titanic.cli` (`overview`, `evaluate`, `compare`, `train`, `predict`) |
| `tests/` | pytest suite (177 tests) + `conftest.py` fixtures |
| `analysis/` | Reproducible experiment scripts writing to `reports/` |
| `reports/` | Generated Markdown/JSON reports, report index and curated summary (see index below) |
| `notebooks/` | New unexecuted reading copies: `01_data_exploration.ipynb`, `02_modeling_and_evaluation.ipynb` |
| `docs/` | Architecture, methodology, data dictionary, usage, experiments, testing, limitations and more |
| `passengerdetails.csv`, `CS2500Project.ipynb` | Original 2018 dataset and notebook, untouched |
| `requirements.txt`, `requirements-dev.txt`, `pyproject.toml` | Dependencies and project/pytest configuration (`titanic-ml` 0.2.0) |
| `CONTRIBUTING.md`, `NOTICE` | Contribution guide and credits/licensing notice |

## Results summary

All eight models are trained on the same 712-row training split of the stratified 80/20 split (`random_state=42`), evaluated on the 179-row held-out test split, and cross-validated with 5-fold stratified CV on the training rows only (`reports/model_comparison.md`). Rows are sorted by test F1 descending, matching the package's comparison ordering.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV Acc (mean ± std) |
| ----- | -------: | --------: | -----: | -: | ------: | ------------------: |
| Linear SVM | 0.8436 | 0.8254 | 0.7536 | 0.7879 | 0.8788 | 0.8230 ± 0.0244 |
| Logistic Regression | 0.8380 | 0.8125 | 0.7536 | 0.7820 | 0.8777 | 0.8231 ± 0.0204 |
| Decision Tree | 0.8212 | 0.7534 | 0.7971 | 0.7746 | 0.8509 | 0.8189 ± 0.0252 |
| Gradient Boosting | 0.8324 | 0.8197 | 0.7246 | 0.7692 | 0.8453 | 0.8231 ± 0.0251 |
| RBF SVM | 0.8268 | 0.8276 | 0.6957 | 0.7559 | 0.8460 | 0.8216 ± 0.0216 |
| Gaussian Naive Bayes | 0.8045 | 0.7297 | 0.7826 | 0.7552 | 0.8455 | 0.7978 ± 0.0282 |
| Random Forest | 0.8045 | 0.7742 | 0.6957 | 0.7328 | 0.8489 | 0.8203 ± 0.0312 |
| K-Nearest Neighbours | 0.7765 | 0.7458 | 0.6377 | 0.6875 | 0.8618 | 0.8048 ± 0.0241 |

Accuracy spans 0.7765–0.8436 across very different model families, with test F1 0.6875–0.7879. With a 179-row test set, one passenger changes accuracy by about 0.56 percentage points, so small gaps should be read as comparable rather than decisive. The default hyperparameters, tuning results, feature importance, ablation and learning curve are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) and the reports index below.

## Key findings

Condensed from [`reports/key_findings.md`](reports/key_findings.md); full tables and protocol notes are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

- **Dataset and exploration (EDA):** 891 passengers, 342 survived (38.38%). `Age` is missing for 177 (19.87%), `Cabin` for 687 (77.10%), `Embarked` for 2 (0.22%). Female survival is 74.20% vs. 18.89% for males, the strongest single categorical split; class survival is 62.96% (1st), 47.28% (2nd) and 24.24% (3rd), and the female advantage holds within every class (96.81%, 92.11% and 50.00% vs. 36.89%, 15.74% and 13.54%). Recorded survival is highest for ages 0–11 (57.35%) and lowest for 60+ (26.92%); solo travellers survived at 30.35% vs. 50.56% with family; `Mrs` has the highest title rate (79.37%) and `Mr` the lowest (15.67%). Pearson correlations with survival are strongest negative for `Pclass` (−0.3385) and strongest positive for `Fare` (0.2573).
- **Benchmark:** with default hyperparameters, **Linear SVM** ranks first by test F1 (0.7879) and test accuracy (0.8436, ROC AUC 0.8788, confusion 99 TN / 11 FP / 17 FN / 52 TP). **Logistic Regression** is a close second (accuracy 0.8380, F1 0.7820) and has the best mean CV accuracy (0.8231 ± 0.0204, essentially tied with Linear SVM's 0.8230 ± 0.0244). Decision Tree and Gaussian Naive Bayes have the highest recall (0.7971, 0.7826) but lower precision; Random Forest trails on test F1 (0.7328) despite CV accuracy 0.8203 ± 0.0312.
- **Hyperparameter tuning:** `GridSearchCV` over the seven non-empty `PARAM_GRIDS` (Gaussian Naive Bayes is not tuned) gives the best tuned CV accuracy to **RBF SVM** (0.8329 with `C=1.0, gamma=0.05`, +0.0113 over default), whose holdout accuracy also rises from 0.8268 to 0.8380 (F1 0.7559 → 0.7786). Holdout accuracy improves for two models (RBF SVM, and K-Nearest Neighbours +0.0336 to 0.8101 with `n_neighbors=11`, the largest holdout gain), is unchanged for five and decreases for none. Tuned Linear SVM (`C=0.1`) keeps the same holdout accuracy 0.8436 and F1 0.7879, so it remains the best held-out model.
- **Permutation importance (Random Forest, 10 repeats):** permuting raw input columns through the full pipeline drops accuracy most for `Sex` (+0.1050), `Name` (+0.0458, via title), `Age` (+0.0196) and `Pclass` (+0.0173); `Ticket` and `Cabin` are dropped by the preprocessor (0.0000). At the transformed-feature level the largest positive drops are `Title_Master` (+0.0268), `Title_Mr` (+0.0257), `Age` (+0.0196) and `FamilySize` (+0.0134); many individual one-hot columns are near zero or slightly negative because correlated categories share signal on a single 179-row split.
- **Feature-set ablation:** the full engineered pipeline clearly helps Logistic Regression over the 4-feature baseline (`Pclass`, `Sex`, `Age`, `Fare`): CV accuracy 0.7950 → 0.8231 (+0.0281), holdout accuracy 0.7877 → 0.8380 (+0.0503), holdout F1 0.7121 → 0.7820 (+0.0699); dropping `Title` causes the largest CV decrease among drop-one variants (−0.0239), while dropping `FarePerPerson` has almost no effect. For Random Forest the full pipeline raises holdout accuracy (0.7933 → 0.8045) and F1 (0.7040 → 0.7328) despite a small CV dip (−0.0056), and `Drop FarePerPerson` gives the best forest holdout accuracy (0.8212, F1 0.7460).
- **Learning curve (Random Forest, 5-fold CV on all 891 rows):** CV accuracy rises from 0.8069 ± 0.0244 at 142 training rows to 0.8429 ± 0.0130 at 712 rows (+0.0360 overall), but the final 569 → 712 step adds only +0.0012 while the train−CV gap narrows from 0.0663 to 0.0470 — a persistent in-sample advantage and diminishing returns at this dataset size.
- **Example predictions (final Random Forest trained on all 891 rows, `random_state=42`):** a First-class woman is predicted to survive with probability 0.9192 and a Third-class man not to survive with 0.1988; Second-class child (0.5015) and First-class older man (0.5441) sit close to the 0.5 threshold and are less certain. These are illustrative, uncalibrated scores from a model fitted on every row, not held-out results.
- **Read with care:** with a 179-row test set, one passenger shifts accuracy by about 0.56 percentage points, so small ranking/tuning gaps are within noise; benchmark and tuning also reuse the same held-out split for reporting. All patterns are historical associations, not causal effects (see [docs/LIMITATIONS_AND_ETHICS.md](docs/LIMITATIONS_AND_ETHICS.md)).

## Notebooks

- **`CS2500Project.ipynb`** — the original 2018 CS2500 notebook by Prasanga Dhakal. It explores survival patterns with pandas/matplotlib charts and fits a single default `LinearSVC` on `Age`, `Pclass`, `Sex` and `Fare` after median-imputing `Age` and mapping `Sex` to 0/1. It is kept as submitted (50 cells) for history; its limitations — unseeded model, pre-split imputation, unstratified 67/33 split, accuracy-only evaluation — motivated the refactor.
- **`notebooks/01_data_exploration.ipynb`** — clean 23-cell data-exploration walkthrough built on the package helpers (overview and missing values, survival by sex/class/class × sex, engineered titles and family features, age bands, embarkation, fares and correlations); mirrors the generated EDA reports.
- **`notebooks/02_modeling_and_evaluation.ipynb`** — clean 14-cell modelling walkthrough: stratified split, model registry and grid sizes, benchmark with `compare_models()`, a compact Random Forest `GridSearchCV` example, logistic regression CV, and final-model predictions for `EXAMPLE_PASSENGERS`.

The two new notebooks are committed as **unexecuted reading copies** (no stored outputs): open them from the repository root or `notebooks/` and run all cells to view results (install Jupyter locally if needed). See [`notebooks/README.md`](notebooks/README.md) and [docs/NOTEBOOK_GUIDE.md](docs/NOTEBOOK_GUIDE.md). Reports are regenerated with the scripts in `analysis/`, not from notebooks.

## Reports index

Generated by the scripts in `analysis/` from `passengerdetails.csv` (see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for commands and protocol).

The full file-by-file listing and regeneration guide is also in [`reports/README.md`](reports/README.md).

| Report | What it contains | Script |
| ------ | ---------------- | ------ |
| [`key_findings.md`](reports/key_findings.md) | Concise summary of EDA, benchmark, tuning, feature importance, ablation, learning curve, example predictions and limitations | Companion summary |
| `eda_overview.md`, `eda_survival_by_sex.md`, `eda_survival_by_class.md`, `eda_age_family.md`, `eda_embarkation_fare.md`, `eda_titles_correlations.md`, `eda_metrics.json` | Dataset shape, missingness, survival by sex/class/class×sex/age/family/embarkation/fare/title, correlations; consolidated JSON | `python analysis/eda.py` |
| [`model_comparison.md`](reports/model_comparison.md), [`model_comparison.json`](reports/model_comparison.json) | All eight models with defaults: test metrics, CV accuracy ± std, confusion matrices, highlights | `python analysis/benchmark.py` |
| [`hyperparameter_tuning.md`](reports/hyperparameter_tuning.md), [`hyperparameter_tuning.json`](reports/hyperparameter_tuning.json) | `GridSearchCV` best parameters, tuned CV vs. default, tuned holdout metrics | `python analysis/tune.py` |
| [`feature_importance.md`](reports/feature_importance.md), [`feature_importance.json`](reports/feature_importance.json) | Random Forest permutation importance, transformed features and raw-column check | `python analysis/feature_importance.py` |
| [`feature_ablation.md`](reports/feature_ablation.md), [`feature_ablation.json`](reports/feature_ablation.json) | Baseline 4 features vs. full engineered pipeline and drop-one variants for Logistic Regression and Random Forest | `python analysis/ablation.py` |
| [`learning_curve.md`](reports/learning_curve.md), [`learning_curve.json`](reports/learning_curve.json) | Random Forest training vs. CV accuracy across training fractions 0.2–1.0 | `python analysis/learning_curve.py` |
| [`example_predictions.md`](reports/example_predictions.md), [`example_predictions.json`](reports/example_predictions.json) | Predictions and probabilities for the four built-in example passengers plus four extra profiles | `python analysis/predict_examples.py` |

## Documentation

| Document | What it covers |
| -------- | -------------- |
| [docs/USAGE.md](docs/USAGE.md) | CLI reference for every command/flag, JSON input/output, model saving/loading, Python snippets |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Repository layout, module map, data flow, design principles, tests |
| [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) | All 12 columns, missing values, target distribution, data quality notes and quirks |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | Problem framing, stratified split, 5-fold CV, pipelines to avoid leakage, comparison/tuning protocol, reproducibility |
| [docs/FEATURE_ENGINEERING.md](docs/FEATURE_ENGINEERING.md) | `Title`, `FamilySize`, `IsAlone`, `FarePerPerson`, title grouping, imputation/scaling/one-hot, rationale and caveats |
| [docs/MODELS.md](docs/MODELS.md) | The eight models, default hyperparameters, `PARAM_GRIDS`, probability limitations and deprecation warning note |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Metric definitions, confusion matrix, CV, comparison sorting, worked Titanic example and class-imbalance interpretation |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | How to run each analysis script, outputs in `reports/`, experiment protocol, recorded results and runtimes |
| [docs/NOTEBOOK_GUIDE.md](docs/NOTEBOOK_GUIDE.md) | Original vs. new notebooks, original notebook's history and limitations, how to run notebooks |
| [docs/TESTING.md](docs/TESTING.md) | Running `pytest -q`, per-file coverage, determinism, fast-test constraints, adding tests |
| [docs/LIMITATIONS_AND_ETHICS.md](docs/LIMITATIONS_AND_ETHICS.md) | Small historical dataset, imputation assumptions, ~80–85% ceiling, no causal claims, provenance, fairness, educational-use-only |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Future work: packaging, CI, calibration/thresholds, fairness audit, educational survival-rate API, more datasets, notebook automation, experiment tracking |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | Keep a Changelog history: `[Unreleased]`, `[0.2.0] - 2020`, `[0.1.0] - 2018` |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | Concise definitions of the ML terms used in the project |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Dev setup, coding conventions, deterministic seeds, avoiding leakage, tests, Conventional Commits, updating docs/reports |
| [NOTICE](NOTICE) | Original author/course credit, dataset provenance and licensing caveats, third-party library licences |

## Responsible ML and disclaimer

- **Educational use only.** This is a small historical dataset (891 passengers aboard RMS Titanic in 1912) used to practise a clean machine-learning workflow. Results, predictions and reports are **not medical, legal, financial or real-world risk advice**, and must not be used for decisions about people.
- **No causal claims.** Survival patterns by sex, class, age, fare and family reflect the era's evacuation norms, ship layout and access to lifeboats, confounded with one another. Models describe associations in historical records; changing a hypothetical passenger's fields in `predict` does not estimate what would have happened to a real person.
- **Accuracy ceiling around 80–85%.** The target is imbalanced (38.38% survived vs. 61.62% died), missing values are imputed, and many survival factors (deck position, timing, luck) are unrecorded. An accuracy in the 80s is expected; near-perfect scores on this data would signal leakage or overfitting.
- **Data provenance.** `passengerdetails.csv` is a public educational copy of the 891-passenger Titanic subset. The original 2018 repository carried no licence file, so verify original source terms before redistributing. See [NOTICE](NOTICE).
- **Credit.** Original 2018 coursework: Prasanga Dhakal, CS2500 project, `pgdkl/Machine-Learning-using-SciKit-Learn-`. Package, tests, analysis scripts, reports, new notebooks and documentation were added in the later 2018–2020 evolution (`0.2.0`).

See [docs/LIMITATIONS_AND_ETHICS.md](docs/LIMITATIONS_AND_ETHICS.md) for the full discussion.
