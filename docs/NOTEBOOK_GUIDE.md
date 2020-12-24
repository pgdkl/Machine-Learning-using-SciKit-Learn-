# Notebook Guide

The repository contains three notebooks. The 2018 coursework notebook is preserved as submitted; two newer notebooks provide a clean, package-based walkthrough. This page explains what each notebook is for, how they relate to the analysis scripts and reports, and which limitations of the original notebook motivated the 2020 refactor.

## At a glance

| Notebook | Origin / status | How to use it | Companion material |
| -------- | --------------- | ------------- | ------------------ |
| `CS2500Project.ipynb` | Original 2018 CS2500 project by Prasanga Dhakal. 50 cells, stored outputs, nbformat 4.2, **kept untouched**. | Read as a historical record of the first analysis and LinearSVC model. Do not edit. | [CHANGELOG.md](CHANGELOG.md) `[0.1.0] - 2018`; [LIMITATIONS_AND_ETHICS.md](LIMITATIONS_AND_ETHICS.md) |
| `notebooks/01_data_exploration.ipynb` | New (2020), 23 cells, nbformat 4.5, committed **unexecuted** (no outputs, `execution_count` null) as a reading copy. | Open from the repository root or `notebooks/` and run all cells, or read the equivalent `reports/eda_*.md` files. | `analysis/eda.py` → `reports/eda_*.md`, `reports/eda_metrics.json` |
| `notebooks/02_modeling_and_evaluation.ipynb` | New (2020), 14 cells, nbformat 4.5, committed **unexecuted** as a reading copy. | Run all cells from the repository root or `notebooks/`; numbers mirror the benchmark and tuning reports. | `analysis/benchmark.py`, `analysis/tune.py` and other scripts → `reports/` |

The original notebook is part of the historical record and is guarded by `tests/test_dataset.py` (valid notebook JSON with 50 cells). The two new notebooks are committed **without outputs** so they stay small and diffs stay clean; executing them does not write to `reports/`. `notebooks/README.md` is a short directory guide with the same open/run instructions.

## Original notebook: `CS2500Project.ipynb` (2018)

- **Header cell:** "Data analysis on passengers of RMS Titanic" — Prasanga Dhakal, 201459542; prepared for the CS2500 project (2018).
- **Format:** nbformat 4.2, Python 3 kernel, 50 cells mixing markdown explanations with pandas, matplotlib and scikit-learn code, with outputs stored from the 2018 run. It loads `passengerdetails.csv` directly from the repository root.

### What it did

1. **Loading and trimming:** read the CSV, then dropped `Cabin`, `SibSp` and `Parch` because they "were not used for the analysis", keeping `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `Ticket`, `Fare` and `Embarked` for exploration.
2. **Exploratory charts:** survival counts (about 38% survived), survival vs. age scatter and age-group bar charts, passenger counts and column averages by class, age kernel-density plots per class, a sex pie chart and survival rate table, a class × sex average table with bar chart, and a stacked bar chart of embarkation port by outcome. Conclusions were written as short markdown notes (for example, that women were more likely to survive, that children aged 0–10 appeared to have a good chance, and that the survived/died bars by port looked similar in proportion).
3. **Modelling:** selected `Age`, `Pclass`, `Sex` and `Fare` as features and `Survived` as the target, filled missing `Age` values with the median of the column, and mapped `Sex` to integers (`male` → 0, `female` → 1).
4. **Split and classifier:** `train_test_split(..., test_size=0.33, random_state=42)`, then a default `sklearn.svm.LinearSVC()` fitted on the training rows, followed by printing predictions for the first row and first ten rows of `X_test` and calling `clf.score(X_test, Y_test)`.
5. **Closing note:** the final markdown cell reads: "The score differs every time we run the notebook."

### Limitations of the 2018 notebook

These are the issues the package was built to address — not faults to fix retroactively in the original:

- **Non-reproducible score.** `LinearSVC()` was created without `random_state`; its internal optimisation is randomised, so the test score changed on every run (as the notebook itself notes). The package builds every estimator through `build_model(name, random_state=42)`.
- **Imputation before the split.** Missing `Age` was filled with the median computed over all 891 rows before `train_test_split`, leaking a little test-set information into training. The current pipeline fits its median imputer only on training rows (or each CV fold).
- **No stratification, single split, single metric.** The 67/33 split was not stratified and was evaluated once with accuracy (`clf.score`) only — no precision, recall, F1, ROC AUC, confusion matrix or cross-validation. With only 38.38% survivors, accuracy alone hides how well survivors are found.
- **Manual, inconsistent preprocessing.** `Sex` was label-encoded by hand for one model and no feature scaling was applied even though `Fare` ranges from 0 to 512 and `Age` from 0.4 to 80, which affects a margin-based linear SVM. There was no shared preprocessing for future predictions.
- **Narrow feature set.** Only four columns were used. Cabin, family counts, title, fare per person and embarkation port were ignored in modelling despite being explored in the notebook (and `Embarked` contained blanks not handled explicitly).
- **Single model, no validation or comparison.** No baseline comparison, no hyperparameter tuning, no probability output and no way to save/reload a fitted model or score a new passenger from the command line.
- **Notebook-only workflow.** Analysis, plots, preprocessing and modelling were interleaved in one notebook with magic commands and no schema checks, error handling or tests.

The full list of what replaced each limitation is in [CHANGELOG.md](CHANGELOG.md) and [README.md](../README.md).

## New notebook: `notebooks/01_data_exploration.ipynb`

A clean, narrative exploration of the same 891-passenger dataset built on the package helpers.

- **Covers:** loading the data with `load_data()` and checking its shape; `dataset_overview()` and a missing-value table; survival by sex and passenger class with `survival_by()` plus a class × sex breakdown; inspecting the engineered `Title`, `FamilySize`, `IsAlone` and `FarePerPerson` columns from `add_engineered_features()` (without mutating the input); survival by age band (with a separate `Missing` group) and family size; survival by embarkation port and normalised title; fare statistics by class; and Pearson correlations of numeric/engineered features with `Survived`.
- **Relationship to reports:** its numbers and tables mirror the generated `reports/eda_*.md` reports and `reports/eda_metrics.json` from `analysis/eda.py`. The final markdown cell lists the `analysis/eda.py` command that regenerates them.
- **Dependencies and setup:** only pandas and the `titanic` package (no plotting library is required — tables are displayed as pandas DataFrames). The first code cell locates the repository root whether the working directory is the repository root or `notebooks/`, and adds `src/` to `sys.path` so `import titanic` works without installing the package. It prints the package version.

## New notebook: `notebooks/02_modeling_and_evaluation.ipynb`

A clean walkthrough of the modelling and evaluation workflow using the same package API that powers the CLI and analysis scripts.

- **Covers:** loading and splitting the data with the stratified 80/20 default (`test_size=0.2`, `random_state=42`) and printing train/test sizes and survival rates; a table of the registered models with labels and grid-combination counts from `MODEL_NAMES`, `PARAM_GRIDS` and `get_model_label()`; the benchmark comparison with `compare_models()` over all eight models (5-fold stratified CV on training rows only) and `format_comparison_table()`; a compact `GridSearchCV` example tuning only the Random Forest over its package grid on the training split, followed by a default-vs-tuned holdout metric comparison with `format_metrics()`; `cross_validate_pipeline()` for logistic regression; and `train_final_model()` + `predict_passenger()` to score the four `EXAMPLE_PASSENGERS` with the final Random Forest.
- **Relationship to reports:** results correspond to the benchmark and tuning reports generated by `analysis/benchmark.py` and `analysis/tune.py`; the authoritative committed numbers are under `reports/`. The closing markdown cell lists the commands that regenerate the modelling reports.
- **Setup:** the first code cell performs the same repository-root and `src/` path setup as notebook 01. The benchmark cell trains all eight models with 5-fold CV and takes a few seconds; the grid-search cell tunes only the Random Forest. Predictions from the final all-row model are labelled in the notebook as illustrative, not held-out evaluation results.

## Running notebooks locally

Notebook tooling is not part of the runtime or development dependency pins (`requirements-dev.txt` contains only runtime packages plus `pytest` and `nbformat` for notebook validation in tests). To execute notebooks, install Jupyter in your project virtual environment (for example `pip install notebook` or `pip install jupyterlab`), select the project environment as the Python 3 kernel, and open the notebook from either the repository root or the `notebooks/` directory:

```bash
source .venv/bin/activate
jupyter notebook notebooks/        # or: jupyter lab notebooks/
```

Then use **Kernel → Restart & Run All** (or your editor's Run All). Both new notebooks locate the repository root from either working directory, so relative paths and imports resolve. The original `CS2500Project.ipynb` can be opened the same way for reading; its stored outputs already show the 2018 run and it expects to be run from the repository root.

## Regenerating reports vs. running notebooks

- **Reports are regenerated by scripts, not notebooks.** The Markdown/JSON files under `reports/` come from `python analysis/<script>.py` commands listed in [EXPERIMENTS.md](EXPERIMENTS.md); running a notebook does not overwrite them.
- **Keep reading copies unexecuted when committing.** If you change a notebook's code or markdown, clear its outputs (for example `jupyter nbconvert --clear-output --inplace <notebook>` or your editor's "Clear All Outputs") and update any docs whose narrative numbers would change.
- **Do not modify `CS2500Project.ipynb`.** It is the 2018 original; new analysis belongs in the new notebooks, analysis scripts or package code.
- **Tests:** `tests/test_dataset.py` checks that the original notebook remains valid JSON with 50 cells; tests do not execute any notebook. `nbformat` is available in the development environment if you want to validate edits (`nbformat.validate(nb)`).

## Related documentation

- [EXPERIMENTS.md](EXPERIMENTS.md) — scripts, reports and recorded results
- [METHODOLOGY.md](METHODOLOGY.md) — splitting, preprocessing and evaluation protocol used in the modelling notebook
- [ARCHITECTURE.md](ARCHITECTURE.md) — where notebooks sit relative to the library and analysis layer
- [CHANGELOG.md](CHANGELOG.md) — version history from 2018 to 2020
