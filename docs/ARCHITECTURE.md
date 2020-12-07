# Architecture

This page describes how the repository is organised, what each module in `src/titanic/` is responsible for, how data flows from the CSV to CLI output and reports, and the design principles that keep the project reproducible.

## Repository layout

```text
.
├── passengerdetails.csv          # original 891-row dataset (untouched since 2018)
├── CS2500Project.ipynb           # original 2018 student notebook (untouched)
├── README.md                     # project overview, quick start, results summary
├── CONTRIBUTING.md               # development setup, conventions, commit style
├── NOTICE                        # credits, data provenance and third-party licences
├── requirements.txt              # runtime dependencies
├── requirements-dev.txt          # runtime + pytest + nbformat
├── pyproject.toml                # project metadata (titanic-ml 0.2.0) + pytest config
├── src/
│   └── titanic/                  # importable package
│       ├── __init__.py           # version + re-exports data/features/models API
│       ├── data.py               # loading, schema validation, summaries, splitting
│       ├── features.py           # title/feature engineering, preprocessor, pipeline
│       ├── models.py             # model registry, labels, hyperparameter grids
│       ├── evaluate.py           # metrics, CV, model comparison, formatting, saving
│       ├── predict.py            # passenger validation, prediction, persistence
│       └── cli.py                # argparse command-line interface (python -m titanic.cli)
├── tests/                        # pytest suite (177 tests) + conftest.py fixtures
├── analysis/                     # reproducible experiment scripts (run from repo root)
├── reports/                      # generated Markdown/JSON reports + index and summary
├── notebooks/                    # new unexecuted reading copies (EDA, modelling)
├── docs/                         # documentation pages (this file and siblings)
└── models/                       # generated joblib models (created by `train`; not source)
```

The layout separates four concerns: the reusable **library** (`src/titanic`), its **command-line front end** (`cli.py`), the **experiment layer** (`analysis/` → `reports/`, `notebooks/`), and **documentation/tests** (`docs/`, `tests/`, `README.md`, etc.). Original 2018 files sit at the repository root so the history stays visible.

## Module map

| Module | Responsibility | Key public names | Depends on |
| ------ | -------------- | ---------------- | ---------- |
| `src/titanic/__init__.py` | Package version (`0.2.0`) and the stable top-level API | `DATA_PATH`, `EXPECTED_COLUMNS`, `RAW_FEATURES`, `load_data`, `dataset_overview`, `survival_by`, `split_features_target`, `make_train_test_split`, `validate_schema`, `DataValidationError`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `extract_title`, `add_engineered_features`, `build_preprocessor`, `build_pipeline`, `MODEL_NAMES`, `MODEL_LABELS`, `PARAM_GRIDS`, `build_model`, `get_model_label`, `UnknownModelError` | `data`, `features`, `models` |
| `data.py` | Locate and load the CSV, validate its 12-column schema, compute overview and grouped survival tables, split features/target and stratified train/test sets | `load_data`, `validate_schema`, `dataset_overview`, `survival_by`, `split_features_target`, `make_train_test_split`, `DataValidationError` | pandas, scikit-learn `train_test_split` |
| `features.py` | Stateless feature engineering (title, family size, alone flag, fare per person) and the stateful preprocessing `ColumnTransformer` wrapped with an estimator into one `Pipeline` | `extract_title`, `add_engineered_features`, `build_preprocessor`, `build_pipeline`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES` | pandas, scikit-learn, `data.DataValidationError` |
| `models.py` | Registry of eight classifiers with project default hyperparameters, human labels and `GridSearchCV` grids | `MODEL_NAMES`, `MODEL_LABELS`, `PARAM_GRIDS`, `build_model`, `get_model_label`, `UnknownModelError` | scikit-learn estimators |
| `evaluate.py` | Positive-class score extraction, metric computation, train-only CV, all-model comparison, text/Markdown formatting and JSON output | `predict_scores`, `evaluate_predictions`, `evaluate_model`, `cross_validate_pipeline`, `compare_models`, `format_metrics`, `format_comparison_table`, `save_comparison` | numpy, scikit-learn metrics/model_selection, `features`, `models` |
| `predict.py` | Validate a passenger dict into a one-row frame, predict with a fitted pipeline, train final/evaluated models, save/load joblib pipelines | `EXAMPLE_PASSENGERS`, `prepare_passenger`, `predict_passenger`, `train_final_model`, `train_and_evaluate`, `save_model`, `load_model`, `DEFAULT_MODEL_PATH` | joblib, pandas, `data`, `evaluate`, `features`, `models` |
| `cli.py` | Argument parsing, command dispatch, human-readable output, error-to-exit-code mapping | `build_parser`, `main`, `command_overview`, `command_evaluate`, `command_compare`, `command_train`, `command_predict` | argparse, all package modules |

Dependency direction is acyclic: `data` ← `features` ← `models`; `evaluate` combines `features` and `models`; `predict` builds on those and `evaluate`; `cli` sits on top and is the only module that prints. `__init__.py` re-exports only the data/feature/model API, so importing `titanic` is cheap and stable; evaluation and prediction helpers are imported from their submodules (`from titanic.evaluate import ...`, `from titanic.predict import ...`).

## Data flow

```text
                     passengerdetails.csv  (891 rows × 12 columns, read-only)
                               │
                     load_data(path)  ──► validate_schema()  (DataValidationError)
                               │
          ┌────────────────────┼─────────────────────────────┐
          ▼                    ▼                             ▼
 dataset_overview /      split_features_target()       train_final_model()
 survival_by()           └─► X (RAW_FEATURES), y          │  all 891 rows
 (CLI overview, EDA)          │                           │
                               ▼                           │
                   make_train_test_split()  (80/20,          │
                   stratified, random_state=42)             │
                     │ X_train, y_train   │ X_test, y_test   │
                     ▼                    │                 ▼
        build_pipeline(build_model(name))  │      build_pipeline(build_model)
        ┌───────────────────────────────┐  │                 │
        │ features: add_engineered_     │  │                 │
        │   features (stateless)        │  │                 │
        │ preprocess: ColumnTransformer │  │                 │
        │   numeric: median impute +    │  │                 │
        │     StandardScaler            │  │                 │
        │   categorical: mode impute +  │  │                 │
        │     OneHotEncoder             │  │                 │
        │ model: cloned classifier      │  │                 │
        └───────────────────────────────┘  │                 │
                     │ fit(X_train, y_train)                  │ fit(X, y)
                     ▼                    ▼                 ▼
        evaluate_model() / cross_validate_pipeline()   save_model(joblib)
        compare_models() (8 models, CV on train only)       │
                     │                                       ▼
         format_metrics / format_comparison_table /     load_model(path)
         save_comparison (JSON + Markdown)                   │
                     │                                       ▼
                     ▼                    prepare_passenger(dict) ─► 1-row frame
          CLI output, analysis scripts,         │
          reports/ (Markdown, JSON)              ▼
                                     pipeline.predict / predict_proba
                                                │
                                                ▼
                                     predict_passenger() ─► JSON result
```

Key flow properties:

- **One feature path everywhere.** The EDA script computes descriptive statistics with the package helpers, and every model — CLI `evaluate`/`compare`/`train`/`predict`, analysis scripts, notebooks, tests — goes through `build_pipeline()`. There is no separate hand-written preprocessing for prediction.
- **Split before fit.** Training statistics (medians, mode, scaler mean/std, one-hot categories) are learned only from the rows passed to `pipeline.fit()`. Within CV, `cross_val_score` refits the whole pipeline per fold on the training portion.
- **Two model-fitting entry points.** `train_and_evaluate()` / `compare_models()` fit on the training split and score the untouched test split; `train_final_model()` refits the chosen configuration on all 891 rows for saving and interactive prediction.
- **Registry drives everything.** Adding an entry in `models.py` makes it available to `evaluate --model`, `compare`, `train --model`, `predict --model`, the analysis scripts and the tests without touching the CLI or pipeline code.
- **Plain-text artifacts.** Reports are Markdown and JSON with rounded numbers and sorted JSON keys, deterministic apart from measured fit times (which the committed benchmark report omits), so diffs are reviewable. `reports/README.md` indexes every file and `reports/key_findings.md` is a curated summary; the scripts are the single source of the numbers.

## Design principles

1. **Single preprocessing pipeline.** `build_pipeline(model)` is the only way models are fitted. Feature engineering, imputation, scaling and encoding live inside it so training, cross-validation, evaluation, saved models and single-passenger prediction transform data identically and without leakage.
2. **Clone, don't mutate.** `build_pipeline()` wraps `sklearn.base.clone(model)` so a passed estimator is never fitted in place; `add_engineered_features()` returns a copy; `split_features_target()` copies `X`/`y`. Functions avoid surprising side effects.
3. **Reproducibility by default.** Every stochastic component takes `random_state=42` (split, CV splitter, estimators, tuning); `build_model` forwards it; comparison sorting uses deterministic tie-breakers; the original CSV/notebook are fixed inputs guarded by tests; reports are regenerated by scripts.
4. **Clear separation of concerns.** Library code never prints or reads CLI arguments; `cli.py` handles presentation and exit codes; `analysis/` scripts compute experiment outputs into `reports/`; `notebooks/` are reading/exploration companions; `docs/` explains usage, methodology and limitations without hiding caveats.
5. **Explicit validation and errors.** `DataValidationError` (schema problems), `UnknownModelError` (registry misses) and `ValueError` (passenger field validation) are specific and tested. `prepare_passenger()` validates JSON/CLI inputs before the pipeline sees them; `load_data()` strips header whitespace; `OneHotEncoder(handle_unknown="ignore")` tolerates unseen categories.
6. **Small, honest models and outputs.** Eight familiar classifiers with modest defaults, rounded metrics, explicit handling of missing ROC AUC / probabilities (`None` → `N/A`/`null`), and documented limitations rather than chasing leaderboard scores.
7. **No hidden global state.** `DATA_PATH` is resolved relative to the package file (`Path(__file__).resolve().parents[2] / "passengerdetails.csv"`), `DEFAULT_MODEL_PATH` is relative to the current working directory (`models/titanic_model.joblib`), and all file-writing helpers create parent directories and accept explicit paths so tests can use `tmp_path`.
8. **Historical files preserved.** The 2018 notebook and CSV are read-only artifacts; new work lives in new files, which keeps the 2018→2020 evolution legible.

## How tests fit

`tests/` mirrors the module boundaries and treats the public API as a contract:

- `tests/conftest.py` adds `src/` to `sys.path` (redundant with `pyproject.toml`'s `pythonpath = ["src"]` for editor/runner compatibility) and provides session fixtures `df`, `X_y` and `small_split`; individual test modules add local fixtures such as `comparison_rows`, `fitted_logistic` and `fast_compare`.
- `test_data.py`, `test_features.py` and `test_models.py` test the low-level helpers in isolation, including edge cases and exception types.
- `test_dataset.py` is a guard rail: it re-reads `passengerdetails.csv` and `CS2500Project.ipynb` from disk and asserts the original facts (891 rows, survival counts, 50-cell valid notebook JSON, files present), so refactors cannot silently alter the historical inputs.
- `test_evaluate.py` checks metric maths on hand-built arrays, score-extraction fallbacks, CV determinism, comparison sorting and — importantly — that CV in `compare_models()` never sees the test split (a monkeypatched leakage test). Formatting and file-writing helpers are verified against `tmp_path`.
- `test_predict.py` covers input validation, prediction structure, probability availability, model training entry points and save/load round trips.
- `test_cli.py` drives `main(argv)` in-process with `capsys` and `tmp_path`, monkeypatching the comparison where needed so the suite stays fast, and asserts exit codes for success and error paths.

Tests are intentionally fast (the whole suite runs in a couple of seconds) and deterministic; they avoid network access and slow grid searches, and never write inside the repository tree.

## Extension points

- **New estimator:** add to `models.py` (+ tests, docs) — it automatically appears in `compare_models()` and the CLI.
- **New engineered feature:** update `add_engineered_features()` and the `NUMERIC_FEATURES`/`CATEGORICAL_FEATURES` lists, then regenerate reports and ablation results.
- **New experiment:** add a script under `analysis/` that imports from `titanic` and writes Markdown/JSON under `reports/`, document it in `docs/EXPERIMENTS.md`, and keep outputs deterministic.
- **New CLI command:** add a subparser and `command_*` handler in `cli.py`, print via `print()`, return an exit code, and cover it in `tests/test_cli.py`.

## Related documentation

- [DATA_DICTIONARY.md](DATA_DICTIONARY.md) — input columns and quirks
- [FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md) — pipeline internals
- [MODELS.md](MODELS.md) — registry contents and defaults
- [METHODOLOGY.md](METHODOLOGY.md) — split, CV and evaluation protocol
- [EXPERIMENTS.md](EXPERIMENTS.md) — analysis scripts and reports
- [USAGE.md](USAGE.md) — CLI and Python API reference
- [TESTING.md](TESTING.md) — test suite details
