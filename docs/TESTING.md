# Testing

The project has a pytest suite of **177 tests** covering data loading and validation, dataset facts, feature engineering, the model registry, evaluation helpers, prediction helpers, persistence and the CLI. It is designed to run in a couple of seconds so it can be used as a quick regression check before every commit.

## Running the tests

From the repository root, with the development dependencies installed (`pip install -r requirements-dev.txt`):

```bash
pytest -q
```

At the time of writing this passes **177 tests in about 2–3 seconds** (`~2.7 s` wall time locally) on the verification environment (pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, pytest 9.2.0). No network access or external services are needed.

Useful variations:

```bash
pytest tests/test_features.py -q        # one file
pytest -k "cli and predict" -q          # tests matching a keyword
pytest --collect-only -q                # list test counts per file
pytest -q -W default                    # show warnings (e.g. SVC probability deprecation)
```

`pyproject.toml` configures pytest with `pythonpath = ["src"]`, `testpaths = ["tests"]` and `addopts = "-q"`, so tests import `titanic` from `src/` without installing the package and `pytest` already behaves like `pytest -q`. `tests/conftest.py` adds `src/` to `sys.path` and provides session fixtures: `df` (the loaded bundled dataset), `X_y` (raw features and target) and `small_split` (the default stratified 80/20 train/test split with `random_state=42`). Test modules define their own local fixtures where needed (e.g. `comparison_rows` in `test_evaluate.py`, `fitted_logistic` in `test_predict.py`, `fast_compare` in `test_cli.py`).

## What each test file covers

Per-file collected test counts at time of writing (from `pytest --collect-only -q`):

| File | Tests | Focus |
| ---- | ----: | ----- |
| `tests/test_data.py` | 27 | `validate_schema()` error cases (None, empty, non-DataFrame, missing columns listing), `load_data()` (column whitespace stripping, blanks as `NaN`, missing file, invalid schema), `dataset_overview()` real totals and categories, `survival_by()` for sex/class/missing groups and errors, `split_features_target()` defaults/custom features/errors, `make_train_test_split()` shapes, stratification, non-stratified mode and determinism. |
| `tests/test_dataset.py` | 4 | Guards the original files: `passengerdetails.csv` still has 891 data rows and the expected survival facts; `CS2500Project.ipynb` is valid JSON with 50 cells; original repository files are present. |
| `tests/test_features.py` | 16 | `extract_title()` common titles, aliases, rare titles, missing/unparsable names, lists and empty input; `add_engineered_features()` values, immutability, single travellers/NaN handling, full-dataset shape, required columns; column lists; `build_preprocessor()` configuration, finite output, unseen categories; `build_pipeline()` structure, estimator cloning, custom preprocessor, end-to-end logistic regression and decision tree fits. |
| `tests/test_models.py` | 25 | `MODEL_NAMES` order, estimator classes for each name, labels, `UnknownModelError`, override handling, default hyperparameters, custom `random_state` and invalid override, `PARAM_GRIDS` coverage and key validation against `get_params()`, grid values, public package exports. |
| `tests/test_evaluate.py` | 29 | `evaluate_predictions()` on perfect/imperfect arrays, missing scores, single-class ROC AUC, zero-division handling; `predict_scores()` preference order (`predict_proba` → `decision_function` → `None`) and fitted pipelines; `evaluate_model()` for probability, decision-function and predict-only models; `cross_validate_pipeline()` summary, determinism, model-name input, invalid `cv`; `compare_models()` row shape, sorting, train-only CV (leakage guard), skipped CV, unknown model; `format_metrics()`, `format_comparison_table()` and `save_comparison()` JSON/Markdown output. |
| `tests/test_predict.py` | 55 | Default model path, example passenger validity, `prepare_passenger()` required/optional fields and validation errors (parametrised over many invalid inputs), `predict_passenger()` result structure, agreement with pipeline predictions, `None` probability for models without `predict_proba`, invalid input; `train_final_model()` rows and errors; `train_and_evaluate()` keys and custom options; save/load round trip and missing model file; default output directory handling. |
| `tests/test_cli.py` | 21 | `overview`, `evaluate` (defaults and custom flags), `compare` (table, JSON + Markdown writes, Markdown-only JSON fallback), `train` (custom and default output paths), `predict` (examples, JSON object/list input, flag-based single passenger, saved model path, errors), `main()` error exit codes and stderr messages, argparse exits for unknown/missing commands and `--version`. |
| `tests/conftest.py` | — | Shared path setup and fixtures (no tests). |

Total: **177 tests** (27 + 4 + 16 + 25 + 29 + 55 + 21). Parametrised test functions expand into multiple collected cases, so per-file counts are collected cases rather than `def test_` line counts.

## Determinism and seeds

- Tests that split data or fit stochastic models rely on the package defaults (`random_state=42`) and assert reproducibility explicitly: split determinism (`test_make_train_test_split_deterministic`), CV determinism (`test_cross_validate_pipeline_is_deterministic`), save/load round trips.
- Assertions on real dataset facts use the known CSV values (891 rows, 342 survived / 549 died, 38.38%, missing Age 177, Cabin 687, Embarked 2, survival rates by sex/class) with tolerances where appropriate.
- CLI tests that would otherwise run a full eight-model comparison use a `fast_compare` monkeypatched fixture or small `--cv 2` settings to stay fast.

## Fast-test constraints

- The full suite is expected to stay in the seconds range (target well under 25 s). Avoid adding slow `GridSearchCV` runs, large hyperparameter sweeps or full-dataset fits of expensive ensembles.
- When testing `compare_models()` or CLI `compare`, restrict to 2–3 fast models (`logistic_regression`, `decision_tree`, `gaussian_nb`) or monkeypatch the comparison function; small CV folds (`cv=2`) are acceptable in CLI integration tests.
- Use `tmp_path` for any file writes (models, JSON, Markdown, edited CSVs) so tests never touch the repository's tracked files.
- Tests should not require network access or optional packages beyond `requirements-dev.txt`.

## Adding tests

1. Put new tests in the matching `tests/test_<module>.py` file and reuse fixtures from `conftest.py`.
2. Cover the happy path, boundary cases and error paths (custom exception types/messages where part of the public contract).
3. For a new feature or model, add tests for its registry entry, pipeline integration, CLI reachability where relevant and docs/report updates.
4. For bug fixes, add a regression test that fails before the fix and passes after.
5. Run `pytest -q` before committing and keep the suite fast and deterministic.

## Related documentation

- [CONTRIBUTING.md](../CONTRIBUTING.md) — development workflow and conventions
- [ARCHITECTURE.md](ARCHITECTURE.md) — how tests fit alongside the package
- [USAGE.md](USAGE.md) — CLI and Python usage the tests exercise
