# Contributing

Thanks for taking a look at the project. It started as a 2018 course notebook and is maintained as a small, readable, reproducible scikit-learn example, so contributions should keep it simple, tested and honest about its limits. This guide covers the development setup, coding conventions, testing expectations and commit style.

## Development setup

Requirements: Python 3.10 or newer (the project metadata declares `requires-python = ">=3.10"`).

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt  # runtime deps + pytest + nbformat
pytest -q
```

`requirements.txt` pins minimum versions of the runtime libraries (`pandas>=1.5`, `numpy>=1.23`, `scikit-learn>=1.2`, `joblib>=1.2`); `requirements-dev.txt` adds `pytest>=7.0` and `nbformat>=5.0` for tests and notebook validation. The package lives under `src/titanic/` and is used directly via `python -m titanic.cli ...` from the repository root (pytest adds `src` to the path via `pyproject.toml`). If your shell does not pick it up, set `PYTHONPATH=src` or install in editable mode.

Quick smoke check after setup:

```bash
python -m titanic.cli overview
python -m titanic.cli evaluate --model logistic_regression
```

## Coding conventions

- **PEP 8**, four-space indentation, line lengths kept readable (~88 characters), imports grouped standard library / third-party / local.
- **Type hints and docstrings where they help.** Public functions in `src/titanic/` use NumPy-style docstrings describing parameters, returns and raised exceptions. Keep them accurate when changing behaviour.
- **Python 3.10+ compatible, no new runtime dependencies** beyond `requirements.txt` without discussion. Avoid APIs removed in recent pandas/scikit-learn releases (e.g. use `OneHotEncoder(sparse_output=False)` rather than the removed `sparse=` argument).
- **Deterministic by default.** Any randomised step (splits, CV folds, estimators, resampling) must accept and pass a `random_state`, defaulting to `42`. New estimators in `build_model()` should accept `random_state` through the existing mechanism. Tests must not depend on unseeded randomness.
- **No data leakage.** Feature engineering stays stateless inside `FunctionTransformer`; imputation, scaling and encoding stay inside the pipeline (`build_preprocessor()` / `build_pipeline()`). Never fit a preprocessor or scaler on the full dataset or the test split. Cross-validation folds must be fitted independently. Tune hyperparameters using CV on training data, not by evaluating the test set.
- **No manual edits to `passengerdetails.csv` or `CS2500Project.ipynb`.** They are the historical record of the 2018 project and are guarded by `tests/test_dataset.py`. Derived data belongs in `reports/`.
- **Single source of truth for registries.** Add a model in `models.py` (`MODEL_NAMES`, `MODEL_LABELS`, `build_model`, `PARAM_GRIDS`) and let the CLI, analysis scripts, notebooks and docs pick it up from there.
- **Keep generated artifacts out of hand-editing.** Reports in `reports/` are produced by scripts in `analysis/`; if you fix a script, rerun it rather than editing its output.
- **Reasonable ML hygiene.** No causal claims in comments, docs or outputs; don't introduce metrics that are not defined in `evaluate.py`; keep outputs rounded consistently (4 decimals for metrics).

## Tests for new features or models

- Run the full suite before opening a pull request: `pytest -q` (177 tests, roughly 2–3 seconds at time of writing). All tests must pass.
- **New feature engineering:** add unit tests for values, immutability, missing/edge inputs, column constants and pipeline integration in `tests/test_features.py`; update `NUMERIC_FEATURES`/`CATEGORICAL_FEATURES` and the docs if the feature set changes.
- **New model:** add tests in `tests/test_models.py` for class, labels, defaults, overrides and `PARAM_GRIDS` keys; verify it works through `build_pipeline()` and appears in `compare_models()`; update `docs/MODELS.md` and the README results after regenerating reports.
- **Evaluation/CLI/predict changes:** add tests to the matching file (`test_evaluate.py`, `test_predict.py`, `test_cli.py`), including error paths and exit codes.
- **Keep tests fast:** no slow `GridSearchCV` or full sweeps in the suite; use small subsets, `cv=2`, fast models or monkeypatching; write only to `tmp_path`.
- If you add an analysis script or notebook, document it in `docs/EXPERIMENTS.md` / `docs/NOTEBOOK_GUIDE.md` and make sure it runs from the repository root.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
<type>(<optional scope>): <short summary>
```

Common types: `feat` (new capability), `fix` (bug fix), `test`, `docs`, `refactor`, `chore` (tooling/config), `analysis` or `feat(analysis)` for experiment scripts, `docs(reports)` for regenerated reports, `notebooks` or `docs(notebooks)` for notebook work. Examples:

- `feat(features): add FarePerPerson engineered feature`
- `fix(evaluate): compute CV on training rows only`
- `test(cli): cover predict errors and argparse exits`
- `docs: expand usage guide for predict JSON input`
- `docs(reports): add model comparison report`

Keep commits focused; describe **why** in the body when it is not obvious. Don't mix unrelated refactors with behaviour changes.

## Documentation and reports

- **When results change, update the reports and any docs quoting them.** Rerun the relevant `analysis/` scripts so `reports/` is regenerated, then update numbers in `README.md` and `docs/EXPERIMENTS.md` (and any other page quoting metrics). Quote numbers only from generated reports.
- **Keep the docs index in sync.** New docs pages should be linked from `README.md` and, where relevant, from related pages.
- **Notebooks:** `notebooks/01_data_exploration.ipynb` and `notebooks/02_modeling_and_evaluation.ipynb` are committed unexecuted as reading copies. If you change one, keep outputs cleared and regenerate report artifacts with the `analysis/` scripts rather than committing ad-hoc numbers.
- **Tone and responsible ML:** this is a historical dataset and an educational project. Avoid claims about real-world risk, medical advice, or causal effects of sex, class or fare; keep disclaimers and limitations intact.

## Reporting issues

Please include the command you ran, the full traceback or output, your Python and library versions (`pip list`) and whether the original CSV/notebook were modified. For result discrepancies, mention the report file and whether the issue reproduces after rerunning the corresponding analysis script.
