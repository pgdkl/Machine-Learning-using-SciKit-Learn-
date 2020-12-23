# Usage

This page is the reference for the command-line interface (`python -m titanic.cli ...`), model persistence and using the package directly from Python.

## Before you start

Run commands from the repository root. The package source lives in `src/`, so either put `src` on `PYTHONPATH` or install the project into your environment (packaging/editable install is on the [ROADMAP.md](ROADMAP.md)).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH="src"
python -m titanic.cli --version  # titanic-ml 0.2.0
```

`pytest` does not need `PYTHONPATH` because `pyproject.toml` sets `pythonpath = ["src"]`.

## Command overview

```
python -m titanic.cli [-h] [--version] {overview,evaluate,compare,train,predict} ...
```

| Command | Purpose | Writes files? |
| ------- | ------- | ------------- |
| `overview` | Print summary statistics of the bundled 891-passenger dataset | No |
| `evaluate` | Train, test-split evaluate and cross-validate one model | No |
| `compare` | Compare all eight registered models on one train/test split | Optional JSON / Markdown |
| `train` | Fit a model on all 891 rows and persist the pipeline | Yes (`--output`) |
| `predict` | Predict survival for example passengers, JSON input or flag-built passenger | No |

Global flags: `-h`/`--help` on any command; `--version` prints `titanic-ml 0.2.0`.

## `overview`

```bash
python -m titanic.cli overview
```

Prints rows, survived/died counts, survival rate as a percentage, missing counts and percentages for all 12 columns, and class, sex and embarkation-port counts. Expected key lines: `Rows: 891`, `Survived: 342`, `Died: 549`, `Survival rate: 38.38%`, `Age: 177 (19.87%)`, `Cabin: 687 (77.10%)`, `Embarked: 2 (0.22%)`.

## `evaluate`

```bash
python -m titanic.cli evaluate [--model MODEL] [--test-size TEST_SIZE] [--random-state RANDOM_STATE] [--cv CV]
```

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--model` | `logistic_regression` | Registered model name (see [MODELS.md](MODELS.md) for the eight names) |
| `--test-size` | `0.2` | Fraction held out for the test split; split is stratified on `Survived` |
| `--random-state` | `42` | Seed for split, model and CV folds |
| `--cv` | `5` | Stratified CV folds on the training split; values below 2 skip CV |

Example:

```bash
python -m titanic.cli evaluate --model logistic_regression
```

```text
Logistic Regression
Accuracy:  0.8380
Precision: 0.8125
Recall:    0.7536
F1:        0.7820
ROC AUC:   0.8777
Confusion matrix:
  TN: 98  FP: 12
  FN: 17  TP: 52
Cross-validation accuracy: 0.8231 +/- 0.0204 (5 folds)
```

Exact decimals can vary slightly with library versions; the current recorded comparison lives in `reports/model_comparison.md`.

## `compare`

```bash
python -m titanic.cli compare [--cv CV] [--random-state RANDOM_STATE] [--output PATH] [--markdown PATH]
```

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--cv` | `5` | CV folds on the training split for each model (`< 2` skips CV, printed as `N/A`) |
| `--random-state` | `42` | Seed for the split, models and CV |
| `--output` | none | Write full comparison rows as JSON to this path |
| `--markdown` | none | Write the comparison as a Markdown table to this path |

The command fits all eight models on the same 80/20 stratified split, prints a plain-text table (`Model`, `Accuracy`, `Precision`, `Recall`, `F1`, `ROC AUC`, `CV Acc`, `Fit(s)`) sorted by F1 descending, then accuracy, then model name, and runs 5-fold CV on training rows only. Example with saved artifacts:

```bash
python -m titanic.cli compare --cv 5 --output reports/cli_comparison.json --markdown reports/cli_comparison.md
```

If only `--markdown` is given, the JSON is written next to it with a `.json` suffix. Running `compare` takes a few seconds (the tree ensembles dominate fit time).

## `train`

```bash
python -m titanic.cli train [--model MODEL] [--output OUTPUT] [--random-state RANDOM_STATE]
```

| Flag | Default | Meaning |
| ---- | ------- | ------- |
| `--model` | `random_forest` | Registered model name to fit on **all** 891 rows |
| `--output` | `models/titanic_model.joblib` | Destination file for the fitted pipeline (parent dirs created) |
| `--random-state` | `42` | Seed passed to the estimator |

Example:

```bash
python -m titanic.cli train --model random_forest --output models/titanic_model.joblib
```

```text
Model: Random Forest
Training rows: 891
Saved model to: models/titanic_model.joblib
```

The saved object is the complete `sklearn.pipeline.Pipeline` (feature engineering + preprocessing + classifier), so it can score raw passenger DataFrames directly.

## `predict`

```bash
python -m titanic.cli predict [--model-path MODEL_PATH] [--train] [--model MODEL]
                              [--input INPUT_PATH] [--examples]
                              [--name NAME] [--pclass {1,2,3}] [--sex {male,female}]
                              [--age AGE] [--sibsp SIBSP] [--parch PARCH]
                              [--fare FARE] [--embarked {S,C,Q}]
```

**Choosing the model**

- `--model-path PATH` loads a persisted pipeline (see `train`). Missing files produce `Error: Model file not found: ...`.
- Without `--model-path`, the CLI trains a fresh model **in memory** on all 891 rows using `--model` (default `random_forest`). `--train` is accepted as an explicit way to request the same thing; it does not save the model to disk.

**Choosing the passenger(s)** — pick one source:

1. `--examples` — runs the four built-in `EXAMPLE_PASSENGERS` (first-class woman, third-class man, second-class child, first-class older man) and prints a JSON list including each `profile`.
2. `--input FILE.json` — a JSON file containing one passenger object (prints one JSON object) or a list of objects (prints a JSON list). If an object has `"profile"`, it is echoed in that item's output. Required keys per passenger object: `Pclass`, `Sex`, `SibSp`, `Parch`, `Fare`. Optional: `Age` (omit, `null` or `""` to let the pipeline impute it), `Embarked` (defaults to `"S"`), `Name` (defaults to `""`, title becomes `Rare`), `Ticket`, `Cabin`.
3. Single-passenger flags — requires `--pclass` and `--sex`; `--sibsp` defaults to `0`, `--parch` to `0`, `--fare` to `32.0`, `--embarked` to `S`; `--age` is optional (omitted = missing, imputed); `--name` is optional.

| Flag | Default | Notes |
| ---- | ------- | ----- |
| `--model` | `random_forest` | Registered model name used when training in memory |
| `--pclass` | none (required for single) | `1`, `2` or `3` |
| `--sex` | none (required for single) | `male` or `female` (case-insensitive) |
| `--age` | none | Years, 0–120; leave out if unknown |
| `--sibsp` | `0` | Non-negative integer |
| `--parch` | `0` | Non-negative integer |
| `--fare` | `32.0` | Non-negative number |
| `--embarked` | `S` | `S`, `C` or `Q` (case-insensitive) |
| `--name` | none | Optional full name; only the title is used (e.g. `"Doe, Master. John"` → `Master`) |

Examples:

```bash
python -m titanic.cli predict --model-path models/titanic_model.joblib --examples
python -m titanic.cli predict --model-path models/titanic_model.joblib --input passengers.json
python -m titanic.cli predict --model-path models/titanic_model.joblib \
  --pclass 3 --sex male --age 24 --sibsp 0 --parch 0 --fare 8.5 --embarked S
python -m titanic.cli predict --train --model logistic_regression --pclass 1 --sex female --fare 80
```

JSON output shape (pretty-printed with `indent=2`):

```json
{
  "prediction": "did_not_survive",
  "survived": false,
  "probability": 0.1988,
  "label": "Did not survive"
}
```

`prediction` is `"survived"` or `"did_not_survive"`; `survived` is a boolean; `label` is `"Survived"` or `"Did not survive"`. `probability` is the positive-class probability rounded to 4 decimals, or `null` for models without `predict_proba` (e.g. `linear_svc`). Example passenger JSON:

```json
{
  "profile": "First-class woman",
  "Pclass": 1,
  "Sex": "female",
  "Age": 28,
  "SibSp": 0,
  "Parch": 0,
  "Fare": 80.0,
  "Embarked": "C"
}
```

## Errors and exit codes

| Code | Meaning |
| ---- | ------- |
| `0` | Success |
| `1` | Handled application error (`ValueError`, `FileNotFoundError`, `UnknownModelError`); prints `Error: <message>` to stderr, e.g. unknown model name (message lists available models), missing model file, invalid passenger fields, JSON input that is not an object/list, or missing `--pclass`/`--sex` with no `--examples`/`--input`. |
| `2` | argparse usage error: unknown or missing command, invalid `--pclass` choice, malformed flags, etc. |

Invalid field examples that raise `ValueError` (exit 1 or shown in `Error:` output): `Pclass` outside {1,2,3}, `Sex` not `male`/`female`, negative `SibSp`/`Parch`/`Fare`, non-finite numbers, `Age` outside 0–120, `Embarked` not in `S`/`C`/`Q`, booleans or wrong types in JSON.

## Saving and loading models

- `train` writes a joblib file (default `models/titanic_model.joblib`, relative to the current working directory) and creates the parent folder.
- Load it with `--model-path` or `titanic.predict.load_model(path)`.
- A saved pipeline is tied to the Python, NumPy, pandas and scikit-learn versions that created it. Loading across major versions may emit warnings or fail; retrain with `train` in the target environment. Do not commit generated model files unless your workflow explicitly needs a fixed artifact.
- The default `train` model is `random_forest`, but any of the eight registered names works (`--model logistic_regression`, `--model linear_svc`, etc.).

## Using the package from Python

Top-level `titanic` re-exports the data, feature and model registries. Evaluation, prediction and CLI helpers are imported from their submodules.

```python
from titanic import (
    load_data, dataset_overview, survival_by,
    split_features_target, make_train_test_split,
    add_engineered_features, build_preprocessor, build_pipeline,
    build_model, get_model_label, MODEL_NAMES, PARAM_GRIDS,
)

df = load_data()                          # bundled passengerdetails.csv
overview = dataset_overview(df)           # rows=891, survived=342, ...
df.groupby("Sex")["Survived"].mean()      # quick look; or survival_by(df, "Sex")

X, y = split_features_target(df)          # ten raw features, target Survived
X_train, X_test, y_train, y_test = make_train_test_split(X, y)  # 80/20, stratified, seed 42

pipeline = build_pipeline(build_model("logistic_regression"))
pipeline.fit(X_train, y_train)
pipeline.predict(X_test.head(3))
```

Evaluation and comparison helpers:

```python
from titanic.evaluate import (
    evaluate_model, cross_validate_pipeline, compare_models,
    format_metrics, format_comparison_table, save_comparison,
)

metrics = evaluate_model(pipeline, X_test, y_test)   # accuracy, precision, recall, f1, roc_auc, confusion
cv = cross_validate_pipeline("logistic_regression", X_train, y_train, cv=5)
rows = compare_models(X_train, y_train, X_test, y_test)  # all eight models, sorted by F1
print(format_metrics(metrics, title="Logistic Regression"))
print(format_comparison_table(rows))
save_comparison(rows, "reports/comparison.json", "reports/comparison.md")
```

Prediction, persistence and tuning:

```python
from sklearn.model_selection import GridSearchCV
from titanic import PARAM_GRIDS, build_model, build_pipeline
from titanic.predict import (
    prepare_passenger, predict_passenger,
    train_final_model, save_model, load_model,
)

# Tune with CV on a training split only (never score the test split here)
search = GridSearchCV(build_pipeline(build_model("random_forest")),
                      PARAM_GRIDS["random_forest"], cv=5, scoring="accuracy")
search.fit(X_train, y_train)
print(search.best_params_, round(search.best_score_, 4))

final = train_final_model("random_forest")       # fits on all 891 rows
save_model(final["pipeline"], "models/titanic_model.joblib")
loaded = load_model("models/titanic_model.joblib")

result = predict_passenger(loaded, {
    "Pclass": 1, "Sex": "female", "Age": 28,
    "SibSp": 0, "Parch": 0, "Fare": 80.0, "Embarked": "C",
})
# {'prediction': 'survived', 'survived': True, 'probability': 0.9192, 'label': 'Survived'}
```

Individual pipeline steps can also be used directly: `add_engineered_features(df)` returns a copy with `Title`, `FamilySize`, `IsAlone` and `FarePerPerson`; `build_preprocessor().fit_transform(engineered)` returns the numeric design matrix. Remember that a preprocessor fitted on a full dataset would leak into later splits — prefer `build_pipeline()` unless you are doing exploratory inspection.

## Related documentation

- [EXPERIMENTS.md](EXPERIMENTS.md) — running the analysis scripts and regenerating reports
- [MODELS.md](MODELS.md) — registered model names and defaults
- [ARCHITECTURE.md](ARCHITECTURE.md) — module responsibilities and data flow
- [EVALUATION.md](EVALUATION.md) — how to read the printed metrics
- [TESTING.md](TESTING.md) — running and extending the test suite
