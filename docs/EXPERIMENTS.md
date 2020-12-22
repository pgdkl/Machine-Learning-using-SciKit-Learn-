# Experiments

This page explains how to reproduce every experiment in the repository, what each script in `analysis/` writes under `reports/`, the protocol behind the numbers, and a summary of the recorded results. Every number quoted here comes from the generated report files unless marked as illustrative.

## Running the experiments

Prerequisites: Python 3.10+, runtime and pytest/notebook dependencies installed (`pip install -r requirements-dev.txt`), and commands run from the **repository root**. Each script inserts `src/` into `sys.path` itself, so `PYTHONPATH=src` is not required for `python analysis/<script>.py` (it is only needed for `python -m titanic.cli ...`).

```bash
source .venv/bin/activate
python analysis/eda.py                 # ~2 s
python analysis/benchmark.py           # ~4 s
python analysis/tune.py                # ~10 s
python analysis/feature_importance.py  # ~8 s
python analysis/ablation.py            # ~8 s
python analysis/learning_curve.py      # ~6 s
python analysis/predict_examples.py    # ~2 s
```

The timings are approximate single-run wall-clock times on a laptop CPU (order of magnitude; total about 40 s for all seven scripts, single-threaded script execution plus scikit-learn parallelism in the forest). Each command prints a short progress/summary line and is safe to rerun.

| Script | Writes to `reports/` | Typical runtime |
| ------ | -------------------- | --------------- |
| `analysis/eda.py` | `eda_overview.md`, `eda_survival_by_sex.md`, `eda_survival_by_class.md`, `eda_age_family.md`, `eda_embarkation_fare.md`, `eda_titles_correlations.md`, `eda_metrics.json` | ~2 s |
| `analysis/benchmark.py` | `model_comparison.md`, `model_comparison.json` | ~4 s |
| `analysis/tune.py` | `hyperparameter_tuning.md`, `hyperparameter_tuning.json` | ~10 s |
| `analysis/feature_importance.py` | `feature_importance.md`, `feature_importance.json` | ~8 s |
| `analysis/ablation.py` | `feature_ablation.md`, `feature_ablation.json` | ~8 s |
| `analysis/learning_curve.py` | `learning_curve.md`, `learning_curve.json` | ~6 s |
| `analysis/predict_examples.py` | `example_predictions.md`, `example_predictions.json` | ~2 s |

Scripts overwrite their outputs under `reports/` in place. Committed reports are deterministic (seeds fixed, measured fit times omitted or normalised), so rerunning should produce the same files apart from harmless library-version rounding. Python and library versions used for verification: pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0; the benchmark and feature-importance scripts suppress scikit-learn's `FutureWarning` about `SVC(probability=True)` so console output stays readable.

## Experiment protocol

All experiments share the same rules so their numbers can be compared:

- **Data:** `passengerdetails.csv` (891 passengers, 38.38% survived) loaded through `titanic.load_data()` with schema validation; the CSV is never modified.
- **Split:** stratified 80/20 train/test split with `random_state=42`, giving **712 training rows and 179 held-out test rows** (69 survivors in test). The same split is reused across scripts.
- **Pipeline:** every model goes through `build_pipeline(build_model(name, random_state=42))` — the same engineered features (`Title`, `FamilySize`, `IsAlone`, `FarePerPerson`), median/mode imputation, `StandardScaler` and `OneHotEncoder` fitted inside the pipeline.
- **Cross-validation:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the **training split only**. CV results are reported as mean and standard deviation of accuracy over the five folds.
- **Tuning:** `GridSearchCV` with the same 5-fold stratified splitter over `PARAM_GRIDS`, scoring accuracy, refit on the full training split. Hyperparameters are selected by CV on training rows; the test split is only used to report the tuned model's holdout metrics afterwards. `gaussian_nb` has an empty grid and is not tuned.
- **No test-set selection:** models, features and hyperparameters are not chosen by repeatedly scoring the test split. The test metrics for all eight models are reported side by side, including those that do worse.
- **Seeds and ordering:** `random_state=42` is passed to the split, every estimator, CV, `GridSearchCV` and permutation importance; comparison rows are sorted by F1 descending, accuracy descending, then model name.

## `analysis/eda.py` — exploratory data analysis

```bash
python analysis/eda.py
```

Computes descriptive statistics from the full dataset using the package helpers (`dataset_overview`, `survival_by`, `add_engineered_features`, `extract_title`) and writes seven files:

| Output | Contents |
| ------ | -------- |
| `reports/eda_overview.md` | Shape, target counts, class/sex/embarkation counts, missing values |
| `reports/eda_survival_by_sex.md` | Survival counts and rates by sex |
| `reports/eda_survival_by_class.md` | Survival by passenger class and class × sex |
| `reports/eda_age_family.md` | Age summary and survival by age band, family size and travelling alone |
| `reports/eda_embarkation_fare.md` | Survival by port (and port × class), fare summaries by class/outcome and fare bands |
| `reports/eda_titles_correlations.md` | Normalised title groups and Pearson/Spearman correlations with `Survived` |
| `reports/eda_metrics.json` | Consolidated machine-readable metrics behind all six Markdown reports |

**Recorded highlights:**

- 891 passengers, 342 survived (38.38%) / 549 died (61.62%); missing: `Age` 177 (19.87%), `Cabin` 687 (77.10%), `Embarked` 2 (0.22%).
- **Sex:** female 74.20% (233/314) vs. male 18.89% (109/577) — a gap of 55.31 percentage points.
- **Class:** first 62.96% (136/216), second 47.28% (87/184), third 24.24% (119/491), falling monotonically. Within class × sex: 1st female 96.81% vs. 1st male 36.89%; 2nd female 92.11% vs. 2nd male 15.74%; 3rd female 50.00% vs. 3rd male 13.54%.
- **Age:** highest recorded survival in the 0–11 band (57.35%, 39/68), lowest in 60+ (26.92%, 7/26); passengers with missing age survived at 29.38% (52/177).
- **Family:** solo travellers (`FamilySize=1`, 537 passengers) survived at 30.35% vs. 50.56% for those with family aboard. Families of 4 had the highest rate (72.41%, 21/29), while family parties of five or more (62 passengers across sizes 5, 6, 7, 8 and 11) had only 10 survivors between them (16.13%).
- **Embarkation and fare:** Cherbourg 55.36%, Queenstown 38.96%, Southampton 33.70% (port differences partly reflect class mix). Median fare was £26.00 for survivors vs. £10.50 for those who died; survival by fare band rises from 19.94% (£0–9.99) to 73.58% (£100+).
- **Titles:** `Mrs` 79.37% and `Miss` 70.27% highest, `Master` 57.50%, `Rare` 34.78%, `Mr` 15.67% lowest.
- **Correlations with `Survived` (Pearson):** strongest negative `Pclass` (r = −0.3385), strongest positive `Fare` (r = 0.2573); `FarePerPerson` 0.2216, `IsAlone` −0.2034, `Age` −0.0772 (714 rows with recorded age).

These are descriptive associations in a historical dataset, not causal effects (see [LIMITATIONS_AND_ETHICS.md](LIMITATIONS_AND_ETHICS.md)).

## `analysis/benchmark.py` — model comparison

```bash
python analysis/benchmark.py
```

Runs `compare_models()` over all eight registered models with default hyperparameters on the shared split and 5-fold CV on training rows, prints the comparison table (including wall-clock fit times) to the console, and writes:

- `reports/model_comparison.json` — one sorted object per model with `model`, `label`, `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `confusion` (`tn`/`fp`/`fn`/`tp`), `cv_mean`, `cv_std`.
- `reports/model_comparison.md` — setup, results table, confusion matrices and highlights for the committed report. Fit timings are omitted from both committed files so the outputs are reproducible across machines.

**Recorded results** (sorted by test F1):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV Acc ± std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear SVM | 0.8436 | 0.8254 | 0.7536 | 0.7879 | 0.8788 | 0.8230 ± 0.0244 |
| Logistic Regression | 0.8380 | 0.8125 | 0.7536 | 0.7820 | 0.8777 | 0.8231 ± 0.0204 |
| Decision Tree | 0.8212 | 0.7534 | 0.7971 | 0.7746 | 0.8509 | 0.8189 ± 0.0252 |
| Gradient Boosting | 0.8324 | 0.8197 | 0.7246 | 0.7692 | 0.8453 | 0.8231 ± 0.0251 |
| RBF SVM | 0.8268 | 0.8276 | 0.6957 | 0.7559 | 0.8460 | 0.8216 ± 0.0216 |
| Gaussian Naive Bayes | 0.8045 | 0.7297 | 0.7826 | 0.7552 | 0.8455 | 0.7978 ± 0.0282 |
| Random Forest | 0.8045 | 0.7742 | 0.6957 | 0.7328 | 0.8489 | 0.8203 ± 0.0312 |
| K-Nearest Neighbours | 0.7765 | 0.7458 | 0.6377 | 0.6875 | 0.8618 | 0.8048 ± 0.0241 |

**Highlights from the report:**

- Best test F1 and best test accuracy: **Linear SVM** (F1 0.7879, accuracy 0.8436, recall 0.7536, confusion `TN=99, FP=11, FN=17, TP=52`).
- Best mean CV accuracy: **Logistic Regression** (0.8231 ± 0.0204), essentially tied with Gradient Boosting (0.8231 ± 0.0251) and Linear SVM (0.8230 ± 0.0244).
- Linear and margin-based models lead on this split, while the default random forest trails on test F1 (0.7328) despite CV accuracy of 0.8203 ± 0.0312. Decision Tree and Gaussian Naive Bayes have the highest recall (0.7971 and 0.7826) but lower precision, i.e. they find more survivors at the cost of more false alarms.
- Every model is far above the 0.6162 majority-class accuracy baseline, and ROC AUC ranges from 0.8453 to 0.8788.

## `analysis/tune.py` — hyperparameter tuning

```bash
python analysis/tune.py
```

For every registered model with a non-empty `PARAM_GRIDS` entry (all except `gaussian_nb`), fits `GridSearchCV` over the pipeline with 5-fold stratified CV on the training split, scoring accuracy. It compares the tuned configuration with the same model's default hyperparameters on (a) training-split CV and (b) the held-out test split, and writes:

- `reports/hyperparameter_tuning.json` — per-model best parameters, best CV score, default CV summary, tune/default holdout metrics and deltas, plus config and skipped models.
- `reports/hyperparameter_tuning.md` — best parameters and CV accuracy, tuned holdout metrics, comparison with defaults and highlights.

**Recorded results:**

| Model | Best parameters | Tuned CV Acc | Default CV Acc | Tuned holdout Acc | Tuned holdout F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic Regression | `C=1.0` | 0.8231 | 0.8231 | 0.8380 | 0.7820 |
| Linear SVM | `C=0.1` | 0.8245 | 0.8230 | 0.8436 | 0.7879 |
| RBF SVM | `C=1.0`, `gamma=0.05` | 0.8329 | 0.8216 | 0.8380 | 0.7786 |
| Decision Tree | `max_depth=3` | 0.8260 | 0.8189 | 0.8212 | 0.7746 |
| Random Forest | `max_depth=10`, `n_estimators=200` | 0.8273 | 0.8203 | 0.8045 | 0.7287 |
| Gradient Boosting | `learning_rate=0.1`, `n_estimators=100` | 0.8231 | 0.8231 | 0.8324 | 0.7692 |
| K-Nearest Neighbours | `n_neighbors=11` | 0.8118 | 0.8048 | 0.8101 | 0.7302 |

**Highlights from the report:**

- Highest tuned CV accuracy: **RBF SVM** (0.8329, a +0.0113 gain over its default CV accuracy). Tuned RBF SVM also improves holdout accuracy from 0.8268 to 0.8380 and F1 from 0.7559 to 0.7786.
- Best tuned holdout accuracy remains **Linear SVM** (0.8436, F1 0.7879); tuning its `C` to 0.1 raises CV accuracy slightly (+0.0015) without changing holdout metrics.
- Largest holdout accuracy gain from tuning: **K-Nearest Neighbours** (+0.0336, 0.7765 → 0.8101; F1 +0.0427, 0.6875 → 0.7302) with `n_neighbors=11`.
- Holdout accuracy improved for 2 models (RBF SVM, KNN), was unchanged for 5 and decreased for 0; Random Forest's tuned holdout F1 slipped slightly (−0.0041, 0.7328 → 0.7287).
- Overall, gains are modest and mostly within a few test passengers; CV accuracy improves more consistently than the single 179-row holdout split.

## `analysis/feature_importance.py` — permutation importance

```bash
python analysis/feature_importance.py
```

Fits the default **Random Forest** pipeline on the training split and measures `sklearn.inspection.permutation_importance` on the held-out test split (`scoring='accuracy'`, `n_repeats=10`, `random_state=42`), reporting the mean accuracy drop and standard deviation across repeats. It checks importance in two ways:

1. **Transformed features** — permuting each column of the preprocessed numeric design matrix (`Age`, `Fare`, `FamilySize`, `FarePerPerson`, and individual one-hot columns such as `Title_Master`, `Sex_male`, `Pclass_1`).
2. **Raw columns through the full pipeline** — shuffling each raw input column (e.g. `Name` changes the derived `Title`; `Ticket` and `Cabin` are dropped and score 0).

Outputs: `reports/feature_importance.json` and `reports/feature_importance.md`. Holdout accuracy of the fitted forest is 0.8045.

**Recorded results:**

- **Top transformed features:** `Title_Master` (+0.0268 mean accuracy drop), `Title_Mr` (+0.0257), `Age` (+0.0196), `FamilySize` (+0.0134), `Sex_male` (+0.0084), `Sex_female` (+0.0078). Many individual one-hot columns have near-zero or negative mean values (e.g. `FarePerPerson` −0.0240, `Embarked_C` −0.0207, `Pclass_1` −0.0162) because shuffling one indicator leaves correlated indicators intact, and a negative value on a 179-row split is noise rather than evidence of harm.
- **Raw-column permutation (cleaner group view):** `Sex` +0.1050, `Name` +0.0458, `Age` +0.0196, `Pclass` +0.0173, `SibSp` +0.0145, `Fare` +0.0112, `Cabin` 0.0000, `Ticket` 0.0000, `Embarked` −0.0050, `Parch` −0.0089.
- **Interpretation:** `Sex` is by far the largest raw-column driver, followed by `Name` (through title), with `Age` and `Pclass` next — consistent with the EDA splits. Importance is model- and split-specific, correlated features share signal, and the numbers describe what this fitted forest relies on, not causal effects.

## `analysis/ablation.py` — feature-set ablation

```bash
python analysis/ablation.py
```

Tests whether the engineered features actually help by evaluating five feature sets with two models (Logistic Regression and Random Forest, configured to match package defaults): 5-fold stratified CV on the training split (accuracy and F1) plus accuracy, precision, recall, F1 and ROC AUC on the held-out test split. To support arbitrary feature subsets, the script builds the pipelines directly from scikit-learn components and estimators while still using the package for loading and splitting the data.

Feature sets compared:

- **Baseline 4 features** (`baseline_4_features`): raw `Pclass`, `Sex`, `Age`, `Fare` only — the same inputs as the 2018 notebook, but with the current imputation/scaling/encoding pipeline.
- **Full engineered pipeline** (`full_engineered`): numeric `Age`, `Fare`, `FamilySize`, `FarePerPerson`; categorical `Pclass`, `Sex`, `Embarked`, `Title`, `IsAlone`.
- **Drop Title**, **Drop FamilySize + IsAlone**, **Drop FarePerPerson**: full pipeline with the named engineered inputs removed.

Outputs: `reports/feature_ablation.json` and `reports/feature_ablation.md`.

**Recorded results (CV accuracy mean ± std; holdout accuracy / holdout F1):**

| Model | Feature set | CV Acc | Holdout Acc | Holdout F1 |
| --- | --- | --- | ---: | ---: |
| Logistic Regression | Baseline (Pclass, Sex, Age, Fare) | 0.7950 ± 0.0237 | 0.7877 | 0.7121 |
| Logistic Regression | Full engineered pipeline | 0.8231 ± 0.0204 | 0.8380 | 0.7820 |
| Logistic Regression | Drop Title | 0.7992 ± 0.0142 | 0.7989 | 0.7231 |
| Logistic Regression | Drop FamilySize + IsAlone | 0.8076 ± 0.0225 | 0.7821 | 0.7023 |
| Logistic Regression | Drop FarePerPerson | 0.8216 ± 0.0190 | 0.8380 | 0.7820 |
| Random Forest | Baseline (Pclass, Sex, Age, Fare) | 0.8259 ± 0.0238 | 0.7933 | 0.7040 |
| Random Forest | Full engineered pipeline | 0.8203 ± 0.0312 | 0.8045 | 0.7328 |
| Random Forest | Drop Title | 0.8217 ± 0.0280 | 0.7989 | 0.7097 |
| Random Forest | Drop FamilySize + IsAlone | 0.8231 ± 0.0355 | 0.7989 | 0.7143 |
| Random Forest | Drop FarePerPerson | 0.8216 ± 0.0192 | 0.8212 | 0.7460 |

**Highlights from the report:**

- **Logistic Regression benefits clearly from the full engineered pipeline:** +0.0281 CV accuracy and +0.0503 holdout accuracy (holdout F1 +0.0699) versus the 4-feature baseline. Among drop-one variants, dropping `Title` hurts most (CV accuracy −0.0239 vs. full; holdout accuracy 0.7989 vs. 0.8380), followed by dropping `FamilySize` + `IsAlone` (−0.0155 CV); dropping `FarePerPerson` changes CV accuracy by only −0.0015 and leaves holdout accuracy/F1 unchanged (ROC AUC 0.8773 vs. 0.8777).
- **Random Forest changes are smaller and mixed:** versus the 4-feature baseline, the full pipeline has slightly lower CV accuracy (−0.0056) but higher holdout accuracy (+0.0112) and F1 (+0.0288). Every drop-one variant has CV accuracy within +0.0028 of the full pipeline, while holdout results vary by a few passengers: `Drop FarePerPerson` posts the best forest holdout accuracy (0.8212, F1 0.7460), whereas `Drop Title` and `Drop FamilySize + IsAlone` are each −0.0056 accuracy / −0.0231 and −0.0185 F1 vs. full.
- **Caveats (from the report):** deltas come from one 179-row test split and are sensitive to split noise; dropping `FamilySize` and `IsAlone` keeps `FarePerPerson`, which is still computed from family size, so this ablates model inputs rather than the arithmetic.

## `analysis/learning_curve.py` — learning curve

```bash
python analysis/learning_curve.py
```

Uses `sklearn.model_selection.learning_curve` with the default Random Forest pipeline to see how training and validation accuracy change as more training rows become available. Unlike the benchmark, this diagnostic cross-validates over **all 891 passengers** with `StratifiedKFold(5, shuffle=True, random_state=42)`, `scoring='accuracy'`, and training-set fractions `[0.2, 0.4, 0.6, 0.8, 1.0]` (142, 284, 427, 569 and 712 rows per fold). The report notes that these CV scores are therefore not directly comparable to the benchmark CV, which uses only the 712-row training split.

Outputs: `reports/learning_curve.json` and `reports/learning_curve.md`.

**Recorded results:**

| Training fraction | Train rows | Train Acc (mean ± std) | CV Acc (mean ± std) | Train − CV gap |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 142 | 0.8732 ± 0.0045 | 0.8069 ± 0.0244 | +0.0663 |
| 0.4 | 284 | 0.8732 ± 0.0039 | 0.8215 ± 0.0224 | +0.0517 |
| 0.6 | 427 | 0.8806 ± 0.0055 | 0.8305 ± 0.0121 | +0.0500 |
| 0.8 | 569 | 0.8893 ± 0.0025 | 0.8417 ± 0.0103 | +0.0475 |
| 1.0 | 712 | 0.8899 ± 0.0029 | 0.8429 ± 0.0130 | +0.0470 |

**Interpretation from the report:**

- Mean CV accuracy rises from 0.8069 at 142 training rows to 0.8429 at 712 rows (+0.0360 overall), but the final step adds only +0.0012 — the curve is flattening, so more rows of the same kind would likely bring limited gains.
- Training accuracy moves from 0.8732 to 0.8899 (+0.0167) while the train-minus-CV gap narrows from +0.0663 to +0.0470: higher variance at small sample sizes, with a persistent in-sample advantage for the forest at the full available training size. This mild optimism gap is part of why the forest's CV accuracy sits around 0.84 here while its held-out benchmark accuracy is 0.8045.
- Fold-to-fold variability at the largest size is 0.0130 standard deviation, so differences of a few tenths of a percentage point are not meaningful.
- Caveats: the curve measures accuracy only; with 891 total passengers the largest training set per fold is 712 rows; the Random Forest is a diagnostic model of interest, not the top-ranked model on benchmark holdout F1.

## `analysis/predict_examples.py` — example predictions

```bash
python analysis/predict_examples.py
```

Trains the default **Random Forest** on **all 891 passengers** via `train_final_model(model_name="random_forest", random_state=42)` (the same configuration as `python -m titanic.cli train`) and scores the four built-in `EXAMPLE_PASSENGERS` plus four extra illustrative profiles with `predict_passenger()`. Probabilities are positive-class `predict_proba` scores rounded to four decimals. This model is fitted on every row for illustration; it is not evaluated on a holdout split in this script, and its saved-file counterpart can be produced with `python -m titanic.cli train --model random_forest --output models/titanic_model.joblib`.

Outputs: `reports/example_predictions.json` and `reports/example_predictions.md`.

**Recorded predictions:**

| Profile | Source | Pclass | Sex | Age | SibSp | Parch | Fare | Embarked | Prediction | Probability |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| First-class woman | Built-in example | 1 | female | 28 | 0 | 0 | 80.00 | C | Survived | 0.9192 |
| Third-class man | Built-in example | 3 | male | 24 | 0 | 0 | 8.50 | S | Did not survive | 0.1988 |
| Second-class child | Built-in example | 2 | male | 6 | 1 | 1 | 26.00 | S | Survived | 0.5015 |
| First-class older man | Built-in example | 1 | male | 60 | 0 | 1 | 75.00 | C | Survived | 0.5441 |
| Second-class woman | Extra profile | 2 | female | 30 | 0 | 0 | 13.00 | S | Survived | 0.7430 |
| Third-class girl with family | Extra profile | 3 | female | 7 | 1 | 1 | 15.75 | S | Survived | 0.5850 |
| Third-class young man | Extra profile | 3 | male | 20 | 0 | 0 | 7.25 | S | Did not survive | 0.2473 |
| First-class boy with parents | Extra profile | 1 | male | 7 | 1 | 1 | 120.00 | C | Survived | 0.8179 |

**Reading the predictions (from the report):**

- Highest predicted survival probability: **First-class woman** (0.9192); lowest: **Third-class man** (0.1988).
- Profiles near the 0.5 threshold — Second-class child (0.5015) and First-class older man (0.5441) — have less certain predicted labels than the extreme profiles; a tiny change in inputs or model seed could flip them.
- Built-in profiles come from `titanic.predict.EXAMPLE_PASSENGERS`; the four extra profiles add a second-class woman, a third-class girl with family, a third-class young man, and a first-class boy travelling with parents (the supplied `Name` `"Allison, Master. Hudson"` gives him the `Master` title).
- Probabilities are uncalibrated forest vote shares for synthetic profiles; they illustrate historical associations in the 891-row dataset, not causal effects or real-world survival chances.

The four built-in rows match the JSON printed by `python -m titanic.cli predict --model-path models/titanic_model.joblib --examples` when the saved model is the default Random Forest trained with the same seed.

## Consolidated summary and reports index

Two files in `reports/` are curated rather than script-generated:

- [`reports/key_findings.md`](../reports/key_findings.md) — a concise, hand-maintained summary that pulls together the dataset/EDA facts, benchmark table, best model, tuning outcomes, permutation importance, ablation, learning curve, example predictions and limitations, with every number traceable to the generated reports.
- [`reports/README.md`](../reports/README.md) — the full file-by-file report index and regeneration notes.

**Headline findings across experiments** (details and tables in the sections above and in `reports/key_findings.md`):

1. **Best overall model on the shared split:** Linear SVM with package defaults — test accuracy 0.8436, F1 0.7879, ROC AUC 0.8788, CV accuracy 0.8230 ± 0.0244. Logistic Regression is a close second (accuracy 0.8380, F1 0.7820) with the best mean CV accuracy (0.8231 ± 0.0204). All eight models fall between 0.7765 and 0.8436 accuracy, well above the 0.6162 majority baseline but within a narrow band where one passenger is ~0.56 percentage points.
2. **Tuning helps some models, not the leader:** RBF SVM reaches the highest tuned CV accuracy (0.8329, `C=1.0, gamma=0.05`) and improves holdout accuracy from 0.8268 to 0.8380; KNN gains the most holdout accuracy (+0.0336 to 0.8101). Tuned Linear SVM (`C=0.1`) keeps the same 0.8436 accuracy / 0.7879 F1 and remains the best held-out model.
3. **Signals the models rely on:** permutation importance for Random Forest ranks raw `Sex` (+0.1050 accuracy drop), `Name`/title (+0.0458), `Age` (+0.0196) and `Pclass` (+0.0173) highest; engineered titles (`Title_Master`, `Title_Mr`) and `FamilySize` lead at the transformed-feature level.
4. **Engineered features help linear models clearly:** ablation shows Logistic Regression improving from 0.7950 to 0.8231 CV accuracy (+0.0281) and 0.7877 to 0.8380 holdout accuracy (+0.0503) versus the 4-feature baseline; `Title` is the most valuable engineered addition for that model, while `FarePerPerson` adds little on its own. Random Forest differences are smaller and mixed between CV and the single holdout split.
5. **More rows would bring limited gains at this size:** the Random Forest learning curve rises from 0.8069 CV accuracy at 142 rows to 0.8429 at 712 rows, with only +0.0012 on the last step and a persistent train−CV gap (+0.0470).
6. **Example predictions are illustrative only:** the final all-row Random Forest (seed 42) scores a First-class woman at 0.9192 and a Third-class man at 0.1988, with near-threshold profiles around 0.50–0.54. Probabilities are uncalibrated and come from a model refit on every row.

**Reproducibility checks:** each script was run from a clean copy of the repository against the verification environment and reproduced the committed report files byte-for-byte; only wall-clock timings vary and are excluded from the committed benchmark report. Library version changes may shift some fourth-decimal scores slightly.

## Related documentation

- [METHODOLOGY.md](METHODOLOGY.md) — shared split, CV and tuning rules
- [MODELS.md](MODELS.md) — the eight models, defaults and grids
- [EVALUATION.md](EVALUATION.md) — metric definitions and interpretation
- [ARCHITECTURE.md](ARCHITECTURE.md) — how `analysis/` and `reports/` fit into the repository
- [README.md](../README.md) — short results summary and key findings
