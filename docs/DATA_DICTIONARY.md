# Data Dictionary

The project uses a single bundled file, `passengerdetails.csv` (61 KB, comma-separated, UTF-8, header row plus 891 passenger rows and 12 columns). It is a public educational Titanic dataset in the familiar "train" layout: one row per passenger, with a known `Survived` label. The file has been kept byte-for-byte unchanged since the original 2018 project.

## Columns

| # | Column | Role | Type (pandas) | Missing | Summary / values |
| - | ------ | ---- | ------------- | ------- | ---------------- |
| 1 | `PassengerId` | Identifier | int64 | 0 | Unique row number, 1–891. Not used as a feature. |
| 2 | `Survived` | **Target** | int64 | 0 | `1` = survived (342 rows, 38.38%), `0` = died (549 rows, 61.62%). |
| 3 | `Pclass` | Feature | int64 | 0 | Ticket class: `1` = 216, `2` = 184, `3` = 491. Ordinal in meaning, treated as categorical by the pipeline. |
| 4 | `Name` | Feature (raw) | str | 0 | Full name as `"Surname, Title. Given names"`, e.g. `"Braund, Mr. Owen Harris"`. All 891 values are unique. Only the title is extracted for modelling. |
| 5 | `Sex` | Feature | str | 0 | `male` = 577, `female` = 314. |
| 6 | `Age` | Feature | float64 | 177 (19.87%) | Age in years, fractional for infants; observed range 0.42–80, mean 29.70, median 28.0. |
| 7 | `SibSp` | Feature | int64 | 0 | Number of siblings and/or spouses aboard: 0–8; 608 passengers have 0. |
| 8 | `Parch` | Feature | int64 | 0 | Number of parents and/or children aboard: 0–6; 678 passengers have 0. |
| 9 | `Ticket` | Unused raw column | str | 0 | Ticket number/string (681 distinct values, mixed formats such as `A/5 21171` or `PC 17599`). Kept in the CSV; not used by the current feature set. |
| 10 | `Fare` | Feature | float64 | 0 | Passenger fare in pre-decimal British pounds; range 0.00–512.33, mean 32.20, median 14.45; 15 rows have a fare of 0. |
| 11 | `Cabin` | Unused raw column | str | 687 (77.10%) | Cabin identifier when known (e.g. `C85`, `E46`, or several cabins `C23 C25 C27`). Deck letter counts: C 59, B 47, D 33, E 32, A 15, F 13, G 4, T 1. Not used by the current feature set. |
| 12 | `Embarked` | Feature | str | 2 (0.22%) | Port of embarkation: `S` = Southampton (644), `C` = Cherbourg (168), `Q` = Queenstown (77). Two rows have a blank value. |

Missing counts come from `passengerdetails.csv` and are asserted in the test suite (`dataset_overview()` and `tests/test_data.py`).

## Target distribution

| Label | Meaning | Count | Share |
| ----- | ------- | ----- | ----- |
| `1` | Survived | 342 | 38.38% |
| `0` | Did not survive | 549 | 61.62% |
| **Total** | | **891** | **100.00%** |

This roughly 38/62 split is the reason accuracy alone is not enough when evaluating models (see [EVALUATION.md](EVALUATION.md)).

## Survival rates by key groups

| Group | Passengers | Survived | Survival rate |
| ----- | ---------: | -------: | ------------: |
| Female | 314 | 233 | 74.20% |
| Male | 577 | 109 | 18.89% |
| 1st class | 216 | 136 | 62.96% |
| 2nd class | 184 | 87 | 47.28% |
| 3rd class | 491 | 119 | 24.24% |
| Embarked C | 168 | 93 | 55.36% |
| Embarked Q | 77 | 30 | 38.96% |
| Embarked S | 644 | 217 | 33.70% |
| Embarked missing | 2 | 2 | 100.00% |

These are descriptive counts, not causal effects. Sex and class are strongly associated with each other and with other passenger circumstances.

## Data quality notes

- **No duplicate rows and no duplicate `PassengerId` or `Name` values.** `PassengerId` runs from 1 to 891 without gaps.
- **Missing values are concentrated in three columns:** `Age` (177), `Cabin` (687) and `Embarked` (2). All other columns are complete.
- **Age missingness is not evenly spread across classes:** 136 of 177 missing ages are third-class passengers (30 in first class, 11 in second class). Median imputation is simple, but it treats missing ages as "typical" passengers and can blur real age differences.
- **Cabin is mostly missing (77.10%) and also unevenly missing** (40 missing in first class, 168 in second, 479 in third). In this project `Cabin` is loaded and validated but not used as a model feature; using "Cabin known/missing" or deck as a feature is left as future work.
- **`Fare` is right-skewed** with a long upper tail (max 512.33 vs. median 14.45) and 15 zero fares, so the numeric pipeline standardises it after median imputation.
- **`Age` contains fractional values** (infants younger than one) and is stored as float.
- **`Sex`, `Embarked` and `Pclass` are clean categorical codes**, but `Embarked` has two blanks that are imputed with the most frequent port (`S`) inside the pipeline.
- **`Ticket` and `Cabin` are free-text-like** with inconsistent formatting. A naive integer or label encoding would invent false order, so they are excluded from the default model features.

## Known quirks

- **This is passengers only.** Crew members and many real passengers are absent; the file is the standard 891-row educational subset, not a complete passenger manifest of the disaster.
- **Column names have no leading/trailing spaces in the bundled file**, but `load_data()` strips whitespace from headers so that hand-edited or re-saved CSVs still validate.
- **Blank fields are read as `NaN`** by pandas, matching how the original notebook saw the data.
- **`Pclass` is numeric in the CSV** but has only three values (1, 2, 3); the model pipeline one-hot encodes it as a categorical feature alongside `Sex`, `Embarked`, `Title` and `IsAlone`.
- **`SibSp` and `Parch` are counts, not individual flags.** Both take larger values for a few large families (max 8 and 6); the engineered `FamilySize` combines them.
- **`Survived` is a historical outcome**, not a decision or intervention. The dataset records what happened to real people in 1912 and is used here only for educational machine-learning practice.
- **Single historical snapshot.** The file has no date or version column; the project treats its 891 rows and 12 columns as fixed and checks them in `tests/test_dataset.py`.

## Related documentation

- [FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md) — how the raw columns become model inputs
- [METHODOLOGY.md](METHODOLOGY.md) — splitting, preprocessing and evaluation protocol
- [LIMITATIONS_AND_ETHICS.md](LIMITATIONS_AND_ETHICS.md) — responsible-use caveats
