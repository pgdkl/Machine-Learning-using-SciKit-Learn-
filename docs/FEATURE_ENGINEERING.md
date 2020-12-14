# Feature Engineering

All feature engineering lives in `src/titanic/features.py`. The goal is a single, reusable transformation that accepts raw passenger rows (with the ten columns in `RAW_FEATURES`) and produces numeric model inputs without manual edits to the CSV.

## Raw inputs

`RAW_FEATURES` contains the ten passenger columns other than `PassengerId` and the target `Survived`:

```
Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked
```

Of these, `Ticket` and `Cabin` are carried through validation and loaded by `load_data()` but are **not** used to build model features at present. The engineered columns are derived from `Name`, `Age`, `SibSp`, `Parch`, `Fare`, `Pclass`, `Sex` and `Embarked`.

## Engineered features

`add_engineered_features(df)` returns a copy of the input frame (the original is never mutated) with original columns plus four new columns:

| Feature | Formula / rule | Why it is included |
| ------- | -------------- | ------------------ |
| `Title` | Title parsed from `Name`, normalised (see below) | A compact proxy for sex, age group and social role (e.g. `Master` = young boy, `Mrs` = married woman) that the raw name string cannot give a model directly. |
| `FamilySize` | `SibSp + Parch + 1` | Captures travelling party size in one number; the `+1` is the passenger themself. Missing `SibSp`/`Parch` counts are treated as 0. |
| `IsAlone` | `1` if `FamilySize == 1`, else `0` | Separates solo travellers, whose survival pattern differs from families, and lets the categorical encoder model "alone vs not alone" directly. |
| `FarePerPerson` | `Fare / FamilySize` | Total fare is shared by a family or group; fare per person is a closer proxy for the accommodation level of an individual passenger. Missing `Fare` stays `NaN` and is imputed later. |

Required input columns are `Name`, `SibSp`, `Parch` and `Fare`; a missing column raises `DataValidationError`.

## Title extraction and grouping

`extract_title(names)` accepts a pandas Series or a plain list (including an empty list) and returns a Series of titles aligned with the input. Names follow the format `"Surname, Title. Given names"`, so the title is read from between the first comma and the first period with a regular expression.

Normalisation rules:

1. **Kept as-is:** `Mr`, `Mrs`, `Miss`, `Master`.
2. **Aliases merged:**
   - `Mlle` → `Miss`
   - `Ms` → `Miss`
   - `Mme` → `Mrs`
3. **Everything else → `Rare`**: e.g. `Dr`, `Rev`, `Major`, `Col`, `Capt`, `Don`, `Lady`, `Sir`, `the Countess`, `Jonkheer`.
4. **Missing (`NaN`, `None`) or unparsable names → `Rare`.**

In the full dataset, after merging aliases, the resulting title groups are `Mr` (517), `Miss` (185: 182 `Miss` + 2 `Mlle` + 1 `Ms`), `Mrs` (126: 125 `Mrs` + 1 `Mme`), `Master` (40) and `Rare` (23 passengers with titles such as `Dr`, `Rev`, `Major`, `Col`, `Capt`, `Lady`, `Sir`, `the Countess` or `Jonkheer`). Grouping rare titles avoids a long tail of one- and two-passenger categories that a one-hot encoder would otherwise create.

## Preprocessing pipeline

`build_preprocessor()` returns an unfitted scikit-learn `ColumnTransformer` with two branches and `remainder="drop"`:

| Branch | Columns (`NUMERIC_FEATURES` / `CATEGORICAL_FEATURES`) | Steps |
| ------ | ----------------------------------------------------- | ----- |
| `num` | `Age`, `Fare`, `FamilySize`, `FarePerPerson` | `SimpleImputer(strategy="median")` → `StandardScaler()` |
| `cat` | `Pclass`, `Sex`, `Embarked`, `Title`, `IsAlone` | `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |

- **Median imputation** is robust to skew and outliers (notably `Fare`) and keeps every row usable without dropping passengers. All numeric columns go through it, although only `Age`, `Fare` and `FarePerPerson` can contain missing values after engineering.
- **Mode (most frequent) imputation** fills the two missing `Embarked` values, and would fill any future missing categorical value.
- **StandardScaler** centres each numeric column to mean 0 and scales to unit variance. This matters for distance- and gradient-based models (KNN, SVMs, logistic regression, Naive Bayes) and does no harm to tree models.
- **OneHotEncoder** turns each category into 0/1 indicator columns (no false ordering, unlike integer label encoding). `handle_unknown="ignore"` means a new/unseen category at prediction time produces all zeros for that feature instead of an error; `sparse_output=False` returns a dense array compatible with all estimators.
- **`Pclass` is treated as categorical** even though it is stored as an integer, so the models do not assume a linear effect across ticket classes. `IsAlone` is also categorical (0/1).
- Columns not listed (e.g. `Name`, `Ticket`, `Cabin`, `PassengerId`) are dropped.

## Full model pipeline

`build_pipeline(model)` wraps everything into one scikit-learn `Pipeline`:

1. `features` — `FunctionTransformer(add_engineered_features, validate=False)` adds `Title`, `FamilySize`, `IsAlone` and `FarePerPerson` to raw rows.
2. `preprocess` — the `ColumnTransformer` from `build_preprocessor()` (or a custom one passed via `preprocessor=`).
3. `model` — a `sklearn.base.clone` of the supplied estimator, with step name `model`.

Because feature engineering and imputation/scaling/encoding are pipeline steps, `.fit()` learns medians, the modal port, scaler statistics and category levels **only from the training rows** (or each CV fold). The fitted object accepts raw passenger DataFrames, which is what the CLI, saved joblib models and `predict_passenger()` rely on.

## Design rationale

- **One transformation path for training, evaluation and serving.** `evaluate`, `compare`, `train`, `predict` and the analysis scripts all use `build_pipeline()`, so a passenger is preprocessed identically in every context.
- **No manual pre-split edits.** Imputing before splitting (as the 2018 notebook did for `Age`) leaks test-set information into training; keeping imputers inside the pipeline prevents that.
- **Readable, low-dimensional feature set.** Eight source columns become nine model features (four numeric, five categorical) before one-hot encoding. The set is small enough to explain quickly and strong enough for solid baseline accuracy on 891 rows.
- **Immutability and reuse.** `add_engineered_features()` copies its input, and `build_pipeline()` clones the estimator so shared model objects are never fitted in place.

## Caveats

- **Imputation is a simplification.** Median age and modal port are guesses; they do not express the uncertainty of missing values, and age is missing disproportionately for third-class passengers.
- **`FarePerPerson` can be misleading** when fares were bundled across cabins or groups, and 15 passengers have fare 0 (possibly crew or complimentary tickets), giving `FarePerPerson` = 0.
- **`Title` is parsed from historical name strings**, so it reflects 1912 naming conventions and is not a general-purpose feature for other data. `prepare_passenger()` defaults a missing name to `""`, which maps to `Rare`.
- **`Rare` mixes very different passengers** (officers, nobles, doctors, clergy). Splitting rare titles or adding age/sex interactions is left for future work.
- **`Ticket` and `Cabin` are ignored.** Cabin deck and "cabin recorded" are plausible predictive signals (cabin missingness tracks class), but they are excluded from the default pipeline to keep the baseline simple and stable.
- **Standard scaling is fitted on the training split**; for a single-row prediction the scaler uses stored training statistics, so output is unaffected by batch size.

## Related documentation

- [DATA_DICTIONARY.md](DATA_DICTIONARY.md) — raw columns and missing values
- [MODELS.md](MODELS.md) — estimators wrapped by the pipeline
- [ARCHITECTURE.md](ARCHITECTURE.md) — where `features.py` sits in the package
- [METHODOLOGY.md](METHODOLOGY.md) — how leakage is avoided across splits and CV folds
