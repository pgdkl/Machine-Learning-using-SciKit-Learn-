# Feature Importance (Permutation)

Source: `passengerdetails.csv`, computed by `analysis/feature_importance.py` for the Random Forest classifier.

## Setup

- Model: Random Forest (`random_forest`) with package default hyperparameters (`random_state=42`).
- Data: 891 passengers split into 712 training rows and 179 held-out test rows (stratified, `test_size=0.2`, `random_state=42`).
- Method: `sklearn.inspection.permutation_importance` on the held-out test split with `scoring='accuracy'`, `n_repeats=10` and `random_state=42`. Importance is the mean drop in accuracy when one feature column is shuffled; the standard deviation across repeats is shown.
- Holdout accuracy of the fitted forest: 0.8045.

## Transformed feature importance

Features are named after the package preprocessing step: numeric features (`Age`, `Fare`, `FamilySize`, `FarePerPerson`) and one-hot encoded categories (`Pclass_*`, `Sex_*`, `Embarked_*`, `Title_*`, `IsAlone_*`).

| Transformed feature | Mean accuracy drop | Std |
| --- | --- | --- |
| `Title_Master` | +0.0268 | 0.0022 |
| `Title_Mr` | +0.0257 | 0.0168 |
| `Age` | +0.0196 | 0.0076 |
| `FamilySize` | +0.0134 | 0.0087 |
| `Sex_male` | +0.0084 | 0.0110 |
| `Sex_female` | +0.0078 | 0.0109 |
| `Title_Rare` | +0.0056 | 0.0000 |
| `Title_Mrs` | +0.0006 | 0.0017 |
| `Embarked_Q` | -0.0006 | 0.0039 |
| `Title_Miss` | -0.0006 | 0.0039 |
| `IsAlone_0` | -0.0017 | 0.0036 |
| `Embarked_S` | -0.0067 | 0.0082 |
| `Fare` | -0.0095 | 0.0071 |
| `Pclass_3` | -0.0128 | 0.0075 |
| `IsAlone_1` | -0.0151 | 0.0050 |
| `Pclass_2` | -0.0151 | 0.0056 |
| `Pclass_1` | -0.0162 | 0.0081 |
| `Embarked_C` | -0.0207 | 0.0050 |
| `FarePerPerson` | -0.0240 | 0.0117 |

The largest positive mean accuracy drops come from `Title_Master` (+0.0268), `Title_Mr` (+0.0257), `Age` (+0.0196). Many one-hot columns show near-zero or negative mean values because shuffling a single category column leaves correlated columns (for example the other title/sex indicators) intact, so the forest can partly route around the permutation. Negative values mean the shuffled column happened to improve test accuracy slightly on this 179-row split and should be read as noise rather than evidence that the feature is harmful.

## Raw-column permutation check

Permuting raw input columns through the full pipeline shuffles the entire source column (for example, permuting `Name` changes the derived `Title`). `Ticket` and `Cabin` are dropped by the default preprocessor and therefore have zero importance.

| Raw column | Mean accuracy drop | Std |
| --- | --- | --- |
| `Sex` | +0.1050 | 0.0323 |
| `Name` | +0.0458 | 0.0163 |
| `Age` | +0.0196 | 0.0076 |
| `Pclass` | +0.0173 | 0.0131 |
| `SibSp` | +0.0145 | 0.0140 |
| `Fare` | +0.0112 | 0.0160 |
| `Cabin` | +0.0000 | 0.0000 |
| `Ticket` | +0.0000 | 0.0000 |
| `Embarked` | -0.0050 | 0.0101 |
| `Parch` | -0.0089 | 0.0072 |

At the raw-column level the three largest accuracy drops are `Sex` (+0.1050), `Name` (+0.0458), `Age` (+0.0196), led by `Sex`, consistent with the strong sex split in the exploratory analysis. Raw-column permutation preserves the joint one-hot encoding of each input feature, so it gives a cleaner group-level view than permuting individual one-hot columns.

## Caveats

- Importance is measured on a single 179-passenger test split, so standard deviations over repeats understate split-to-split variation.
- Correlated features (sex, title, class, fare and family variables) share predictive signal, which can depress individual permutation scores.
- The default random forest is used here as the tree/ensemble model of interest; absolute importances need not match a tuned or linear model.
