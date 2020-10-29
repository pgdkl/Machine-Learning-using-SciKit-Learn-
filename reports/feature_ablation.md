# Feature-Set Ablation

Source: `passengerdetails.csv`, computed by `analysis/ablation.py`. Pipelines are constructed directly with scikit-learn components and estimators, while data loading and splitting use the `titanic` package.

## Setup

- Data: 891 passengers split into 712 training rows and 179 held-out test rows (stratified, `test_size=0.2`, `random_state=42`).
- Models: Logistic Regression (`max_iter=1000`, `random_state=42`) and Random Forest (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=3`, `random_state=42`), matching the package defaults.
- Evaluation: 5-fold stratified cross-validation on the training split (accuracy and F1) plus accuracy, precision, recall, F1 and ROC AUC on the held-out test split.

### Feature sets

- **Baseline (Pclass, Sex, Age, Fare)** (`baseline_4_features`): Raw columns only; numeric = Age, Fare; categorical = Pclass, Sex.
- **Full engineered pipeline** (`full_engineered`): Engineered features (`Title`, `FamilySize`, `IsAlone`, `FarePerPerson`) are derived from raw columns before preprocessing; numeric = Age, Fare, FamilySize, FarePerPerson; categorical = Pclass, Sex, Embarked, Title, IsAlone.
- **Drop Title** (`drop_title`): Engineered features (`Title`, `FamilySize`, `IsAlone`, `FarePerPerson`) are derived from raw columns before preprocessing; numeric = Age, Fare, FamilySize, FarePerPerson; categorical = Pclass, Sex, Embarked, IsAlone.
- **Drop FamilySize + IsAlone** (`drop_family_size_is_alone`): Engineered features (`Title`, `FamilySize`, `IsAlone`, `FarePerPerson`) are derived from raw columns before preprocessing; numeric = Age, Fare, FarePerPerson; categorical = Pclass, Sex, Embarked, Title.
- **Drop FarePerPerson** (`drop_fare_per_person`): Engineered features (`Title`, `FamilySize`, `IsAlone`, `FarePerPerson`) are derived from raw columns before preprocessing; numeric = Age, Fare, FamilySize; categorical = Pclass, Sex, Embarked, Title, IsAlone.

Numeric features are median-imputed and standardised; categorical features are mode-imputed and one-hot encoded with unknown categories ignored.

## Cross-validation results

| Model | Feature set | CV Acc mean | CV Acc std | CV F1 mean | CV F1 std |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | Baseline (Pclass, Sex, Age, Fare) | 0.7950 | 0.0237 | 0.7249 | 0.0352 |
| Logistic Regression | Full engineered pipeline | 0.8231 | 0.0204 | 0.7625 | 0.0243 |
| Logistic Regression | Drop Title | 0.7992 | 0.0142 | 0.7272 | 0.0223 |
| Logistic Regression | Drop FamilySize + IsAlone | 0.8076 | 0.0225 | 0.7456 | 0.0289 |
| Logistic Regression | Drop FarePerPerson | 0.8216 | 0.0190 | 0.7600 | 0.0225 |
| Random Forest | Baseline (Pclass, Sex, Age, Fare) | 0.8259 | 0.0238 | 0.7584 | 0.0284 |
| Random Forest | Full engineered pipeline | 0.8203 | 0.0312 | 0.7513 | 0.0410 |
| Random Forest | Drop Title | 0.8217 | 0.0280 | 0.7523 | 0.0320 |
| Random Forest | Drop FamilySize + IsAlone | 0.8231 | 0.0355 | 0.7557 | 0.0436 |
| Random Forest | Drop FarePerPerson | 0.8216 | 0.0192 | 0.7435 | 0.0338 |

## Holdout results

| Model | Feature set | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | Baseline (Pclass, Sex, Age, Fare) | 0.7877 | 0.7460 | 0.6812 | 0.7121 | 0.8386 |
| Logistic Regression | Full engineered pipeline | 0.8380 | 0.8125 | 0.7536 | 0.7820 | 0.8777 |
| Logistic Regression | Drop Title | 0.7989 | 0.7705 | 0.6812 | 0.7231 | 0.8462 |
| Logistic Regression | Drop FamilySize + IsAlone | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8606 |
| Logistic Regression | Drop FarePerPerson | 0.8380 | 0.8125 | 0.7536 | 0.7820 | 0.8773 |
| Random Forest | Baseline (Pclass, Sex, Age, Fare) | 0.7933 | 0.7857 | 0.6377 | 0.7040 | 0.8302 |
| Random Forest | Full engineered pipeline | 0.8045 | 0.7742 | 0.6957 | 0.7328 | 0.8489 |
| Random Forest | Drop Title | 0.7989 | 0.8000 | 0.6377 | 0.7097 | 0.8324 |
| Random Forest | Drop FamilySize + IsAlone | 0.7989 | 0.7895 | 0.6522 | 0.7143 | 0.8448 |
| Random Forest | Drop FarePerPerson | 0.8212 | 0.8246 | 0.6812 | 0.7460 | 0.8507 |

## Deltas relative to the full engineered pipeline

| Model | Feature set | Delta CV Acc | Delta Holdout Acc | Delta Holdout F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | Baseline (Pclass, Sex, Age, Fare) | -0.0281 | -0.0503 | -0.0699 |
| Logistic Regression | Full engineered pipeline | +0.0000 | +0.0000 | +0.0000 |
| Logistic Regression | Drop Title | -0.0239 | -0.0391 | -0.0589 |
| Logistic Regression | Drop FamilySize + IsAlone | -0.0155 | -0.0559 | -0.0797 |
| Logistic Regression | Drop FarePerPerson | -0.0015 | +0.0000 | +0.0000 |
| Random Forest | Baseline (Pclass, Sex, Age, Fare) | +0.0056 | -0.0112 | -0.0288 |
| Random Forest | Full engineered pipeline | +0.0000 | +0.0000 | +0.0000 |
| Random Forest | Drop Title | +0.0014 | -0.0056 | -0.0231 |
| Random Forest | Drop FamilySize + IsAlone | +0.0028 | -0.0056 | -0.0185 |
| Random Forest | Drop FarePerPerson | +0.0013 | +0.0167 | +0.0132 |

## Highlights

- **Logistic Regression**: moving from the 4-feature baseline to the full engineered pipeline changes CV accuracy by +0.0281 and holdout accuracy by +0.0503 (holdout F1 +0.0699).
  The largest CV accuracy decrease among drop-one variants is for **Drop Title** (-0.0239 vs full); the variant closest to the full pipeline on CV accuracy is **Drop FarePerPerson** (-0.0015).
- **Random Forest**: moving from the 4-feature baseline to the full engineered pipeline changes CV accuracy by -0.0056 and holdout accuracy by +0.0112 (holdout F1 +0.0288).
  No drop-one variant lowers CV accuracy below the full pipeline; the lowest CV delta is for **Drop FarePerPerson** (+0.0013 vs full); the variant closest to the full pipeline on CV accuracy is **Drop FarePerPerson** (+0.0013).

## Caveats

- Differences are measured on one stratified 179-row test split, so small holdout deltas (a few passengers) are sensitive to split noise; cross-validation deltas are more stable.
- Dropping `FamilySize` and `IsAlone` retains `FarePerPerson`, which is still computed from the family size; the ablation tests model inputs, not removal of the underlying arithmetic.
- The full engineered set improves logistic regression clearly on both CV and holdout accuracy, whereas random forest changes are smaller and mixed between CV and the single holdout split.
