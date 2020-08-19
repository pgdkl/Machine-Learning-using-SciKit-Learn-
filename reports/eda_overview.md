# Dataset Overview

Source: `passengerdetails.csv`, computed by `analysis/eda.py`.

## Shape and target

- Passengers (rows): 891
- Columns (12): `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`
- Survived: 342 (38.38%)
- Died: 549 (61.62%)

## Class, sex and embarkation counts

### Passenger class

| Pclass | Passengers | Share |
| --- | --- | --- |
| 1 | 216 | 24.24% |
| 2 | 184 | 20.65% |
| 3 | 491 | 55.11% |

### Sex

| Sex | Passengers | Share |
| --- | --- | --- |
| male | 577 | 64.76% |
| female | 314 | 35.24% |

### Embarkation port

| Embarked | Passengers | Share |
| --- | --- | --- |
| S | 644 | 72.28% |
| C | 168 | 18.86% |
| Q | 77 | 8.64% |

## Missing data

3 of 12 columns contain missing values; the other 9 columns are complete.

| Column | Missing | Percent |
| --- | --- | --- |
| Age | 177 | 19.87% |
| Cabin | 687 | 77.10% |
| Embarked | 2 | 0.22% |

Notes: `Age` is median-imputed in the modelling pipeline, `Embarked` is mode-imputed, and `Cabin` (dropped by the default preprocessor) is the only column with majority missingness.
