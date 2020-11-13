# Example Predictions

Source: `analysis/predict_examples.py`, computed from a deterministic final Random Forest model trained on `passengerdetails.csv`.

## Final model

- Model: Random Forest (`random_forest`) with package default hyperparameters and `random_state=42`.
- Trained on all 891 passengers via the package's `train_final_model` helper.
- Inputs: `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`; the pipeline derives `Title`, `FamilySize`, `IsAlone` and `FarePerPerson` internally.
- Probabilities are positive-class `predict_proba` scores rounded to four decimals. This final model is refit on every row for illustrative predictions and is not evaluated on a holdout split here.

## Predictions

| Profile | Source | Pclass | Sex | Age | SibSp | Parch | Fare | Embarked | Prediction | Survival probability |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| First-class woman | Built-in example | 1 | female | 28 | 0 | 0 | 80.00 | C | Survived | 0.9192 |
| Third-class man | Built-in example | 3 | male | 24 | 0 | 0 | 8.50 | S | Did not survive | 0.1988 |
| Second-class child | Built-in example | 2 | male | 6 | 1 | 1 | 26.00 | S | Survived | 0.5015 |
| First-class older man | Built-in example | 1 | male | 60 | 0 | 1 | 75.00 | C | Survived | 0.5441 |
| Second-class woman | Extra profile | 2 | female | 30 | 0 | 0 | 13.00 | S | Survived | 0.7430 |
| Third-class girl with family | Extra profile | 3 | female | 7 | 1 | 1 | 15.75 | S | Survived | 0.5850 |
| Third-class young man | Extra profile | 3 | male | 20 | 0 | 0 | 7.25 | S | Did not survive | 0.2473 |
| First-class boy with parents | Extra profile | 1 | male | 7 | 1 | 1 | 120.00 | C | Survived | 0.8179 |

## Reading the predictions

- The highest predicted survival probability is for **First-class woman** (0.9192); the lowest is for **Third-class man** (0.1988).
- Profiles close to the 0.5 threshold are Second-class child (0.5015), First-class older man (0.5441); their predicted labels are less certain than the extreme profiles.
- Built-in profiles come from `titanic.predict.EXAMPLE_PASSENGERS`. The four extra profiles add a second-class woman, a third-class girl with family, a third-class young man, and a first-class boy travelling with parents (the supplied `Name` gives him the `Master` title).
- Predictions are illustrative model scores for synthetic passenger profiles and reflect historical associations in the 891-row dataset, not causal effects or calibrated real-world survival rates.
