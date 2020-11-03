# Learning Curve (Random Forest)

Source: `passengerdetails.csv`, computed by `analysis/learning_curve.py` using `sklearn.model_selection.learning_curve` for the Random Forest classifier.

## Setup

- Model: Random Forest (`random_forest`) with package default hyperparameters (`n_estimators=200`, `max_depth=8`, `min_samples_leaf=3`, `random_state=42`).
- Data: all 891 passengers, using the package feature-engineering and preprocessing pipeline.
- Validation: 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on all rows, `scoring='accuracy'`.
- Training sizes requested as fractions [0.2, 0.4, 0.6, 0.8, 1.0] of each fold's training partition, returned by sklearn as 142, 284, 427, 569, 712 rows.
- Note: because the curve uses all 891 rows, the largest fraction trains on 712 rows per fold and holds out about 179; these CV scores are therefore not directly comparable with the benchmark CV computed on the 712-row training split only.

## Results

| Requested fraction | Train rows | Train Acc mean | Train Acc std | CV Acc mean | CV Acc std | Train-CV gap |
| --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 142 | 0.8732 | 0.0045 | 0.8069 | 0.0244 | +0.0663 |
| 0.4 | 284 | 0.8732 | 0.0039 | 0.8215 | 0.0224 | +0.0517 |
| 0.6 | 427 | 0.8806 | 0.0055 | 0.8305 | 0.0121 | +0.0500 |
| 0.8 | 569 | 0.8893 | 0.0025 | 0.8417 | 0.0103 | +0.0475 |
| 1.0 | 712 | 0.8899 | 0.0029 | 0.8429 | 0.0130 | +0.0470 |

## Interpretation

- Mean CV accuracy moves from 0.8069 at 142 training rows to 0.8429 at 712 rows (+0.0360); the final step adds +0.0012 CV accuracy.
- Mean training accuracy moves from 0.8732 to 0.8899 (+0.0167), while the train-minus-CV gap narrows from +0.0663 to +0.0470. This is consistent with higher variance at small sample sizes and a persistent in-sample advantage for the forest at the full available training size.
- CV fold-to-fold variability at the largest size is 0.0130 standard deviation, so differences of a few tenths of a percentage point are not meaningful.

## Caveats

- The curve measures accuracy only; the same splits could rank models differently on F1 or ROC AUC.
- With 891 total passengers, the largest training set available per 5-fold split is 712 rows, which limits how far the curve can show data-scaling gains.
- The random forest is used as the tree/ensemble model of interest for this diagnostic; it is not the top-ranked model on the benchmark holdout F1 table.
