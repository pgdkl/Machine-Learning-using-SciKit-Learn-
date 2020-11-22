# Key Findings

Concise summary of the reproducible experiments generated from
`passengerdetails.csv` by `analysis/eda.py`, `analysis/benchmark.py`,
`analysis/tune.py`, `analysis/feature_importance.py`, `analysis/ablation.py`,
`analysis/learning_curve.py` and `analysis/predict_examples.py`. All numbers
below come from the committed report files under `reports/`.

## Dataset and exploratory analysis

- **Dataset:** 891 passengers and 12 columns; 342 survived (38.38%) and 549
  died (61.62%). Passenger classes are 216 first, 184 second and 491 third;
  577 are male and 314 female; ports are S 644, C 168 and Q 77.
- **Missing data:** `Age` has 177 missing values (19.87%), `Cabin` has 687
  (77.10%) and `Embarked` has 2 (0.22%); the other nine columns are complete.
  The modelling pipeline median-imputes `Age`, mode-imputes `Embarked`, and
  drops `Cabin`.
- **Sex:** female survival is 74.20% (233/314) versus 18.89% (109/577) for
  males, a 55.31 percentage-point gap and the strongest single categorical
  split.
- **Passenger class:** survival is 62.96% (136/216) in first class, 47.28%
  (87/184) in second and 24.24% (119/491) in third (first-versus-third gap
  38.72 points). The female advantage holds within every class: female rates
  are 96.81%, 92.11% and 50.00% for classes 1–3, versus male rates of 36.89%,
  15.74% and 13.54%.
- **Age and family:** 714 passengers have recorded ages (median 28.0, mean
  29.70, range 0.42–80.0). Survival is highest in the 0–11 band (57.35%,
  39/68) and lowest among recorded ages in the 60+ band (26.92%, 7/26);
  passengers with missing age survived at 29.38% (52/177). Solo travellers
  (537 passengers) survived at 30.35% versus 50.56% for those with family;
  family size 4 had the highest rate (72.41%, 21/29), while family parties of
  five or more (62 passengers) had only 10 survivors (16.13%).
- **Embarkation and fare:** survival by port is C 55.36% (93/168), Q 38.96%
  (30/77) and S 33.70% (217/644); the two passengers with missing port both
  survived, and first-class passengers dominate the Cherbourg group (85 of
  168). Fare is right-skewed: median £14.45, mean £32.20, range £0.00–£512.33,
  with 15 zero-fare passengers. Median fare by class is £60.29, £14.25 and
  £8.05; survivors paid a median £26.00 (mean £48.40) versus £10.50 (mean
  £22.12) for those who died. Survival rises across fare bands from 19.94%
  (£0–9.99) to 73.58% (£100+).
- **Titles and correlations:** `Mrs` has the highest title survival (79.37%,
  100/126) and `Mr` the lowest (15.67%, 81/517); `Miss` is 70.27% (130/185),
  `Master` 57.50% (23/40) and `Rare` 34.78% (8/23). Pearson correlations with
  survival are strongest positive for `Fare` (0.2573) and strongest negative
  for `Pclass` (-0.3385); `FarePerPerson` is 0.2216 and `IsAlone` -0.2034,
  while `Age` is weakly correlated (-0.0772).

## Model benchmark (default hyperparameters)

Stratified 80/20 split (`random_state=42`): 712 training rows and 179 test
rows; 5-fold stratified CV accuracy is computed on the training split only.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV Acc (mean ± std) |
| --- | --- | --- | --- | --- | --- | --- |
| Linear SVM | 0.8436 | 0.8254 | 0.7536 | 0.7879 | 0.8788 | 0.8230 ± 0.0244 |
| Logistic Regression | 0.8380 | 0.8125 | 0.7536 | 0.7820 | 0.8777 | 0.8231 ± 0.0204 |
| Decision Tree | 0.8212 | 0.7534 | 0.7971 | 0.7746 | 0.8509 | 0.8189 ± 0.0252 |
| Gradient Boosting | 0.8324 | 0.8197 | 0.7246 | 0.7692 | 0.8453 | 0.8231 ± 0.0251 |
| RBF SVM | 0.8268 | 0.8276 | 0.6957 | 0.7559 | 0.8460 | 0.8216 ± 0.0216 |
| Gaussian Naive Bayes | 0.8045 | 0.7297 | 0.7826 | 0.7552 | 0.8455 | 0.7978 ± 0.0282 |
| Random Forest | 0.8045 | 0.7742 | 0.6957 | 0.7328 | 0.8489 | 0.8203 ± 0.0312 |
| K-Nearest Neighbours | 0.7765 | 0.7458 | 0.6377 | 0.6875 | 0.8618 | 0.8048 ± 0.0241 |

**Best model:** Linear SVM (default hyperparameters) ranks first by test F1
(0.7879) and posts the best held-out accuracy (0.8436) with ROC AUC 0.8788;
its confusion matrix is 99 TN, 11 FP, 17 FN and 52 TP. Logistic Regression is
a close second (0.8380 accuracy, 0.7820 F1 whose CV accuracy is 0.8231 ± 0.0204
and essentially tied with Linear SVM's 0.8230 ± 0.0244 on CV). Tuned Linear
SVM (`C=0.1`) keeps the same holdout accuracy 0.8436 and F1 0.7879.

## Hyperparameter tuning

`GridSearchCV` over `PARAM_GRIDS` (5-fold CV, `scoring='accuracy'`) tunes the
seven models with non-empty grids; Gaussian Naive Bayes is skipped.

- **Best tuned CV accuracy:** RBF SVM 0.8329 with `C=1.0, gamma=0.05`, up
  0.0113 from its default CV accuracy; its holdout accuracy also improves from
  0.8268 to 0.8380 (F1 0.7559 to 0.7786).
- **Other tuned CV results:** Random Forest 0.8273 (`max_depth=10,
  n_estimators=200`), Decision Tree 0.8260 (`max_depth=3`), Linear SVM 0.8245
  (`C=0.1`), Logistic Regression 0.8231 (`C=1.0`), Gradient Boosting 0.8231
  (`learning_rate=0.1, n_estimators=100`) and K-Nearest Neighbours 0.8118
  (`n_neighbors=11`).
- **Holdout comparison:** tuning improves holdout accuracy for two models —
  K-Nearest Neighbours (+0.0336 to 0.8101, F1 +0.0427) and RBF SVM (+0.0112)
  — is unchanged for five models, including Linear SVM and Logistic
  Regression, and decreases no model's accuracy. Random Forest holdout
  accuracy is unchanged at 0.8045 while its F1 slips slightly from 0.7328 to
  0.7287. Linear SVM remains the best held-out model after tuning.

## Feature importance, ablation and learning curve

- **Random Forest permutation importance** (accuracy drop, 10 repeats,
  `random_state=42`, 179 test rows; holdout accuracy 0.8045): at the
  transformed-feature level the largest positive mean drops are
  `Title_Master` (+0.0268), `Title_Mr` (+0.0257), `Age` (+0.0196),
  `FamilySize` (+0.0134), `Sex_male` (+0.0084) and `Sex_female` (+0.0078).
  Permuting raw input columns through the full pipeline gives `Sex` (+0.1050),
  `Name` (+0.0458), `Age` (+0.0196), `Pclass` (+0.0173), `SibSp` (+0.0145) and
  `Fare` (+0.0112); `Ticket` and `Cabin` are dropped by the preprocessor and
  score 0.0000. Many individual one-hot columns have small negative means
  because correlated categories share signal and a single 179-row split is
  noisy.
- **Feature-set ablation** (two models, 5-fold CV plus holdout): for Logistic
  Regression the full engineered pipeline improves CV accuracy from 0.7950 to
  0.8231 (+0.0281), holdout accuracy from 0.7877 to 0.8380 (+0.0503) and
  holdout F1 from 0.7121 to 0.7820 (+0.0699) over the 4-feature baseline
  (`Pclass`, `Sex`, `Age`, `Fare`). Dropping `Title` causes the largest
  Logistic Regression CV decrease among drop-one variants (-0.0239; holdout
  -0.0391), and dropping `FamilySize` + `IsAlone` lowers CV accuracy by 0.0155
  and holdout accuracy by 0.0559; dropping `FarePerPerson` has almost no
  effect. For Random Forest the full pipeline raises holdout accuracy from
  0.7933 to 0.8045 (+0.0112) and F1 from 0.7040 to 0.7328 (+0.0288) versus
  baseline, though CV accuracy slips slightly (-0.0056); among drop-one
  variants, dropping `FarePerPerson` gives the best Random Forest holdout
  accuracy (0.8212, F1 0.7460) while dropping `Title` or `FamilySize` +
  `IsAlone` lowers holdout accuracy by 0.0056 each.
- **Learning curve** (Random Forest, all 891 rows, 5-fold CV accuracy): mean CV
  accuracy rises from 0.8069 ± 0.0244 at 142 training rows to 0.8429 ± 0.0130
  at 712 rows (+0.0360 overall), with the final 569→712 step adding only
  +0.0012. Training accuracy moves from 0.8732 to 0.8899 while the train-CV
  gap narrows from 0.0663 to 0.0470, indicating a persistent in-sample
  advantage and diminishing returns at the available dataset size.
- **Example predictions** (final Random Forest refit on all 891 rows,
  `random_state=42`): First-class woman survives with probability 0.9192 and
  Third-class man does not with 0.1988; Second-class child (0.5015) and
  First-class older man (0.5441) sit near the decision threshold. Among extra
  profiles, Second-class woman scores 0.7430, Third-class girl with family
  0.5850, Third-class young man 0.2473 and First-class boy with parents
  0.8179. These are illustrative scores from a model trained on all rows, not
  held-out evaluation results.

## Limitations

- **Single small holdout split:** the test set has 179 passengers, so one
  passenger changes accuracy by about 0.56 percentage points. Model ranking
  and tuning deltas of a few tenths of a point are within split noise; no
  repeated holdout splits or confidence intervals are reported.
- **Selection reuse of the test split:** benchmark and tuning reports compare
  models on the same held-out split used for reporting, which can make the
  selected best model and tuned scores slightly optimistic without nested
  cross-validation.
- **Dataset coverage and missingness:** only 891 historical passengers are
  available; 19.87% of ages are median-imputed and `Cabin` (77.10% missing) is
  dropped rather than exploited, and `Ticket` is unused by the default
  pipeline.
- **Scope of model diagnostics:** random forest is the tree/ensemble model
  studied for permutation importance, learning curve and example predictions,
  even though Linear SVM and Logistic Regression outperform it on holdout F1.
  Permutation importance uses one split and correlated one-hot columns can
  split or mask importance; tuning grids are small and Gaussian Naive Bayes has
  an empty grid, so tuning conclusions are bounded by `PARAM_GRIDS`.
- **Interpretation:** EDA associations reflect historical survival patterns
  and are not causal effects; example profiles are synthetic, and predicted
  probabilities are uncalibrated illustrative scores rather than real-world
  survival rates.
