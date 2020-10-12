# Hyperparameter Tuning

Source: `passengerdetails.csv`, computed by `analysis/tune.py` using `GridSearchCV` over `titanic.PARAM_GRIDS`.

## Setup

- Data: 891 passengers split into 712 training rows and 179 held-out test rows (stratified, `test_size=0.2`, `random_state=42`), matching the benchmark split.
- Search: `GridSearchCV` with 5-fold stratified cross-validation on the training split only, `scoring='accuracy'`, refitting the best estimator on the full training split.
- Scoring choice: accuracy is used so the tuned CV score is directly comparable with the package's `cross_validate_pipeline` accuracy for default hyperparameters; holdout precision, recall, F1 and ROC AUC are also reported.
- Baseline: each model is also fitted with package default hyperparameters on the same split for a like-for-like comparison.
- Not tuned: Gaussian Naive Bayes (empty `PARAM_GRIDS` entry).

## Best parameters and cross-validation accuracy

| Model | Best parameters | Best CV Acc | Default CV Acc | Delta CV |
| --- | --- | --- | --- | --- |
| Logistic Regression | C=1.0 | 0.8231 | 0.8231 | +0.0000 |
| Linear SVM | C=0.1 | 0.8245 | 0.8230 | +0.0015 |
| RBF SVM | C=1.0, gamma=0.05 | 0.8329 | 0.8216 | +0.0113 |
| Decision Tree | max_depth=3 | 0.8260 | 0.8189 | +0.0071 |
| Random Forest | max_depth=10, n_estimators=200 | 0.8273 | 0.8203 | +0.0070 |
| Gradient Boosting | learning_rate=0.1, n_estimators=100 | 0.8231 | 0.8231 | +0.0000 |
| K-Nearest Neighbours | n_neighbors=11 | 0.8118 | 0.8048 | +0.0070 |

## Tuned holdout metrics

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.8380 | 0.8125 | 0.7536 | 0.7820 | 0.8777 |
| Linear SVM | 0.8436 | 0.8254 | 0.7536 | 0.7879 | 0.8742 |
| RBF SVM | 0.8380 | 0.8226 | 0.7391 | 0.7786 | 0.8390 |
| Decision Tree | 0.8212 | 0.7534 | 0.7971 | 0.7746 | 0.8476 |
| Random Forest | 0.8045 | 0.7833 | 0.6812 | 0.7287 | 0.8448 |
| Gradient Boosting | 0.8324 | 0.8197 | 0.7246 | 0.7692 | 0.8453 |
| K-Nearest Neighbours | 0.8101 | 0.8070 | 0.6667 | 0.7302 | 0.8629 |

## Comparison with default hyperparameters

| Model | Default holdout Acc | Tuned holdout Acc | Delta Acc | Default holdout F1 | Tuned holdout F1 | Delta F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.8380 | 0.8380 | +0.0000 | 0.7820 | 0.7820 | +0.0000 |
| Linear SVM | 0.8436 | 0.8436 | +0.0000 | 0.7879 | 0.7879 | +0.0000 |
| RBF SVM | 0.8268 | 0.8380 | +0.0112 | 0.7559 | 0.7786 | +0.0227 |
| Decision Tree | 0.8212 | 0.8212 | +0.0000 | 0.7746 | 0.7746 | +0.0000 |
| Random Forest | 0.8045 | 0.8045 | +0.0000 | 0.7328 | 0.7287 | -0.0041 |
| Gradient Boosting | 0.8324 | 0.8324 | +0.0000 | 0.7692 | 0.7692 | +0.0000 |
| K-Nearest Neighbours | 0.7765 | 0.8101 | +0.0336 | 0.6875 | 0.7302 | +0.0427 |

## Highlights

- Highest tuned CV accuracy: RBF SVM (0.8329).
- Best tuned holdout accuracy: Linear SVM (0.8436, F1 0.7879).
- Largest holdout accuracy gain from tuning: K-Nearest Neighbours (+0.0336).
- Holdout accuracy improved for 2 models, was unchanged for 5 and decreased for 0 model(s) relative to their defaults.

Tuning improves CV accuracy for several models but holdout changes are small (a few test passengers), so the single 179-row test split should be read alongside cross-validation results.
