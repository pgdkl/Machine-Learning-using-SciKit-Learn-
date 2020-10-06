# Model Comparison

Source: `passengerdetails.csv`, computed by `analysis/benchmark.py` with the package's `compare_models` helper and default hyperparameters.

## Setup

- Data: 891 passengers split into 712 training rows and 179 held-out test rows (stratified, `test_size=0.2`, `random_state=42`).
- Cross-validation: 5-fold stratified CV on the training split only (accuracy reported as mean and standard deviation).
- Models: all 8 classifiers registered in `MODEL_NAMES` with their package default hyperparameters.
- Ranking: F1 descending, then accuracy descending, then model name.
- Fit timings: wall-clock `fit_seconds` values are omitted from this report and the JSON so committed outputs are reproducible across machines; timings are only printed when the script runs.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | CV Acc | CV Std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Linear SVM | 0.8436 | 0.8254 | 0.7536 | 0.7879 | 0.8788 | 0.8230 | 0.0244 |
| Logistic Regression | 0.8380 | 0.8125 | 0.7536 | 0.7820 | 0.8777 | 0.8231 | 0.0204 |
| Decision Tree | 0.8212 | 0.7534 | 0.7971 | 0.7746 | 0.8509 | 0.8189 | 0.0252 |
| Gradient Boosting | 0.8324 | 0.8197 | 0.7246 | 0.7692 | 0.8453 | 0.8231 | 0.0251 |
| RBF SVM | 0.8268 | 0.8276 | 0.6957 | 0.7559 | 0.8460 | 0.8216 | 0.0216 |
| Gaussian Naive Bayes | 0.8045 | 0.7297 | 0.7826 | 0.7552 | 0.8455 | 0.7978 | 0.0282 |
| Random Forest | 0.8045 | 0.7742 | 0.6957 | 0.7328 | 0.8489 | 0.8203 | 0.0312 |
| K-Nearest Neighbours | 0.7765 | 0.7458 | 0.6377 | 0.6875 | 0.8618 | 0.8048 | 0.0241 |

## Confusion matrices (held-out test split)

| Model | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| Linear SVM | 99 | 11 | 17 | 52 |
| Logistic Regression | 98 | 12 | 17 | 52 |
| Decision Tree | 92 | 18 | 14 | 55 |
| Gradient Boosting | 99 | 11 | 19 | 50 |
| RBF SVM | 100 | 10 | 21 | 48 |
| Gaussian Naive Bayes | 90 | 20 | 15 | 54 |
| Random Forest | 96 | 14 | 21 | 48 |
| K-Nearest Neighbours | 95 | 15 | 25 | 44 |

## Highlights

- Best test F1: Linear SVM (F1 0.7879, accuracy 0.8436, recall 0.7536).
- Best test accuracy: Linear SVM (0.8436).
- Best mean CV accuracy: Logistic Regression (0.8231 ± 0.0204).

Linear and margin-based models lead on this split, while the default random forest trails on F1 despite similar CV accuracy; the tuning report examines whether grid search changes that ordering.
