# Glossary

Short, practical definitions for the machine-learning terms used across this project. Examples refer to the Titanic dataset.

| Term | Meaning in this project |
| ---- | ----------------------- |
| **Features** | The input columns a model uses to make a prediction. Raw features are in `RAW_FEATURES` (e.g. `Pclass`, `Sex`, `Age`, `Fare`); after engineering and encoding they become numeric model inputs. |
| **Target** | The value being predicted. Here `Survived` (1 = survived, 0 = did not survive). Also called the label or response. |
| **Classification (binary)** | Predicting one of two classes. Titanic survival is binary: survived vs. did not survive. |
| **Class imbalance** | When classes are not equally frequent. Here 38.38% survived and 61.62% died, so a model can look accurate while mostly predicting the majority class. |
| **Baseline** | A simple reference result to beat, such as always predicting "did not survive" (61.62% accuracy, F1 = 0) or a single logistic regression. |
| **Imputation** | Filling missing values with an estimate so rows can still be used. The pipeline median-imputes numeric features (e.g. missing `Age`) and mode-imputes categorical features (the two blank `Embarked` values). |
| **One-hot encoding** | Turning a categorical column into 0/1 indicator columns, e.g. `Embarked` becomes `Embarked_C`, `Embarked_Q`, `Embarked_S`. Avoids inventing a false numeric order between categories. |
| **Scaling (standardisation)** | Rescaling numeric features to mean 0 and standard deviation 1 (`StandardScaler`). Helps distance- and gradient-based models such as KNN, SVMs and logistic regression. |
| **Pipeline** | A scikit-learn object chaining preprocessing steps and an estimator into one fit/predict unit. Here `features → preprocess → model`; fitting the pipeline fits every stateful step on training rows only. |
| **ColumnTransformer** | A scikit-learn tool applying different preprocessing pipelines to different column groups — here numeric vs. categorical features. |
| **Data leakage** | When information from validation/test data (or the target) sneaks into training. Imputing or scaling before the split is a classic leak; keeping those steps inside the pipeline prevents it. |
| **Train/test split** | Holding out part of the data (default 20%) to estimate performance on unseen rows. The model is fitted on the training split and scored once on the test split. |
| **Stratified split** | A split that preserves the target class proportions in both parts. With stratification both train and test remain roughly 38% survivors / 62% non-survivors. |
| **Cross-validation (k-fold CV)** | Splitting training data into k parts; each part is used once for validation while the model trains on the other k−1. Gives a mean and spread of scores instead of one number. |
| **StratifiedKFold** | K-fold CV that keeps class proportions in every fold; the project uses 5 folds, shuffled with `random_state=42`. |
| **Overfitting** | Learning noise specific to the training rows so performance drops on unseen data. A deep unconstrained decision tree on 891 rows is prone to it, which is why defaults limit depth and leaf size. |
| **Regularisation / hyperparameter** | A setting chosen before fitting (e.g. `C` for SVMs/logistic regression, `max_depth` for trees, `n_neighbors` for KNN). Hyperparameters are tuned with CV on training data, never by scoring the test set. |
| **Accuracy** | Fraction of all predictions that are correct: `(TP + TN) / total`. |
| **Precision** | Of passengers predicted to survive, the fraction that actually survived: `TP / (TP + FP)`. |
| **Recall (sensitivity)** | Of passengers who actually survived, the fraction the model identified: `TP / (TP + FN)`. |
| **F1 score** | Harmonic mean of precision and recall, `2 · P · R / (P + R)`. Balances the two; used as the primary sorting key in model comparison. |
| **Confusion matrix** | Table of counts of true negatives, false positives, false negatives and true positives — the raw material for accuracy, precision, recall and F1. |
| **ROC AUC** | Area under the receiver operating characteristic curve; the probability that a randomly chosen survivor is ranked above a randomly chosen non-survivor by the model's score. 0.5 = random, 1.0 = perfect. |
| **Decision function** | A model's signed distance from its decision boundary (e.g. `LinearSVC`). Usable for ranking/ROC AUC, but not a calibrated probability. |
| **Probability calibration** | How closely predicted probabilities match observed frequencies. Raw SVM and Naive Bayes outputs are typically not well calibrated. |
| **Random state / seed** | Integer controlling random operations (shuffling, tree building, SVM internals). Fixing `random_state=42` makes runs reproducible; the 2018 notebook's unfixed `LinearSVC` gave a different score per run. |
| **Permutation importance** | Measuring a feature's contribution by repeatedly shuffling its values and observing how much a fitted model's score drops. Model-agnostic and computed on held-out data; large drops mean the model relies on that feature. |
| **Ablation** | Systematically removing or adding features/groups and re-evaluating to see which parts actually help. The project ablates engineered and raw feature groups against the full baseline pipeline. |
| **Learning curve** | Plotting training and validation scores as the number of training rows grows, to see whether more data would help (gap between curves) or the model is under/overfitting. |
| **Grid search** | Exhaustively trying combinations of hyperparameters from a predefined grid (`PARAM_GRIDS`) and picking the best by cross-validation score. |
| **Ensemble** | A model combining many simpler models. Random Forest averages many trees; Gradient Boosting adds trees sequentially to correct earlier errors. |
| **Naive Bayes** | A fast probabilistic classifier assuming features are independent given the class. The assumption is unrealistic here, but it is a useful baseline. |
| **KNN (k-nearest neighbours)** | Classifies a passenger by the majority label among the k nearest training passengers in scaled feature space. |
| **SVM (support vector machine)** | A classifier finding a boundary that maximises the margin between classes. `LinearSVC` uses a linear boundary; `SVC(kernel="rbf")` uses an RBF kernel for non-linear boundaries. |
| **Causal claim** | A statement that changing X causes a change in Y. This project makes none: feature effects are associations in historical data, not interventions. |
