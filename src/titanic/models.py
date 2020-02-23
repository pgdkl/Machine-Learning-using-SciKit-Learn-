"""Model registry, factory and hyperparameter grids for Titanic classifiers."""

MODEL_NAMES = [
    "logistic_regression",
    "linear_svc",
    "svc_rbf",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "knn",
    "gaussian_nb",
]

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "linear_svc": "Linear SVM",
    "svc_rbf": "RBF SVM",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "knn": "K-Nearest Neighbours",
    "gaussian_nb": "Gaussian Naive Bayes",
}
