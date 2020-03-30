"""Titanic survival prediction package.

The package exposes data loading and validation helpers, feature engineering
utilities and the model registry used across the project.
"""

__version__ = "0.2.0"

from .data import (
    DATA_PATH,
    EXPECTED_COLUMNS,
    RAW_FEATURES,
    DataValidationError,
    dataset_overview,
    load_data,
    make_train_test_split,
    split_features_target,
    survival_by,
    validate_schema,
)
from .features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_engineered_features,
    build_pipeline,
    build_preprocessor,
    extract_title,
)
from .models import (
    MODEL_LABELS,
    MODEL_NAMES,
    PARAM_GRIDS,
    UnknownModelError,
    build_model,
    get_model_label,
)

__all__ = [
    "DATA_PATH",
    "EXPECTED_COLUMNS",
    "DataValidationError",
    "load_data",
    "dataset_overview",
    "validate_schema",
    "survival_by",
    "split_features_target",
    "make_train_test_split",
    "RAW_FEATURES",
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "extract_title",
    "add_engineered_features",
    "build_preprocessor",
    "build_pipeline",
    "MODEL_NAMES",
    "MODEL_LABELS",
    "PARAM_GRIDS",
    "UnknownModelError",
    "build_model",
    "get_model_label",
]
