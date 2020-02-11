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

__all__ = [
    "DATA_PATH",
    "EXPECTED_COLUMNS",
    "RAW_FEATURES",
    "DataValidationError",
    "dataset_overview",
    "load_data",
    "make_train_test_split",
    "split_features_target",
    "survival_by",
    "validate_schema",
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "extract_title",
    "add_engineered_features",
    "build_preprocessor",
    "build_pipeline",
]
