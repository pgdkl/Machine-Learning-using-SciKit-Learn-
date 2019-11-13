"""Shared pytest fixtures for the Titanic test suite."""

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from titanic import load_data, make_train_test_split, split_features_target


@pytest.fixture(scope="session")
def df():
    """Real Titanic passenger dataset loaded from the bundled CSV."""
    return load_data()


@pytest.fixture(scope="session")
def X_y(df):
    """Raw feature frame and survival target from the real dataset."""
    return split_features_target(df)


@pytest.fixture(scope="session")
def small_split(X_y):
    """Stratified train/test split of the real dataset (random_state=42)."""
    X, y = X_y
    return make_train_test_split(X, y, test_size=0.2, random_state=42)
