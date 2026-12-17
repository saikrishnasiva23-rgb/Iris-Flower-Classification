"""Shared test fixtures.

Session-scoped fixtures are created once and reused by every test, which keeps
the whole test suite fast. No fixture writes to data/ or models/: the saved SVM
model and its metadata are only loaded, never re-created.
"""

import pytest

from utils.config import METADATA_PATH, MODEL_PATH
from utils.data_loader import load_dataset
from utils.model_utils import build_candidate_models, load_metadata, load_model
from utils.preprocessing import clean_dataset, split_features_target, split_train_test


@pytest.fixture(scope="session")
def raw_dataset():
    """The uploaded dataset exactly as stored in data/Iris.csv."""
    return load_dataset()


@pytest.fixture(scope="session")
def split_data(raw_dataset):
    """(x_train, x_test, y_train, y_test) using the project's real split settings."""
    clean_df, _ = clean_dataset(raw_dataset)
    features, target = split_features_target(clean_df)
    return split_train_test(features, target)


@pytest.fixture(scope="session")
def trained_svm(split_data):
    """A freshly trained SVM pipeline, kept in memory only (never saved)."""
    x_train, _, y_train, _ = split_data
    model = build_candidate_models()["Support Vector Machine"]
    return model.fit(x_train, y_train)


@pytest.fixture(scope="session")
def saved_model():
    """The existing model and metadata the web app uses (loaded read-only)."""
    assert MODEL_PATH.is_file() and METADATA_PATH.is_file(), (
        "models/iris_model.joblib or models/model_metadata.json is missing; "
        "restore the original files (the tests never re-create them)."
    )
    return load_model(), load_metadata()
