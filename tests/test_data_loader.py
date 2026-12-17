"""Tests for loading and validating the dataset file."""

import pandas as pd
import pytest

from utils.config import FEATURE_COLUMNS, SPECIES, TARGET_COLUMN
from utils.data_loader import DatasetValidationError, load_dataset


def test_loads_uploaded_dataset(raw_dataset):
    assert raw_dataset.shape == (150, 6)
    assert list(raw_dataset.columns) == [
        "Id", "SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm", "Species",
    ]


def test_feature_columns_are_numeric(raw_dataset):
    for column in FEATURE_COLUMNS:
        assert pd.api.types.is_numeric_dtype(raw_dataset[column]), column


def test_dataset_contains_the_three_species(raw_dataset):
    assert sorted(raw_dataset[TARGET_COLUMN].unique()) == SPECIES


def test_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_missing_column_is_rejected(tmp_path):
    path = tmp_path / "broken.csv"
    path.write_text("Id,SepalLengthCm,SepalWidthCm,PetalLengthCm,Species\n1,5.1,3.5,1.4,Iris-setosa\n")
    with pytest.raises(DatasetValidationError, match="PetalWidthCm"):
        load_dataset(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(DatasetValidationError, match="empty"):
        load_dataset(path)


def test_header_only_file_is_rejected(tmp_path):
    path = tmp_path / "header_only.csv"
    path.write_text("Id,SepalLengthCm,SepalWidthCm,PetalLengthCm,PetalWidthCm,Species\n")
    with pytest.raises(DatasetValidationError, match="no rows"):
        load_dataset(path)
