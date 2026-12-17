"""Tests for cleaning, feature/target separation and the train/test split."""

import numpy as np
import pandas as pd

from utils.config import FEATURE_COLUMNS, SPECIES, TARGET_COLUMN
from utils.preprocessing import (
    clean_dataset,
    feature_ranges,
    split_features_target,
    split_train_test,
)


def test_cleaning_report_for_uploaded_dataset(raw_dataset):
    clean_df, report = clean_dataset(raw_dataset)
    assert report["rows_before"] == 150
    assert report["rows_after"] == 150
    assert sum(report["missing_values"].values()) == 0
    assert sum(report["non_numeric_values"].values()) == 0
    assert sum(report["out_of_range_values"].values()) == 0
    assert report["invalid_labels"] == 0
    assert report["duplicate_rows"] == 3
    assert report["duplicate_ids"] == [10, 35, 38, 102, 143]
    assert report["class_counts"] == {species: 50 for species in SPECIES}
    assert len(clean_df) == 150


def test_cleaning_does_not_modify_the_input(raw_dataset):
    before = raw_dataset.copy()
    clean_dataset(raw_dataset)
    pd.testing.assert_frame_equal(raw_dataset, before)


def test_duplicates_can_be_dropped(raw_dataset):
    clean_df, report = clean_dataset(raw_dataset, drop_duplicates=True)
    assert len(clean_df) == 147
    assert report["duplicates_dropped"] is True


def test_messy_values_are_handled():
    messy = pd.DataFrame(
        {
            "Id": [1, 2, 3, 4, 5],
            "SepalLengthCm": [5.1, "abc", 6.3, 5.0, 6.0],
            "SepalWidthCm": [3.5, 3.0, -1.0, 3.4, 2.9],
            "PetalLengthCm": [1.4, 4.5, 6.0, 1.5, None],
            "PetalWidthCm": [0.2, 1.5, 2.5, 0.2, 1.4],
            "Species": [" iris-SETOSA ", "Iris-versicolor", "Iris-virginica", None, "Iris-unknown"],
        }
    )
    clean_df, report = clean_dataset(messy)

    assert report["non_numeric_values"]["SepalLengthCm"] == 1          # "abc"
    assert report["out_of_range_values"]["SepalWidthCm"] == 1          # -1.0
    assert report["invalid_labels"] == 1                               # "Iris-unknown"
    assert report["rows_dropped_missing_target"] == 2                  # None + unknown
    assert clean_df[TARGET_COLUMN].tolist() == ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    assert report["rows_with_missing_features"] == 2                   # "abc" and -1.0 rows
    assert clean_df[FEATURE_COLUMNS].dtypes.eq("float64").all()


def test_id_column_is_not_a_feature(raw_dataset):
    clean_df, _ = clean_dataset(raw_dataset)
    features, target = split_features_target(clean_df)
    assert list(features.columns) == FEATURE_COLUMNS
    assert "Id" not in features.columns
    assert target.name == TARGET_COLUMN
    assert len(features) == len(target) == 150


def test_split_is_stratified_and_reproducible(split_data, raw_dataset):
    x_train, x_test, y_train, y_test = split_data
    assert (len(x_train), len(x_test)) == (120, 30)
    assert y_test.value_counts().to_dict() == {species: 10 for species in SPECIES}
    assert y_train.value_counts().to_dict() == {species: 40 for species in SPECIES}
    assert set(x_train.index).isdisjoint(x_test.index)  # no flower is in both sets

    clean_df, _ = clean_dataset(raw_dataset)
    _, x_test_again, _, _ = split_train_test(*split_features_target(clean_df))
    assert x_test.index.tolist() == x_test_again.index.tolist()


def test_feature_ranges(split_data):
    x_train = split_data[0]
    ranges = feature_ranges(x_train)
    assert set(ranges) == set(FEATURE_COLUMNS)
    for column, bounds in ranges.items():
        assert bounds["min"] == x_train[column].min()
        assert bounds["max"] == x_train[column].max()


def test_pipeline_fills_missing_measurement(trained_svm):
    flower = pd.DataFrame([[5.1, np.nan, 1.4, 0.2]], columns=FEATURE_COLUMNS)
    assert trained_svm.predict(flower)[0] == "Iris-setosa"
