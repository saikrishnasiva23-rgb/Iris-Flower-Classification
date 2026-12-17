"""Tests for input validation and species prediction (one case per species)."""

import math

import pytest

from utils.config import FEATURE_COLUMNS, SPECIES
from utils.prediction import predict_species, validate_measurements


def make_input(sepal_length, sepal_width, petal_length, petal_width) -> dict:
    return dict(zip(FEATURE_COLUMNS, [sepal_length, sepal_width, petal_length, petal_width]))


# Typical flowers of each species (values taken from rows of data/Iris.csv).
SPECIES_CASES = [
    pytest.param(make_input(5.1, 3.5, 1.4, 0.2), "Iris-setosa", id="setosa-row-1"),
    pytest.param(make_input(5.7, 2.8, 4.1, 1.3), "Iris-versicolor", id="versicolor-row-100"),
    pytest.param(make_input(6.7, 3.3, 5.7, 2.5), "Iris-virginica", id="virginica-row-145"),
]


@pytest.mark.parametrize("measurements, expected", SPECIES_CASES)
def test_saved_model_predicts_each_species(saved_model, measurements, expected):
    model, metadata = saved_model
    validation = validate_measurements(measurements, metadata["feature_ranges"])
    assert validation.is_valid and not validation.warnings

    result = predict_species(model, validation.values)
    assert result.species == expected
    assert result.display_name == expected.replace("Iris-", "Iris ").title()
    assert set(result.probabilities) == set(SPECIES)
    assert math.isclose(sum(result.probabilities.values()), 1.0, abs_tol=1e-6)
    assert result.confidence == max(result.probabilities.values())


def test_text_and_comma_decimals_are_accepted():
    validation = validate_measurements(make_input("5.1", "3,5", " 1.4 ", 0.2))
    assert validation.is_valid
    assert validation.values == make_input(5.1, 3.5, 1.4, 0.2)


@pytest.mark.parametrize(
    "bad_value, message",
    [
        (None, "required"),
        ("", "required"),
        ("abc", "must be a number"),
        (True, "must be a number"),
        (float("nan"), "finite"),
        (float("inf"), "finite"),
        (0, "between"),
        (-1.5, "between"),
        (25, "between"),
    ],
)
def test_invalid_values_are_rejected(bad_value, message):
    validation = validate_measurements(make_input(5.1, 3.5, bad_value, 0.2))
    assert not validation.is_valid
    assert len(validation.errors) == 1
    assert message in validation.errors[0]
    assert "Petal length" in validation.errors[0]


def test_missing_field_is_rejected():
    measurements = make_input(5.1, 3.5, 1.4, 0.2)
    del measurements["PetalWidthCm"]
    validation = validate_measurements(measurements)
    assert not validation.is_valid
    assert "Petal width is required." in validation.errors


def test_values_outside_training_range_give_a_warning(saved_model):
    _, metadata = saved_model
    validation = validate_measurements(make_input(9.5, 3.0, 5.0, 1.8), metadata["feature_ranges"])
    assert validation.is_valid
    assert any("outside the range seen during training" in w for w in validation.warnings)


def test_unusual_shapes_give_a_warning():
    validation = validate_measurements(make_input(5.0, 3.0, 1.0, 2.0))
    assert validation.is_valid
    assert any("Petal width is larger than petal length" in w for w in validation.warnings)


# --------------------------------------------------------------------------- #
# Feature ordering
# --------------------------------------------------------------------------- #
def test_model_expects_the_four_features_in_dataset_order(saved_model):
    model, _ = saved_model
    assert list(model.feature_names_in_) == [
        "SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
    assert FEATURE_COLUMNS == list(model.feature_names_in_)


def test_values_reach_the_model_in_the_correct_order(saved_model):
    """predict_species must give exactly what the model gives for the four values in
    dataset order, whatever order the dictionary was written in."""
    import pandas as pd

    model, _ = saved_model
    values = {"PetalWidthCm": 1.8, "SepalLengthCm": 6.3, "PetalLengthCm": 4.9, "SepalWidthCm": 2.7}
    ordered = pd.DataFrame([[6.3, 2.7, 4.9, 1.8]], columns=FEATURE_COLUMNS)
    result = predict_species(model, values)
    assert result.species == model.predict(ordered)[0]
    expected = dict(zip(model.classes_, model.predict_proba(ordered)[0]))
    assert result.probabilities == pytest.approx(expected)


def test_swapping_measurements_changes_the_prediction(saved_model):
    """Sanity check that order matters: a virginica (row 145) with its sepal width and
    petal length swapped is predicted as a setosa, so a wrong order would be noticed."""
    model, _ = saved_model
    correct = predict_species(model, make_input(6.7, 3.3, 5.7, 2.5))
    swapped = predict_species(model, make_input(6.7, 5.7, 3.3, 2.5))
    assert correct.species == "Iris-virginica"
    assert swapped.species == "Iris-setosa"


def test_predict_requires_all_measurements(trained_svm):
    with pytest.raises(ValueError, match="Missing"):
        predict_species(trained_svm, {"SepalLengthCm": 5.1})
