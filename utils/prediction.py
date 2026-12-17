"""Validate user measurements and predict the Iris species with a trained model.

This module has no Streamlit code, so the same logic is used by the web app,
by the tests and by any other script that needs a prediction.
"""

import math
from dataclasses import dataclass, field

import pandas as pd

from utils.config import (
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    INPUT_MAX_CM,
    INPUT_MIN_CM,
    SPECIES_DISPLAY_NAMES,
)


@dataclass
class ValidationResult:
    """Outcome of checking the four measurements entered by a user."""

    values: dict[str, float] = field(default_factory=dict)   # cleaned numbers
    errors: list[str] = field(default_factory=list)          # block the prediction
    warnings: list[str] = field(default_factory=list)        # shown, but allowed

    @property
    def is_valid(self) -> bool:
        return not self.errors


@dataclass
class PredictionResult:
    """The predicted species and the model's probability for every species."""

    species: str                              # e.g. "Iris-setosa"
    display_name: str                         # e.g. "Iris Setosa"
    confidence: float | None                  # probability of the predicted species
    probabilities: dict[str, float] | None    # None if the model has no predict_proba


def _to_number(raw) -> float:
    """Convert user input to float. Accepts numbers and strings such as '5.1' or '5,1'."""
    if isinstance(raw, bool):  # True/False would silently become 1.0/0.0
        raise ValueError("boolean is not a measurement")
    if isinstance(raw, str):
        raw = raw.strip().replace(",", ".")
    return float(raw)


def validate_measurements(
    measurements: dict, training_ranges: dict[str, dict[str, float]] | None = None
) -> ValidationResult:
    """Check that all four measurements are present, numeric and realistic.

    Parameters
    ----------
    measurements:
        Mapping of feature column name (e.g. ``"PetalLengthCm"``) to the value
        entered by the user (number or text).
    training_ranges:
        Optional ``{"PetalLengthCm": {"min": 1.0, "max": 6.9}, ...}``. Values
        outside these ranges are allowed but produce a warning, because the
        model has never seen such flowers.
    """
    result = ValidationResult()

    for column in FEATURE_COLUMNS:
        name = FEATURE_DISPLAY_NAMES[column].replace(" (cm)", "")  # e.g. "Petal width"
        raw = measurements.get(column)

        if raw is None or (isinstance(raw, str) and not raw.strip()):
            result.errors.append(f"{name} is required.")
            continue
        try:
            value = _to_number(raw)
        except (TypeError, ValueError):
            result.errors.append(f"{name} must be a number (received '{raw}').")
            continue
        if not math.isfinite(value):
            result.errors.append(f"{name} must be a finite number.")
            continue
        if not INPUT_MIN_CM <= value <= INPUT_MAX_CM:
            result.errors.append(
                f"{name} must be between {INPUT_MIN_CM} and {INPUT_MAX_CM} cm "
                f"(received {value:g})."
            )
            continue

        result.values[column] = value
        if training_ranges and column in training_ranges:
            low, high = training_ranges[column]["min"], training_ranges[column]["max"]
            if not low <= value <= high:
                result.warnings.append(
                    f"{name} = {value:g} cm is outside the range seen during training "
                    f"({low:g}-{high:g} cm), so this prediction is less reliable."
                )

    values = result.values
    if {"PetalLengthCm", "PetalWidthCm"} <= values.keys():
        if values["PetalWidthCm"] > values["PetalLengthCm"]:
            result.warnings.append(
                "Petal width is larger than petal length, which is unusual for an Iris flower."
            )
    if {"SepalLengthCm", "PetalLengthCm"} <= values.keys():
        if values["PetalLengthCm"] > values["SepalLengthCm"]:
            result.warnings.append(
                "Petal length is longer than sepal length, which does not occur in the dataset."
            )
    return result


def predict_species(model, values: dict[str, float]) -> PredictionResult:
    """Predict the species for one flower.

    ``values`` must contain all four feature columns (use the ``values`` of a
    valid :class:`ValidationResult`). The model is the saved pipeline, so raw
    centimetre values are passed in and scaling happens inside it.
    """
    missing = [column for column in FEATURE_COLUMNS if column not in values]
    if missing:
        raise ValueError(f"Missing measurement(s): {missing}")

    flower = pd.DataFrame([[values[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
    species = str(model.predict(flower)[0])

    probabilities = None
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(flower)[0]
        probabilities = {str(label): float(p) for label, p in zip(model.classes_, scores)}

    return PredictionResult(
        species=species,
        display_name=SPECIES_DISPLAY_NAMES.get(species, species),
        confidence=probabilities.get(species) if probabilities else None,
        probabilities=probabilities,
    )
