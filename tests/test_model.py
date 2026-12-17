"""Tests for model building, training, selection, saving and loading."""

import json

import pytest

from utils.config import SPECIES
from utils.model_utils import (
    ModelLoadError,
    ModelNotFoundError,
    build_candidate_models,
    load_metadata,
    load_model,
    save_metadata,
    save_model,
    select_best_model,
    train_and_compare,
)

EXPECTED_MODELS = [
    "Logistic Regression",
    "K-Nearest Neighbors",
    "Decision Tree",
    "Random Forest",
    "Support Vector Machine",
]


def test_five_candidate_models_with_correct_scaling():
    models = build_candidate_models()
    assert list(models) == EXPECTED_MODELS
    for name, pipeline in models.items():
        has_scaler = "scaler" in pipeline.named_steps
        assert has_scaler == (name not in {"Decision Tree", "Random Forest"}), name
        assert "imputer" in pipeline.named_steps
        assert hasattr(pipeline, "predict_proba"), name


def test_train_and_compare_all_models(split_data):
    results, evaluations, fitted = train_and_compare(build_candidate_models(), *split_data)
    assert [row["model"] for row in results] == EXPECTED_MODELS
    for row in results:
        assert 0.0 <= row["test_accuracy"] <= 1.0
        assert 0.0 <= row["cv_accuracy_mean"] <= 1.0
        # Iris is an easy dataset: every reasonable model should beat 85%.
        assert row["test_accuracy"] > 0.85, row["model"]
    for evaluation in evaluations.values():
        matrix = evaluation["confusion_matrix"]
        assert len(matrix) == 3 and all(len(r) == 3 for r in matrix)
        assert sum(map(sum, matrix)) == 30
        assert evaluation["labels"] == SPECIES
    assert set(fitted) == set(EXPECTED_MODELS)


def test_selection_uses_test_accuracy_then_tie_breakers():
    results = [
        {"model": "A", "test_accuracy": 0.90, "f1_macro": 0.90, "cv_accuracy_mean": 0.99},
        {"model": "B", "test_accuracy": 0.97, "f1_macro": 0.96, "cv_accuracy_mean": 0.95},
        {"model": "C", "test_accuracy": 0.97, "f1_macro": 0.96, "cv_accuracy_mean": 0.97},
        {"model": "D", "test_accuracy": 0.97, "f1_macro": 0.95, "cv_accuracy_mean": 0.99},
    ]
    assert select_best_model(results) == "C"


def test_selection_with_no_results_raises():
    with pytest.raises(ValueError):
        select_best_model([])


def test_save_and_load_round_trip(tmp_path, trained_svm, split_data):
    x_test = split_data[1]
    path = save_model(trained_svm, tmp_path / "model.joblib")
    loaded = load_model(path)
    assert (loaded.predict(x_test) == trained_svm.predict(x_test)).all()


def test_metadata_round_trip(tmp_path):
    data = {"selected_model": "X", "values": [1, 2, 3]}
    path = save_metadata(data, tmp_path / "meta.json")
    assert load_metadata(path) == data


def test_missing_model_raises_clear_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="train_model.py"):
        load_model(tmp_path / "missing.joblib")
    with pytest.raises(ModelNotFoundError, match="train_model.py"):
        load_metadata(tmp_path / "missing.json")


def test_damaged_files_raise_clear_error(tmp_path):
    bad_model = tmp_path / "bad.joblib"
    bad_model.write_bytes(b"this is not a model")
    with pytest.raises(ModelLoadError):
        load_model(bad_model)

    bad_metadata = tmp_path / "bad.json"
    bad_metadata.write_text("{not valid json")
    with pytest.raises(ModelLoadError):
        load_metadata(bad_metadata)


def test_saved_metadata_matches_saved_model(saved_model, split_data):
    """The accuracy shown in the app must be the saved model's real test accuracy."""
    model, metadata = saved_model
    x_test, y_test = split_data[1], split_data[3]
    real_accuracy = float((model.predict(x_test) == y_test.to_numpy()).mean())
    assert metadata["test_metrics"]["accuracy"] == pytest.approx(real_accuracy)
    assert metadata["selected_model"] in EXPECTED_MODELS
    json.dumps(metadata)  # metadata must stay valid JSON
