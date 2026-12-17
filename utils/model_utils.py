"""Build, compare, evaluate, save and load the classification models.

Every model is wrapped in a scikit-learn ``Pipeline`` so that preprocessing
(filling missing values and, where needed, scaling) is learned from the
training data only and is saved together with the model. The web app can then
pass raw centimetre values straight to the saved pipeline.
"""

import json
import platform
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.config import CV_FOLDS, METADATA_PATH, MODEL_PATH, RANDOM_STATE, SPECIES


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model (or its metadata) has not been created yet."""


class ModelLoadError(RuntimeError):
    """Raised when a saved model file exists but cannot be loaded."""


# --------------------------------------------------------------------------- #
# Building the candidate models
# --------------------------------------------------------------------------- #
def _make_pipeline(classifier, scale_features: bool) -> Pipeline:
    """Wrap a classifier with a median imputer and, optionally, a scaler."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_features:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def build_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create the five classification pipelines that will be compared.

    * Logistic Regression, KNN and SVM depend on distances or weights, so their
      inputs are standardised with ``StandardScaler``.
    * Tree-based models split on thresholds and are not affected by scale.
    * The tree depth is limited to 3 levels so the trees learn general rules
      instead of memorising individual training flowers (overfitting).
    * The SVM is wrapped in ``CalibratedClassifierCV`` to provide reliable
      ``predict_proba`` probabilities. This replaces ``SVC(probability=True)``,
      which is deprecated from scikit-learn 1.9.
    """
    return {
        "Logistic Regression": _make_pipeline(
            LogisticRegression(max_iter=1000, random_state=random_state),
            scale_features=True,
        ),
        "K-Nearest Neighbors": _make_pipeline(
            KNeighborsClassifier(n_neighbors=5), scale_features=True
        ),
        "Decision Tree": _make_pipeline(
            DecisionTreeClassifier(max_depth=3, random_state=random_state),
            scale_features=False,
        ),
        "Random Forest": _make_pipeline(
            RandomForestClassifier(
                n_estimators=200, max_depth=3, random_state=random_state
            ),
            scale_features=False,
        ),
        "Support Vector Machine": _make_pipeline(
            CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, gamma="scale"), ensemble=False),
            scale_features=True,
        ),
    }


# --------------------------------------------------------------------------- #
# Training and evaluation
# --------------------------------------------------------------------------- #
def cross_validate_model(
    model: Pipeline,
    features_train: pd.DataFrame,
    target_train: pd.Series,
    folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Return the accuracy of each stratified cross-validation fold (training data only)."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    return cross_val_score(model, features_train, target_train, cv=splitter, scoring="accuracy")


def evaluate_model(model: Pipeline, features_test: pd.DataFrame, target_test: pd.Series) -> dict:
    """Score a fitted model on unseen test data.

    Returns accuracy, macro-averaged precision/recall/F1, the per-species
    classification report and the confusion matrix (rows = actual species,
    columns = predicted species, both in ``config.SPECIES`` order).
    """
    predictions = model.predict(features_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        target_test, predictions, labels=SPECIES, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(target_test, predictions)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "classification_report": classification_report(
            target_test, predictions, labels=SPECIES, output_dict=True, zero_division=0
        ),
        "classification_report_text": classification_report(
            target_test, predictions, labels=SPECIES, digits=3, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(target_test, predictions, labels=SPECIES).tolist(),
        "labels": list(SPECIES),
        "test_samples": int(len(target_test)),
        "misclassified": int((predictions != np.asarray(target_test)).sum()),
    }


def train_and_compare(
    models: dict[str, Pipeline],
    features_train: pd.DataFrame,
    features_test: pd.DataFrame,
    target_train: pd.Series,
    target_test: pd.Series,
) -> tuple[list[dict], dict[str, dict], dict[str, Pipeline]]:
    """Cross-validate, train and test every candidate model.

    Returns
    -------
    (results, evaluations, fitted_models)
        ``results``       one summary row per model (for the comparison table),
        ``evaluations``   the full test evaluation of each model,
        ``fitted_models`` each pipeline fitted on the whole training set.
    """
    results, evaluations, fitted_models = [], {}, {}
    for name, model in models.items():
        cv_scores = cross_validate_model(model, features_train, target_train)
        model.fit(features_train, target_train)
        evaluation = evaluate_model(model, features_test, target_test)

        fitted_models[name] = model
        evaluations[name] = evaluation
        results.append(
            {
                "model": name,
                "cv_accuracy_mean": float(cv_scores.mean()),
                "cv_accuracy_std": float(cv_scores.std()),
                "train_accuracy": float(model.score(features_train, target_train)),
                "test_accuracy": evaluation["accuracy"],
                "precision_macro": evaluation["precision_macro"],
                "recall_macro": evaluation["recall_macro"],
                "f1_macro": evaluation["f1_macro"],
                "misclassified": evaluation["misclassified"],
            }
        )
    return results, evaluations, fitted_models


def select_best_model(results: list[dict]) -> str:
    """Pick the model with the best test performance.

    Ranking: highest test accuracy, then highest macro F1-score, then highest
    cross-validation accuracy. With only 30 test flowers several models can tie
    on accuracy, so the tie-breakers keep the choice fair and repeatable. If they
    still tie, the first model in the candidate order wins.
    """
    if not results:
        raise ValueError("No model results to choose from.")
    best = max(
        results,
        key=lambda row: (row["test_accuracy"], row["f1_macro"], row["cv_accuracy_mean"]),
    )
    return best["model"]


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    """Return the comparison results as a table sorted from best to worst."""
    table = pd.DataFrame(results)
    return table.sort_values(
        ["test_accuracy", "f1_macro", "cv_accuracy_mean"], ascending=False
    ).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Saving and loading
# --------------------------------------------------------------------------- #
def library_versions() -> dict[str, str]:
    """Versions used for training (a model should be loaded with the same versions)."""
    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _json_default(value):
    """Convert NumPy types that the json module cannot write on its own."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serialisable")


def save_model(model: Pipeline, path: Path | str = MODEL_PATH) -> Path:
    """Save a fitted pipeline with Joblib and return the file path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def save_metadata(metadata: dict, path: Path | str = METADATA_PATH) -> Path:
    """Save the training summary (metrics, versions, etc.) as readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, default=_json_default)
    return path


def load_model(path: Path | str = MODEL_PATH) -> Pipeline:
    """Load the saved pipeline, with clear errors if it is missing or unreadable."""
    path = Path(path)
    if not path.is_file():
        raise ModelNotFoundError(
            f"No trained model found at '{path}'. Run 'python train_model.py' first."
        )
    try:
        with warnings.catch_warnings():
            # A version-mismatch warning is reported by the app using the metadata.
            warnings.simplefilter("ignore", category=UserWarning)
            model = joblib.load(path)
    except Exception as exc:  # corrupted file, incompatible library versions, ...
        raise ModelLoadError(
            f"The model file '{path}' could not be loaded ({exc}). "
            "Re-create it with 'python train_model.py'."
        ) from exc
    if not hasattr(model, "predict"):
        raise ModelLoadError(f"'{path}' does not contain a trained model.")
    return model


def load_metadata(path: Path | str = METADATA_PATH) -> dict:
    """Load the training summary written by ``train_model.py``."""
    path = Path(path)
    if not path.is_file():
        raise ModelNotFoundError(
            f"No model metadata found at '{path}'. Run 'python train_model.py' first."
        )
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except json.JSONDecodeError as exc:
        raise ModelLoadError(
            f"The metadata file '{path}' is damaged ({exc}). "
            "Re-create it with 'python train_model.py'."
        ) from exc
