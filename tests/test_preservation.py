"""Guards that the original dataset, the trained SVM model and its metadata are
preserved byte-for-byte, and that the project is the simple numerical app."""

import hashlib

from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

from utils.config import DATA_PATH, METADATA_PATH, MODEL_PATH, PROJECT_ROOT

# SHA-256 checksums of the original files. If one of these tests fails, the file
# was changed. (Only update a value if you deliberately retrain the model.)
ORIGINAL_DATASET_SHA256 = "600ac44f23c2e6e0ae37daac8ceb2baba4df963efa580eb31b3b576b28e34c55"
ORIGINAL_MODEL_SHA256 = "bd0c93d39b51e5d242b5e830dd2e216a1d56a43ff20c8a867a2e70335fbb8fca"
ORIGINAL_METADATA_SHA256 = "20438bf965201f3263d1b4733baa1b693ad96cc7a8cbc4ce37fb06c69737e97f"


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_original_dataset_is_unchanged():
    assert sha256(DATA_PATH) == ORIGINAL_DATASET_SHA256


def test_trained_svm_model_is_unchanged():
    assert sha256(MODEL_PATH) == ORIGINAL_MODEL_SHA256


def test_model_metadata_is_unchanged():
    assert sha256(METADATA_PATH) == ORIGINAL_METADATA_SHA256


def test_saved_model_is_the_svm_pipeline(saved_model):
    model, metadata = saved_model
    assert metadata["selected_model"] == "Support Vector Machine"
    classifier = model.named_steps["classifier"]
    assert isinstance(classifier, CalibratedClassifierCV)
    assert isinstance(classifier.estimator, SVC)
    assert list(model.feature_names_in_) == [
        "SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm",
    ]


def test_photo_measurement_and_3d_features_are_not_back():
    for removed in ("static/vendor", "training", "validation", "models/vision", "setup_models.py",
                    "utils/image_analysis.py", "utils/part_segmentation.py",
                    "utils/depth_estimation.py", "utils/scale_estimation.py",
                    "utils/photo_pipeline.py", "utils/flower_scanner.py"):
        assert not (PROJECT_ROOT / removed).exists(), removed
    # static/ now only holds the stylesheet and the three reference photographs
    static_files = sorted(p.relative_to(PROJECT_ROOT / "static").as_posix()
                          for p in (PROJECT_ROOT / "static").rglob("*") if p.is_file())
    assert static_files == ["css/style.css", "flowers/ATTRIBUTION.md", "flowers/iris-setosa.jpg",
                            "flowers/iris-versicolor.jpg", "flowers/iris-virginica.jpg"]
    code = "\n".join(path.read_text(encoding="utf-8")
                     for path in [PROJECT_ROOT / "app.py", *(PROJECT_ROOT / "ui").glob("*.py")])
    for term in ("file_uploader", "camera_input", "ultralytics", "torch", "cv2", "three.module",
                 "streamlit.components", "depth"):
        assert term not in code, term
    requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for package in ("torch", "ultralytics", "opencv", "depth_pro", "timm", "pillow"):
        assert package not in requirements, package
