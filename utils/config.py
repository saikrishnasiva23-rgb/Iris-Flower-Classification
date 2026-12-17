"""Central configuration for the Iris Flower Classification project.

Every path, column name and setting lives here, so the rest of the code never
hard-codes them. If you rename a folder or change the random seed, change it once
in this file.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (all relative to the project root, so the project runs from any folder)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Iris.csv"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "iris_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"

# --------------------------------------------------------------------------- #
# Dataset columns (taken from the header of data/Iris.csv)
# --------------------------------------------------------------------------- #
ID_COLUMN = "Id"
FEATURE_COLUMNS = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
TARGET_COLUMN = "Species"
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# The three species exactly as they are written in the CSV file.
SPECIES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]

# Friendly names used in charts and in the web app.
SPECIES_DISPLAY_NAMES = {
    "Iris-setosa": "Iris Setosa",
    "Iris-versicolor": "Iris Versicolor",
    "Iris-virginica": "Iris Virginica",
}
FEATURE_DISPLAY_NAMES = {
    "SepalLengthCm": "Sepal length (cm)",
    "SepalWidthCm": "Sepal width (cm)",
    "PetalLengthCm": "Petal length (cm)",
    "PetalWidthCm": "Petal width (cm)",
}

# --------------------------------------------------------------------------- #
# Preprocessing and training settings
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42      # fixed seed -> the same split and results on every run
TEST_SIZE = 0.2        # 20% of the flowers are kept aside as unseen test data
CV_FOLDS = 5           # folds for cross-validation on the training data

# Duplicate measurements in this dataset are real flowers that happen to share
# the same 0.1 cm readings, so they are kept (and reported) by default.
DROP_DUPLICATES = False

# --------------------------------------------------------------------------- #
# Input validation for the web app (centimetres)
# --------------------------------------------------------------------------- #
# Values outside this range are rejected as physically unrealistic for an iris.
INPUT_MIN_CM = 0.1
INPUT_MAX_CM = 10.0

# --------------------------------------------------------------------------- #
# Chart colours (colour-blind-safe, one fixed colour per species)
# --------------------------------------------------------------------------- #
SPECIES_COLORS = {
    "Iris-setosa": "#2a78d6",      # blue
    "Iris-versicolor": "#eb6834",  # orange
    "Iris-virginica": "#1baf7a",   # green
}
