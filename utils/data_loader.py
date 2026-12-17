"""Load the Iris CSV file and check that it has the structure the project expects."""

from pathlib import Path

import pandas as pd

from utils.config import DATA_PATH, REQUIRED_COLUMNS


class DatasetValidationError(ValueError):
    """Raised when the CSV file is readable but does not look like the Iris dataset."""


def load_dataset(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Read the Iris dataset from a CSV file and validate its structure.

    Parameters
    ----------
    path:
        Location of the CSV file. Defaults to ``data/Iris.csv``.

    Returns
    -------
    pandas.DataFrame
        The raw dataset, exactly as stored in the file.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    DatasetValidationError
        If the file is empty or required columns are missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Place Iris.csv inside the project's 'data' folder."
        )

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(f"The dataset file '{path}' is empty.") from exc

    validate_structure(df)
    return df


def validate_structure(df: pd.DataFrame) -> None:
    """Check that the DataFrame has rows and all required columns.

    Value-level problems (missing numbers, invalid measurements, unknown labels)
    are handled later by :func:`utils.preprocessing.clean_dataset`.
    """
    if df.empty:
        raise DatasetValidationError("The dataset contains no rows.")

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise DatasetValidationError(
            f"The dataset is missing required column(s): {missing_columns}. "
            f"Columns found: {list(df.columns)}"
        )
