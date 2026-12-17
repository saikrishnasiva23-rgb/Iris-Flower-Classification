"""Data cleaning, feature/target separation and the train/test split.

How each preprocessing requirement is handled
---------------------------------------------
* Missing species label  -> the row is dropped (a model cannot learn from it).
* Missing measurement    -> kept here and filled later with the *training-set*
                            median by a ``SimpleImputer`` inside each model
                            pipeline, so test data never influences the fill value.
* Invalid measurement    -> text, zero, negative or unrealistically large values
                            are turned into missing values and handled as above.
* Inconsistent labels    -> extra spaces and upper/lower-case differences are
                            fixed; unknown species names are treated as missing.
* Duplicate records      -> reported and kept by default (see config.DROP_DUPLICATES).
* Id column              -> never used as a feature: the file is sorted by species,
                            so the row number would leak the answer.
* Feature scaling        -> done inside the model pipelines (see model_utils.py),
                            fitted on training data only.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from utils.config import (
    DROP_DUPLICATES,
    FEATURE_COLUMNS,
    ID_COLUMN,
    INPUT_MAX_CM,
    INPUT_MIN_CM,
    RANDOM_STATE,
    REQUIRED_COLUMNS,
    SPECIES,
    TARGET_COLUMN,
    TEST_SIZE,
)


def clean_dataset(
    df: pd.DataFrame, drop_duplicates: bool = DROP_DUPLICATES
) -> tuple[pd.DataFrame, dict]:
    """Clean the raw dataset and describe every change that was made.

    Parameters
    ----------
    df:
        Raw dataset as returned by :func:`utils.data_loader.load_dataset`.
    drop_duplicates:
        If True, repeated measurement rows are removed (the first copy is kept).

    Returns
    -------
    (clean_df, report)
        ``clean_df`` is a cleaned copy (the input is not modified) and ``report``
        is a JSON-friendly dictionary that summarises the data-quality checks.
    """
    clean_df = df.copy()
    report: dict = {"rows_before": int(len(df)), "columns_before": int(df.shape[1])}

    # 1. Measurements: convert to numbers and reject impossible values.
    non_numeric, out_of_range = {}, {}
    for column in FEATURE_COLUMNS:
        numeric = pd.to_numeric(clean_df[column], errors="coerce")
        non_numeric[column] = int((numeric.isna() & clean_df[column].notna()).sum())
        invalid = (numeric < INPUT_MIN_CM) | (numeric > INPUT_MAX_CM)
        out_of_range[column] = int(invalid.sum())
        clean_df[column] = numeric.mask(invalid).astype("float64")
    report["non_numeric_values"] = non_numeric
    report["out_of_range_values"] = out_of_range

    # 2. Species labels: fix spacing/case, flag unknown names.
    canonical_names = {name.lower(): name for name in SPECIES}
    raw_labels = clean_df[TARGET_COLUMN]
    clean_labels = raw_labels.map(
        lambda value: canonical_names.get(str(value).strip().lower())
        if pd.notna(value)
        else None
    )
    report["invalid_labels"] = int((raw_labels.notna() & clean_labels.isna()).sum())
    clean_df[TARGET_COLUMN] = clean_labels

    # 3. Missing values (counted after the conversions above).
    report["missing_values"] = {
        column: int(clean_df[column].isna().sum()) for column in REQUIRED_COLUMNS
    }

    # 4. Rows without a valid species cannot be used for training.
    no_label = clean_df[TARGET_COLUMN].isna()
    report["rows_dropped_missing_target"] = int(no_label.sum())
    clean_df = clean_df.loc[~no_label]
    report["rows_with_missing_features"] = int(
        clean_df[FEATURE_COLUMNS].isna().any(axis=1).sum()
    )

    # 5. Duplicate measurements (the Id column is ignored when comparing rows).
    is_duplicate = clean_df.duplicated(subset=REQUIRED_COLUMNS, keep=False)
    extra_copies = clean_df.duplicated(subset=REQUIRED_COLUMNS, keep="first")
    report["duplicate_rows"] = int(extra_copies.sum())
    report["duplicate_ids"] = (
        pd.to_numeric(clean_df.loc[is_duplicate, ID_COLUMN], errors="coerce")
        .dropna()
        .astype(int)
        .tolist()
        if ID_COLUMN in clean_df.columns
        else []
    )
    report["duplicates_dropped"] = bool(drop_duplicates)
    if drop_duplicates:
        clean_df = clean_df.loc[~extra_copies]

    report["rows_after"] = int(len(clean_df))
    report["class_counts"] = {
        species: int((clean_df[TARGET_COLUMN] == species).sum()) for species in SPECIES
    }
    return clean_df, report


def format_cleaning_report(report: dict) -> str:
    """Turn the report from :func:`clean_dataset` into readable console text."""

    def total(key: str) -> int:
        return sum(report[key].values())

    duplicate_note = "removed" if report["duplicates_dropped"] else "kept"
    lines = [
        f"Rows before cleaning         : {report['rows_before']}",
        f"Missing values (all columns) : {total('missing_values')}",
        f"Non-numeric measurements     : {total('non_numeric_values')}",
        f"Out-of-range measurements    : {total('out_of_range_values')}",
        f"Unknown species labels       : {report['invalid_labels']}",
        f"Rows dropped (no species)    : {report['rows_dropped_missing_target']}",
        f"Rows with a missing value    : {report['rows_with_missing_features']}"
        " (filled with the training median inside the model)",
        f"Repeated measurement rows    : {report['duplicate_rows']} extra copies ({duplicate_note})"
        + (f", rows involved: Ids {report['duplicate_ids']}" if report["duplicate_ids"] else ""),
        f"Rows after cleaning          : {report['rows_after']}",
        "Class counts                 : "
        + ", ".join(f"{name} {count}" for name, count in report["class_counts"].items()),
    ]
    return "\n".join(lines)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the four measurement columns (X) from the species label (y).

    The ``Id`` column is deliberately left out of X.
    """
    features = df[FEATURE_COLUMNS].astype("float64")
    target = df[TARGET_COLUMN].astype(str)
    return features, target


def split_train_test(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Shuffle and split into training and test sets, keeping species proportions.

    ``stratify`` keeps the 1:1:1 species balance in both sets, and the fixed
    ``random_state`` makes the split identical on every run.
    """
    return train_test_split(
        features,
        target,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )


def feature_ranges(features: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return the min and max of each feature (used to warn about unusual inputs)."""
    return {
        column: {
            "min": float(features[column].min()),
            "max": float(features[column].max()),
        }
        for column in FEATURE_COLUMNS
    }
