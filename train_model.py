"""Train, compare, evaluate and save the Iris flower classification model.

Run from the project folder (with the virtual environment activated):

    python train_model.py

What it does
------------
1. Loads data/Iris.csv and runs data-quality checks.
2. Saves exploratory charts to the visualizations/ folder.
3. Makes a stratified 80/20 train/test split (fixed random state).
4. Trains and compares five classifiers (cross-validation + test set).
5. Selects the best model, prints its evaluation and saves the
   confusion matrix and model comparison charts.
6. Saves the fitted pipeline to models/iris_model.joblib and a summary of the
   real results to models/model_metadata.json (read by the web app).
"""

import sys
import time
from datetime import datetime, timezone

from utils import visualization as viz
from utils.config import (
    CV_FOLDS,
    DATA_PATH,
    FEATURE_COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
    RANDOM_STATE,
    SPECIES,
    TARGET_COLUMN,
    TEST_SIZE,
    VISUALIZATIONS_DIR,
)
from utils.data_loader import DatasetValidationError, load_dataset
from utils.model_utils import (
    build_candidate_models,
    library_versions,
    results_to_dataframe,
    save_metadata,
    save_model,
    select_best_model,
    train_and_compare,
)
from utils.preprocessing import (
    clean_dataset,
    feature_ranges,
    format_cleaning_report,
    split_features_target,
    split_train_test,
)

SELECTION_RULE = (
    "Highest test accuracy; ties broken by macro F1-score, "
    "then by cross-validation accuracy on the training set."
)


def print_header(title: str) -> None:
    """Print a section title in the console."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def relative(path) -> str:
    """Show a path relative to the project folder (shorter console output)."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def save_eda_charts(df, features) -> list:
    """Create and save the exploratory data analysis charts."""
    return [
        viz.save_figure(viz.plot_species_distribution(df[TARGET_COLUMN]), "species_distribution.png"),
        viz.save_figure(viz.plot_sepal_scatter(df), "sepal_length_vs_width.png"),
        viz.save_figure(viz.plot_petal_scatter(df), "petal_length_vs_width.png"),
        viz.save_figure(viz.plot_correlation_heatmap(features), "correlation_heatmap.png"),
        viz.save_figure(viz.plot_feature_distributions(df), "feature_distributions.png"),
    ]


def format_comparison_table(table) -> str:
    """Format the model comparison DataFrame for the console."""
    printable = table[
        ["model", "cv_accuracy_mean", "cv_accuracy_std", "train_accuracy",
         "test_accuracy", "precision_macro", "recall_macro", "f1_macro", "misclassified"]
    ].copy()
    for column in ["cv_accuracy_mean", "cv_accuracy_std", "train_accuracy",
                   "test_accuracy", "precision_macro", "recall_macro", "f1_macro"]:
        printable[column] = printable[column].map(lambda v: f"{v:.2%}")
    printable.columns = ["Model", "CV acc", "CV std", "Train acc", "Test acc",
                         "Precision", "Recall", "F1", "Errors"]
    return printable.to_string(index=False)


def main() -> int:
    """Run the full training workflow. Returns 0 on success."""
    start_time = time.perf_counter()

    # 1. Load -----------------------------------------------------------------
    print_header("1. Loading the dataset")
    raw_df = load_dataset(DATA_PATH)
    print(f"File    : {relative(DATA_PATH)}")
    print(f"Shape   : {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")
    print(f"Columns : {list(raw_df.columns)}")

    # 2. Clean ----------------------------------------------------------------
    print_header("2. Data-quality checks and cleaning")
    df, cleaning_report = clean_dataset(raw_df)
    print(format_cleaning_report(cleaning_report))
    print(f"Features: {FEATURE_COLUMNS}")
    print(f"Target  : {TARGET_COLUMN} (the Id column is not used as a feature)")

    # 3. Explore --------------------------------------------------------------
    print_header("3. Exploratory data analysis charts")
    features, target = split_features_target(df)
    for path in save_eda_charts(df, features):
        print(f"Saved {relative(path)}")

    # 4. Split ----------------------------------------------------------------
    print_header("4. Stratified train/test split")
    x_train, x_test, y_train, y_test = split_train_test(features, target)
    print(f"Test size {TEST_SIZE:.0%}, random_state={RANDOM_STATE}")
    print(f"Training set : {len(x_train)} flowers")
    print(f"Test set     : {len(x_test)} flowers "
          f"{y_test.value_counts().reindex(SPECIES).to_dict()}")

    # 5. Train and compare ----------------------------------------------------
    print_header(f"5. Training and comparing models ({CV_FOLDS}-fold cross-validation + test set)")
    results, evaluations, fitted_models = train_and_compare(
        build_candidate_models(), x_train, x_test, y_train, y_test
    )
    comparison = results_to_dataframe(results)
    print(format_comparison_table(comparison))

    # 6. Evaluate the selected model -----------------------------------------
    best_name = select_best_model(results)
    best_eval = evaluations[best_name]
    best_row = comparison.loc[comparison["model"] == best_name].iloc[0]

    print_header(f"6. Selected model: {best_name}")
    print(f"Selection rule : {SELECTION_RULE}")
    print(f"Test accuracy  : {best_eval['accuracy']:.2%} "
          f"({best_eval['test_samples'] - best_eval['misclassified']} of "
          f"{best_eval['test_samples']} test flowers correct)")
    print(f"Precision      : {best_eval['precision_macro']:.2%} (macro average)")
    print(f"Recall         : {best_eval['recall_macro']:.2%} (macro average)")
    print(f"F1-score       : {best_eval['f1_macro']:.2%} (macro average)")
    print(f"CV accuracy    : {best_row['cv_accuracy_mean']:.2%} "
          f"+/- {best_row['cv_accuracy_std']:.2%} (training data)")
    print("\nClassification report:")
    print(best_eval["classification_report_text"])
    print("Confusion matrix (rows = actual, columns = predicted):")
    print("                 " + "  ".join(f"{s:>15}" for s in SPECIES))
    for species, row in zip(SPECIES, best_eval["confusion_matrix"]):
        print(f"{species:>15}  " + "  ".join(f"{count:>15}" for count in row))

    chart_paths = [
        viz.save_figure(
            viz.plot_confusion_matrix(
                best_eval["confusion_matrix"], SPECIES, f"Confusion matrix - {best_name}"
            ),
            "confusion_matrix.png",
        ),
        viz.save_figure(
            viz.plot_model_comparison(comparison, selected_model=best_name),
            "model_comparison.png",
        ),
    ]
    print()
    for path in chart_paths:
        print(f"Saved {relative(path)}")

    # 7. Save -----------------------------------------------------------------
    print_header("7. Saving the model")
    metadata = {
        "project": "Iris Flower Classification",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selected_model": best_name,
        "selection_rule": SELECTION_RULE,
        "dataset": {
            "file": relative(DATA_PATH),
            "rows": int(raw_df.shape[0]),
            "columns": int(raw_df.shape[1]),
            "column_names": list(raw_df.columns),
            "rows_used": int(len(df)),
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "classes": SPECIES,
            "cleaning_report": cleaning_report,
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
            "cv_folds": CV_FOLDS,
        },
        "feature_ranges": feature_ranges(x_train),
        "test_metrics": best_eval,
        "cv_accuracy_mean": float(best_row["cv_accuracy_mean"]),
        "cv_accuracy_std": float(best_row["cv_accuracy_std"]),
        "model_comparison": comparison.to_dict(orient="records"),
        "library_versions": library_versions(),
    }
    print(f"Saved {relative(save_model(fitted_models[best_name], MODEL_PATH))}")
    print(f"Saved {relative(save_metadata(metadata, METADATA_PATH))}")
    print(f"Charts are in {relative(VISUALIZATIONS_DIR)}/")

    elapsed = time.perf_counter() - start_time
    print(f"\nTraining finished in {elapsed:.1f} s. Start the app with: streamlit run app.py")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, DatasetValidationError) as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
