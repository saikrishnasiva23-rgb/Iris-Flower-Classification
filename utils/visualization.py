"""All charts for the project, drawn with one consistent, colour-blind-safe style.

Every function returns a Matplotlib ``Figure``. The training script saves the
figures as PNG files in visualizations/ with :func:`save_figure`.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files/memory only - no pop-up windows

import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from utils.config import (  # noqa: E402
    FEATURE_COLUMNS,
    FEATURE_DISPLAY_NAMES,
    SPECIES,
    SPECIES_COLORS,
    SPECIES_DISPLAY_NAMES,
    TARGET_COLUMN,
    VISUALIZATIONS_DIR,
)

# Neutral colours for text, axes and grid lines.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Two-series colours (model comparison) and colour scales.
SERIES_PRIMARY = "#2a78d6"    # blue
SERIES_SECONDARY = "#eb6834"  # orange
SEQUENTIAL_BLUES = LinearSegmentedColormap.from_list(
    "iris_blues", ["#f4f8fd", "#86b6ef", "#2a78d6", "#104281"]
)
DIVERGING_RED_BLUE = LinearSegmentedColormap.from_list(
    "iris_diverging", ["#e34948", "#f0efec", "#2a78d6"]
)


def apply_style() -> None:
    """Apply the shared chart style to every Matplotlib figure."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "legend.frameon": False,
            "legend.labelcolor": INK_SECONDARY,
            "savefig.facecolor": SURFACE,
        }
    )


apply_style()


def _species_label(species: str) -> str:
    return SPECIES_DISPLAY_NAMES.get(species, species)


def save_figure(fig: Figure, filename: str, directory: Path | str = VISUALIZATIONS_DIR) -> Path:
    """Save a figure as a PNG file, close it to free memory and return its path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Exploratory data analysis charts
# --------------------------------------------------------------------------- #
def plot_species_distribution(target: pd.Series) -> Figure:
    """Bar chart of how many flowers of each species are in the dataset."""
    counts = target.value_counts().reindex(SPECIES, fill_value=0)
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(
        [_species_label(s) for s in SPECIES],
        counts.values,
        width=0.55,
        color=[SPECIES_COLORS[s] for s in SPECIES],
        edgecolor=SURFACE,
        linewidth=2,
        zorder=3,
    )
    for bar, count in zip(bars, counts.values):
        share = count / total if total else 0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + total * 0.006,
            f"{count} ({share:.1%})",
            ha="center",
            va="bottom",
            color=INK,
        )
    ax.set_title("Species distribution")
    ax.set_xlabel("Species")
    ax.set_ylabel("Number of flowers")
    ax.set_ylim(0, max(counts.max() * 1.18, 1))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_feature_scatter(
    df: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    highlight: tuple[float, float] | None = None,
) -> Figure:
    """Scatter plot of two measurements, coloured by species.

    ``highlight`` optionally marks one extra point (e.g. the user's flower).
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    for species in SPECIES:
        subset = df[df[TARGET_COLUMN] == species]
        ax.scatter(
            subset[x_column],
            subset[y_column],
            s=44,
            color=SPECIES_COLORS[species],
            edgecolor=SURFACE,
            linewidth=1.2,
            label=_species_label(species),
            zorder=3,
        )
    if highlight is not None:
        ax.scatter(
            [highlight[0]],
            [highlight[1]],
            s=320,
            marker="*",
            color=INK,
            edgecolor=SURFACE,
            linewidth=1.5,
            label="Your flower",
            zorder=4,
        )
    ax.set_title(title)
    ax.set_xlabel(FEATURE_DISPLAY_NAMES[x_column])
    ax.set_ylabel(FEATURE_DISPLAY_NAMES[y_column])
    ax.legend(title="Species", title_fontsize=9, loc="best")
    fig.tight_layout()
    return fig


def plot_sepal_scatter(df: pd.DataFrame, highlight: tuple[float, float] | None = None) -> Figure:
    """Sepal length versus sepal width."""
    return plot_feature_scatter(
        df, "SepalLengthCm", "SepalWidthCm", "Sepal length vs sepal width", highlight
    )


def plot_petal_scatter(df: pd.DataFrame, highlight: tuple[float, float] | None = None) -> Figure:
    """Petal length versus petal width."""
    return plot_feature_scatter(
        df, "PetalLengthCm", "PetalWidthCm", "Petal length vs petal width", highlight
    )


def plot_correlation_heatmap(features: pd.DataFrame) -> Figure:
    """Heatmap of the Pearson correlation between the four measurements."""
    corr = features[FEATURE_COLUMNS].corr()
    short_names = ["Sepal length", "Sepal width", "Petal length", "Petal width"]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        corr,
        vmin=-1,
        vmax=1,
        cmap=DIVERGING_RED_BLUE,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=2,
        linecolor=SURFACE,
        xticklabels=short_names,
        yticklabels=short_names,
        cbar_kws={"label": "Correlation coefficient", "shrink": 0.8},
        annot_kws={"fontsize": 11},
        ax=ax,
    )
    ax.set_title("Feature correlation heatmap")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_feature_distributions(df: pd.DataFrame) -> Figure:
    """One histogram per measurement, with a separate outline for each species."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, column in zip(axes.flat, FEATURE_COLUMNS):
        values = df[column].dropna()
        bins = np.arange(values.min() - 0.05, values.max() + 0.25, 0.2)
        for species in SPECIES:
            species_values = df.loc[df[TARGET_COLUMN] == species, column].dropna()
            color = SPECIES_COLORS[species]
            ax.hist(species_values, bins=bins, histtype="stepfilled", alpha=0.22, color=color)
            ax.hist(
                species_values,
                bins=bins,
                histtype="step",
                linewidth=2,
                color=color,
                label=f"{_species_label(species)} (mean {species_values.mean():.2f})",
            )
        ax.set_title(FEATURE_DISPLAY_NAMES[column].replace(" (cm)", ""))
        ax.set_xlabel(FEATURE_DISPLAY_NAMES[column])
        ax.set_ylabel("Number of flowers")
        ax.legend(fontsize=8.5, loc="upper right")
    fig.suptitle(
        "Feature distributions by species", x=0.01, ha="left",
        fontsize=14, fontweight="bold", color=INK,
    )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Model evaluation charts
# --------------------------------------------------------------------------- #
def plot_model_comparison(results: pd.DataFrame, selected_model: str | None = None) -> Figure:
    """Grouped bar chart of test accuracy and cross-validation accuracy per model.

    ``results`` needs the columns ``model``, ``test_accuracy``,
    ``cv_accuracy_mean`` and ``cv_accuracy_std``.
    """
    data = results.reset_index(drop=True)
    positions = np.arange(len(data))
    bar_height = 0.36

    fig, ax = plt.subplots(figsize=(9, 0.9 * len(data) + 1.6))
    ax.barh(
        positions - bar_height / 2,
        data["test_accuracy"],
        height=bar_height,
        color=SERIES_PRIMARY,
        edgecolor=SURFACE,
        linewidth=2,
        label="Test accuracy (unseen data)",
        zorder=3,
    )
    ax.barh(
        positions + bar_height / 2,
        data["cv_accuracy_mean"],
        height=bar_height,
        xerr=data["cv_accuracy_std"],
        color=SERIES_SECONDARY,
        edgecolor=SURFACE,
        linewidth=2,
        error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1.2, "capsize": 3},
        label="Cross-validation accuracy (mean ± std)",
        zorder=3,
    )
    for i, row in data.iterrows():
        ax.text(row["test_accuracy"] + 0.01, i - bar_height / 2, f"{row['test_accuracy']:.1%}",
                va="center", color=INK, fontsize=9)
        ax.text(row["cv_accuracy_mean"] + row["cv_accuracy_std"] + 0.01, i + bar_height / 2,
                f"{row['cv_accuracy_mean']:.1%}", va="center", color=INK, fontsize=9)

    labels = [
        f"{name}  (selected)" if name == selected_model else name for name in data["model"]
    ]
    ax.set_yticks(positions, labels)
    for tick, name in zip(ax.get_yticklabels(), data["model"]):
        if name == selected_model:
            tick.set_fontweight("bold")
            tick.set_color(INK)
    ax.invert_yaxis()  # best model at the top
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Accuracy")
    ax.set_title("Model accuracy comparison")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    matrix: list[list[int]] | np.ndarray,
    labels: list[str] = SPECIES,
    title: str = "Confusion matrix",
) -> Figure:
    """Heatmap of actual vs predicted species, with the count in every cell."""
    matrix = np.asarray(matrix)
    names = [_species_label(label) for label in labels]

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=SEQUENTIAL_BLUES,
        vmin=0,
        linewidths=2,
        linecolor=SURFACE,
        square=True,
        xticklabels=names,
        yticklabels=names,
        cbar_kws={"label": "Number of test flowers", "shrink": 0.8},
        annot_kws={"fontsize": 13},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted species")
    ax.set_ylabel("Actual species")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    ax.grid(False)
    fig.tight_layout()
    return fig
