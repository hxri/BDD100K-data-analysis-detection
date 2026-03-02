"""
BDD100K Visualization Module.

Generates all plots and figures for the analysis dashboard,
including class distributions, bbox statistics, and anomaly views.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw

from bdd_parser import BDDDataset, DETECTION_CLASSES, ImageSample

logger = logging.getLogger(__name__)

# Color palette for detection classes
CLASS_COLORS = {
    "car": "#2196F3",
    "pedestrian": "#F44336",
    "traffic sign": "#FF9800",
    "traffic light": "#FFEB3B",
    "truck": "#9C27B0",
    "bus": "#00BCD4",
    "bicycle": "#4CAF50",
    "motorcycle": "#FF5722",
    "rider": "#E91E63",
    "train": "#607D8B",
}

sns.set_theme(style="darkgrid", palette="muted", font_scale=1.1)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight"})


def plot_class_distribution(
    df: pd.DataFrame, output_dir: Path
) -> Path:
    """Bar chart of annotation counts per class, train vs val.

    Args:
        df: Output of BDDAnalyzer.class_distribution().
        output_dir: Directory to save figure.

    Returns:
        Path to saved figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("BDD100K Object Detection Class Distribution", fontsize=16, y=1.02)

    for ax, split in zip(axes, ["train", "val"]):
        col = f"{split}_count"
        colors = [CLASS_COLORS.get(c, "#888") for c in df["class"]]
        bars = ax.barh(df["class"], df[col], color=colors, edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Number of Annotations")
        ax.set_title(f"{split.capitalize()} Split")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1000:.0f}k"))

        for bar, val in zip(bars, df[col]):
            ax.text(
                val + max(df[col]) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:,}",
                va="center",
                fontsize=8,
            )

    plt.tight_layout()
    out = output_dir / "class_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_bbox_size_heatmap(df: pd.DataFrame, output_dir: Path) -> Optional[Path]:
    """Plot bounding box size heatmap per class."""
    if df.empty:
        logger.warning("bbox_statistics DataFrame is empty, skipping heatmap.")
        return None

    # Fix column naming mismatch (median_area vs area_median)
    # The analyzer outputs 'median' stats for 'area', so checks for 'area_median'
    rename_map = {}
    for col in df.columns:
        if col == "median_area": rename_map[col] = "area_median"
        if col == "median_width": rename_map[col] = "width_median"
        if col == "median_height": rename_map[col] = "height_median"
    
    if rename_map:
        df = df.rename(columns=rename_map)

    required_col = "area_median"
    if required_col not in df.columns:
        logger.warning(f"Column '{required_col}' missing. Columns: {df.columns.tolist()}")
        return None

    pivot = df.pivot_table(
        index="class",
        columns="split",
        values=required_col,
        aggfunc="mean",
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="YlOrRd",
        annot=True,
        fmt=".0f",
        linewidths=0.5,
        cbar_kws={"label": "Median Box Area (px²)"},
    )
    ax.set_title("Median Bounding Box Area by Class (px²)")
    ax.set_ylabel("")
    plt.tight_layout()
    out = output_dir / "bbox_area_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_aspect_ratio_distribution(
    dataset: BDDDataset, output_dir: Path, split: str = "train"
) -> Path:
    """Violin plot of aspect ratio distributions per class.

    Args:
        dataset: Loaded BDDDataset.
        output_dir: Directory to save figure.
        split: Dataset split.

    Returns:
        Path to saved figure.
    """
    data_rows = []
    for cls in DETECTION_CLASSES:
        anns = dataset._class_index[cls][split]
        for ann in anns:
            ar = ann.bbox.aspect_ratio
            if 0 < ar < 15:  # exclude extreme outliers for visualization
                data_rows.append({"class": cls, "aspect_ratio": ar})

    df = pd.DataFrame(data_rows)
    if df.empty:
        logger.warning("No data for aspect ratio plot.")
        return output_dir

    fig, ax = plt.subplots(figsize=(14, 6))
    order = df.groupby("class")["aspect_ratio"].median().sort_values().index.tolist()
    sns.violinplot(
        data=df,
        x="class",
        y="aspect_ratio",
        order=order,
        palette=[CLASS_COLORS.get(c, "#888") for c in order],
        ax=ax,
        inner="quartile",
        cut=0,
    )
    ax.set_title(f"Aspect Ratio Distribution per Class ({split} split)")
    ax.set_xlabel("")
    ax.set_ylabel("Aspect Ratio (W/H)")
    ax.tick_params(axis="x", rotation=35)
    ax.axhline(1.0, color="white", linestyle="--", linewidth=1, alpha=0.7, label="Square (AR=1)")
    ax.legend()
    plt.tight_layout()
    out = output_dir / f"aspect_ratio_{split}.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_cooccurrence(df: pd.DataFrame, output_dir: Path, split: str = "train") -> Path:
    """Heatmap of class co-occurrence.

    Args:
        df: Output of BDDAnalyzer.cooccurrence_matrix().
        output_dir: Directory to save figure.
        split: Split label for title/filename.

    Returns:
        Path to saved figure.
    """
    # Normalize by diagonal (self-count) for relative co-occurrence
    diag = np.diag(df.values).astype(float)
    norm = df.values / np.maximum(diag[:, None], 1)
    norm_df = pd.DataFrame(norm, index=df.index, columns=df.columns)

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        norm_df,
        ax=ax,
        cmap="Blues",
        annot=True,
        fmt=".2f",
        linewidths=0.3,
        cbar_kws={"label": "Co-occurrence rate"},
    )
    ax.set_title(f"Class Co-occurrence Matrix ({split} split)\n(row class present → col class rate)")
    plt.tight_layout()
    out = output_dir / f"cooccurrence_{split}.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_scene_weather_timeofday(stats: Dict, output_dir: Path) -> Path:
    """Grouped bar charts for scene, weather, and time-of-day.

    Args:
        stats: Output of BDDAnalyzer.image_level_stats().
        output_dir: Directory to save figure.

    Returns:
        Path to saved figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Image-Level Attribute Distribution", fontsize=15)

    for ax, key, title in zip(
        axes,
        ["weather", "scene", "timeofday"],
        ["Weather Conditions", "Scene Types", "Time of Day"],
    ):
        categories = sorted(
            set(list(stats["train"].get(key, {}).keys()) + list(stats["val"].get(key, {}).keys()))
        )
        x = np.arange(len(categories))
        width = 0.35

        train_vals = [stats["train"].get(key, {}).get(c, 0) for c in categories]
        val_vals = [stats["val"].get(key, {}).get(c, 0) for c in categories]

        ax.bar(x - width / 2, train_vals, width, label="Train", color="#2196F3", alpha=0.85)
        ax.bar(x + width / 2, val_vals, width, label="Val", color="#FF5722", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=30, ha="right")
        ax.set_title(title)
        ax.legend()
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))

    plt.tight_layout()
    out = output_dir / "scene_weather_timeofday.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def plot_objects_per_image(df: pd.DataFrame, output_dir: Path) -> Path:
    """Histogram of objects per image for train and val.

    Args:
        df: Output of BDDAnalyzer.objects_per_image_distribution().
        output_dir: Directory to save figure.

    Returns:
        Path to saved figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Objects Per Image Distribution", fontsize=14)

    for ax, split in zip(axes, ["train", "val"]):
        sub = df[df["split"] == split]
        centers = (sub["bin_left"] + sub["bin_right"]) / 2
        ax.bar(centers, sub["frequency"], width=centers.diff().fillna(1).iloc[0] * 0.8,
               color="#4CAF50" if split == "train" else "#FF9800", edgecolor="white", linewidth=0.4)
        ax.set_title(f"{split.capitalize()} Split")
        ax.set_xlabel("Number of Objects per Image")
        ax.set_ylabel("Number of Images")

    plt.tight_layout()
    out = output_dir / "objects_per_image.png"
    fig.savefig(out)
    plt.close(fig)
    logger.info("Saved %s", out)
    return out


def visualize_sample(
    sample: ImageSample,
    image_root: Path,
    output_dir: Path,
    max_size: int = 800,
) -> Optional[Path]:
    """Draw bounding boxes on an image sample and save.

    Args:
        sample: ImageSample with annotations.
        image_root: Root directory of BDD images.
        output_dir: Directory to save the annotated image.
        max_size: Max width/height for saved image.

    Returns:
        Path to saved image, or None if image file not found.
    """
    split = sample.split
    img_path = image_root / "images" / "100k" / split / sample.name
    if not img_path.exists():
        logger.warning("Image not found: %s", img_path)
        return None

    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    for ann in sample.annotations:
        b = ann.bbox
        color = CLASS_COLORS.get(ann.category, "#FFFFFF")
        draw.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=2)
        draw.text((b.x1 + 2, b.y1 + 2), ann.category, fill=color)

    # Resize to max_size if needed
    w, h = img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    out = output_dir / f"sample_{sample.name}"
    img.save(out)
    return out


def generate_all_plots(
    dataset: BDDDataset,
    analyzer_results: Dict,
    output_dir: Path,
) -> List[Path]:
    """Generate all visualization figures.

    Args:
        dataset: Loaded BDDDataset.
        analyzer_results: Dict from BDDAnalyzer.run_all().
        output_dir: Directory to save all figures.

    Returns:
        List of paths to all generated figures.
    """
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = []

    figures.append(
        plot_class_distribution(analyzer_results["class_distribution"], figures_dir)
    )
    figures.append(
        plot_bbox_size_heatmap(analyzer_results["bbox_statistics"], figures_dir)
    )
    figures.append(plot_aspect_ratio_distribution(dataset, figures_dir, "train"))
    figures.append(plot_aspect_ratio_distribution(dataset, figures_dir, "val"))
    figures.append(
        plot_cooccurrence(analyzer_results["cooccurrence_train"], figures_dir, "train")
    )
    figures.append(
        plot_cooccurrence(analyzer_results["cooccurrence_val"], figures_dir, "val")
    )
    figures.append(
        plot_scene_weather_timeofday(analyzer_results["image_level_stats"], figures_dir)
    )
    figures.append(
        plot_objects_per_image(analyzer_results["objects_per_image"], figures_dir)
    )

    logger.info("Generated %d figures in %s", len(figures), figures_dir)
    return [f for f in figures if f is not None]
