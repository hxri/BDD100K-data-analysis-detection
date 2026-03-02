"""
BDD100K Interactive Analysis Dashboard.

Streamlit app that loads pre-computed analysis outputs and
displays interactive charts and statistics.

Usage:
    streamlit run dashboard/app.py -- --data-root /data/bdd100k
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BDD100K Analysis Dashboard",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

logger = logging.getLogger(__name__)

OUTPUTS_DIR = Path(os.environ.get("ANALYSIS_OUTPUTS", "outputs"))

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


# ---------------------------------------------------------------------------
# Data loaders (cached)
# ---------------------------------------------------------------------------


@st.cache_data
def load_class_distribution() -> pd.DataFrame:
    """Load class distribution CSV."""
    path = OUTPUTS_DIR / "class_distribution.csv"
    if not path.exists():
        st.error(f"Missing file: {path}. Run analysis first.")
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_bbox_stats() -> pd.DataFrame:
    """Load bbox statistics CSV."""
    path = OUTPUTS_DIR / "bbox_statistics.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_image_stats() -> dict:
    """Load image-level stats JSON."""
    path = OUTPUTS_DIR / "image_level_stats.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_cooccurrence(split: str) -> pd.DataFrame:
    """Load co-occurrence matrix CSV."""
    path = OUTPUTS_DIR / f"cooccurrence_{split}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, index_col=0)


@st.cache_data
def load_anomaly_report() -> dict:
    """Load anomaly report JSON."""
    path = OUTPUTS_DIR / "anomaly_report.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_objects_per_image() -> pd.DataFrame:
    """Load objects-per-image histogram CSV."""
    path = OUTPUTS_DIR / "objects_per_image_dist.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Dashboard sections
# ---------------------------------------------------------------------------


def section_overview(img_stats: dict):
    """Render dataset overview KPI cards."""
    st.header("Dataset Overview")
    cols = st.columns(4)

    for col, split in zip(cols[:2], ["train", "val"]):
        s = img_stats.get(split, {})
        col.metric(
            f"{split.capitalize()} Images",
            f"{s.get('total_images', 0):,}",
            help=f"Empty (no detections): {s.get('empty_images', 0):,}",
        )

    for col, split in zip(cols[2:], ["train", "val"]):
        s = img_stats.get(split, {})
        opc = s.get("objects_per_image", {})
        col.metric(
            f"Avg Objects / Image ({split})",
            f"{opc.get('mean', 0):.1f}",
            help=f"Max: {opc.get('max', 0)}",
        )


def section_class_distribution(df: pd.DataFrame):
    """Interactive class distribution bar chart."""
    st.header("Class Distribution")

    if df.empty:
        st.warning("No class distribution data found.")
        return

    split = st.radio("Select Split", ["train", "val"], horizontal=True, key="cd_split")
    col_name = f"{split}_count"

    df_sorted = df.sort_values(col_name, ascending=True)
    colors = [CLASS_COLORS.get(c, "#888888") for c in df_sorted["class"]]

    fig = go.Figure(
        go.Bar(
            x=df_sorted[col_name],
            y=df_sorted["class"],
            orientation="h",
            marker_color=colors,
            text=df_sorted[col_name].apply(lambda v: f"{v:,}"),
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Annotation Counts per Class ({split} split)",
        xaxis_title="Number of Annotations",
        height=420,
        margin=dict(l=20, r=80, t=50, b=30),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Train vs Val comparison
    st.subheader("Train / Val Comparison")
    fig2 = go.Figure()
    for sp, color in [("train", "#2196F3"), ("val", "#FF5722")]:
        col = f"{sp}_count"
        fig2.add_trace(
            go.Bar(name=sp.capitalize(), x=df["class"], y=df[col], marker_color=color)
        )
    fig2.update_layout(
        barmode="group",
        xaxis_tickangle=-30,
        height=380,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig2, use_container_width=True)


def section_bbox_stats(df: pd.DataFrame):
    """Bounding box statistics section."""
    st.header("Bounding Box Statistics")
    if df.empty:
        st.warning("No bbox statistics data found.")
        return

    split = st.radio("Select Split", ["train", "val"], horizontal=True, key="bb_split")
    metric = st.selectbox(
        "Metric",
        ["area_median", "area_mean", "width_median", "height_median", "aspect_ratio_median"],
    )

    sub = df[df["split"] == split].sort_values(metric, ascending=False)
    colors = [CLASS_COLORS.get(c, "#888888") for c in sub["class"]]

    fig = px.bar(
        sub,
        x="class",
        y=metric,
        color="class",
        color_discrete_map=CLASS_COLORS,
        title=f"{metric.replace('_', ' ').title()} per Class ({split})",
        labels={"class": "Class", metric: metric.replace("_", " ").title()},
    )
    fig.update_layout(
        showlegend=False,
        xaxis_tickangle=-30,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Full Statistics Table"):
        st.dataframe(sub.reset_index(drop=True), use_container_width=True)


def section_image_attributes(img_stats: dict):
    """Scene, weather, time-of-day distribution."""
    st.header("Image Attributes")
    if not img_stats:
        st.warning("No image stats found.")
        return

    for attr, title in [("weather", "Weather"), ("scene", "Scene"), ("timeofday", "Time of Day")]:
        st.subheader(title)
        fig = go.Figure()
        for sp, color in [("train", "#2196F3"), ("val", "#FF5722")]:
            data = img_stats.get(sp, {}).get(attr, {})
            if data:
                fig.add_trace(
                    go.Bar(
                        name=sp.capitalize(),
                        x=list(data.keys()),
                        y=list(data.values()),
                        marker_color=color,
                    )
                )
        fig.update_layout(
            barmode="group",
            height=320,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)


def section_cooccurrence():
    """Co-occurrence matrix heatmap."""
    st.header("Class Co-occurrence")
    split = st.radio("Select Split", ["train", "val"], horizontal=True, key="co_split")
    df = load_cooccurrence(split)
    if df.empty:
        st.warning("No co-occurrence data found.")
        return

    # Normalize by diagonal
    import numpy as np
    diag = np.diag(df.values).astype(float)
    norm = df.values / np.maximum(diag[:, None], 1)

    fig = go.Figure(
        go.Heatmap(
            z=norm,
            x=df.columns.tolist(),
            y=df.index.tolist(),
            colorscale="Blues",
            text=[[f"{v:.2f}" for v in row] for row in norm],
            texttemplate="%{text}",
            showscale=True,
            colorbar=dict(title="Rate"),
        )
    )
    fig.update_layout(
        title=f"Co-occurrence Rate Matrix ({split})<br><sup>Entry (i,j): P(j present | i present)</sup>",
        height=520,
        xaxis_tickangle=-35,
    )
    st.plotly_chart(fig, use_container_width=True)


def section_objects_per_image(df: pd.DataFrame):
    """Objects per image histogram."""
    st.header("Objects Per Image")
    if df.empty:
        st.warning("No histogram data found.")
        return

    fig = go.Figure()
    for sp, color in [("train", "#4CAF50"), ("val", "#FF9800")]:
        sub = df[df["split"] == sp]
        centers = (sub["bin_left"] + sub["bin_right"]) / 2
        fig.add_trace(
            go.Bar(
                name=sp.capitalize(),
                x=centers,
                y=sub["frequency"],
                marker_color=color,
                opacity=0.75,
            )
        )
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Objects per Image",
        yaxis_title="Image Count",
        height=380,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)


def section_anomalies(report: dict):
    """Anomaly summary section."""
    st.header("Anomaly Report")
    if not report:
        st.warning("No anomaly report found.")
        return

    for split, summary in report.items():
        st.subheader(f"{split.capitalize()} Split")
        cols = st.columns(len(summary))
        for col, (anomaly_type, count) in zip(cols, summary.items()):
            col.metric(
                anomaly_type.replace("_", " ").title(),
                f"{count:,}",
            )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Main dashboard entry point."""
    st.title("BDD100K Object Detection Analysis Dashboard")
    st.caption("Comprehensive analysis of the Berkeley DeepDrive 100K dataset")

    # Sidebar navigation
    st.sidebar.title("Navigation")
    sections = [
        "Overview",
        "Class Distribution",
        "Bounding Box Stats",
        "Image Attributes",
        "Co-occurrence",
        "Objects per Image",
        "Anomalies",
    ]
    selected = st.sidebar.radio("Go to", sections)

    # Load data
    class_dist = load_class_distribution()
    bbox_stats = load_bbox_stats()
    img_stats = load_image_stats()
    anomaly_report = load_anomaly_report()
    obj_per_img = load_objects_per_image()

    if selected == "Overview":
        section_overview(img_stats)
        section_class_distribution(class_dist)
    elif selected == "Class Distribution":
        section_class_distribution(class_dist)
    elif selected == "Bounding Box Stats":
        section_bbox_stats(bbox_stats)
    elif selected == "Image Attributes":
        section_image_attributes(img_stats)
    elif selected == "Co-occurrence":
        section_cooccurrence()
    elif selected == "Objects per Image":
        section_objects_per_image(obj_per_img)
    elif selected == "Anomalies":
        section_anomalies(anomaly_report)

    st.sidebar.markdown("---")
    st.sidebar.info(
        "Data generated by the BDD100K Analysis Pipeline.\n"
        "Set `ANALYSIS_OUTPUTS` env var to point to your outputs directory."
    )


if __name__ == "__main__":
    main()
