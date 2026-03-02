# BDD100K Object Detection — Data Analysis Pipeline

A fully containerized data analysis pipeline for the [BDD100K dataset](https://bdd-data.berkeley.edu/), covering the 10 object detection classes with bounding box annotations. Includes an interactive Streamlit dashboard for visual exploration.

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Dataset Setup](#dataset-setup)
3. [Quick Start (Docker)](#quick-start-docker)
4. [Running Without Docker](#running-without-docker)
5. [Analysis Outputs](#analysis-outputs)
6. [Interactive Dashboard](#interactive-dashboard)
7. [Key Findings](#key-findings)
8. [Code Quality](#code-quality)
9. [Testing](#testing)

---

## Project Structure

```
bdd100k-analysis/
├── src/
│   ├── bdd_parser.py       # Dataset parser & data structures
│   ├── analysis.py         # Statistics computation & CSV/JSON export
│   └── visualization.py    # Matplotlib figure generation
├── dashboard/
│   └── app.py              # Streamlit interactive dashboard
├── tests/
│   └── test_pipeline.py    # Unit & integration tests (no real data needed)
├── main.py                 # CLI entry point for the full pipeline
├── Dockerfile              # Multi-stage Docker build
├── docker-compose.yml      # Orchestrates analysis + dashboard services
├── requirements.txt
└── README.md
```

---

## Dataset Setup

Download the BDD100K dataset from [https://bdd-data.berkeley.edu/](https://bdd-data.berkeley.edu/):

| File | Size | Required |
|------|------|----------|
| `bdd100k_images_100k.zip` | 5.3 GB | Yes |
| `bdd100k_det_20_labels.zip` | ~200 MB | **Yes** |

Extract so your directory looks like:

```
/path/to/bdd100k/
├── images/
│   └── 100k/
│       ├── train/
│       └── val/
|       └── test/
└── labels/
    └── det_20/
        ├── train/
        └── val/
        └── test/
```

Label files are supported in either of these formats:

1) Per-image JSON files (supported):
```
labels/det_20/train/*.json
labels/det_20/val/*.json
```

2) Merged split files (also supported):
```
labels/det_20/det_train.json
labels/det_20/det_val.json
```

> **Note:** Images are only needed if you use `--sample-vis`. The analysis pipeline runs on **labels only** (107 MB).

---

## Quick Start (Docker)

### Option A — Docker Compose (Recommended)

```bash
# 1. Clone the repository
git clone <repo-url>
cd bdd100k-analysis

# 2. Set your dataset path
export BDD_DATA_ROOT=/path/to/bdd100k

# 3. Build and run the full analysis pipeline
docker compose build --no-cache analysis
docker compose up --force-recreate analysis

# 4. Launch the interactive dashboard (in a separate terminal)
docker compose up dashboard
# → Open http://localhost:8501 in your browser
```

If you changed parser/visualization code and still see old behavior, rebuild and recreate:

```bash
docker compose down
docker compose build --no-cache analysis
docker compose up --force-recreate analysis
```

### Option B — Plain Docker

```bash
# Build the image
docker build -t bdd100k-analysis:latest .

# Run the analysis pipeline
docker run --rm \
  -v /path/to/bdd100k:/data/bdd100k:ro \
  -v $(pwd)/outputs:/outputs \
  bdd100k-analysis:latest \
  python main.py \
    --data-root /data/bdd100k \
    --output-dir /outputs \
    --splits train val \
    --sample-vis 20

# Launch the dashboard (after analysis completes)
docker run --rm \
  -v $(pwd)/outputs:/outputs:ro \
  -p 8501:8501 \
  -e ANALYSIS_OUTPUTS=/outputs \
  bdd100k-analysis:latest \
  streamlit run dashboard/app.py \
    --server.port=8501 \
    --server.address=0.0.0.0 \
    --server.headless=true
```

Open **http://localhost:8501** in your browser.

### CLI Options

```
python main.py [OPTIONS]

Options:
  --data-root PATH      BDD100K root directory       [default: /data/bdd100k]
  --output-dir PATH     Where to write outputs       [default: outputs]
  --splits [train val]  Splits to analyze            [default: train val]
  --sample-vis INT      Random samples to visualize  [default: 0]
  --skip-plots          Skip matplotlib figures      [flag]
```

---

## Running Without Docker

```bash
# Install dependencies
pip install -r requirements.txt

# Run analysis
python main.py \
  --data-root /path/to/bdd100k \
  --output-dir ./outputs \
  --sample-vis 10

# Launch dashboard
ANALYSIS_OUTPUTS=./outputs streamlit run dashboard/app.py
```

---

## Analysis Outputs

After running the pipeline, `outputs/` contains:

| File | Description |
|------|-------------|
| `class_distribution.csv` | Train/val annotation counts and percentages per class |
| `bbox_statistics.csv` | Area, width, height, aspect ratio stats per class/split |
| `image_level_stats.json` | Objects/image, weather, scene, time-of-day distributions |
| `cooccurrence_train.csv` | Class co-occurrence matrix (train) |
| `cooccurrence_val.csv` | Class co-occurrence matrix (val) |
| `anomaly_report.json` | Counts of tiny boxes, extreme aspect ratios, OOB boxes |
| `objects_per_image_dist.csv` | Histogram data for object count distribution |
| `figures/` | All generated PNG figures |
| `sample_images/` | Random annotated sample images (if `--sample-vis > 0`) |

---

## Interactive Dashboard

The Streamlit dashboard provides 7 interactive sections:

| Section | What it shows |
|---------|---------------|
| **Overview** | KPI cards: total images, empty images, avg objects/image |
| **Class Distribution** | Horizontal bar charts, train vs val comparison |
| **Bounding Box Stats** | Selectable metric heatmaps per class |
| **Image Attributes** | Weather, scene type, time-of-day breakdown |
| **Co-occurrence** | Normalized heatmap: P(class B present | class A present) |
| **Objects per Image** | Overlaid histograms for train and val |
| **Anomalies** | Summary of data quality issues found |

---

## Key Findings

### Class Imbalance
- **Car** dominates both splits: **55.43%** (714,121) in train and **55.25%** (102,540) in val.
- **Traffic sign** and **traffic light** are the next largest classes at ~18.6% and ~14.5% in both splits.
- **Train** remains the rarest class: **136** boxes in train and **15** in val.
- Train/val class count ratios are consistently close to **~7:1** across major classes.

![Class Distribution](outputs/figures/class_distribution.png)

### Bounding Box Characteristics
- Median box area confirms strong scale differences:
  - **traffic light**: ~**263 px²** (train/val)
  - **traffic sign**: ~**444–447 px²**
  - **car**: ~**1,365–1,383 px²**
  - **truck / bus**: ~**5,507–6,330 px²**
- Aspect-ratio medians align with object geometry:
  - **pedestrian**: ~**0.41** (tall/narrow)
  - **car**: ~**1.25** (wide)
  - **traffic sign**: ~**1.17–1.18**
- Area spread is broad across classes (large std values), indicating substantial multi-scale variation.

![BBox Area Heatmap](outputs/figures/bbox_area_heatmap.png)
![Aspect Ratio (Train)](outputs/figures/aspect_ratio_train.png)
![Aspect Ratio (Val)](outputs/figures/aspect_ratio_val.png)

### Scene & Condition Distribution
- Split composition is highly consistent:
  - **Scene**: city street dominates (**43,581** train, **6,112** val), followed by highway (**17,414**, **2,499**) and residential (**8,105**, **1,253**).
  - **Time of day**: daytime (**36,800**, **5,258**) and night (**28,028**, **3,929**) are the largest groups.
  - **Weather**: clear is the largest weather type (**37,412**, **5,346**), with overcast/snowy/rainy providing diversity.

![Scene, Weather, Time of Day](outputs/figures/scene_weather_timeofday.png)

### Co-occurrence Patterns
- Strong co-occurrence appears among common urban classes:
  - **car ↔ traffic sign**: 56,535 (train), 8,109 (val)
  - **car ↔ traffic light**: 38,875 (train), 5,596 (val)
  - **traffic sign ↔ traffic light**: 34,614 (train), 5,012 (val)
- **Pedestrian** often appears with signs/lights and vehicles, reflecting dense city scenes.
- **Train** has very low co-occurrence counts with other classes in both splits.

![Co-occurrence (Train)](outputs/figures/cooccurrence_train.png)
![Co-occurrence (Val)](outputs/figures/cooccurrence_val.png)

### Anomalies
- **Empty images**: **0** in both splits (all loaded images include at least one supported object annotation).
- **Tiny boxes**: **43,085** (train), **6,178** (val).
- **Extreme aspect ratios**: **816** (train), **105** (val).
- **Out-of-bounds boxes**: **0** in both splits.
- **Zero-area boxes**: **395** (train), **52** (val).

### Objects per Image
- Average objects per image are stable across splits: **18.41** (train) vs **18.56** (val).
- Median is **17** for both splits; maxima are **91** (train) and **66** (val).

![Objects per Image](outputs/figures/objects_per_image.png)

---

## Code Quality

This codebase follows [PEP 8](https://pep8.org/) standards:

```bash
# Format with black
black src/ dashboard/ main.py tests/

# Lint with pylint
pylint src/ dashboard/ main.py

# Type check with mypy
mypy src/ --ignore-missing-imports
```

All public functions and classes include Google-style docstrings.

---

## Testing

Tests use synthetic data and **do not require the real BDD100K dataset**:

```bash
# Run all tests
python -m pytest tests/ -v

# With coverage
pip install pytest-cov
python -m pytest tests/ -v --cov=src --cov-report=term-missing

# Run inside Docker
docker run --rm bdd100k-analysis:latest \
  python -m pytest /app/../tests/ -v
```

Test coverage includes:
- `BoundingBox` property calculations
- `ImageSample` computed properties
- `BDDDataset` loading, indexing, anomaly detection
- `BDDAnalyzer` CSV/JSON output structure and content

---

## Detection Classes

The pipeline analyzes the following 10 BDD100K object detection classes:

| Class | Description |
|-------|-------------|
| `car` | Passenger vehicles |
| `pedestrian` | Walking persons |
| `traffic sign` | Road signs |
| `traffic light` | Traffic signals |
| `truck` | Large goods vehicles |
| `bus` | Public transit buses |
| `bicycle` | Bicycles (without rider) |
| `motorcycle` | Motorcycles (without rider) |
| `rider` | Person on bicycle/motorcycle |
| `train` | Rail vehicles |
