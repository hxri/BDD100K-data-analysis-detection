"""
BDD100K Analysis Pipeline Entry Point.

Runs the full data analysis pipeline: loads the BDD100K dataset,
computes statistics, generates visualizations, and saves all outputs.

Usage:
    python main.py --data-root /path/to/bdd100k --output-dir ./outputs
    python main.py --data-root /data/bdd100k --splits train val --sample-vis 10
"""

import argparse
import logging
import random
import sys
from pathlib import Path

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from bdd_parser import BDDDataset
from analysis import BDDAnalyzer
from visualization import generate_all_plots, visualize_sample

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="BDD100K Object Detection Dataset Analysis Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="/data/bdd100k",
        help="Root directory of the BDD100K dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save analysis outputs and figures.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        choices=["train", "val"],
        help="Dataset splits to analyze.",
    )
    parser.add_argument(
        "--sample-vis",
        type=int,
        default=0,
        help="Number of random samples to visualize with bounding boxes (0 = skip).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating matplotlib figures (faster, useful for CI).",
    )
    return parser.parse_args()


def main():
    """Run the BDD100K analysis pipeline."""
    args = parse_args()

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("BDD100K Object Detection Analysis")
    logger.info("  Data root : %s", data_root)
    logger.info("  Output dir: %s", output_dir)
    logger.info("  Splits    : %s", args.splits)
    logger.info("=" * 60)

    # 1. Load dataset
    logger.info("Step 1/4: Loading dataset...")
    dataset = BDDDataset(str(data_root))
    try:
        dataset.load(splits=args.splits)
    except FileNotFoundError as exc:
        logger.error("Failed to load dataset: %s", exc)
        logger.error(
            "Please ensure --data-root points to your BDD100K directory "
            "containing labels/ and images/ subdirectories."
        )
        sys.exit(1)
    logger.info("Dataset loaded: %s", dataset)

    # 2. Run analysis
    logger.info("Step 2/4: Running analysis...")
    analyzer = BDDAnalyzer(dataset, output_dir=str(output_dir))
    results = analyzer.run_all()

    # 3. Print summary to console
    logger.info("Step 3/4: Summary statistics")
    cls_dist = results["class_distribution"]
    logger.info("\nClass Distribution (train):\n%s", cls_dist[["class", "train_count", "val_count"]].to_string(index=False))

    for split in args.splits:
        stats = results["image_level_stats"].get(split, {})
        opc = stats.get("objects_per_image", {})
        logger.info(
            "[%s] Images: %d | Empty: %d | Avg obj/img: %.2f | Max: %d",
            split,
            stats.get("total_images", 0),
            stats.get("empty_images", 0),
            opc.get("mean", 0),
            opc.get("max", 0),
        )

    anomalies = results["anomaly_report"]
    for split, data in anomalies.items():
        logger.info("[%s] Anomaly summary: %s", split, data.get("summary", {}))

    # 4. Generate visualizations
    if not args.skip_plots:
        logger.info("Step 4/4: Generating visualizations...")
        generate_all_plots(dataset, results, output_dir)
    else:
        logger.info("Step 4/4: Skipping plots (--skip-plots set).")

    # 5. Optional: visualize random samples
    if args.sample_vis > 0:
        logger.info("Visualizing %d random samples...", args.sample_vis)
        samples_dir = output_dir / "sample_images"
        samples_dir.mkdir(exist_ok=True)
        pool = dataset.samples.get("train", [])
        chosen = random.sample(pool, min(args.sample_vis, len(pool)))
        for sample in chosen:
            visualize_sample(sample, data_root, samples_dir)

    logger.info("=" * 60)
    logger.info("Analysis complete! Outputs saved to: %s", output_dir.resolve())
    logger.info(
        "To launch the interactive dashboard:\n"
        "  ANALYSIS_OUTPUTS=%s streamlit run dashboard/app.py",
        output_dir.resolve(),
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
