"""
BDD100K Dataset Analysis Module.

Computes, aggregates, and exports comprehensive statistics
for the BDD100K object detection dataset.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from bdd_parser import BDDDataset, DETECTION_CLASSES

logger = logging.getLogger(__name__)


class BDDAnalyzer:
    """Runs analysis routines over a loaded BDDDataset.

    Attributes:
        dataset: The loaded BDDDataset instance.
        output_dir: Directory where analysis artifacts are saved.
    """

    def __init__(self, dataset: BDDDataset, output_dir: str = "outputs"):
        """Initialize analyzer.

        Args:
            dataset: A loaded BDDDataset instance.
            output_dir: Path to save CSV / JSON outputs.
        """
        self.dataset = dataset
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def class_distribution(self) -> pd.DataFrame:
        """Compute class distribution across splits.

        Returns:
            DataFrame with columns: class, train_count, val_count,
            train_pct, val_pct.
        """
        rows = []
        train_total = sum(self.dataset.get_class_stats("train").values())
        val_total = sum(self.dataset.get_class_stats("val").values())

        for cls in DETECTION_CLASSES:
            train_cnt = self.dataset.get_class_stats("train").get(cls, 0)
            val_cnt = self.dataset.get_class_stats("val").get(cls, 0)
            rows.append(
                {
                    "class": cls,
                    "train_count": train_cnt,
                    "val_count": val_cnt,
                    "train_pct": 100 * train_cnt / train_total if train_total else 0,
                    "val_pct": 100 * val_cnt / val_total if val_total else 0,
                    "train_val_ratio": train_cnt / val_cnt if val_cnt else 0,
                }
            )

        df = pd.DataFrame(rows).sort_values("train_count", ascending=False)
        df.to_csv(self.output_dir / "class_distribution.csv", index=False)
        logger.info("Saved class_distribution.csv")
        return df

    def bbox_statistics(self) -> pd.DataFrame:
        """Compute bounding box statistics per class per split.

        Returns:
            DataFrame with bbox area, width, height, aspect ratio stats.
        """
        rows = []
        for split in ["train", "val"]:
            for cls in DETECTION_CLASSES:
                stats = self.dataset.get_bbox_stats(cls, split)
                if not stats:
                    continue
                row = {"class": cls, "split": split, "count": stats["count"]}
                for metric in ["area", "width", "height", "aspect_ratio"]:
                    for stat_name, val in stats[metric].items():
                        row[f"{metric}_{stat_name}"] = round(val, 3)
                rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(self.output_dir / "bbox_statistics.csv", index=False)
        logger.info("Saved bbox_statistics.csv")
        return df

    def image_level_stats(self) -> Dict:
        """Compute and save image-level statistics for both splits.

        Returns:
            Dict with 'train' and 'val' sub-dicts of stats.
        """
        results = {}
        for split in ["train", "val"]:
            results[split] = self.dataset.get_image_level_stats(split)

        out_path = self.output_dir / "image_level_stats.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved image_level_stats.json")
        return results

    def cooccurrence_matrix(self, split: str = "train") -> pd.DataFrame:
        """Compute and save class co-occurrence matrix.

        Args:
            split: Dataset split.

        Returns:
            DataFrame (NxN) with class co-occurrences.
        """
        matrix = self.dataset.get_cooccurrence_matrix(split)
        df = pd.DataFrame(matrix, index=DETECTION_CLASSES, columns=DETECTION_CLASSES)
        df.to_csv(self.output_dir / f"cooccurrence_{split}.csv")
        logger.info("Saved cooccurrence_%s.csv", split)
        return df

    def anomaly_report(self) -> Dict:
        """Find and save anomalies for both splits.

        Returns:
            Dict with anomaly findings per split.
        """
        report = {}
        for split in ["train", "val"]:
            anomalies = self.dataset.find_anomalies(split)
            summary = {k: len(v) for k, v in anomalies.items()}
            report[split] = {"summary": summary, "details": anomalies}
            logger.info("Anomalies in %s: %s", split, summary)

        out_path = self.output_dir / "anomaly_report.json"
        # Save summary only (details can be huge)
        summary_report = {
            split: data["summary"] for split, data in report.items()
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary_report, f, indent=2)
        logger.info("Saved anomaly_report.json")
        return report

    def objects_per_image_distribution(self) -> pd.DataFrame:
        """Compute histogram of object counts per image.

        Returns:
            DataFrame with count bins and frequencies per split.
        """
        rows = []
        for split in ["train", "val"]:
            obj_counts = [
                s.num_objects for s in self.dataset.samples[split]
            ]
            hist, edges = np.histogram(obj_counts, bins=20)
            for count, left, right in zip(hist, edges[:-1], edges[1:]):
                rows.append(
                    {
                        "split": split,
                        "bin_left": int(left),
                        "bin_right": int(right),
                        "frequency": int(count),
                    }
                )
        df = pd.DataFrame(rows)
        df.to_csv(self.output_dir / "objects_per_image_dist.csv", index=False)
        return df

    def run_all(self) -> Dict:
        """Run the full analysis pipeline and return all results.

        Returns:
            Dict containing all analysis DataFrames and dicts.
        """
        logger.info("Starting full BDD100K analysis...")
        results = {
            "class_distribution": self.class_distribution(),
            "bbox_statistics": self.bbox_statistics(),
            "image_level_stats": self.image_level_stats(),
            "cooccurrence_train": self.cooccurrence_matrix("train"),
            "cooccurrence_val": self.cooccurrence_matrix("val"),
            "anomaly_report": self.anomaly_report(),
            "objects_per_image": self.objects_per_image_distribution(),
        }
        logger.info("Analysis complete. Outputs saved to: %s", self.output_dir)
        return results
