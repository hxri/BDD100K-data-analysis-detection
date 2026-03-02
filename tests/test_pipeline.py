"""
Unit tests for BDD100K parser and analysis modules.

Uses a small synthetic dataset (no real BDD images required)
so tests run quickly in CI and the container.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bdd_parser import BDDDataset, BoundingBox, Annotation, ImageSample, DETECTION_CLASSES
from analysis import BDDAnalyzer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_label_entry(name: str, labels: list) -> dict:
    """Create a synthetic BDD100K label entry."""
    return {
        "name": name,
        "attributes": {"weather": "clear", "scene": "city street", "timeofday": "daytime"},
        "labels": labels,
    }


def _make_label(category: str, x1: float, y1: float, x2: float, y2: float) -> dict:
    """Create a synthetic bounding box label."""
    return {
        "category": category,
        "attributes": {"occluded": False, "truncated": False, "crowd": False},
        "box2d": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def _write_synthetic_dataset(root: Path, n_train: int = 50, n_val: int = 10) -> Path:
    """Write synthetic BDD100K label JSONs to a temp directory.

    Args:
        root: Root directory to write to.
        n_train: Number of synthetic train images.
        n_val: Number of synthetic val images.

    Returns:
        Root path.
    """
    import random

    labels_dir = root / "labels" / "det_20"
    labels_dir.mkdir(parents=True)

    for split, n in [("train", n_train), ("val", n_val)]:
        entries = []
        for i in range(n):
            num_labels = random.randint(0, 8)
            labels = []
            for _ in range(num_labels):
                cls = random.choice(DETECTION_CLASSES)
                x1 = random.uniform(0, 1000)
                y1 = random.uniform(0, 600)
                x2 = x1 + random.uniform(10, 200)
                y2 = y1 + random.uniform(10, 200)
                labels.append(_make_label(cls, x1, y1, x2, y2))
            entries.append(_make_label_entry(f"img_{i:05d}.jpg", labels))

        out = labels_dir / f"det_{split}.json"
        with open(out, "w") as f:
            json.dump(entries, f)

    return root


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestBoundingBox(unittest.TestCase):
    """Tests for the BoundingBox dataclass."""

    def setUp(self):
        self.bbox = BoundingBox(x1=10, y1=20, x2=110, y2=70)

    def test_width(self):
        self.assertAlmostEqual(self.bbox.width, 100.0)

    def test_height(self):
        self.assertAlmostEqual(self.bbox.height, 50.0)

    def test_area(self):
        self.assertAlmostEqual(self.bbox.area, 5000.0)

    def test_aspect_ratio(self):
        self.assertAlmostEqual(self.bbox.aspect_ratio, 2.0)

    def test_center(self):
        cx, cy = self.bbox.center
        self.assertAlmostEqual(cx, 60.0)
        self.assertAlmostEqual(cy, 45.0)

    def test_zero_height(self):
        b = BoundingBox(0, 0, 100, 0)
        self.assertEqual(b.aspect_ratio, 0.0)


class TestImageSample(unittest.TestCase):
    """Tests for ImageSample properties."""

    def _make_sample(self, n_anns: int) -> ImageSample:
        anns = [
            Annotation(
                category="car",
                bbox=BoundingBox(0, 0, 100, 50),
            )
            for _ in range(n_anns)
        ]
        return ImageSample(name="test.jpg", annotations=anns)

    def test_num_objects(self):
        s = self._make_sample(5)
        self.assertEqual(s.num_objects, 5)

    def test_is_empty(self):
        self.assertTrue(self._make_sample(0).is_empty)
        self.assertFalse(self._make_sample(1).is_empty)

    def test_class_counts(self):
        s = self._make_sample(3)
        self.assertEqual(s.class_counts["car"], 3)


class TestBDDDataset(unittest.TestCase):
    """Integration tests for BDDDataset loading and analysis."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        _write_synthetic_dataset(root, n_train=100, n_val=20)
        cls.dataset = BDDDataset(str(root)).load()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_sample_counts(self):
        self.assertEqual(len(self.dataset.samples["train"]), 100)
        self.assertEqual(len(self.dataset.samples["val"]), 20)

    def test_class_stats_keys(self):
        stats = self.dataset.get_class_stats("train")
        for cls in DETECTION_CLASSES:
            self.assertIn(cls, stats)

    def test_bbox_stats_structure(self):
        stats = self.dataset.get_bbox_stats("car", "train")
        if stats:
            self.assertIn("area", stats)
            self.assertIn("mean", stats["area"])

    def test_image_level_stats(self):
        stats = self.dataset.get_image_level_stats("train")
        self.assertEqual(stats["total_images"], 100)
        self.assertIn("objects_per_image", stats)

    def test_cooccurrence_shape(self):
        n = len(DETECTION_CLASSES)
        matrix = self.dataset.get_cooccurrence_matrix("train")
        self.assertEqual(matrix.shape, (n, n))

    def test_find_anomalies(self):
        anomalies = self.dataset.find_anomalies("train")
        for key in ["tiny_boxes", "extreme_aspect", "out_of_bounds", "zero_area"]:
            self.assertIn(key, anomalies)

    def test_repr(self):
        r = repr(self.dataset)
        self.assertIn("BDDDataset", r)
        self.assertIn("train=100", r)


class TestBDDAnalyzer(unittest.TestCase):
    """Tests for BDDAnalyzer outputs."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name) / "data"
        out = Path(cls.tmp.name) / "outputs"
        _write_synthetic_dataset(root, n_train=60, n_val=15)
        dataset = BDDDataset(str(root)).load()
        cls.analyzer = BDDAnalyzer(dataset, output_dir=str(out))
        cls.results = cls.analyzer.run_all()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_class_distribution_columns(self):
        df = self.results["class_distribution"]
        for col in ["class", "train_count", "val_count"]:
            self.assertIn(col, df.columns)

    def test_class_distribution_rows(self):
        df = self.results["class_distribution"]
        self.assertEqual(len(df), len(DETECTION_CLASSES))

    def test_bbox_statistics_nonempty(self):
        df = self.results["bbox_statistics"]
        self.assertFalse(df.empty)

    def test_anomaly_report_structure(self):
        report = self.results["anomaly_report"]
        for split in ["train", "val"]:
            self.assertIn(split, report)
            self.assertIn("summary", report[split])

    def test_output_files_created(self):
        out = Path(self.analyzer.output_dir)
        for fname in [
            "class_distribution.csv",
            "bbox_statistics.csv",
            "image_level_stats.json",
            "anomaly_report.json",
        ]:
            self.assertTrue((out / fname).exists(), f"Missing: {fname}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
