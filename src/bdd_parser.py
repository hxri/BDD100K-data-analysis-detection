"""
BDD100K Dataset Parser and Data Structures.

Provides classes and utilities to load, parse, and structure
the BDD100K dataset for object detection analysis.
"""

import json
import logging
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# BDD100K object detection classes
DETECTION_CLASSES = [
    "pedestrian",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic sign",
]

# Map alternative category names to canonical DETECTION_CLASSES names
CATEGORY_ALIASES = {
    "person": "pedestrian",
    "motor": "motorcycle",
    "bike": "bicycle",
}


@dataclass
class BoundingBox:
    """Represents a 2D bounding box annotation.

    Attributes:
        x1: Left coordinate.
        y1: Top coordinate.
        x2: Right coordinate.
        y2: Bottom coordinate.
    """

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        """Width of the bounding box."""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Height of the bounding box."""
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        """Area of the bounding box."""
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio (width / height)."""
        return self.width / self.height if self.height > 0 else 0.0

    @property
    def center(self) -> Tuple[float, float]:
        """Center point (cx, cy)."""
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2


@dataclass
class Annotation:
    """Single object annotation in an image.

    Attributes:
        category: Object class label.
        bbox: Bounding box coordinates.
        occluded: Whether the object is occluded.
        truncated: Whether the object is truncated.
        crowd: Whether annotation is a crowd region.
        attributes: Additional key-value attributes.
    """

    category: str
    bbox: BoundingBox
    occluded: bool = False
    truncated: bool = False
    crowd: bool = False
    attributes: Dict = field(default_factory=dict)


@dataclass
class ImageSample:
    """Represents a single image and its annotations.

    Attributes:
        name: Image filename.
        annotations: List of object annotations.
        attributes: Image-level attributes (weather, scene, etc.).
        split: Dataset split ('train' or 'val').
    """

    name: str
    annotations: List[Annotation]
    attributes: Dict = field(default_factory=dict)
    split: str = "train"

    @property
    def num_objects(self) -> int:
        """Total number of annotated objects."""
        return len(self.annotations)

    @property
    def class_counts(self) -> Counter:
        """Count of objects per class."""
        return Counter(ann.category for ann in self.annotations)

    @property
    def is_empty(self) -> bool:
        """True if image has no detection annotations."""
        return len(self.annotations) == 0


class BDDDataset:
    """Loads and provides access to BDD100K annotations.

    Parses the JSON label files and filters to object detection
    classes only (bounding boxes, no segmentation).

    Attributes:
        data_root: Root directory of the BDD dataset.
        samples: Dict mapping split name to list of ImageSamples.
    """

    IMAGE_SIZE = (1280, 720)  # BDD100K standard image resolution

    def __init__(self, data_root: str):
        """Initialize dataset loader.

        Args:
            data_root: Path to BDD100K root directory containing
                       labels/ and images/ subdirectories.
        """
        self.data_root = Path(data_root)
        self.samples: Dict[str, List[ImageSample]] = {"train": [], "val": []}
        self._class_index: Dict[str, Dict[str, List[Annotation]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self._loaded = False

    def load(self, splits: Optional[List[str]] = None) -> "BDDDataset":
        """Load annotation JSON files for requested splits.

        Args:
            splits: List of splits to load ('train', 'val').
                    Defaults to both.

        Returns:
            Self, for method chaining.

        Raises:
            FileNotFoundError: If label file or directory is missing.
        """
        if splits is None:
            splits = ["train", "val"]

        for split in splits:
            label_path = self._find_label_source(split)
            logger.info("Loading %s split from %s", split, label_path)

            if label_path.is_dir():
                self.samples[split] = self._parse_json_dir(label_path, split)
            else:
                self.samples[split] = self._parse_json(label_path, split)

            logger.info(
                "Loaded %d images for '%s' split.", len(self.samples[split]), split
            )

        self._build_index()
        self._loaded = True
        return self

    def _find_label_source(self, split: str) -> Path:
        """Locate label source for a split — merged JSON file or per-image directory.

        Checks in order:
          1. labels/det_20/det_{split}.json       (original merged format)
          2. labels/bdd100k_labels_images_{split}.json  (alternative merged)
          3. labels/det_20/{split}/               (per-image JSON directory)

        Args:
            split: Dataset split ('train' or 'val').

        Returns:
            Path to the merged JSON file or the per-image split directory.

        Raises:
            FileNotFoundError: If none of the above are found.
        """
        # 1. Standard merged file
        p1 = self.data_root / "labels" / "det_20" / f"det_{split}.json"
        if p1.exists():
            return p1

        # 2. Alternative merged file
        p2 = self.data_root / "labels" / f"bdd100k_labels_images_{split}.json"
        if p2.exists():
            return p2

        # 3. Per-image JSON directory
        p3 = self.data_root / "labels" / "det_20" / split
        if p3.is_dir() and any(p3.glob("*.json")):
            return p3

        raise FileNotFoundError(
            f"Label file not found for split '{split}'. Tried:\n"
            f"  {p1}\n  {p2}\n  {p3}/"
        )

    def _parse_json_dir(self, directory: Path, split: str) -> List[ImageSample]:
        """Parse per-image JSON files from a split directory."""
        json_files = sorted(directory.glob("*.json"))
        if not json_files:
            logger.warning("No JSON files found in %s", directory)
            return []

        logger.info("Found %d per-image JSON files in %s", len(json_files), directory)

        all_entries = []
        for json_file in json_files:
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                # NORMALIZATION: The parser expects a list of image entries.
                # Your file is a single dict representing one image.
                if isinstance(data, dict):
                    all_entries.append(data)
                elif isinstance(data, list):
                    all_entries.extend(data)
            except Exception as e:
                logger.warning("Failed to parse %s: %s", json_file, e)

        return self._parse_entries(all_entries, split)

    def _parse_json(self, path: Path, split: str) -> List[ImageSample]:
        """Parse a merged BDD100K label JSON file.

        Args:
            path: Path to the JSON file.
            split: Split name ('train' or 'val').

        Returns:
            List of ImageSample objects.
        """
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        return self._parse_entries(raw, split)

    def _parse_entries(self, raw: list, split: str) -> List[ImageSample]:
        """Parse a list of raw BDD100K annotation entries."""
        samples = []
        
        # DEBUG: Log the structure of the first entry to confirm what we have
        if raw:
            first = raw[0]
            keys = list(first.keys())
            has_frames = "frames" in first
            has_labels = "labels" in first
            logger.info("DEBUG PARSER: Entry keys=%s | has_frames=%s | has_labels=%s", keys, has_frames, has_labels)

        for entry in raw:
            # 1. Try legacy/official "labels" key
            if "labels" in entry:
                label_list = entry["labels"]
            
            # 2. Try Scalabel/BDD100K-per-image "frames" -> "objects" key
            elif "frames" in entry and len(entry["frames"]) > 0:
                # The objects are inside the first frame
                label_list = entry["frames"][0].get("objects", [])
            
            else:
                label_list = []

            annotations = []
            for label in label_list:
                category = label.get("category", "")
                
                # Apply alias mapping (e.g. person -> pedestrian)
                category = CATEGORY_ALIASES.get(category, category)

                if category not in DETECTION_CLASSES:
                    continue

                box2d = label.get("box2d")
                if not box2d:
                    continue
                
                # Create annotation object
                bbox = BoundingBox(
                    x1=box2d["x1"],
                    y1=box2d["y1"],
                    x2=box2d["x2"],
                    y2=box2d["y2"],
                )
                
                # Check attributes
                attrs = label.get("attributes", {})
                
                ann = Annotation(
                    category=category,
                    bbox=bbox,
                    occluded=attrs.get("occluded", False),
                    truncated=attrs.get("truncated", False),
                    crowd=attrs.get("crowd", False),
                    attributes=attrs,
                )
                annotations.append(ann)

            # Clean up image name
            name = entry.get("name", "")
            if name and not name.endswith(".jpg"):
                name += ".jpg"

            sample = ImageSample(
                name=name,
                annotations=annotations,
                attributes=entry.get("attributes", {}),
                split=split,
            )
            samples.append(sample)

        return samples

    def _build_index(self):
        """Build inverted index from class -> split -> annotations."""
        for split, samples in self.samples.items():
            for sample in samples:
                for ann in sample.annotations:
                    self._class_index[ann.category][split].append(ann)

    def get_class_stats(self, split: str = "train") -> Dict[str, int]:
        """Return annotation counts per class for a split.

        Args:
            split: Dataset split ('train' or 'val').

        Returns:
            Dict mapping class name to annotation count.
        """
        counts = {cls: 0 for cls in DETECTION_CLASSES}
        for sample in self.samples[split]:
            for cls, cnt in sample.class_counts.items():
                if cls in counts:
                    counts[cls] += cnt
        return counts

    def get_bbox_stats(self, class_name: str, split: str = "train") -> Dict:
        """Compute bounding box statistics for a given class.

        Args:
            class_name: Object class to analyze.
            split: Dataset split.

        Returns:
            Dict with area, width, height, aspect ratio statistics.
        """
        anns = self._class_index[class_name][split]
        if not anns:
            return {}

        areas = np.array([a.bbox.area for a in anns])
        widths = np.array([a.bbox.width for a in anns])
        heights = np.array([a.bbox.height for a in anns])
        aspect_ratios = np.array([a.bbox.aspect_ratio for a in anns])

        def stats(arr: np.ndarray) -> Dict:
            return {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "median": float(np.median(arr)),
                "p25": float(np.percentile(arr, 25)),
                "p75": float(np.percentile(arr, 75)),
            }

        return {
            "count": len(anns),
            "area": stats(areas),
            "width": stats(widths),
            "height": stats(heights),
            "aspect_ratio": stats(aspect_ratios),
        }

    def get_image_level_stats(self, split: str = "train") -> Dict:
        """Compute per-image statistics.

        Args:
            split: Dataset split.

        Returns:
            Dict with objects_per_image, empty_image counts, etc.
        """
        samples = self.samples[split]
        obj_counts = [s.num_objects for s in samples]
        empty = sum(1 for s in samples if s.is_empty)

        weather_counts = Counter(
            s.attributes.get("weather", "unknown") for s in samples
        )
        scene_counts = Counter(
            s.attributes.get("scene", "unknown") for s in samples
        )
        timeofday_counts = Counter(
            s.attributes.get("timeofday", "unknown") for s in samples
        )

        arr = np.array(obj_counts)
        return {
            "total_images": len(samples),
            "empty_images": empty,
            "objects_per_image": {
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": int(np.min(arr)),
                "max": int(np.max(arr)),
                "median": float(np.median(arr)),
            },
            "weather": dict(weather_counts),
            "scene": dict(scene_counts),
            "timeofday": dict(timeofday_counts),
        }

    def get_cooccurrence_matrix(self, split: str = "train") -> np.ndarray:
        """Compute class co-occurrence matrix.

        Args:
            split: Dataset split.

        Returns:
            NxN numpy array where entry [i,j] is the number of images
            containing both class i and class j.
        """
        n = len(DETECTION_CLASSES)
        matrix = np.zeros((n, n), dtype=int)
        cls_to_idx = {c: i for i, c in enumerate(DETECTION_CLASSES)}

        for sample in self.samples[split]:
            present = set(ann.category for ann in sample.annotations)
            indices = [cls_to_idx[c] for c in present if c in cls_to_idx]
            for i in indices:
                for j in indices:
                    matrix[i][j] += 1

        return matrix

    def find_anomalies(self, split: str = "train") -> Dict:
        """Identify potential anomalies in the dataset.

        Checks for: very small boxes, extreme aspect ratios,
        boxes outside image boundaries, and class imbalance.

        Args:
            split: Dataset split.

        Returns:
            Dict of anomaly type -> list of findings.
        """
        img_w, img_h = self.IMAGE_SIZE
        anomalies: Dict[str, list] = {
            "tiny_boxes": [],       # area < 100 px²
            "extreme_aspect": [],   # AR < 0.1 or AR > 10
            "out_of_bounds": [],    # coordinates outside image
            "zero_area": [],        # degenerate boxes
        }

        for sample in self.samples[split]:
            for ann in sample.annotations:
                b = ann.bbox
                if b.area <= 0:
                    anomalies["zero_area"].append(
                        {"image": sample.name, "class": ann.category}
                    )
                elif b.area < 100:
                    anomalies["tiny_boxes"].append(
                        {
                            "image": sample.name,
                            "class": ann.category,
                            "area": b.area,
                        }
                    )
                ar = b.aspect_ratio
                if ar < 0.1 or ar > 10:
                    anomalies["extreme_aspect"].append(
                        {
                            "image": sample.name,
                            "class": ann.category,
                            "aspect_ratio": ar,
                        }
                    )
                if b.x1 < 0 or b.y1 < 0 or b.x2 > img_w or b.y2 > img_h:
                    anomalies["out_of_bounds"].append(
                        {"image": sample.name, "class": ann.category}
                    )

        return anomalies

    def __repr__(self) -> str:
        train_n = len(self.samples["train"])
        val_n = len(self.samples["val"])
        return f"BDDDataset(train={train_n}, val={val_n}, loaded={self._loaded})"
