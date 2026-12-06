"""Evaluation Metrics & Harmonized Dataset Summary Formatter.

Formats pre-trained model evaluation reports alongside harmonized dataset
statistics, ensuring defect classes with zero test instances are reported as
'N/A (0 test samples)' rather than copying overall mAP50-95.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_HARMONIZED_DATASET_SUMMARY: Dict[str, Any] = {
    "total_processed_images": 5671,
    "original_images": 4975,
    "augmented_sample_count": 696,
    "augmentation_types": [
        "Rotation (±15°)",
        "Motion Blur",
        "Rain Simulation",
        "Fog / Haze",
        "Illumination Shift",
    ],
    "split_counts": {
        "train": {
            "original_images": 3482,
            "augmented_images": 696,
            "total_images": 4178,
            "class_instances": {
                "rail_crack": 8899,
                "missing_fastener": 255,
                "rail_corrosion": 330,
                "obstacle": 0,
                "sleeper_misalignment": 0,
            },
        },
        "val": {
            "original_images": 995,
            "augmented_images": 0,
            "total_images": 995,
            "class_instances": {
                "rail_crack": 2254,
                "missing_fastener": 52,
                "rail_corrosion": 84,
                "obstacle": 0,
                "sleeper_misalignment": 0,
            },
        },
        "test": {
            "original_images": 498,
            "augmented_images": 0,
            "total_images": 498,
            "class_instances": {
                "rail_crack": 1034,
                "missing_fastener": 31,
                "rail_corrosion": 20,
                "obstacle": 0,
                "sleeper_misalignment": 0,
            },
        },
    },
}


def load_dataset_summary(report_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load dataset_report.json when available on disk, or return verified static summary."""
    if report_path is not None and report_path.exists():
        try:
            raw = json.loads(report_path.read_text(encoding="utf-8"))
            split_counts = raw.get("split_counts")
            if isinstance(split_counts, dict) and "test" in split_counts:
                return {
                    "total_processed_images": int(raw.get("total_processed_images", 5671)),
                    "original_images": sum(
                        int(split_counts.get(s, {}).get("original_images", 0))
                        for s in ("train", "val", "test")
                    ),
                    "augmented_sample_count": int(raw.get("augmented_sample_count", 696)),
                    "augmentation_types": list(DEFAULT_HARMONIZED_DATASET_SUMMARY["augmentation_types"]),
                    "split_counts": split_counts,
                }
        except Exception:
            pass
    return DEFAULT_HARMONIZED_DATASET_SUMMARY


def format_per_class_evaluation(
    metrics_data: Optional[Dict[str, Any]],
    dataset_summary: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Build per-class evaluation rows marking 0-sample test classes as 'N/A (0 test samples)'."""
    if not metrics_data:
        return []

    summary = dataset_summary or DEFAULT_HARMONIZED_DATASET_SUMMARY
    split_counts = summary.get("split_counts", {})
    train_instances = split_counts.get("train", {}).get("class_instances", {})
    val_instances = split_counts.get("val", {}).get("class_instances", {})
    test_instances = split_counts.get("test", {}).get("class_instances", {})

    per_class_map = metrics_data.get("metrics", {}).get("per_class_map", {})
    rows: List[Dict[str, Any]] = []

    for class_name, raw_map in per_class_map.items():
        test_count = int(test_instances.get(class_name, 0))
        val_count = int(val_instances.get(class_name, 0))
        train_count = int(train_instances.get(class_name, 0))

        if test_count <= 0:
            map_display = "N/A (0 test samples)"
            status = "Unrepresented in Test Split"
        else:
            map_display = f"{float(raw_map):.4f}"
            status = "Evaluated"

        rows.append(
            {
                "Defect Class": class_name,
                "mAP@50-95": map_display,
                "Train Boxes": train_count,
                "Val Boxes": val_count,
                "Test Boxes": test_count,
                "Evaluation Status": status,
            }
        )

    return rows


def format_dataset_split_rows(dataset_summary: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Format Train/Val/Test split counts for tabular display."""
    summary = dataset_summary or DEFAULT_HARMONIZED_DATASET_SUMMARY
    split_counts = summary.get("split_counts", {})
    rows: List[Dict[str, Any]] = []
    for split_key, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        info = split_counts.get(split_key, {})
        rows.append(
            {
                "Split": label,
                "Original Images": int(info.get("original_images", 0)),
                "Augmented Images": int(info.get("augmented_images", 0)),
                "Total Images": int(info.get("total_images", 0)),
            }
        )
    return rows
