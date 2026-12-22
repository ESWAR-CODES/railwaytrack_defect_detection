"""Evaluation Metrics & Harmonized Dataset Summary Formatter.

Formats trained model evaluation reports alongside harmonized dataset statistics,
benchmark reports, and the separate single-class sleeper localizer metrics.
Classes with zero test instances are reported as 'N/A (0 test samples)' rather
than copying aggregate mAP50-95.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_HARMONIZED_DATASET_SUMMARY: Dict[str, Any] = {
    "total_processed_images": 0,
    "original_images": 0,
    "augmented_sample_count": 0,
    "augmentation_types": [
        "Rotation (±15°)",
        "Motion Blur",
        "Rain Simulation",
        "Fog / Haze",
        "Illumination Shift",
    ],
    "split_counts": {
        "train": {
            "original_images": 0,
            "augmented_images": 0,
            "total_images": 0,
            "class_instances": {
                "rail_crack": 0,
                "missing_fastener": 0,
                "rail_corrosion": 0,
                "obstacle": 0,
                "sleeper_misalignment": 0,
            },
        },
        "val": {
            "original_images": 0,
            "augmented_images": 0,
            "total_images": 0,
            "class_instances": {
                "rail_crack": 0,
                "missing_fastener": 0,
                "rail_corrosion": 0,
                "obstacle": 0,
                "sleeper_misalignment": 0,
            },
        },
        "test": {
            "original_images": 0,
            "augmented_images": 0,
            "total_images": 0,
            "class_instances": {
                "rail_crack": 0,
                "missing_fastener": 0,
                "rail_corrosion": 0,
                "obstacle": 0,
                "sleeper_misalignment": 0,
            },
        },
    },
}


def load_dataset_summary(report_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load dataset_report.json dynamically when available on disk."""
    target = report_path or (
        Path(__file__).resolve().parent.parent / "data" / "processed" / "dataset_report.json"
    )
    if target.exists():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            split_counts = raw.get("split_counts")
            if isinstance(split_counts, dict) and "test" in split_counts:
                orig_total = sum(
                    int(split_counts.get(s, {}).get("original_images", 0))
                    for s in ("train", "val", "test")
                )
                aug_total = int(raw.get("augmented_sample_count", 0))
                summary: Dict[str, Any] = {
                    "total_processed_images": int(raw.get("total_processed_images", orig_total + aug_total)),
                    "original_images": orig_total,
                    "augmented_sample_count": aug_total,
                    "augmentation_types": list(DEFAULT_HARMONIZED_DATASET_SUMMARY["augmentation_types"]),
                    "split_counts": split_counts,
                }
                for optional_key in (
                    "reproducibility",
                    "augmentation_config",
                    "label_mapping_summary",
                    "class_coverage",
                    "zero_sample_classes",
                    "zero_test_sample_classes",
                    "source_contributions",
                    "dropped_all_boxes_images",
                    "malformed_lines_skipped",
                    "duplicate_stems_renamed",
                ):
                    if optional_key in raw:
                        summary[optional_key] = raw[optional_key]
                return summary
        except Exception:
            pass
    return json.loads(json.dumps(DEFAULT_HARMONIZED_DATASET_SUMMARY))


def load_sleeper_localizer_metrics(metrics_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Load sleeper_localizer_metrics.json when available on disk."""
    target = metrics_path or (
        Path(__file__).resolve().parent.parent / "models" / "sleeper_localizer_metrics.json"
    )
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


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
    ordered_classes: List[str] = list(per_class_map.keys())
    for cname in test_instances.keys():
        if cname not in per_class_map:
            ordered_classes.append(cname)

    rows: List[Dict[str, Any]] = []

    for class_name in ordered_classes:
        raw_map = per_class_map.get(class_name)
        test_count = int(test_instances.get(class_name, 0))
        val_count = int(val_instances.get(class_name, 0))
        train_count = int(train_instances.get(class_name, 0))

        if test_count <= 0:
            map_display = "N/A (0 test samples)"
            if train_count == 0 and val_count == 0:
                status = "Unrepresented (0 train/val/test samples)"
            else:
                status = "Unrepresented in Test Split"
        elif raw_map is None or isinstance(raw_map, str):
            map_display = str(raw_map) if raw_map is not None else "N/A"
            status = "Evaluated" if raw_map is not None else "Metric Unavailable"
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


def sanitize_metrics_payload(
    metrics_data: Optional[Dict[str, Any]],
    dataset_summary: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Return a copy of evaluation_metrics payload with 0-test-sample classes marked 'N/A (0 test samples)'."""
    if not metrics_data:
        return metrics_data

    summary = dataset_summary or DEFAULT_HARMONIZED_DATASET_SUMMARY
    test_instances = summary.get("split_counts", {}).get("test", {}).get("class_instances", {})
    cleaned = json.loads(json.dumps(metrics_data))
    metrics = cleaned.get("metrics")
    if isinstance(metrics, dict):
        per_class = metrics.get("per_class_map")
        if isinstance(per_class, dict):
            for cname in list(per_class.keys()):
                if int(test_instances.get(cname, 0)) <= 0:
                    per_class[cname] = "N/A (0 test samples)"
            for cname, cnt in test_instances.items():
                if cname not in per_class and int(cnt) <= 0:
                    per_class[cname] = "N/A (0 test samples)"
        metrics["per_class_details"] = format_per_class_evaluation(cleaned, summary)
    return cleaned


def load_benchmark_report(report_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Load benchmark_report.json when available on disk."""
    target = report_path or (Path(__file__).resolve().parent.parent / "models" / "benchmark_report.json")
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def format_baseline_comparison_rows(benchmark_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Format baseline comparison entries from benchmark_report.json into flat table rows."""
    if not benchmark_data:
        return []
    rows: List[Dict[str, Any]] = []
    for item in benchmark_data.get("baseline_comparison", []) or []:
        lat = item.get("latency", {}) or {}
        rows.append(
            {
                "Model": item.get("model_name", "unknown"),
                "Status": item.get("status", "unknown"),
                "Size (MB)": item.get("model_size_mb", "—"),
                "Params": item.get("parameters", "—"),
                "mAP@50": f"{item['mAP50']:.4f}" if isinstance(item.get("mAP50"), (int, float)) else "N/A",
                "mAP@50-95": f"{item['mAP50_95']:.4f}" if isinstance(item.get("mAP50_95"), (int, float)) else "N/A",
                "Precision": f"{item['precision']:.4f}" if isinstance(item.get("precision"), (int, float)) else "N/A",
                "Recall": f"{item['recall']:.4f}" if isinstance(item.get("recall"), (int, float)) else "N/A",
                "Wall Latency (ms/img)": lat.get("wall_clock_ms_per_image", "—"),
                "FPS": lat.get("fps", "—"),
            }
        )
    return rows


def format_ablation_rows(benchmark_data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Format ablation variants from benchmark_report.json into flat table rows."""
    if not benchmark_data:
        return []
    ablation = benchmark_data.get("ablation_study", {}) or {}
    rows: List[Dict[str, Any]] = []
    for var in ablation.get("variants", []) or []:
        rows.append(
            {
                "Variant": var.get("variant", "unknown"),
                "Status": var.get("status", "unknown"),
                "Split": var.get("split", "test"),
                "mAP@50": f"{var['mAP50']:.4f}" if isinstance(var.get("mAP50"), (int, float)) else "N/A",
                "mAP@50-95": f"{var['mAP50_95']:.4f}" if isinstance(var.get("mAP50_95"), (int, float)) else "N/A",
                "Precision": f"{var['precision']:.4f}" if isinstance(var.get("precision"), (int, float)) else "N/A",
                "Recall": f"{var['recall']:.4f}" if isinstance(var.get("recall"), (int, float)) else "N/A",
            }
        )
    return rows


def format_class_coverage_rows(dataset_summary: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Format per-class box counts across train/val/test splits and evaluation readiness."""
    summary = dataset_summary or DEFAULT_HARMONIZED_DATASET_SUMMARY
    split_counts = summary.get("split_counts", {})
    train_instances = split_counts.get("train", {}).get("class_instances", {})
    val_instances = split_counts.get("val", {}).get("class_instances", {})
    test_instances = split_counts.get("test", {}).get("class_instances", {})

    class_names = list(DEFAULT_HARMONIZED_DATASET_SUMMARY["split_counts"]["train"]["class_instances"].keys())
    for extra_name in list(train_instances.keys()) + list(val_instances.keys()) + list(test_instances.keys()):
        if extra_name not in class_names:
            class_names.append(extra_name)

    rows: List[Dict[str, Any]] = []
    for cname in class_names:
        tr = int(train_instances.get(cname, 0))
        va = int(val_instances.get(cname, 0))
        te = int(test_instances.get(cname, 0))
        rows.append(
            {
                "Defect Class": cname,
                "Train Boxes": tr,
                "Val Boxes": va,
                "Test Boxes": te,
                "Total Boxes": tr + va + te,
                "Evaluation Readiness": "Evaluated" if te > 0 else "N/A (0 test samples)",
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
