"""Unit Tests for Objective 3 Visual Risk Classification, Objective 4 Augmentations, and Evaluation Formatting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.engine.augmentations import (
    AUGMENTATION_OPTIONS,
    apply_fog,
    apply_illumination,
    apply_motion_blur,
    apply_rain,
    apply_robustness_augmentation,
    apply_rotation,
    normalize_augmentation_mode,
)
from backend.engine.config_loader import load_classes_config
from backend.engine.evaluation_formatter import (
    DEFAULT_HARMONIZED_DATASET_SUMMARY,
    format_ablation_rows,
    format_baseline_comparison_rows,
    format_class_coverage_rows,
    format_dataset_split_rows,
    format_per_class_evaluation,
    load_benchmark_report,
    load_dataset_summary,
    sanitize_metrics_payload,
)
from backend.engine.severity_engine import SeverityEngine


@pytest.fixture
def engine() -> SeverityEngine:
    return SeverityEngine(load_classes_config())


@pytest.fixture
def synthetic_bgr() -> np.ndarray:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    img[60:180, 100:120] = (200, 200, 200)
    img[110:130, 40:280] = (60, 50, 40)
    return img


class TestObjective3VisualRiskClassification:
    """Tests for class-specific visual risk metrics, elongation, and rationales."""

    def test_rail_crack_visual_metric_and_elongation_escalation(self, engine: SeverityEngine) -> None:
        # Moderate diagonal (0.0716 <= 0.08) but high aspect ratio (0.07 / 0.015 = 4.67x) -> HIGH
        res = engine.evaluate_detections(
            [
                {
                    "class_name": "rail_crack",
                    "confidence": 0.72,
                    "bbox_norm": [0.5, 0.5, 0.07, 0.015],
                }
            ]
        )
        det = res.detections[0]
        assert det.severity == "HIGH"
        assert det.aspect_ratio >= 4.5
        assert "Crack Span:" in det.visual_metric
        assert "Aspect:" in det.visual_metric
        assert "elongation" in det.risk_rationale.lower()

    def test_rail_corrosion_surface_coverage_and_confidence(self, engine: SeverityEngine) -> None:
        # 14% area coverage with high confidence -> escalated to HIGH
        res = engine.evaluate_detections(
            [
                {
                    "class_name": "rail_corrosion",
                    "confidence": 0.85,
                    "bbox_norm": [0.5, 0.5, 0.35, 0.40],
                }
            ]
        )
        det = res.detections[0]
        assert det.severity == "HIGH"
        assert "Surface Area: 14.0%" in det.visual_metric
        assert "oxidation risk" in det.risk_rationale.lower()

    def test_missing_fastener_visual_scale_and_note(self, engine: SeverityEngine) -> None:
        # Single fastener with large localized gap footprint -> MEDIUM
        res = engine.evaluate_detections(
            [
                {
                    "class_name": "missing_fastener",
                    "confidence": 0.88,
                    "bbox_norm": [0.5, 0.5, 0.40, 0.30],
                }
            ]
        )
        det = res.detections[0]
        assert det.severity == "MEDIUM"
        assert "Cluster: 1" in det.visual_metric
        assert "fastener structural impact" in det.risk_rationale.lower()

    def test_obstacle_and_sleeper_visual_metrics(self, engine: SeverityEngine) -> None:
        res = engine.evaluate_detections(
            [
                {
                    "class_name": "obstacle",
                    "confidence": 0.91,
                    "bbox_norm": [0.5, 0.5, 0.10, 0.10],
                },
                {
                    "class_name": "sleeper_misalignment",
                    "confidence": 0.80,
                    "bbox_norm": [0.5, 0.5, 0.50, 0.12],
                },
            ]
        )
        obs, sleeper = res.detections[0], res.detections[1]
        assert obs.severity == "HIGH"
        assert "Clearance Area:" in obs.visual_metric
        assert "Mandatory HIGH" in obs.risk_rationale

        assert sleeper.severity == "MEDIUM"  # max_span = 0.50 >= 0.45
        assert "Aligned Span:" in sleeper.visual_metric
        assert "sleeper displacement" in sleeper.risk_rationale.lower()


class TestObjective4Augmentations:
    """Tests for rotation, motion blur, rain, fog, and low illumination transforms."""

    @pytest.mark.parametrize(
        "fn",
        [apply_rotation, apply_motion_blur, apply_rain, apply_fog, apply_illumination],
    )
    def test_individual_transforms_preserve_shape_and_modify_pixels(
        self, synthetic_bgr: np.ndarray, fn
    ) -> None:
        out = fn(synthetic_bgr)
        assert out.shape == synthetic_bgr.shape
        assert out.dtype == np.uint8
        assert not np.array_equal(out, synthetic_bgr)

    def test_dispatcher_all_options_and_aliases(self, synthetic_bgr: np.ndarray) -> None:
        orig, meta_orig = apply_robustness_augmentation(synthetic_bgr, "None (Original)")
        assert meta_orig["applied"] is False
        assert np.array_equal(orig, synthetic_bgr)

        for mode in AUGMENTATION_OPTIONS[1:]:
            transformed, meta = apply_robustness_augmentation(synthetic_bgr, mode, seed=42)
            assert meta["applied"] is True
            assert meta["mode"] == mode
            assert transformed.shape == synthetic_bgr.shape
            assert not np.array_equal(transformed, synthetic_bgr)

        assert normalize_augmentation_mode("rain") == "Rain Simulation"
        assert normalize_augmentation_mode("fog") == "Fog / Haze"
        assert normalize_augmentation_mode("blur") == "Motion Blur"
        assert normalize_augmentation_mode("rotation") == "Rotation (±15°)"
        assert normalize_augmentation_mode("illumination") == "Low Illumination"

        with pytest.raises(ValueError, match="Unsupported augmentation mode"):
            normalize_augmentation_mode("snow_storm")


class TestEvaluationFormatter:
    """Tests for evaluation metrics formatting and 0-sample test class handling."""

    def test_zero_sample_test_classes_marked_na(self) -> None:
        metrics_data = {
            "metrics": {
                "mAP50": 0.3979,
                "mAP50_95": 0.1725,
                "per_class_map": {
                    "rail_crack": 0.2176,
                    "missing_fastener": 0.1972,
                    "rail_corrosion": 0.1027,
                    "obstacle": 0.1725,
                    "sleeper_misalignment": 0.1725,
                },
            }
        }
        fixture_summary = {
            "split_counts": {
                "train": {"class_instances": {"rail_crack": 100, "missing_fastener": 20, "rail_corrosion": 15, "obstacle": 0, "sleeper_misalignment": 0}},
                "val": {"class_instances": {"rail_crack": 25, "missing_fastener": 5, "rail_corrosion": 4, "obstacle": 0, "sleeper_misalignment": 0}},
                "test": {"class_instances": {"rail_crack": 15, "missing_fastener": 3, "rail_corrosion": 2, "obstacle": 0, "sleeper_misalignment": 0}},
            }
        }
        rows = format_per_class_evaluation(metrics_data, fixture_summary)
        by_cls = {r["Defect Class"]: r for r in rows}

        assert by_cls["rail_crack"]["mAP@50-95"] == "0.2176"
        assert by_cls["missing_fastener"]["mAP@50-95"] == "0.1972"
        assert by_cls["rail_corrosion"]["mAP@50-95"] == "0.1027"
        assert by_cls["obstacle"]["mAP@50-95"] == "N/A (0 test samples)"
        assert by_cls["sleeper_misalignment"]["mAP@50-95"] == "N/A (0 test samples)"
        assert "0 train/val/test samples" in by_cls["obstacle"]["Evaluation Status"]

        coverage_rows = format_class_coverage_rows(fixture_summary)
        coverage_by_cls = {r["Defect Class"]: r for r in coverage_rows}
        assert coverage_by_cls["obstacle"]["Total Boxes"] == 0
        assert coverage_by_cls["obstacle"]["Evaluation Readiness"] == "N/A (0 test samples)"
        assert coverage_by_cls["sleeper_misalignment"]["Total Boxes"] == 0
        assert coverage_by_cls["sleeper_misalignment"]["Evaluation Readiness"] == "N/A (0 test samples)"

    def test_dataset_split_rows_and_loader(self, tmp_path: Path) -> None:
        custom_report = tmp_path / "dataset_report.json"
        custom_report.write_text(
            json.dumps(
                {
                    "total_processed_images": 100,
                    "augmented_sample_count": 20,
                    "split_counts": {
                        "train": {"original_images": 60, "augmented_images": 20, "total_images": 80, "class_instances": {}},
                        "val": {"original_images": 10, "augmented_images": 0, "total_images": 10, "class_instances": {}},
                        "test": {"original_images": 10, "augmented_images": 0, "total_images": 10, "class_instances": {}},
                    },
                }
            ),
            encoding="utf-8",
        )
        loaded = load_dataset_summary(custom_report)
        assert loaded["total_processed_images"] == 100
        assert loaded["original_images"] == 80
        split_rows = format_dataset_split_rows(loaded)
        assert sum(r["Total Images"] for r in split_rows) == 100

        fallback = load_dataset_summary(tmp_path / "missing.json")
        assert fallback["total_processed_images"] == 0

    def test_benchmark_report_loader_and_table_formatters(self, tmp_path: Path) -> None:
        assert load_benchmark_report(tmp_path / "missing_bench.json") is None
        bench_file = tmp_path / "benchmark_report.json"
        bench_file.write_text(
            json.dumps(
                {
                    "baseline_comparison": [
                        {
                            "model_name": "yolo11n.pt",
                            "status": "evaluated",
                            "model_size_mb": 5.3,
                            "parameters": 2600000,
                            "mAP50": 0.45,
                            "mAP50_95": 0.21,
                            "precision": 0.39,
                            "recall": 0.48,
                            "latency": {"wall_clock_ms_per_image": 9.5, "fps": 105.2},
                        }
                    ],
                    "ablation_study": {
                        "variants": [
                            {"variant": "baseline", "status": "evaluated", "split": "test", "mAP50": 0.40, "mAP50_95": 0.18, "precision": 0.35, "recall": 0.44}
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        loaded = load_benchmark_report(bench_file)
        assert loaded is not None
        base_rows = format_baseline_comparison_rows(loaded)
        assert len(base_rows) == 1
        assert base_rows[0]["Model"] == "yolo11n.pt"
        assert base_rows[0]["FPS"] == 105.2

        abl_rows = format_ablation_rows(loaded)
        assert len(abl_rows) == 1
        assert abl_rows[0]["Variant"] == "baseline"

        raw_metrics = {
            "metrics": {
                "mAP50": 0.3979,
                "mAP50_95": 0.1725,
                "per_class_map": {
                    "rail_crack": 0.2176,
                    "missing_fastener": 0.1972,
                    "rail_corrosion": 0.1027,
                    "obstacle": 0.1725,
                    "sleeper_misalignment": 0.1725,
                },
            }
        }
        test_summary = {
            "split_counts": {
                "train": {"class_instances": {"rail_crack": 100, "missing_fastener": 10, "rail_corrosion": 5, "obstacle": 0, "sleeper_misalignment": 0}},
                "val": {"class_instances": {"rail_crack": 20, "missing_fastener": 2, "rail_corrosion": 1, "obstacle": 0, "sleeper_misalignment": 0}},
                "test": {"class_instances": {"rail_crack": 15, "missing_fastener": 2, "rail_corrosion": 1, "obstacle": 0, "sleeper_misalignment": 0}},
            }
        }
        sanitized = sanitize_metrics_payload(raw_metrics, test_summary)
        assert sanitized is not None
        assert sanitized["metrics"]["per_class_map"]["rail_crack"] == 0.2176
        assert sanitized["metrics"]["per_class_map"]["obstacle"] == "N/A (0 test samples)"
        assert sanitized["metrics"]["per_class_map"]["sleeper_misalignment"] == "N/A (0 test samples)"
        assert len(sanitized["metrics"]["per_class_details"]) == 5
