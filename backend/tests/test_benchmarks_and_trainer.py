"""Unit tests for upgraded YOLO trainer metrics, training history parsing, and benchmark helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from backend.engine.benchmark_runner import (
    LatencyBenchmarkConfig,
    benchmark_model_latency,
    build_unaugmented_ablation_dataset_yaml,
    compute_ablation_deltas,
    get_model_footprint,
    run_ablation_study,
    run_baseline_comparison,
    save_benchmark_report,
)
from backend.engine.dataset_evaluator import (
    EvaluationConfig,
    _resolve_split_image_label_pairs,
    analyze_frame_predictions,
    compute_iou_xyxy,
    evaluate_checkpoint,
    load_yolo_gt_boxes,
    yolo_norm_to_xyxy,
)
from backend.engine.yolo_trainer import (
    YoloTrainConfig,
    extract_evaluation_metrics,
    get_default_workers,
    resolve_dataset_test_summary,
    summarize_training_history,
    train_railway_model,
)


class TestYoloTrainerUpgrades:
    """Tests for Windows-safe worker defaults, history parsing, and 0-sample class metrics."""

    def test_get_default_workers_and_config(self) -> None:
        workers = get_default_workers()
        if sys.platform.startswith("win"):
            assert workers == 0
        else:
            assert workers >= 2

        cfg = YoloTrainConfig()
        assert cfg.workers == workers
        assert cfg.deterministic is True
        cfg_dict = cfg.to_dict()
        assert cfg_dict["workers"] == workers
        assert cfg_dict["deterministic"] is True

    def test_summarize_training_history_from_csv(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "results.csv"
        csv_path.write_text(
            "epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,"
            "metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),"
            "val/box_loss,val/cls_loss,val/dfl_loss\n"
            "1,10.5,2.50,3.80,1.90,0.40,0.12,0.06,0.02,2.40,2.70,1.85\n"
            "2,21.0,2.10,2.20,1.65,0.52,0.35,0.28,0.12,2.05,1.95,1.60\n"
            "3,31.5,1.85,1.60,1.50,0.58,0.44,0.41,0.18,1.92,1.58,1.52\n",
            encoding="utf-8",
        )
        summary = summarize_training_history(csv_path)
        assert summary is not None
        assert summary["epochs_completed"] == 3
        assert summary["total_training_time_sec"] == 31.5
        assert summary["best_epoch_by_map50"]["epoch"] == 3
        assert summary["best_epoch_by_map50_95"]["mAP50_95"] == 0.18
        assert summary["initial_epoch"]["train_box_loss"] == 2.5
        assert summary["final_epoch"]["mAP50"] == 0.41
        assert len(summary["epoch_progression"]) == 3

        assert summarize_training_history(tmp_path / "missing.csv") is None

    def test_extract_evaluation_metrics_marks_zero_test_samples_na(self) -> None:
        class MockBox:
            map50 = 0.4100
            map = 0.1900
            mp = 0.3700
            mr = 0.4600
            maps = [0.25, 0.21, 0.11, 0.19, 0.19]

        class MockVal:
            box = MockBox()
            names = {
                0: "rail_crack",
                1: "missing_fastener",
                2: "rail_corrosion",
                3: "obstacle",
                4: "sleeper_misalignment",
            }

        dataset_summary = {
            "split_counts": {
                "train": {"class_instances": {"rail_crack": 100, "missing_fastener": 10, "rail_corrosion": 15, "obstacle": 0, "sleeper_misalignment": 0}},
                "val": {"class_instances": {"rail_crack": 20, "missing_fastener": 4, "rail_corrosion": 5, "obstacle": 0, "sleeper_misalignment": 0}},
                "test": {"class_instances": {"rail_crack": 10, "missing_fastener": 2, "rail_corrosion": 3, "obstacle": 0, "sleeper_misalignment": 0}},
            }
        }
        metrics = extract_evaluation_metrics(MockVal(), dataset_summary=dataset_summary)
        assert metrics["per_class_map"]["rail_crack"] == 0.25
        assert metrics["per_class_map"]["missing_fastener"] == 0.21
        assert metrics["per_class_map"]["rail_corrosion"] == 0.11
        assert metrics["per_class_map"]["obstacle"] == "N/A (0 test samples)"
        assert metrics["per_class_map"]["sleeper_misalignment"] == "N/A (0 test samples)"
        assert len(metrics["per_class_details"]) == 5

    def test_resolve_dataset_test_summary_from_labels_fallback(self, tmp_path: Path) -> None:
        processed = tmp_path / "processed"
        (processed / "images" / "test").mkdir(parents=True)
        (processed / "labels" / "test").mkdir(parents=True)
        (processed / "images" / "test" / "t1.jpg").write_bytes(b"\x00" * 8)
        (processed / "labels" / "test" / "t1.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n2 0.4 0.4 0.2 0.2\n",
            encoding="utf-8",
        )
        ds_yaml = tmp_path / "dataset.yaml"
        ds_yaml.write_text(
            f"path: {processed.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "nc: 5\nnames:\n  0: rail_crack\n  1: missing_fastener\n  2: rail_corrosion\n"
            "  3: obstacle\n  4: sleeper_misalignment\n",
            encoding="utf-8",
        )
        summary = resolve_dataset_test_summary(ds_yaml)
        assert summary is not None
        assert summary["split_counts"]["test"]["class_instances"]["rail_crack"] == 1
        assert summary["split_counts"]["test"]["class_instances"]["rail_corrosion"] == 1
        assert summary["split_counts"]["test"]["class_instances"]["obstacle"] == 0

    def test_dry_run_report_includes_new_metadata_fields(self, tmp_path: Path) -> None:
        models_dir = tmp_path / "models"
        report = train_railway_model(
            YoloTrainConfig(
                epochs=25,
                batch=4,
                imgsz=640,
                workers=2,
                models_dir=models_dir,
                dry_run=True,
            )
        )
        assert report["epochs"] == 25
        assert report["imgsz"] == 640
        assert report["batch"] == 4
        assert report["workers"] == 2
        assert report["deterministic"] is True
        assert report["metrics"]["per_class_map"]["obstacle"] == "N/A (0 test samples)"
        assert report["metrics"]["per_class_map"]["sleeper_misalignment"] == "N/A (0 test samples)"


class TestBenchmarkAndAblationHelpers:
    """Tests for baseline comparison, ablation deltas, latency benchmarking, and report export."""

    def test_latency_benchmark_dry_run(self, tmp_path: Path) -> None:
        result = benchmark_model_latency(
            LatencyBenchmarkConfig(
                model_path=tmp_path / "best.pt",
                imgsz=640,
                batch_size=1,
                warmup_iters=5,
                timed_iters=20,
                dry_run=True,
            )
        )
        assert result["status"] == "dry_run_success"
        assert result["warmup_iters"] == 5
        assert result["timed_iters"] == 20
        assert result["total_pipeline_ms_per_image"] == pytest.approx(
            result["preprocess_ms"] + result["inference_ms"] + result["postprocess_ms"], rel=1e-4
        )
        assert result["fps"] > 0.0

    def test_baseline_comparison_and_ablation_dry_run(self, tmp_path: Path) -> None:
        ds_yaml = tmp_path / "dataset.yaml"
        ds_yaml.write_text("path: ./processed\nnc: 5\nnames: [rail_crack, missing_fastener, rail_corrosion, obstacle, sleeper_misalignment]\n", encoding="utf-8")

        comp = run_baseline_comparison(
            models=["yolov8n.pt", "yolo11n.pt", "yolo11s.pt"],
            dataset_yaml=ds_yaml,
            split="test",
            dry_run=True,
        )
        assert len(comp) == 3
        assert [c["model_name"] for c in comp] == ["yolov8n.pt", "yolo11n.pt", "yolo11s.pt"]
        assert all("latency" in c and c["latency"]["fps"] > 0 for c in comp)

        ablation = run_ablation_study(dataset_yaml=ds_yaml, split="test", dry_run=True)
        assert len(ablation["variants"]) == 2
        assert ablation["deltas"]["delta_mAP50"] > 0.0

        deltas = compute_ablation_deltas(
            {"mAP50": 0.40, "mAP50_95": 0.18, "precision": 0.35, "recall": 0.42},
            {"mAP50": 0.45, "mAP50_95": 0.21, "precision": 0.40, "recall": 0.48},
        )
        assert deltas["delta_mAP50"] == 0.05
        assert deltas["delta_mAP50_95"] == 0.03

        out_path = save_benchmark_report(
            {"baseline_comparison": comp, "ablation_study": ablation},
            output_path=tmp_path / "benchmark_report.json",
        )
        assert out_path.exists()
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert len(loaded["baseline_comparison"]) == 3

    def test_build_unaugmented_ablation_dataset_yaml(self, tmp_path: Path) -> None:
        processed = tmp_path / "processed"
        (processed / "images" / "train").mkdir(parents=True)
        (processed / "images" / "val").mkdir(parents=True)
        (processed / "images" / "test").mkdir(parents=True)
        (processed / "images" / "train" / "dsa_01.jpg").write_bytes(b"\x00")
        (processed / "images" / "train" / "dsa_01_aug1.jpg").write_bytes(b"\x00")

        ds_yaml = tmp_path / "railway_dataset.yaml"
        ds_yaml.write_text(
            f"path: {processed.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "nc: 5\nnames:\n  0: rail_crack\n  1: missing_fastener\n  2: rail_corrosion\n"
            "  3: obstacle\n  4: sleeper_misalignment\n",
            encoding="utf-8",
        )
        ablation_yaml = build_unaugmented_ablation_dataset_yaml(ds_yaml, tmp_path / "ablation_work")
        assert ablation_yaml.exists()
        train_list = (tmp_path / "ablation_work" / "train_unaugmented.txt").read_text(encoding="utf-8").splitlines()
        assert len(train_list) == 1
        assert train_list[0].endswith("dsa_01.jpg")

    def test_get_model_footprint_handles_real_file_size(self, tmp_path: Path) -> None:
        dummy_pt = tmp_path / "dummy.pt"
        dummy_pt.write_bytes(b"0" * (1024 * 512))
        fp = get_model_footprint(dummy_pt)
        assert fp["model_size_mb"] == 0.5
        assert fp["parameters"] is None


class TestDatasetEvaluatorAndErrorAnalysis:
    """Tests for evaluate_dataset helpers: IoU, TP/FP/FN error analysis, and dry-run report."""

    def test_iou_and_yolo_coordinate_conversion(self) -> None:
        assert compute_iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
        assert compute_iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
        assert compute_iou_xyxy([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1.0 / 3.0, rel=1e-4)

        xyxy = yolo_norm_to_xyxy(0.5, 0.5, 0.2, 0.4, img_w=100, img_h=200)
        assert xyxy == [40.0, 60.0, 60.0, 140.0]

    def test_analyze_frame_predictions_tp_fp_fn(self, tmp_path: Path) -> None:
        lbl = tmp_path / "sample.txt"
        lbl.write_text("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
        gt_boxes = load_yolo_gt_boxes(lbl, img_w=100, img_h=100)
        assert len(gt_boxes) == 2

        class_names = {0: "rail_crack", 1: "missing_fastener", 2: "rail_corrosion"}
        preds = [
            {"class_id": 0, "confidence": 0.90, "bbox_xyxy": [40.0, 40.0, 60.0, 60.0]},  # exact TP
            {"class_id": 2, "confidence": 0.80, "bbox_xyxy": [15.0, 15.0, 25.0, 25.0]},  # class_confusion FP
            {"class_id": 0, "confidence": 0.30, "bbox_xyxy": [80.0, 80.0, 95.0, 95.0]},  # background FP
        ]
        res = analyze_frame_predictions(
            image_name="sample.jpg",
            predictions=preds,
            gt_boxes=gt_boxes,
            class_names=class_names,
            iou_threshold=0.5,
        )
        assert res["true_positives"] == 1
        assert res["false_positives"] == 2
        assert res["false_negatives"] == 1
        assert len(res["fp_records"]) == 2
        err_types = {r["error_type"] for r in res["fp_records"]}
        assert "class_confusion" in err_types
        assert "background_false_positive" in err_types
        assert res["missed_gt_records"][0]["gt_class"] == "missing_fastener"

    def test_resolve_split_pairs_and_dry_run_evaluation(self, tmp_path: Path) -> None:
        processed = tmp_path / "processed"
        (processed / "images" / "test").mkdir(parents=True)
        (processed / "labels" / "test").mkdir(parents=True)
        (processed / "images" / "test" / "t1.jpg").write_bytes(b"\x00")
        (processed / "labels" / "test" / "t1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        ds_yaml = tmp_path / "dataset.yaml"
        ds_yaml.write_text(
            f"path: {processed.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
            "nc: 5\nnames:\n  0: rail_crack\n  1: missing_fastener\n  2: rail_corrosion\n"
            "  3: obstacle\n  4: sleeper_misalignment\n",
            encoding="utf-8",
        )
        pairs = _resolve_split_image_label_pairs(ds_yaml, "test")
        assert len(pairs) == 1
        assert pairs[0][1] is not None and pairs[0][1].name == "t1.txt"

        out_report = tmp_path / "evaluation_report.json"
        report = evaluate_checkpoint(
            EvaluationConfig(
                weights_path=tmp_path / "best.pt",
                dataset_yaml=ds_yaml,
                split="test",
                output_path=out_report,
                dry_run=True,
            )
        )
        assert out_report.exists()
        assert report["metrics"]["per_class_map"]["obstacle"] == "N/A (0 test samples)"
        assert report["metrics"]["per_class_map"]["sleeper_misalignment"] == "N/A (0 test samples)"
        assert "error_analysis" in report

