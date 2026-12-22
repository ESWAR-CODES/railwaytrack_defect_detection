"""YOLO Evaluation, Baseline Comparison, Ablation Study, and Latency Benchmark Runner.

Provides reusable benchmarking primitives for:
1. Baseline model comparison across YOLO architectures/checkpoints on the same split.
2. Pipeline ablation runs (e.g., unaugmented baseline vs. harmonized + drone-augmented).
3. GPU/CPU inference latency benchmarking with warm-up, timed iterations, and stage breakdown.
"""

from __future__ import annotations

import json
import logging
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import cv2
import numpy as np
import torch
import yaml

from backend.engine.yolo_trainer import (
    YoloTrainConfig,
    detect_best_device,
    extract_evaluation_metrics,
    get_default_workers,
    resolve_dataset_test_summary,
    resolve_dataset_yaml_for_ultralytics,
    train_railway_model,
)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger("benchmark_runner")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass
class LatencyBenchmarkConfig:
    """Configuration for model inference latency benchmarking."""

    model_path: Path = Path("backend/models/best.pt")
    imgsz: int = 640
    batch_size: int = 1
    device: str = "auto"
    warmup_iters: int = 10
    timed_iters: int = 50
    sample_dir: Optional[Path] = Path("backend/data/demo_samples")
    dry_run: bool = False


def get_model_footprint(model_spec: Union[str, Path], model_obj: Any = None) -> Dict[str, Any]:
    """Return checkpoint file size in MB and parameter count when available."""
    path = Path(model_spec)
    size_mb: Optional[float] = None
    if path.exists() and path.is_file():
        size_mb = round(path.stat().st_size / (1024 * 1024), 3)

    param_count: Optional[int] = None
    num_classes: Optional[int] = None
    if model_obj is not None:
        inner = getattr(model_obj, "model", None)
        if inner is not None and hasattr(inner, "parameters"):
            try:
                param_count = int(sum(p.numel() for p in inner.parameters()))
            except Exception:
                param_count = None
        names = getattr(model_obj, "names", None)
        if isinstance(names, (dict, list)):
            num_classes = len(names)

    return {
        "model_size_mb": size_mb,
        "parameters": param_count,
        "model_nc": num_classes,
    }


def _load_latency_inputs(
    batch_size: int,
    imgsz: int,
    sample_dir: Optional[Path] = None,
) -> List[np.ndarray]:
    """Load real sample frames for latency benchmarking, falling back to synthetic BGR arrays."""
    images: List[np.ndarray] = []
    if sample_dir is not None and Path(sample_dir).exists():
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            for img_path in sorted(Path(sample_dir).glob(ext)):
                mat = cv2.imread(str(img_path))
                if mat is not None:
                    images.append(mat)
                if len(images) >= batch_size:
                    break
            if len(images) >= batch_size:
                break

    if not images:
        synthetic = np.full((imgsz, imgsz, 3), 128, dtype=np.uint8)
        cv2.rectangle(synthetic, (80, 0), (120, imgsz), (190, 190, 190), -1)
        images = [synthetic]

    batch_inputs: List[np.ndarray] = []
    for i in range(max(1, batch_size)):
        batch_inputs.append(images[i % len(images)])
    return batch_inputs


def _sync_if_cuda(device: str) -> None:
    """Synchronize CUDA stream for accurate GPU wall-clock measurements."""
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_model_latency(config: LatencyBenchmarkConfig) -> Dict[str, Any]:
    """Measure warm-up + timed inference latency with preprocess/inference/postprocess breakdown."""
    resolved_device = "dry_run" if config.dry_run else detect_best_device(config.device)

    if config.dry_run:
        pre_ms = 1.2
        inf_ms = 6.8
        post_ms = 1.1
        total_ms = round(pre_ms + inf_ms + post_ms, 3)
        return {
            "status": "dry_run_success",
            "model_path": str(config.model_path),
            "device": resolved_device,
            "imgsz": config.imgsz,
            "batch_size": config.batch_size,
            "warmup_iters": config.warmup_iters,
            "timed_iters": config.timed_iters,
            "preprocess_ms": pre_ms,
            "inference_ms": inf_ms,
            "postprocess_ms": post_ms,
            "total_pipeline_ms_per_image": total_ms,
            "wall_clock_ms_per_image": total_ms,
            "p50_wall_ms_per_image": total_ms,
            "p95_wall_ms_per_image": total_ms,
            "fps": round(1000.0 / total_ms, 2),
        }

    if YOLO is None:
        raise ImportError("Ultralytics is required for latency benchmarking.")

    model = YOLO(str(config.model_path))
    batch_inputs = _load_latency_inputs(
        batch_size=config.batch_size,
        imgsz=config.imgsz,
        sample_dir=config.sample_dir,
    )
    predict_source: Union[np.ndarray, List[np.ndarray]] = (
        batch_inputs[0] if config.batch_size == 1 else batch_inputs
    )

    for _ in range(max(0, config.warmup_iters)):
        model.predict(
            source=predict_source,
            imgsz=config.imgsz,
            device=resolved_device,
            verbose=False,
        )
    _sync_if_cuda(resolved_device)

    pre_times: List[float] = []
    inf_times: List[float] = []
    post_times: List[float] = []
    wall_per_img_ms: List[float] = []

    for _ in range(max(1, config.timed_iters)):
        _sync_if_cuda(resolved_device)
        t0 = time.perf_counter()
        results = model.predict(
            source=predict_source,
            imgsz=config.imgsz,
            device=resolved_device,
            verbose=False,
        )
        _sync_if_cuda(resolved_device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        wall_per_img_ms.append(elapsed_ms / max(1, config.batch_size))

        if results:
            speed = getattr(results[0], "speed", {}) or {}
            pre_times.append(float(speed.get("preprocess", 0.0)))
            inf_times.append(float(speed.get("inference", 0.0)))
            post_times.append(float(speed.get("postprocess", 0.0)))

    mean_pre = round(statistics.mean(pre_times), 3) if pre_times else 0.0
    mean_inf = round(statistics.mean(inf_times), 3) if inf_times else 0.0
    mean_post = round(statistics.mean(post_times), 3) if post_times else 0.0
    total_pipeline_ms = round(mean_pre + mean_inf + mean_post, 3)
    mean_wall_ms = round(statistics.mean(wall_per_img_ms), 3)
    sorted_wall = sorted(wall_per_img_ms)
    p50_wall = round(statistics.median(sorted_wall), 3)
    p95_idx = min(len(sorted_wall) - 1, max(0, int(0.95 * len(sorted_wall)) - 1))
    p95_wall = round(sorted_wall[p95_idx], 3)

    effective_ms = mean_wall_ms if mean_wall_ms > 0 else total_pipeline_ms
    fps = round(1000.0 / effective_ms, 2) if effective_ms > 0 else 0.0
    footprint = get_model_footprint(config.model_path, model)

    return {
        "status": "completed",
        "model_path": str(config.model_path),
        "device": resolved_device,
        "imgsz": config.imgsz,
        "batch_size": config.batch_size,
        "warmup_iters": config.warmup_iters,
        "timed_iters": config.timed_iters,
        "model_size_mb": footprint["model_size_mb"],
        "parameters": footprint["parameters"],
        "preprocess_ms": mean_pre,
        "inference_ms": mean_inf,
        "postprocess_ms": mean_post,
        "total_pipeline_ms_per_image": total_pipeline_ms,
        "wall_clock_ms_per_image": mean_wall_ms,
        "p50_wall_ms_per_image": p50_wall,
        "p95_wall_ms_per_image": p95_wall,
        "fps": fps,
    }


def run_baseline_comparison(
    models: Sequence[str],
    dataset_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    batch: int = 4,
    device: str = "auto",
    workers: Optional[int] = None,
    train_epochs: int = 0,
    fraction: float = 1.0,
    seed: int = 42,
    runs_dir: Path = Path("backend/runs/benchmarks"),
    warmup_iters: int = 5,
    timed_iters: int = 20,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """Evaluate (and optionally fine-tune) multiple YOLO models on the same dataset split."""
    eff_workers = get_default_workers() if workers is None else workers
    resolved_device = "dry_run" if dry_run else detect_best_device(device)
    dataset_summary = resolve_dataset_test_summary(dataset_yaml)
    resolved_yaml = None if dry_run else resolve_dataset_yaml_for_ultralytics(Path(dataset_yaml))
    results_list: List[Dict[str, Any]] = []

    for idx, model_spec in enumerate(models):
        model_tag = Path(model_spec).stem
        if dry_run:
            latency = benchmark_model_latency(
                LatencyBenchmarkConfig(
                    model_path=Path(model_spec),
                    imgsz=imgsz,
                    batch_size=1,
                    device=resolved_device,
                    warmup_iters=warmup_iters,
                    timed_iters=timed_iters,
                    dry_run=True,
                )
            )
            results_list.append(
                {
                    "model_name": model_spec,
                    "status": "dry_run_success",
                    "split": split,
                    "train_epochs": train_epochs,
                    "model_size_mb": 5.4 + idx * 4.0,
                    "parameters": 2600000 + idx * 1500000,
                    "mAP50": round(0.42 + idx * 0.02, 4),
                    "mAP50_95": round(0.19 + idx * 0.015, 4),
                    "precision": round(0.38 + idx * 0.02, 4),
                    "recall": round(0.46 + idx * 0.015, 4),
                    "per_class_map": {
                        "rail_crack": round(0.24 + idx * 0.015, 4),
                        "missing_fastener": round(0.22 + idx * 0.015, 4),
                        "rail_corrosion": round(0.12 + idx * 0.01, 4),
                        "obstacle": "N/A (0 test samples)",
                        "sleeper_misalignment": "N/A (0 test samples)",
                    },
                    "latency": latency,
                }
            )
            continue

        if YOLO is None:
            raise ImportError("Ultralytics is required for baseline comparison.")

        eval_weights = Path(model_spec)
        if train_epochs > 0:
            exp_name = f"compare_{model_tag}"
            train_out = train_railway_model(
                YoloTrainConfig(
                    model_name=model_spec,
                    dataset_yaml=Path(dataset_yaml),
                    epochs=train_epochs,
                    batch=batch,
                    imgsz=imgsz,
                    device=resolved_device,
                    workers=eff_workers,
                    project=runs_dir,
                    name=exp_name,
                    models_dir=runs_dir / exp_name / "exported",
                    fraction=fraction,
                    seed=seed,
                    deterministic=True,
                    dry_run=False,
                )
            )
            eval_weights = Path(train_out["model_path"])
            metrics = train_out["metrics"]
            footprint = get_model_footprint(eval_weights, YOLO(str(eval_weights)))
            status = "trained_and_evaluated"
        else:
            model_obj = YOLO(str(model_spec))
            footprint = get_model_footprint(model_spec, model_obj)
            expected_nc = len(dataset_summary.get("split_counts", {}).get("test", {}).get("class_instances", {})) or 5
            if footprint["model_nc"] is not None and footprint["model_nc"] != expected_nc:
                results_list.append(
                    {
                        "model_name": model_spec,
                        "status": f"skipped_eval_nc_mismatch (model_nc={footprint['model_nc']}, dataset_nc={expected_nc}; pass --train-epochs > 0 to fine-tune)",
                        "split": split,
                        "train_epochs": 0,
                        **footprint,
                        "latency": benchmark_model_latency(
                            LatencyBenchmarkConfig(
                                model_path=Path(model_spec),
                                imgsz=imgsz,
                                batch_size=1,
                                device=resolved_device,
                                warmup_iters=warmup_iters,
                                timed_iters=timed_iters,
                                dry_run=False,
                            )
                        ),
                    }
                )
                continue

            val_res = model_obj.val(
                data=str(resolved_yaml),
                split=split,
                imgsz=imgsz,
                batch=batch,
                workers=eff_workers,
                device=resolved_device,
            )
            metrics = extract_evaluation_metrics(val_res, dataset_summary=dataset_summary)
            status = "evaluated"

        latency = benchmark_model_latency(
            LatencyBenchmarkConfig(
                model_path=eval_weights,
                imgsz=imgsz,
                batch_size=1,
                device=resolved_device,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
                dry_run=False,
            )
        )
        results_list.append(
            {
                "model_name": model_spec,
                "evaluated_weights": str(eval_weights),
                "status": status,
                "split": split,
                "train_epochs": train_epochs,
                "model_size_mb": footprint["model_size_mb"],
                "parameters": footprint["parameters"],
                "mAP50": metrics.get("mAP50"),
                "mAP50_95": metrics.get("mAP50_95"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "per_class_map": metrics.get("per_class_map", {}),
                "latency": latency,
            }
        )

    return results_list


def build_unaugmented_ablation_dataset_yaml(
    dataset_yaml: Path,
    work_dir: Path,
) -> Path:
    """Create a temporary dataset YAML whose train split excludes ``_aug`` augmented images."""
    resolved_yaml = resolve_dataset_yaml_for_ultralytics(Path(dataset_yaml))
    data = yaml.safe_load(resolved_yaml.read_text(encoding="utf-8"))
    dataset_root = Path(data["path"])
    train_img_dir = dataset_root / data.get("train", "images/train")

    work_dir.mkdir(parents=True, exist_ok=True)
    train_list_file = work_dir / "train_unaugmented.txt"
    orig_images = [
        str(p.resolve()).replace("\\", "/")
        for p in sorted(train_img_dir.glob("*"))
        if p.is_file() and "_aug" not in p.stem
    ]
    train_list_file.write_text("\n".join(orig_images) + ("\n" if orig_images else ""), encoding="utf-8")

    ablation_data = dict(data)
    ablation_data["train"] = str(train_list_file.resolve()).replace("\\", "/")
    ablation_yaml = work_dir / "ablation_unaugmented_dataset.yaml"
    ablation_yaml.write_text(yaml.dump(ablation_data, sort_keys=False), encoding="utf-8")
    return ablation_yaml


def compute_ablation_deltas(
    baseline_metrics: Dict[str, Any],
    augmented_metrics: Dict[str, Any],
) -> Dict[str, float]:
    """Compute metric deltas (augmented minus baseline)."""
    keys = ("mAP50", "mAP50_95", "precision", "recall")
    return {
        f"delta_{k}": round(float(augmented_metrics.get(k, 0.0)) - float(baseline_metrics.get(k, 0.0)), 4)
        for k in keys
    }


def run_ablation_study(
    dataset_yaml: Path,
    split: str = "test",
    base_model: str = "yolo11n.pt",
    baseline_weights: Optional[Path] = None,
    augmented_weights: Optional[Path] = Path("backend/models/best.pt"),
    ablation_epochs: int = 0,
    imgsz: int = 640,
    batch: int = 4,
    device: str = "auto",
    workers: Optional[int] = None,
    fraction: float = 1.0,
    seed: int = 42,
    runs_dir: Path = Path("backend/runs/ablation"),
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run an ablation comparison on the same test split: unaugmented baseline vs. harmonized + drone-augmented."""
    eff_workers = get_default_workers() if workers is None else workers
    resolved_device = "dry_run" if dry_run else detect_best_device(device)
    dataset_summary = resolve_dataset_test_summary(dataset_yaml)

    if dry_run:
        baseline_entry = {
            "variant": "baseline_unaugmented_train",
            "status": "dry_run_success",
            "split": split,
            "mAP50": 0.4120,
            "mAP50_95": 0.1810,
            "precision": 0.3650,
            "recall": 0.4400,
        }
        augmented_entry = {
            "variant": "harmonized_drone_augmented_train",
            "status": "dry_run_success",
            "split": split,
            "mAP50": 0.4510,
            "mAP50_95": 0.2040,
            "precision": 0.4020,
            "recall": 0.4790,
        }
        return {
            "split": split,
            "ablation_epochs": ablation_epochs,
            "variants": [baseline_entry, augmented_entry],
            "deltas": compute_ablation_deltas(baseline_entry, augmented_entry),
        }

    if YOLO is None:
        raise ImportError("Ultralytics is required for ablation study.")

    resolved_full_yaml = resolve_dataset_yaml_for_ultralytics(Path(dataset_yaml))
    variants: List[Dict[str, Any]] = []

    if ablation_epochs > 0:
        unaug_yaml = build_unaugmented_ablation_dataset_yaml(Path(dataset_yaml), runs_dir)
        base_report = train_railway_model(
            YoloTrainConfig(
                model_name=base_model,
                dataset_yaml=unaug_yaml,
                epochs=ablation_epochs,
                batch=batch,
                imgsz=imgsz,
                device=resolved_device,
                workers=eff_workers,
                project=runs_dir,
                name="ablation_unaugmented",
                models_dir=runs_dir / "ablation_unaugmented" / "exported",
                fraction=fraction,
                seed=seed,
                deterministic=True,
                dry_run=False,
            )
        )
        # Re-evaluate baseline on the exact full test split YAML
        base_val = YOLO(base_report["model_path"]).val(
            data=str(resolved_full_yaml),
            split=split,
            imgsz=imgsz,
            batch=batch,
            workers=eff_workers,
            device=resolved_device,
        )
        base_metrics = extract_evaluation_metrics(base_val, dataset_summary=dataset_summary)
        variants.append(
            {
                "variant": "baseline_unaugmented_train",
                "status": "trained_and_evaluated",
                "weights": base_report["model_path"],
                "split": split,
                **base_metrics,
            }
        )

        aug_report = train_railway_model(
            YoloTrainConfig(
                model_name=base_model,
                dataset_yaml=Path(dataset_yaml),
                epochs=ablation_epochs,
                batch=batch,
                imgsz=imgsz,
                device=resolved_device,
                workers=eff_workers,
                project=runs_dir,
                name="ablation_drone_augmented",
                models_dir=runs_dir / "ablation_drone_augmented" / "exported",
                fraction=fraction,
                seed=seed,
                deterministic=True,
                dry_run=False,
            )
        )
        aug_metrics = aug_report["metrics"]
        variants.append(
            {
                "variant": "harmonized_drone_augmented_train",
                "status": "trained_and_evaluated",
                "weights": aug_report["model_path"],
                "split": split,
                **aug_metrics,
            }
        )
        deltas = compute_ablation_deltas(base_metrics, aug_metrics)
        return {
            "split": split,
            "ablation_epochs": ablation_epochs,
            "variants": variants,
            "deltas": deltas,
        }

    # Checkpoint evaluation-only ablation mode
    if baseline_weights is not None and Path(baseline_weights).exists():
        b_val = YOLO(str(baseline_weights)).val(
            data=str(resolved_full_yaml),
            split=split,
            imgsz=imgsz,
            batch=batch,
            workers=eff_workers,
            device=resolved_device,
        )
        b_metrics = extract_evaluation_metrics(b_val, dataset_summary=dataset_summary)
        variants.append(
            {
                "variant": "baseline_checkpoint",
                "status": "evaluated",
                "weights": str(baseline_weights),
                "split": split,
                **b_metrics,
            }
        )

    if augmented_weights is not None and Path(augmented_weights).exists():
        a_val = YOLO(str(augmented_weights)).val(
            data=str(resolved_full_yaml),
            split=split,
            imgsz=imgsz,
            batch=batch,
            workers=eff_workers,
            device=resolved_device,
        )
        a_metrics = extract_evaluation_metrics(a_val, dataset_summary=dataset_summary)
        variants.append(
            {
                "variant": "harmonized_drone_augmented_checkpoint",
                "status": "evaluated",
                "weights": str(augmented_weights),
                "split": split,
                **a_metrics,
            }
        )

    deltas = (
        compute_ablation_deltas(variants[0], variants[1])
        if len(variants) >= 2
        else {}
    )
    return {
        "split": split,
        "ablation_epochs": ablation_epochs,
        "note": (
            "Pass --ablation-epochs > 0 or --baseline-weights to train/compare an unaugmented "
            "baseline against the harmonized drone-augmented pipeline on the same test split."
            if len(variants) < 2
            else "Compared baseline vs. harmonized drone-augmented checkpoints on identical split."
        ),
        "variants": variants,
        "deltas": deltas,
    }


def save_benchmark_report(
    report: Dict[str, Any],
    output_path: Path = Path("backend/models/benchmark_report.json"),
) -> Path:
    """Persist structured benchmark report JSON to disk."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Benchmark report saved to {out}")
    return out
