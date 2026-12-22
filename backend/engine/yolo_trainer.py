"""Ultralytics YOLO Training, Evaluation, and Checkpoint Export Engine.

Phase 3: YOLO Model Training & Performance Validation.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import shutil
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import yaml

from backend.engine.evaluation_formatter import (
    format_per_class_evaluation,
    load_dataset_summary,
)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger("yolo_trainer")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def get_default_workers() -> int:
    """Return a platform-safe default DataLoader worker count (0 on Windows, 4 on POSIX)."""
    if sys.platform.startswith("win") or os.name == "nt":
        return 0
    return 4


@dataclass
class YoloTrainConfig:
    """Hyperparameter and training configuration for YOLO railway model."""
    model_name: str = "yolo11n.pt"
    dataset_yaml: Path = Path("backend/configs/railway_dataset.yaml")
    epochs: int = 50
    batch: int = 16
    imgsz: int = 640
    device: str = "auto"
    workers: int = field(default_factory=get_default_workers)
    project: Path = Path("backend/runs")
    name: str = "railway_yolo"
    models_dir: Path = Path("backend/models")
    fraction: float = 1.0
    seed: int = 42
    deterministic: bool = True
    dry_run: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to serializable dictionary."""
        d = asdict(self)
        d["dataset_yaml"] = str(self.dataset_yaml)
        d["project"] = str(self.project)
        d["models_dir"] = str(self.models_dir)
        return d


def resolve_dataset_yaml_for_ultralytics(dataset_yaml_path: Path) -> Path:
    """Read dataset YAML and ensure the root dataset path is resolved to an absolute directory.
    
    This preserves the relative '../data/processed' in the original configuration while
    ensuring Ultralytics check_det_dataset works reliably across any execution working directory.
    """
    dataset_yaml_path = Path(dataset_yaml_path).resolve()
    with open(dataset_yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    raw_path = data.get("path", "")
    resolved_dir = (dataset_yaml_path.parent / raw_path).resolve()

    # Check if images directory exists under resolved path
    if not (resolved_dir / "images").exists():
        fallback_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
        if (fallback_dir / "images").exists():
            resolved_dir = fallback_dir

    data["path"] = str(resolved_dir).replace("\\", "/")

    resolved_yaml = dataset_yaml_path.parent / "resolved_railway_dataset.yaml"
    with open(resolved_yaml, "w", encoding="utf-8") as f:
        yaml.dump(data, f, sort_keys=False)

    return resolved_yaml


def detect_best_device(requested_device: str = "auto") -> str:
    """Determine the optimal compute device (CUDA GPU if available, else CPU)."""
    if requested_device != "auto":
        return requested_device

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"CUDA GPU detected: {gpu_name}. Selecting device='0'.")
        return "0"
    else:
        logger.info("No CUDA device detected. Selecting device='cpu'.")
        return "cpu"


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert numeric string/scalar to rounded float safely."""
    try:
        return round(float(value), 5)
    except (TypeError, ValueError):
        return default


def summarize_training_history(results_csv_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Parse Ultralytics results.csv into an epoch loss and mAP progression summary."""
    csv_path = Path(results_csv_path)
    if not csv_path.exists():
        return None

    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = [{k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k} for row in reader]
    except Exception as e:
        logger.warning(f"Failed to parse training history CSV at {csv_path}: {e}")
        return None

    if not rows:
        return None

    progression: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        epoch_num = int(float(row.get("epoch", idx)))
        progression.append(
            {
                "epoch": epoch_num,
                "time_sec": _safe_float(row.get("time", 0.0)),
                "train_box_loss": _safe_float(row.get("train/box_loss", 0.0)),
                "train_cls_loss": _safe_float(row.get("train/cls_loss", 0.0)),
                "train_dfl_loss": _safe_float(row.get("train/dfl_loss", 0.0)),
                "val_box_loss": _safe_float(row.get("val/box_loss", 0.0)),
                "val_cls_loss": _safe_float(row.get("val/cls_loss", 0.0)),
                "val_dfl_loss": _safe_float(row.get("val/dfl_loss", 0.0)),
                "precision": _safe_float(row.get("metrics/precision(B)", 0.0)),
                "recall": _safe_float(row.get("metrics/recall(B)", 0.0)),
                "mAP50": _safe_float(row.get("metrics/mAP50(B)", 0.0)),
                "mAP50_95": _safe_float(row.get("metrics/mAP50-95(B)", 0.0)),
            }
        )

    best_map50_row = max(progression, key=lambda r: r["mAP50"])
    best_map50_95_row = max(progression, key=lambda r: r["mAP50_95"])

    return {
        "results_csv_path": str(csv_path),
        "epochs_completed": len(progression),
        "total_training_time_sec": round(progression[-1]["time_sec"], 2),
        "best_epoch_by_map50": {
            "epoch": best_map50_row["epoch"],
            "mAP50": best_map50_row["mAP50"],
            "mAP50_95": best_map50_row["mAP50_95"],
        },
        "best_epoch_by_map50_95": {
            "epoch": best_map50_95_row["epoch"],
            "mAP50": best_map50_95_row["mAP50"],
            "mAP50_95": best_map50_95_row["mAP50_95"],
        },
        "initial_epoch": progression[0],
        "final_epoch": progression[-1],
        "epoch_progression": progression,
    }


def resolve_dataset_test_summary(
    dataset_yaml_path: Optional[Union[str, Path]] = None,
) -> Optional[Dict[str, Any]]:
    """Load dataset_report.json (or count test labels on disk) for the configured dataset YAML."""
    if dataset_yaml_path is None:
        return None

    yaml_path = Path(dataset_yaml_path)
    if not yaml_path.exists():
        return None

    try:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return None

    raw_path = data.get("path", "")
    dataset_root = Path(raw_path)
    if not dataset_root.is_absolute():
        dataset_root = (yaml_path.parent / raw_path).resolve()

    report_path = dataset_root / "dataset_report.json"
    if report_path.exists():
        return load_dataset_summary(report_path)

    # Fallback: count label boxes directly under test split if report JSON is absent
    names = data.get("names", {})
    if isinstance(names, list):
        names_dict = {idx: str(n) for idx, n in enumerate(names)}
    elif isinstance(names, dict):
        names_dict = {int(k): str(v) for k, v in names.items()}
    else:
        names_dict = {}

    if not names_dict:
        return None

    split_counts: Dict[str, Any] = {}
    for split_key in ("train", "val", "test"):
        rel_img_dir = data.get(split_key, f"images/{split_key}")
        img_dir = (dataset_root / rel_img_dir).resolve()
        lbl_dir = img_dir.parent.parent / "labels" / img_dir.name
        if not lbl_dir.exists():
            lbl_dir = dataset_root / "labels" / split_key
        counts = {cname: 0 for cname in names_dict.values()}
        orig_imgs = len(list(img_dir.glob("*"))) if img_dir.exists() else 0
        if lbl_dir.exists():
            for lbl_file in lbl_dir.glob("*.txt"):
                for ln in lbl_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = ln.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        cid = int(parts[0])
                    except ValueError:
                        continue
                    cname = names_dict.get(cid)
                    if cname:
                        counts[cname] = counts.get(cname, 0) + 1
        split_counts[split_key] = {
            "original_images": orig_imgs,
            "augmented_images": 0,
            "total_images": orig_imgs,
            "class_instances": counts,
        }

    return {
        "total_processed_images": sum(split_counts[s]["total_images"] for s in ("train", "val", "test")),
        "original_images": sum(split_counts[s]["original_images"] for s in ("train", "val", "test")),
        "augmented_sample_count": 0,
        "split_counts": split_counts,
    }


def extract_evaluation_metrics(
    val_results: Any,
    test_class_counts: Optional[Dict[str, int]] = None,
    dataset_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Safely extract mAP50, mAP50-95, precision, recall, and per-class metrics from Ultralytics val results.

    When ``test_class_counts`` or ``dataset_summary`` indicates 0 test samples for a class,
    its entry in ``per_class_map`` is marked ``'N/A (0 test samples)'`` rather than copying
    the overall mean mAP.
    """
    box = getattr(val_results, "box", None)
    results_dict = getattr(val_results, "results_dict", {})

    # Extract primary metrics with fallback across Ultralytics versions
    map50 = getattr(box, "map50", None)
    if map50 is None:
        map50 = results_dict.get("metrics/mAP50(B)", 0.0)

    map50_95 = getattr(box, "map", None)
    if map50_95 is None:
        map50_95 = results_dict.get("metrics/mAP50-95(B)", 0.0)

    mp = getattr(box, "mp", None)
    if mp is None:
        mp = results_dict.get("metrics/precision(B)", 0.0)

    mr = getattr(box, "mr", None)
    if mr is None:
        mr = results_dict.get("metrics/recall(B)", 0.0)

    effective_test_counts = test_class_counts
    if effective_test_counts is None and dataset_summary is not None:
        effective_test_counts = (
            dataset_summary.get("split_counts", {})
            .get("test", {})
            .get("class_instances")
        )

    # Class-wise mAP50-95 if available
    class_names = getattr(val_results, "names", {}) or {}
    class_maps = getattr(box, "maps", None)
    per_class: Dict[str, Union[float, str]] = {}
    if class_maps is not None and hasattr(class_maps, "__len__"):
        for idx, score in enumerate(class_maps):
            cname = class_names.get(idx, f"class_{idx}")
            if effective_test_counts is not None and int(effective_test_counts.get(cname, 0)) <= 0:
                per_class[cname] = "N/A (0 test samples)"
            else:
                per_class[cname] = round(float(score), 4)

    extracted: Dict[str, Any] = {
        "mAP50": round(float(map50), 4),
        "mAP50_95": round(float(map50_95), 4),
        "precision": round(float(mp), 4),
        "recall": round(float(mr), 4),
        "per_class_map": per_class,
    }

    if dataset_summary is not None and per_class:
        extracted["per_class_details"] = format_per_class_evaluation(
            {"metrics": extracted}, dataset_summary=dataset_summary
        )

    return extracted


def train_railway_model(config: YoloTrainConfig) -> Dict[str, Any]:
    """Train YOLO model on the railway dataset, evaluate on test split, and export best.pt."""
    models_dir = Path(config.models_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = models_dir / "evaluation_metrics.json"

    # 1. Handle Dry-Run Simulation Mode
    if config.dry_run:
        logger.info("Executing YOLO trainer in DRY-RUN mode.")
        mock_best_pt = models_dir / "best.pt"
        if not mock_best_pt.exists():
            mock_best_pt.write_text("# MOCK YOLO WEIGHTS FOR TESTING\n", encoding="utf-8")

        mock_last_pt = models_dir / "last.pt"
        if not mock_last_pt.exists():
            mock_last_pt.write_text("# MOCK YOLO LAST WEIGHTS FOR TESTING\n", encoding="utf-8")

        dataset_summary = resolve_dataset_test_summary(config.dataset_yaml)
        mock_metrics: Dict[str, Any] = {
            "mAP50": 0.8950,
            "mAP50_95": 0.7420,
            "precision": 0.8710,
            "recall": 0.8430,
            "per_class_map": {
                "rail_crack": 0.8850,
                "missing_fastener": 0.9120,
                "rail_corrosion": 0.8880,
                "obstacle": "N/A (0 test samples)",
                "sleeper_misalignment": "N/A (0 test samples)",
            },
        }
        if dataset_summary is not None:
            mock_metrics["per_class_details"] = format_per_class_evaluation(
                {"metrics": mock_metrics}, dataset_summary=dataset_summary
            )

        mock_report = {
            "timestamp": datetime.now().isoformat(),
            "status": "dry_run_success",
            "model_path": str(mock_best_pt),
            "last_model_path": str(mock_last_pt),
            "device": "dry_run",
            "epochs": config.epochs,
            "imgsz": config.imgsz,
            "batch": config.batch,
            "workers": config.workers,
            "seed": config.seed,
            "deterministic": config.deterministic,
            "evaluation_split": "dry_run",
            "results_csv": None,
            "training_history": None,
            "training_parameters": config.to_dict(),
            "metrics": mock_metrics,
        }

        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(mock_report, f, indent=2)
        logger.info(f"Mock evaluation metrics saved to {metrics_file}")
        return mock_report

    if YOLO is None:
        raise ImportError("Ultralytics is required for model training. Run `pip install ultralytics`.")

    device = detect_best_device(config.device)
    dataset_yaml = Path(config.dataset_yaml).resolve()

    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML config not found at: {dataset_yaml}")

    resolved_dataset_yaml = resolve_dataset_yaml_for_ultralytics(dataset_yaml)
    dataset_summary = resolve_dataset_test_summary(resolved_dataset_yaml)

    logger.info(f"Initializing YOLO model: {config.model_name}")
    model = YOLO(config.model_name)

    project_dir = Path(config.project).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    # 2. Execute Training
    logger.info(
        f"Starting YOLO training for {config.epochs} epochs, imgsz={config.imgsz}, "
        f"batch={config.batch}, workers={config.workers}, device={device}, "
        f"deterministic={config.deterministic}, fraction={config.fraction}"
    )

    train_results = model.train(
        data=str(resolved_dataset_yaml),
        epochs=config.epochs,
        batch=config.batch,
        imgsz=config.imgsz,
        device=device,
        workers=config.workers,
        project=str(project_dir),
        name=config.name,
        fraction=config.fraction,
        seed=config.seed,
        deterministic=config.deterministic,
        exist_ok=True,
        verbose=True,
    )

    # 3. Locate & Copy Checkpoint Artifacts and Training History
    run_dir = project_dir / config.name
    weights_dir = run_dir / "weights"
    best_pt_source = weights_dir / "best.pt"
    last_pt_source = weights_dir / "last.pt"
    results_csv_path = run_dir / "results.csv"

    dest_best_pt = models_dir / "best.pt"
    dest_last_pt = models_dir / "last.pt"

    if best_pt_source.exists():
        shutil.copy2(best_pt_source, dest_best_pt)
        logger.info(f"Copied best model checkpoint to: {dest_best_pt}")
    else:
        # Fallback to model weights in memory
        try:
            model.save(str(dest_best_pt))
        except Exception as e:
            logger.warning(f"Could not save best.pt: {e}")

    if last_pt_source.exists():
        shutil.copy2(last_pt_source, dest_last_pt)
        logger.info(f"Copied last model checkpoint to: {dest_last_pt}")

    training_history = summarize_training_history(results_csv_path)

    # 4. Evaluate Best Checkpoint on Test Split
    logger.info("Evaluating best checkpoint on test split...")
    eval_model = YOLO(str(dest_best_pt)) if dest_best_pt.exists() else model
    eval_split = "test"
    try:
        val_results = eval_model.val(
            data=str(resolved_dataset_yaml),
            split="test",
            imgsz=config.imgsz,
            batch=config.batch,
            workers=config.workers,
            device=device,
        )
        extracted_metrics = extract_evaluation_metrics(
            val_results, dataset_summary=dataset_summary
        )
    except Exception as e:
        logger.warning(f"Test split validation encountered an issue ({e}). Falling back to val split...")
        eval_split = "val"
        try:
            val_results = eval_model.val(
                data=str(resolved_dataset_yaml),
                split="val",
                imgsz=config.imgsz,
                batch=config.batch,
                workers=config.workers,
                device=device,
            )
            extracted_metrics = extract_evaluation_metrics(
                val_results, dataset_summary=dataset_summary
            )
        except Exception as e2:
            logger.error(f"Validation failed: {e2}")
            extracted_metrics = {"mAP50": 0.0, "mAP50_95": 0.0, "precision": 0.0, "recall": 0.0}

    # 5. Write Structured Evaluation Report
    report = {
        "timestamp": datetime.now().isoformat(),
        "status": "trained_and_evaluated",
        "model_path": str(dest_best_pt),
        "last_model_path": str(dest_last_pt) if dest_last_pt.exists() else None,
        "device": device,
        "epochs": config.epochs,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "workers": config.workers,
        "seed": config.seed,
        "deterministic": config.deterministic,
        "evaluation_split": eval_split,
        "results_csv": str(results_csv_path) if results_csv_path.exists() else None,
        "training_history": training_history,
        "training_parameters": config.to_dict(),
        "metrics": extracted_metrics,
    }

    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Evaluation metrics report written to: {metrics_file}")

    return report
