"""Dataset Evaluation & Error Analysis Engine for Railway YOLO Checkpoints.

Evaluates a trained YOLO checkpoint on a configured dataset split (default: ``test``
with automatic ``val`` fallback), exports overall and per-class metrics (explicitly
marking 0-sample classes as ``N/A (0 test samples)``), and computes false-positive and
low-confidence prediction summaries for error analysis.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import yaml

from backend.engine.yolo_trainer import (
    detect_best_device,
    extract_evaluation_metrics,
    get_default_workers,
    resolve_dataset_test_summary,
    resolve_dataset_yaml_for_ultralytics,
)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger("dataset_evaluator")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class EvaluationConfig:
    """Configuration for dataset evaluation and error analysis."""

    weights_path: Path = Path("backend/models/best.pt")
    dataset_yaml: Path = Path("backend/configs/railway_dataset.yaml")
    split: str = "test"
    imgsz: int = 640
    batch: int = 4
    device: str = "auto"
    workers: Optional[int] = None
    conf_threshold: float = 0.25
    iou_threshold: float = 0.50
    max_error_examples: int = 15
    output_path: Path = Path("backend/models/evaluation_report.json")
    dry_run: bool = False


def compute_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in box_b[:4]]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def yolo_norm_to_xyxy(
    cx: float,
    cy: float,
    w: float,
    h: float,
    img_w: int,
    img_h: int,
) -> List[float]:
    """Convert normalized YOLO [cx, cy, w, h] coordinates to pixel [x1, y1, x2, y2]."""
    x1 = (float(cx) - float(w) / 2.0) * img_w
    y1 = (float(cy) - float(h) / 2.0) * img_h
    x2 = (float(cx) + float(w) / 2.0) * img_w
    y2 = (float(cy) + float(h) / 2.0) * img_h
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def load_yolo_gt_boxes(
    label_path: Optional[Path],
    img_w: int,
    img_h: int,
) -> List[Dict[str, Any]]:
    """Read ground-truth YOLO boxes from a .txt file in pixel [x1, y1, x2, y2] format."""
    if label_path is None or not label_path.exists():
        return []

    gt_boxes: List[Dict[str, Any]] = []
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        gt_boxes.append(
            {
                "class_id": cid,
                "bbox_xyxy": yolo_norm_to_xyxy(cx, cy, bw, bh, img_w, img_h),
            }
        )
    return gt_boxes


def analyze_frame_predictions(
    image_name: str,
    predictions: Sequence[Dict[str, Any]],
    gt_boxes: Sequence[Dict[str, Any]],
    class_names: Dict[int, str],
    iou_threshold: float = 0.50,
) -> Dict[str, Any]:
    """Match predictions against ground truth for one frame and extract TP/FP/FN error records."""
    sorted_preds = sorted(predictions, key=lambda p: float(p.get("confidence", 0.0)), reverse=True)
    matched_gt_indices: set[int] = set()

    tp_count = 0
    fp_records: List[Dict[str, Any]] = []
    low_conf_records: List[Dict[str, Any]] = []

    for pred in sorted_preds:
        pred_cid = int(pred.get("class_id", -1))
        pred_cname = class_names.get(pred_cid, str(pred.get("class_name", f"class_{pred_cid}")))
        conf = round(float(pred.get("confidence", 0.0)), 4)
        pred_box = [round(float(v), 2) for v in pred.get("bbox_xyxy", [0.0, 0.0, 0.0, 0.0])]

        best_same_iou = 0.0
        best_same_idx = -1
        best_any_iou = 0.0
        best_any_cid: Optional[int] = None

        for gt_idx, gt in enumerate(gt_boxes):
            gt_cid = int(gt["class_id"])
            iou = compute_iou_xyxy(pred_box, gt["bbox_xyxy"])
            if iou > best_any_iou:
                best_any_iou = iou
                best_any_cid = gt_cid
            if gt_cid == pred_cid and gt_idx not in matched_gt_indices and iou > best_same_iou:
                best_same_iou = iou
                best_same_idx = gt_idx

        is_tp = best_same_idx >= 0 and best_same_iou >= iou_threshold
        if is_tp:
            matched_gt_indices.add(best_same_idx)
            tp_count += 1
        else:
            if best_any_iou >= iou_threshold and best_any_cid is not None and best_any_cid != pred_cid:
                err_type = "class_confusion"
            elif best_same_iou > 0.1 or best_any_iou > 0.1:
                err_type = "localization_or_duplicate"
            else:
                err_type = "background_false_positive"

            fp_records.append(
                {
                    "image": image_name,
                    "pred_class": pred_cname,
                    "confidence": conf,
                    "bbox_xyxy": pred_box,
                    "max_iou_same_class": round(best_same_iou, 4),
                    "max_iou_any_class": round(best_any_iou, 4),
                    "nearest_gt_class": class_names.get(best_any_cid, str(best_any_cid))
                    if best_any_cid is not None
                    else None,
                    "error_type": err_type,
                }
            )

        low_conf_records.append(
            {
                "image": image_name,
                "pred_class": pred_cname,
                "confidence": conf,
                "matched_gt": is_tp,
                "max_iou_same_class": round(best_same_iou, 4),
                "bbox_xyxy": pred_box,
            }
        )

    missed_gt_records: List[Dict[str, Any]] = []
    for gt_idx, gt in enumerate(gt_boxes):
        if gt_idx not in matched_gt_indices:
            gt_cid = int(gt["class_id"])
            missed_gt_records.append(
                {
                    "image": image_name,
                    "gt_class": class_names.get(gt_cid, f"class_{gt_cid}"),
                    "bbox_xyxy": [round(float(v), 2) for v in gt["bbox_xyxy"]],
                }
            )

    return {
        "true_positives": tp_count,
        "false_positives": len(fp_records),
        "false_negatives": len(missed_gt_records),
        "fp_records": fp_records,
        "low_conf_records": low_conf_records,
        "missed_gt_records": missed_gt_records,
    }


def _resolve_split_image_label_pairs(
    resolved_dataset_yaml: Path,
    split: str,
) -> List[Tuple[Path, Optional[Path]]]:
    """Locate image and paired YOLO label paths for a dataset split."""
    data = yaml.safe_load(resolved_dataset_yaml.read_text(encoding="utf-8")) or {}
    root = Path(data.get("path", "."))
    entry = data.get(split)
    if not entry:
        return []

    target = Path(entry)
    if not target.is_absolute():
        target = (root / target).resolve()

    image_paths: List[Path] = []
    if target.is_file() and target.suffix.lower() == ".txt":
        for ln in target.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = Path(ln.strip())
            if p.exists():
                image_paths.append(p)
    elif target.is_dir():
        image_paths = [
            p for p in sorted(target.rglob("*"))
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]

    pairs: List[Tuple[Path, Optional[Path]]] = []
    for img_p in image_paths:
        lbl_p: Optional[Path] = None
        parts = list(img_p.parts)
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            parts[idx] = "labels"
            cand = Path(*parts).with_suffix(".txt")
            if cand.exists():
                lbl_p = cand
        if lbl_p is None:
            cand2 = img_p.with_suffix(".txt")
            if cand2.exists():
                lbl_p = cand2
        pairs.append((img_p, lbl_p))
    return pairs


def run_error_analysis(
    model: Any,
    resolved_dataset_yaml: Path,
    split: str,
    class_names: Dict[int, str],
    imgsz: int = 640,
    batch: int = 4,
    device: str = "cpu",
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    max_error_examples: int = 15,
) -> Dict[str, Any]:
    """Run inference on split images and summarize top false positives and low-confidence examples."""
    pairs = _resolve_split_image_label_pairs(resolved_dataset_yaml, split)
    if not pairs:
        return {
            "split": split,
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "total_images_analyzed": 0,
            "total_ground_truth_boxes": 0,
            "total_predictions": 0,
            "true_positives": 0,
            "false_positives": 0,
            "false_negatives": 0,
            "top_false_positives": [],
            "top_low_confidence_predictions": [],
            "sample_missed_ground_truth": [],
        }

    all_fps: List[Dict[str, Any]] = []
    all_low_conf: List[Dict[str, Any]] = []
    all_missed: List[Dict[str, Any]] = []
    total_gt = 0
    total_preds = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0

    chunk_size = max(1, batch * 4)
    for start in range(0, len(pairs), chunk_size):
        chunk = pairs[start : start + chunk_size]
        img_sources = [str(p[0]) for p in chunk]
        pred_results = model.predict(
            source=img_sources,
            imgsz=imgsz,
            conf=conf_threshold,
            device=device,
            verbose=False,
        )

        for (img_path, lbl_path), pred_res in zip(chunk, pred_results):
            orig_shape = getattr(pred_res, "orig_shape", None)
            if orig_shape is not None:
                img_h, img_w = int(orig_shape[0]), int(orig_shape[1])
            else:
                mat = cv2.imread(str(img_path))
                img_h, img_w = (mat.shape[0], mat.shape[1]) if mat is not None else (imgsz, imgsz)

            gt_boxes = load_yolo_gt_boxes(lbl_path, img_w, img_h)
            total_gt += len(gt_boxes)

            preds: List[Dict[str, Any]] = []
            boxes = getattr(pred_res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_list = boxes.xyxy.cpu().tolist()
                conf_list = boxes.conf.cpu().tolist()
                cls_list = boxes.cls.cpu().tolist()
                for xyxy, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
                    preds.append(
                        {
                            "class_id": int(cls_val),
                            "confidence": float(conf_val),
                            "bbox_xyxy": [float(c) for c in xyxy],
                        }
                    )

            total_preds += len(preds)
            frame_stats = analyze_frame_predictions(
                image_name=img_path.name,
                predictions=preds,
                gt_boxes=gt_boxes,
                class_names=class_names,
                iou_threshold=iou_threshold,
            )
            total_tp += frame_stats["true_positives"]
            total_fp += frame_stats["false_positives"]
            total_fn += frame_stats["false_negatives"]
            all_fps.extend(frame_stats["fp_records"])
            all_low_conf.extend(frame_stats["low_conf_records"])
            all_missed.extend(frame_stats["missed_gt_records"])

    all_fps.sort(key=lambda r: r["confidence"], reverse=True)
    all_low_conf.sort(key=lambda r: r["confidence"])

    return {
        "split": split,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
        "total_images_analyzed": len(pairs),
        "total_ground_truth_boxes": total_gt,
        "total_predictions": total_preds,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "top_false_positives": all_fps[:max_error_examples],
        "top_low_confidence_predictions": all_low_conf[:max_error_examples],
        "sample_missed_ground_truth": all_missed[:max_error_examples],
    }


def evaluate_checkpoint(config: EvaluationConfig) -> Dict[str, Any]:
    """Evaluate a YOLO checkpoint against railway_dataset.yaml (test split with val fallback)."""
    eff_workers = get_default_workers() if config.workers is None else config.workers
    dataset_summary = resolve_dataset_test_summary(config.dataset_yaml)

    if config.dry_run:
        metrics: Dict[str, Any] = {
            "mAP50": 0.4100,
            "mAP50_95": 0.1850,
            "precision": 0.3650,
            "recall": 0.4400,
            "per_class_map": {
                "rail_crack": 0.2300,
                "missing_fastener": 0.2050,
                "rail_corrosion": 0.1200,
                "obstacle": "N/A (0 test samples)",
                "sleeper_misalignment": "N/A (0 test samples)",
            },
        }
        report = {
            "timestamp": datetime.now().isoformat(),
            "status": "dry_run_success",
            "weights_path": str(config.weights_path),
            "dataset_yaml": str(config.dataset_yaml),
            "evaluated_split": config.split,
            "device": "dry_run",
            "imgsz": config.imgsz,
            "batch": config.batch,
            "workers": eff_workers,
            "metrics": metrics,
            "error_analysis": {
                "split": config.split,
                "conf_threshold": config.conf_threshold,
                "iou_threshold": config.iou_threshold,
                "total_images_analyzed": 0,
                "total_ground_truth_boxes": 0,
                "total_predictions": 0,
                "true_positives": 0,
                "false_positives": 0,
                "false_negatives": 0,
                "top_false_positives": [],
                "top_low_confidence_predictions": [],
                "sample_missed_ground_truth": [],
            },
        }
        out = Path(config.output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    if YOLO is None:
        raise ImportError("Ultralytics is required for evaluation. Run `pip install ultralytics`.")

    weights_path = Path(config.weights_path).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at: {weights_path}")

    dataset_yaml = Path(config.dataset_yaml).resolve()
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found at: {dataset_yaml}")

    resolved_yaml = resolve_dataset_yaml_for_ultralytics(dataset_yaml)
    device = detect_best_device(config.device)
    model = YOLO(str(weights_path))

    # Determine evaluated split with val fallback
    evaluated_split = config.split
    pairs = _resolve_split_image_label_pairs(resolved_yaml, evaluated_split)
    if not pairs and evaluated_split != "val":
        logger.warning(f"Split '{evaluated_split}' has 0 images; falling back to 'val' split.")
        evaluated_split = "val"

    try:
        val_results = model.val(
            data=str(resolved_yaml),
            split=evaluated_split,
            imgsz=config.imgsz,
            batch=config.batch,
            workers=eff_workers,
            device=device,
        )
    except Exception as exc:
        if evaluated_split != "val":
            logger.warning(f"Evaluation on '{evaluated_split}' failed ({exc}); falling back to 'val'...")
            evaluated_split = "val"
            val_results = model.val(
                data=str(resolved_yaml),
                split="val",
                imgsz=config.imgsz,
                batch=config.batch,
                workers=eff_workers,
                device=device,
            )
        else:
            raise

    split_counts = (
        dataset_summary.get("split_counts", {}).get(evaluated_split, {}).get("class_instances")
        if dataset_summary
        else None
    )
    extracted_metrics = extract_evaluation_metrics(
        val_results,
        test_class_counts=split_counts,
        dataset_summary=dataset_summary,
    )

    class_names_raw = getattr(val_results, "names", None) or getattr(model, "names", {}) or {}
    class_names = {int(k): str(v) for k, v in class_names_raw.items()}

    error_analysis = run_error_analysis(
        model=model,
        resolved_dataset_yaml=resolved_yaml,
        split=evaluated_split,
        class_names=class_names,
        imgsz=config.imgsz,
        batch=config.batch,
        device=device,
        conf_threshold=config.conf_threshold,
        iou_threshold=config.iou_threshold,
        max_error_examples=config.max_error_examples,
    )

    report = {
        "timestamp": datetime.now().isoformat(),
        "status": "evaluated",
        "weights_path": str(weights_path),
        "dataset_yaml": str(dataset_yaml),
        "evaluated_split": evaluated_split,
        "device": device,
        "imgsz": config.imgsz,
        "batch": config.batch,
        "workers": eff_workers,
        "metrics": extracted_metrics,
        "error_analysis": error_analysis,
    }

    out = Path(config.output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"Evaluation report saved to {out}")
    return report
