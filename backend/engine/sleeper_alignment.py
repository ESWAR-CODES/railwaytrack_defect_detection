"""Geometric Sleeper Alignment Checker powered by single-class sleeper_localizer.pt.

Detects individual intact sleepers in top-down drone imagery and flags geometric
spacing or width/aspect anomalies relative to the frame median. Gracefully degrades
when sleeper_localizer.pt is absent.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("sleeper_alignment")

DEFAULT_LOCALIZER_PATH = Path(__file__).resolve().parent.parent / "models" / "sleeper_localizer.pt"


class SleeperAlignmentChecker:
    """Detect sleepers and flag inter-sleeper spacing / geometry anomalies."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        conf_threshold: float = 0.30,
        spacing_deviation_threshold: float = 0.40,
        aspect_deviation_threshold: float = 0.35,
        min_sleepers: int = 3,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_LOCALIZER_PATH
        self.conf_threshold = float(conf_threshold)
        self.spacing_deviation_threshold = float(spacing_deviation_threshold)
        self.aspect_deviation_threshold = float(aspect_deviation_threshold)
        self.min_sleepers = int(min_sleepers)
        self.model: Any = None
        self._load_error: Optional[str] = None
        self._load_model()

    def _load_model(self) -> None:
        if not self.weights_path.exists():
            self._load_error = f"Weights not found at {self.weights_path}"
            return
        try:
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights_path))
            logger.info(f"Loaded sleeper localizer weights from {self.weights_path}")
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning(f"Failed to load sleeper localizer: {exc}")

    @property
    def is_available(self) -> bool:
        return self.model is not None

    @staticmethod
    def _cluster_tracks_by_x(boxes: List[Dict[str, Any]], img_w: int) -> List[List[Dict[str, Any]]]:
        """Group detected sleepers into vertical track columns by x-center proximity."""
        if not boxes:
            return []
        sorted_boxes = sorted(boxes, key=lambda b: b["cx"])
        col_gap = max(25.0, img_w * 0.22)
        columns: List[List[Dict[str, Any]]] = []
        for b in sorted_boxes:
            placed = False
            for col in columns:
                mean_x = sum(item["cx"] for item in col) / len(col)
                if abs(b["cx"] - mean_x) <= col_gap:
                    col.append(b)
                    placed = True
                    break
            if not placed:
                columns.append([b])
        return columns

    def analyze_boxes(
        self,
        boxes: List[Dict[str, Any]],
        img_w: int,
        img_h: int,
    ) -> Dict[str, Any]:
        """Analyze sleeper bounding boxes geometrically for spacing/aspect anomalies."""
        sleepers_detected = len(boxes)
        if sleepers_detected < self.min_sleepers:
            return {
                "available": self.is_available,
                "sleepers_detected": sleepers_detected,
                "misaligned_count": 0,
                "spacing_cv": 0.0,
                "median_spacing_px": 0.0,
                "status": "insufficient_sleepers",
                "method": "geometric_inter_sleeper_spacing_and_aspect_consistency",
                "anomalies": [],
            }

        # Compute median aspect ratio and width across frame
        aspects = [b["w"] / max(1.0, b["h"]) for b in boxes]
        med_aspect = float(np.median(aspects))

        columns = self._cluster_tracks_by_x(boxes, img_w)
        all_spacings: List[float] = []
        anomalies: List[Dict[str, Any]] = []
        flagged_indices: set[int] = set()

        for col_idx, col in enumerate(columns):
            if len(col) < 2:
                continue
            col_sorted = sorted(col, key=lambda b: b["cy"])
            col_spacings = [
                col_sorted[i + 1]["cy"] - col_sorted[i]["cy"]
                for i in range(len(col_sorted) - 1)
                if col_sorted[i + 1]["cy"] - col_sorted[i]["cy"] > 2.0
            ]
            if not col_spacings:
                continue
            med_sp = float(np.median(col_spacings))
            all_spacings.extend(col_spacings)

            for i in range(len(col_sorted) - 1):
                sp = col_sorted[i + 1]["cy"] - col_sorted[i]["cy"]
                if med_sp <= 1e-6:
                    continue
                rel_dev = abs(sp - med_sp) / med_sp
                if rel_dev > self.spacing_deviation_threshold:
                    b_curr = col_sorted[i]
                    b_next = col_sorted[i + 1]
                    reason = "wide_gap" if sp > med_sp else "compressed_spacing"
                    anomalies.append(
                        {
                            "type": reason,
                            "track_column": col_idx,
                            "bbox_xyxy": [round(c, 2) for c in b_curr["xyxy"]],
                            "spacing_px": round(sp, 2),
                            "median_spacing_px": round(med_sp, 2),
                            "deviation_ratio": round(rel_dev, 4),
                            "related_next_center": [round(b_next["cx"], 1), round(b_next["cy"], 1)],
                        }
                    )
                    flagged_indices.add(b_curr["idx"])

        # Check aspect / orientation distortion relative to median
        for b in boxes:
            ar = b["w"] / max(1.0, b["h"])
            if med_aspect > 1e-6:
                ar_dev = abs(ar - med_aspect) / med_aspect
                if ar_dev > self.aspect_deviation_threshold and b["idx"] not in flagged_indices:
                    anomalies.append(
                        {
                            "type": "aspect_orientation_deviation",
                            "track_column": None,
                            "bbox_xyxy": [round(c, 2) for c in b["xyxy"]],
                            "aspect_ratio": round(ar, 3),
                            "median_aspect_ratio": round(med_aspect, 3),
                            "deviation_ratio": round(ar_dev, 4),
                        }
                    )
                    flagged_indices.add(b["idx"])

        if all_spacings:
            mean_sp = float(np.mean(all_spacings))
            std_sp = float(np.std(all_spacings))
            med_spacing_global = float(np.median(all_spacings))
            spacing_cv = round(std_sp / mean_sp, 4) if mean_sp > 1e-6 else 0.0
        else:
            med_spacing_global = 0.0
            spacing_cv = 0.0

        misaligned_count = len(flagged_indices)
        status = "anomaly_detected" if misaligned_count > 0 else "aligned"

        return {
            "available": self.is_available,
            "sleepers_detected": sleepers_detected,
            "misaligned_count": misaligned_count,
            "spacing_cv": spacing_cv,
            "median_spacing_px": round(med_spacing_global, 2),
            "status": status,
            "method": "geometric_inter_sleeper_spacing_and_aspect_consistency",
            "anomalies": anomalies,
        }

    def check_image(
        self,
        image_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        draw_overlay: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
        """Run sleeper_localizer.pt on a BGR image and evaluate alignment."""
        if not self.is_available:
            return (
                {
                    "available": False,
                    "sleepers_detected": 0,
                    "misaligned_count": 0,
                    "spacing_cv": 0.0,
                    "median_spacing_px": 0.0,
                    "status": "unavailable",
                    "method": "geometric_inter_sleeper_spacing_and_aspect_consistency",
                    "anomalies": [],
                    "message": self._load_error or "Sleeper localizer weights not loaded.",
                },
                image_bgr.copy() if draw_overlay else None,
            )

        img_h, img_w = image_bgr.shape[:2]
        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        results = self.model.predict(source=image_bgr, conf=conf, imgsz=384, verbose=False)
        boxes_out: List[Dict[str, Any]] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            xyxy_arr = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for idx, (coords, score) in enumerate(zip(xyxy_arr, confs)):
                x1, y1, x2, y2 = map(float, coords)
                w = max(1.0, x2 - x1)
                h = max(1.0, y2 - y1)
                boxes_out.append(
                    {
                        "idx": idx,
                        "xyxy": [x1, y1, x2, y2],
                        "cx": (x1 + x2) / 2.0,
                        "cy": (y1 + y2) / 2.0,
                        "w": w,
                        "h": h,
                        "conf": float(score),
                    }
                )

        summary = self.analyze_boxes(boxes_out, img_w=img_w, img_h=img_h)
        overlay = None
        if draw_overlay:
            overlay = image_bgr.copy()
            flagged_boxes = {tuple(a["bbox_xyxy"]) for a in summary["anomalies"]}
            for b in boxes_out:
                x1, y1, x2, y2 = map(int, b["xyxy"])
                is_anom = tuple(round(c, 2) for c in b["xyxy"]) in flagged_boxes
                color = (0, 0, 255) if is_anom else (255, 180, 0)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2 if is_anom else 1)
            badge = (
                f"Sleepers={summary['sleepers_detected']} | "
                f"Flagged={summary['misaligned_count']} | CV={summary['spacing_cv']:.3f}"
            )
            cv2.rectangle(overlay, (8, 8), (360, 34), (0, 0, 0), -1)
            cv2.putText(overlay, badge, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return summary, overlay
