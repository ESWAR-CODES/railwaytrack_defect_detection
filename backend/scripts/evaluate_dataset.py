"""CLI Tool to Evaluate a Trained YOLO Checkpoint on the Railway Dataset.

Evaluates a specified .pt checkpoint (default: backend/models/best.pt) on the
held-out test split (with automatic val fallback), saving overall metrics,
per-class metrics (with 0-sample classes marked 'N/A (0 test samples)'), and
top false-positive / low-confidence examples for error analysis.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.engine.dataset_evaluator import EvaluationConfig, evaluate_checkpoint
from backend.engine.yolo_trainer import get_default_workers

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("evaluate_dataset")


def parse_arguments() -> argparse.Namespace:
    """Parse CLI arguments for checkpoint evaluation and error analysis."""
    parser = argparse.ArgumentParser(
        description="Evaluate a YOLO .pt checkpoint on railway_dataset.yaml with per-class & error analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "models" / "best.pt"),
        help="Path to YOLO .pt checkpoint to evaluate",
    )
    parser.add_argument(
        "--dataset-yaml",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "configs" / "railway_dataset.yaml"),
        help="Path to Ultralytics dataset YAML",
    )
    parser.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
        help="Dataset split to evaluate (falls back to val if test is unavailable)",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Evaluation image resolution")
    parser.add_argument("--batch", type=int, default=4, help="Validation batch size")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', '0')")
    parser.add_argument(
        "--workers",
        type=int,
        default=get_default_workers(),
        help="DataLoader workers (defaults safely to 0 on Windows)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for error analysis")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold for TP/FP matching")
    parser.add_argument(
        "--max-error-examples",
        type=int,
        default=15,
        help="Maximum top false-positive / low-confidence examples to include in JSON",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "models" / "evaluation_report.json"),
        help="Destination JSON path for full evaluation & error analysis report",
    )
    parser.add_argument(
        "--compare-with",
        type=str,
        default=None,
        help="Optional prior JSON report path (e.g. evaluation_metrics.json) to print side-by-side comparison",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run evaluation formatter in dry-run mode")
    return parser.parse_args()


def _print_comparison_table(prior_path: Path, current_report: Dict[str, Any]) -> None:
    """Print a concise side-by-side table comparing prior vs. current metrics."""
    if not prior_path.exists():
        return
    prior_data = json.loads(prior_path.read_text(encoding="utf-8"))
    p_met = prior_data.get("metrics", {})
    c_met = current_report.get("metrics", {})

    print("\n" + "-" * 80)
    print(f" COMPARISON: Prior ({prior_path.name}) vs. Current ({current_report.get('evaluated_split')} split)")
    print("-" * 80)
    print(f"  {'Metric':24s} | {'Prior':>14s} | {'Current':>14s} | {'Delta':>12s}")
    print("-" * 80)
    for key in ("precision", "recall", "mAP50", "mAP50_95"):
        pv = p_met.get(key)
        cv = c_met.get(key)
        p_str = f"{pv:.4f}" if isinstance(pv, (int, float)) else "N/A"
        c_str = f"{cv:.4f}" if isinstance(cv, (int, float)) else "N/A"
        d_str = f"{(cv - pv):+.4f}" if isinstance(pv, (int, float)) and isinstance(cv, (int, float)) else "N/A"
        print(f"  {key:24s} | {p_str:>14s} | {c_str:>14s} | {d_str:>12s}")


def main() -> int:
    """Execute dataset evaluation and print metrics + error analysis summary."""
    args = parse_arguments()

    cfg = EvaluationConfig(
        weights_path=Path(args.weights),
        dataset_yaml=Path(args.dataset_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        max_error_examples=args.max_error_examples,
        output_path=Path(args.output),
        dry_run=args.dry_run,
    )
    report = evaluate_checkpoint(cfg)
    metrics = report.get("metrics", {})
    err = report.get("error_analysis", {})

    print("\n" + "=" * 80)
    print(" RAILWAY YOLO CHECKPOINT EVALUATION REPORT")
    print("=" * 80)
    print(f"Weights:         {report.get('weights_path')}")
    print(f"Evaluated Split: {report.get('evaluated_split')} | Device: {report.get('device')} | ImgSz: {report.get('imgsz')}")
    print(f"Report Saved:    {Path(args.output).resolve()}")
    print("-" * 80)
    print(f"  • Precision:      {metrics.get('precision', 0.0):.4f}")
    print(f"  • Recall:         {metrics.get('recall', 0.0):.4f}")
    print(f"  • mAP@0.50:       {metrics.get('mAP50', 0.0):.4f}")
    print(f"  • mAP@0.50:0.95:  {metrics.get('mAP50_95', 0.0):.4f}")
    print("-" * 80)
    print("Per-Class Evaluation (mAP@0.50:0.95):")
    for row in metrics.get("per_class_details", []):
        print(
            f"  - {row['Defect Class']:22s}: {row['mAP@50-95']:22s} "
            f"(train={row['Train Boxes']}, val={row['Val Boxes']}, test={row['Test Boxes']})"
        )
    print("-" * 80)
    print(
        f"Error Analysis (conf>={err.get('conf_threshold')}, IoU>={err.get('iou_threshold')}): "
        f"Images={err.get('total_images_analyzed', 0)}, GT={err.get('total_ground_truth_boxes', 0)}, "
        f"Preds={err.get('total_predictions', 0)}, TP={err.get('true_positives', 0)}, "
        f"FP={err.get('false_positives', 0)}, FN={err.get('false_negatives', 0)}"
    )
    if err.get("top_false_positives"):
        print("Top False Positives (highest confidence):")
        for fp in err["top_false_positives"][:5]:
            print(
                f"  * {fp['image']} | {fp['pred_class']} (conf={fp['confidence']}, "
                f"max_iou={fp['max_iou_same_class']}, type={fp['error_type']})"
            )
    if err.get("top_low_confidence_predictions"):
        print("Lowest-Confidence Predictions:")
        for lc in err["top_low_confidence_predictions"][:5]:
            print(
                f"  * {lc['image']} | {lc['pred_class']} (conf={lc['confidence']}, "
                f"matched_gt={lc['matched_gt']}, iou={lc['max_iou_same_class']})"
            )

    if args.compare_with:
        _print_comparison_table(Path(args.compare_with), report)

    print("=" * 80 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
