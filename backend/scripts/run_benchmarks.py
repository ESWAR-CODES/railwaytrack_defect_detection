"""CLI Tool for Railway YOLO Model Comparison, Ablation Studies, and Latency Benchmarking.

Supports:
  - Baseline comparison across candidate models (e.g. yolov8n.pt, yolo11n.pt, yolo11s.pt)
  - Ablation runs (unaugmented baseline vs. harmonized + drone-augmented pipeline)
  - Inference latency benchmarking (warm-up, timed iterations, preprocess/inference/postprocess ms & FPS)
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.engine.benchmark_runner import (
    LatencyBenchmarkConfig,
    benchmark_model_latency,
    run_ablation_study,
    run_baseline_comparison,
    save_benchmark_report,
)
from backend.engine.yolo_trainer import detect_best_device, get_default_workers

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_benchmarks")


def parse_arguments() -> argparse.Namespace:
    """Parse CLI arguments for benchmarking, model comparison, and ablation runs."""
    parser = argparse.ArgumentParser(
        description="Run baseline model comparison, ablation studies, and latency benchmarks for Railway YOLO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["all", "compare", "ablation", "latency"],
        default="all",
        help="Benchmark suite mode to execute",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[str(PROJECT_ROOT / "backend" / "models" / "best.pt")],
        help="Model weights/names for baseline comparison (e.g. yolov8n.pt yolo11n.pt yolo11s.pt)",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "models" / "best.pt"),
        help="Target checkpoint path for standalone latency benchmark",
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
        help="Dataset split for evaluation and ablation comparisons",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference/evaluation image size")
    parser.add_argument("--batch", type=int, default=4, help="Batch size for evaluation/training")
    parser.add_argument("--latency-batch", type=int, default=1, help="Batch size for latency benchmark")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', '0')")
    parser.add_argument(
        "--workers",
        type=int,
        default=get_default_workers(),
        help="DataLoader worker processes (defaults safely to 2 on Windows)",
    )
    parser.add_argument("--warmup-iters", type=int, default=10, help="Warm-up iterations before timing")
    parser.add_argument("--timed-iters", type=int, default=50, help="Timed iterations for latency benchmark")
    parser.add_argument(
        "--train-epochs",
        type=int,
        default=0,
        help="Optional training epochs per model during baseline comparison (0 = evaluate-only)",
    )
    parser.add_argument(
        "--ablation-epochs",
        type=int,
        default=0,
        help="Optional training epochs for ablation study (0 = checkpoint evaluation-only)",
    )
    parser.add_argument(
        "--ablation-base-model",
        type=str,
        default="yolo11n.pt",
        help="Base YOLO architecture for training-based ablation runs",
    )
    parser.add_argument(
        "--baseline-weights",
        type=str,
        default=None,
        help="Optional pre-trained unaugmented baseline checkpoint for ablation evaluation",
    )
    parser.add_argument(
        "--augmented-weights",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "models" / "best.pt"),
        help="Harmonized + drone-augmented checkpoint for ablation evaluation",
    )
    parser.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Dataset fraction if running training-based comparison/ablation",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "models" / "benchmark_report.json"),
        help="Output path for benchmark_report.json",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate benchmarks without GPU/model training overhead",
    )
    return parser.parse_args()


def main() -> int:
    """Execute requested benchmark modes and save benchmark_report.json."""
    args = parse_arguments()
    resolved_device = "dry_run" if args.dry_run else detect_best_device(args.device)

    report: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "mode": args.mode,
        "device": resolved_device,
        "dataset_yaml": str(args.dataset_yaml),
        "split": args.split,
        "seed": args.seed,
        "dry_run": args.dry_run,
    }

    if args.mode in ("all", "compare"):
        logger.info(f"Running baseline comparison for models={args.models} on split='{args.split}'...")
        report["baseline_comparison"] = run_baseline_comparison(
            models=args.models,
            dataset_yaml=Path(args.dataset_yaml),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=resolved_device,
            workers=args.workers,
            train_epochs=args.train_epochs,
            fraction=args.fraction,
            seed=args.seed,
            warmup_iters=args.warmup_iters,
            timed_iters=args.timed_iters,
            dry_run=args.dry_run,
        )

    if args.mode in ("all", "ablation"):
        logger.info(f"Running ablation study on split='{args.split}'...")
        report["ablation_study"] = run_ablation_study(
            dataset_yaml=Path(args.dataset_yaml),
            split=args.split,
            base_model=args.ablation_base_model,
            baseline_weights=Path(args.baseline_weights) if args.baseline_weights else None,
            augmented_weights=Path(args.augmented_weights) if args.augmented_weights else None,
            ablation_epochs=args.ablation_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=resolved_device,
            workers=args.workers,
            fraction=args.fraction,
            seed=args.seed,
            dry_run=args.dry_run,
        )

    if args.mode in ("all", "latency"):
        logger.info(
            f"Running latency benchmark on {args.model_path} "
            f"(imgsz={args.imgsz}, batch={args.latency_batch}, warmup={args.warmup_iters}, timed={args.timed_iters})..."
        )
        report["latency_benchmark"] = benchmark_model_latency(
            LatencyBenchmarkConfig(
                model_path=Path(args.model_path),
                imgsz=args.imgsz,
                batch_size=args.latency_batch,
                device=resolved_device,
                warmup_iters=args.warmup_iters,
                timed_iters=args.timed_iters,
                sample_dir=PROJECT_ROOT / "backend" / "data" / "demo_samples",
                dry_run=args.dry_run,
            )
        )

    out_path = save_benchmark_report(report, output_path=Path(args.output))

    print("\n" + "=" * 80)
    print(" RAILWAY YOLO BENCHMARK & EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Report Saved: {out_path}")
    print(f"Device:       {resolved_device} | Split: {args.split}")
    if "baseline_comparison" in report:
        print("-" * 80)
        print("Baseline Comparison:")
        for row in report["baseline_comparison"]:
            lat = row.get("latency", {})
            print(
                f"  • {row['model_name']} [{row['status']}]: "
                f"mAP50={row.get('mAP50', 'N/A')}, mAP50-95={row.get('mAP50_95', 'N/A')}, "
                f"P={row.get('precision', 'N/A')}, R={row.get('recall', 'N/A')}, "
                f"FPS={lat.get('fps', 'N/A')}"
            )
    if "latency_benchmark" in report:
        lb = report["latency_benchmark"]
        print("-" * 80)
        print(
            f"Latency Benchmark (imgsz={lb['imgsz']}, batch={lb['batch_size']}, "
            f"warmup={lb['warmup_iters']}, timed={lb['timed_iters']}):"
        )
        print(
            f"  • preprocess={lb['preprocess_ms']} ms | inference={lb['inference_ms']} ms | "
            f"postprocess={lb['postprocess_ms']} ms | total={lb['total_pipeline_ms_per_image']} ms/img | "
            f"wall={lb['wall_clock_ms_per_image']} ms/img | {lb['fps']} FPS"
        )
    print("=" * 80 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
