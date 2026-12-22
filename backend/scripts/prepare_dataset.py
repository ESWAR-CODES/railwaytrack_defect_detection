"""CLI Tool for Railway Defect Dataset Harmonization, Merging, Splitting, and Drone Augmentation.

Phase 2: Dataset Preparation & Preprocessing Pipeline.

Adding real ``obstacle`` (class 3) and ``sleeper_misalignment`` (class 4) labels:
  Place YOLO-annotated images/labels (plus optional ``data.yaml``) inside
  ``backend/data/raw/dataset_c/`` (or pass ``--raw-c <path>``) and run this script.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to sys.path to allow absolute imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.engine.config_loader import load_classes_config
from backend.engine.dataset_pipeline import (
    DEFAULT_SPLIT_RATIOS,
    DatasetDownloadError,
    download_dataset_c_source,
    get_dataset_c_ingestion_guide,
    ingest_raw_sources,
    split_dataset,
    update_railway_dataset_yaml,
    write_processed_dataset,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(asctime)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("prepare_dataset")


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments for the dataset preparation script."""
    parser = argparse.ArgumentParser(
        description="Harmonize, merge, split, and augment railway defect datasets for YOLO training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--raw-a",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "data" / "raw" / "dataset_a"),
        help="Path to raw Dataset A root directory",
    )
    parser.add_argument(
        "--raw-b",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "data" / "raw" / "dataset_b"),
        help="Path to raw Dataset B root directory",
    )
    parser.add_argument(
        "--raw-c",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "data" / "raw" / "dataset_c"),
        help="Optional path to raw Dataset C folder or .zip archive (e.g. obstacle labels)",
    )
    parser.add_argument(
        "--raw-d",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "data" / "raw" / "dataset_d"),
        help="Optional path to raw Dataset D folder or .zip archive (e.g. dedicated sleeper_misalignment labels)",
    )
    parser.add_argument(
        "--roboflow-url",
        type=str,
        default=None,
        help="Optional Roboflow Universe/export URL to download & extract into Dataset C (requires ROBOFLOW_API_KEY unless direct ZIP)",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional Hugging Face dataset repo (<owner>/<name> or URL) to download into Dataset C",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "data" / "processed"),
        help="Output destination directory for harmonized YOLO dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for dataset shuffling and sampling",
    )
    parser.add_argument(
        "--augment-factor",
        type=float,
        default=0.2,
        help="Fraction of training samples to perturb with drone-vision augmentations",
    )
    parser.add_argument(
        "--dataset-yaml",
        type=str,
        default=str(PROJECT_ROOT / "backend" / "configs" / "railway_dataset.yaml"),
        help="Path to the Ultralytics YOLO railway_dataset.yaml configuration file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate the harmonization and splitting pipeline in-memory without modifying files on disk",
    )
    return parser.parse_args()


def main() -> int:
    """Execute the dataset preparation pipeline."""
    args = parse_arguments()

    print("\n" + "=" * 80)
    print(" AI-Based Multi-Defect Railway Monitoring and Severity Assessment")
    print(" Phase 2: Dataset Harmonization, Merging, Splitting & Drone Augmentation")
    print("=" * 80 + "\n")

    logger.info(f"Configuration: Seed={args.seed}, AugmentFactor={args.augment_factor}, DryRun={args.dry_run}")
    logger.info(f"Input Raw A: {args.raw_a}")
    logger.info(f"Input Raw B: {args.raw_b}")
    logger.info(f"Input Raw C (optional): {args.raw_c}")
    logger.info(f"Input Raw D (optional): {args.raw_d}")
    logger.info(f"Output Directory: {args.out_dir}")

    config = load_classes_config()

    # Optional remote download for Dataset C (--roboflow-url / --hf-repo)
    raw_c_source = Path(args.raw_c)
    if args.roboflow_url or args.hf_repo:
        if args.dry_run:
            logger.info(
                "Dry-run enabled: skipping remote network download "
                f"(roboflow_url={args.roboflow_url}, hf_repo={args.hf_repo})."
            )
        else:
            download_target = (
                raw_c_source.parent / raw_c_source.stem
                if raw_c_source.suffix.lower() == ".zip"
                else raw_c_source
            )
            try:
                raw_c_source = download_dataset_c_source(
                    target_dir=download_target,
                    roboflow_url=args.roboflow_url,
                    hf_repo=args.hf_repo,
                )
                logger.info(f"Downloaded/extracted Dataset C to: {raw_c_source}")
            except DatasetDownloadError as exc:
                logger.error(f"Dataset C download failed: {exc}")
                return 1

    # 1. Ingest and harmonize Dataset A, Dataset B, and optional Dataset C / Dataset D
    all_samples, source_stats = ingest_raw_sources(
        sources=[
            ("dataset_a", Path(args.raw_a), "dsa"),
            ("dataset_b", Path(args.raw_b), "dsb"),
            ("dataset_c", raw_c_source, "dsc"),
            ("dataset_d", Path(args.raw_d), "dsd"),
        ],
        config=config,
    )

    total_samples = len(all_samples)
    logger.info(f"Total merged raw samples: {total_samples}")

    if total_samples == 0:
        logger.warning("No samples were discovered in the raw directories. Exiting gracefully.")
        return 0

    # 2. Deterministic 70/20/10 Split
    logger.info("Splitting dataset into Train (70%), Val (20%), and Test (10%)...")
    splits = split_dataset(
        all_samples,
        train_ratio=DEFAULT_SPLIT_RATIOS["train"],
        val_ratio=DEFAULT_SPLIT_RATIOS["val"],
        test_ratio=DEFAULT_SPLIT_RATIOS["test"],
        seed=args.seed,
    )

    logger.info(
        f"Split breakdown: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}"
    )

    # 3. Write Processed Dataset & Apply Drone Augmentations
    logger.info("Writing processed samples and applying drone-vision augmentations...")
    report = write_processed_dataset(
        splits=splits,
        out_dir=Path(args.out_dir),
        config=config,
        augment_factor=args.augment_factor,
        seed=args.seed,
        dry_run=args.dry_run,
        source_stats=source_stats,
        split_ratios=DEFAULT_SPLIT_RATIOS,
    )

    # 4. Validate / Update railway_dataset.yaml
    yaml_path = Path(args.dataset_yaml)
    if yaml_path.exists() and not args.dry_run:
        update_railway_dataset_yaml(yaml_path, Path(args.out_dir), config=config)

    # 5. Print Execution Summary Table
    audit = report.get("label_mapping_summary", {})
    print("\n" + "=" * 80)
    print(" DATASET PREPARATION SUMMARY REPORT")
    print("=" * 80)
    print(f"Total Raw Images Ingested:   {total_samples}")
    print(f"Augmented Images Generated:  {report['augmented_sample_count']}")
    print(f"Total Processed Images:      {report['total_processed_images']}")
    print(f"Deterministic Seed:          {report['reproducibility']['seed']}")
    print(f"Label Audit Passed:          {audit.get('audit_passed', False)}")
    print("-" * 80)
    for src_name, st in source_stats.items():
        print(
            f"  * Source [{src_name:9s}]: status={st.get('status', 'unknown'):12s} "
            f"images={st.get('total_images_found', 0):5d} boxes={st.get('total_boxes_loaded', 0):5d}"
        )
    print("-" * 80)
    for split_name, split_data in report["split_counts"].items():
        print(
            f"  • Split [{split_name.upper():5s}]: {split_data['total_images']:5d} images "
            f"(Original: {split_data['original_images']}, Augmented: {split_data['augmented_images']})"
        )
        print("    Class Instances:")
        for cname, count in split_data["class_instances"].items():
            print(f"      - {cname:22s}: {count:5d}")
    print("-" * 80)
    dropped_total = sum(
        sum(s.get("dropped_unmapped_classes", {}).values()) for s in source_stats.values()
    )
    print(f"Total Unmapped/Non-Defect Labels Dropped: {dropped_total}")
    print(f"Images Dropped (All Boxes Unmapped):        {report.get('dropped_all_boxes_images', 0)}")
    print(f"Invalid/Malformed Annotations Skipped:    {report.get('malformed_lines_skipped', 0)}")
    print(f"Duplicate Stems Renamed:                  {report.get('duplicate_stems_renamed', 0)}")
    for src, st in source_stats.items():
        if st.get("dropped_unmapped_classes"):
            print(f"  [{src}]: {st['dropped_unmapped_classes']}")
    zero_test = report.get("zero_test_sample_classes", [])
    if zero_test:
        guide = get_dataset_c_ingestion_guide()
        print(f"Classes with 0 test samples (N/A): {', '.join(zero_test)}")
        print(f"To add missing classes, place YOLO data in '{guide['target_directory']}' and run:")
        print(f"  {guide['command']}")
    print("=" * 80 + "\n")

    logger.info("Phase 2 dataset preparation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
