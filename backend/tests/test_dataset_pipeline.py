"""Unit and Integration Tests for Railway Defect Dataset Harmonization, Merging, Splitting & Drone Augmentation.

Mohan Babu University - Dept. of CSE (AI & ML) - Team B6-B3.
Phase 2: Test Suite.
"""

import json
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pytest
import yaml

from backend.engine.config_loader import ClassesConfig, load_classes_config
from backend.engine.dataset_pipeline import (
    DEFAULT_SPLIT_RATIOS,
    DRONE_AUGMENTATION_SPEC,
    BBox,
    DatasetDownloadError,
    SampleItem,
    audit_label_mappings,
    augment_sample,
    clamp_and_validate_bbox,
    create_drone_augmentation_pipeline,
    download_dataset_c_source,
    download_from_hf_repo,
    download_from_roboflow_url,
    find_dataset_root,
    find_image_label_pairs,
    get_dataset_c_ingestion_guide,
    ingest_raw_sources,
    load_and_harmonize_dataset,
    make_unique_stem,
    parse_dataset_classes,
    parse_hf_repo,
    parse_roboflow_url,
    resolve_or_extract_raw_source,
    safe_extract_zip,
    split_dataset,
    update_railway_dataset_yaml,
    write_processed_dataset,
)


@pytest.fixture
def config() -> ClassesConfig:
    """Fixture providing freshly loaded ClassesConfig."""
    return load_classes_config()


class TestBBoxClampingAndValidation:
    """Tests verifying bounding box coordinate clamping and degenerate box filtering."""

    def test_valid_bbox_coordinates(self):
        """A normal bounding box within [0.0, 1.0] remains valid."""
        box = clamp_and_validate_bbox(class_id=0, x_c=0.5, y_c=0.5, w=0.2, h=0.3)
        assert box is not None
        assert box.class_id == 0
        assert box.x_center == 0.5
        assert box.y_center == 0.5
        assert box.width == 0.2
        assert box.height == 0.3

    def test_out_of_bounds_clamping(self):
        """Coordinates exceeding 1.0 or below 0.0 are clamped cleanly."""
        # Box extends past right edge: center 0.95, width 0.2 -> right edge 1.05
        box = clamp_and_validate_bbox(class_id=1, x_c=0.95, y_c=0.5, w=0.2, h=0.2)
        assert box is not None
        # Right edge must be clamped to 1.0, left edge is 0.85 -> new center 0.925, width 0.15
        assert box.x_center + box.width / 2.0 <= 1.000001
        assert box.x_center - box.width / 2.0 >= 0.0

        # Box extends past top-left: center 0.05, width 0.2 -> left edge -0.05
        box_left = clamp_and_validate_bbox(class_id=2, x_c=0.05, y_c=0.05, w=0.2, h=0.2)
        assert box_left is not None
        assert box_left.x_center - box_left.width / 2.0 >= -1e-6
        assert box_left.y_center - box_left.height / 2.0 >= -1e-6

    def test_degenerate_and_invalid_inputs(self):
        """Degenerate, negative, zero-size, or NaN values return None."""
        assert clamp_and_validate_bbox(0, 0.5, 0.5, 0.0, 0.2) is None
        assert clamp_and_validate_bbox(0, 0.5, 0.5, -0.1, 0.2) is None
        assert clamp_and_validate_bbox(0, float("nan"), 0.5, 0.2, 0.2) is None
        assert clamp_and_validate_bbox(0, 0.5, float("inf"), 0.2, 0.2) is None
        # Tiny degenerate width
        assert clamp_and_validate_bbox(0, 0.5, 0.5, 1e-6, 1e-6) is None

    def test_to_yolo_line_and_albumentations(self):
        """Verify format conversion methods."""
        box = BBox(class_id=3, x_center=0.456789, y_center=0.567891, width=0.123456, height=0.234567)
        line = box.to_yolo_line()
        parts = line.split()
        assert len(parts) == 5
        assert parts[0] == "3"
        assert float(parts[1]) == pytest.approx(0.456789, rel=1e-4)

        alb_box = box.to_albumentations_bbox()
        assert len(alb_box) == 4
        assert alb_box == pytest.approx([0.456789, 0.567891, 0.123456, 0.234567], rel=1e-5)


class TestDatasetDiscoveryAndClassParsing:
    """Tests verifying robust nested folder detection and data.yaml parsing."""

    def test_find_dataset_root_direct(self, tmp_path: Path):
        """Direct directory with data.yaml is resolved immediately."""
        (tmp_path / "data.yaml").write_text("names: [crack]", encoding="utf-8")
        assert find_dataset_root(tmp_path) == tmp_path

    def test_find_dataset_root_nested_zip(self, tmp_path: Path):
        """Nested subfolder from unzipped archive is detected automatically."""
        nested = tmp_path / "unzipped_subfolder" / "inner_dataset"
        nested.mkdir(parents=True)
        (nested / "data.yaml").write_text("names: [crack]", encoding="utf-8")
        assert find_dataset_root(tmp_path) == nested

    def test_parse_dataset_classes_list_and_dict(self, tmp_path: Path):
        """Supports both YAML list format and dict format for names."""
        list_yaml = tmp_path / "list_data.yaml"
        list_yaml.write_text("names: ['crack', 'fastener', 'corrosion']", encoding="utf-8")
        classes_list = parse_dataset_classes(list_yaml)
        assert classes_list == {0: "crack", 1: "fastener", 2: "corrosion"}

        dict_yaml = tmp_path / "dict_data.yaml"
        dict_yaml.write_text("names:\n  0: crack\n  1: fastener", encoding="utf-8")
        classes_dict = parse_dataset_classes(dict_yaml)
        assert classes_dict == {0: "crack", 1: "fastener"}

        assert parse_dataset_classes(tmp_path / "non_existent.yaml") == {}


class TestImageLabelPairing:
    """Tests verifying pair discovery between image files and YOLO text labels."""

    def test_standard_yolo_structure_pairing(self, tmp_path: Path):
        """Standard split/images and split/labels directories are paired."""
        img_dir = tmp_path / "train" / "images"
        lbl_dir = tmp_path / "train" / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        img_file = img_dir / "sample_01.jpg"
        img_file.write_bytes(b"\x00" * 10)
        lbl_file = lbl_dir / "sample_01.txt"
        lbl_file.write_text("0 0.5 0.5 0.2 0.2", encoding="utf-8")

        pairs = find_image_label_pairs(tmp_path)
        assert len(pairs) == 1
        found_img, found_lbl = pairs[0]
        assert found_img == img_file
        assert found_lbl == lbl_file

    def test_background_image_without_label(self, tmp_path: Path):
        """An image with no label file is discovered with label=None."""
        img_dir = tmp_path / "test" / "images"
        img_dir.mkdir(parents=True)
        img_file = img_dir / "bg_image.png"
        img_file.write_bytes(b"\x00" * 10)

        pairs = find_image_label_pairs(tmp_path)
        assert len(pairs) == 1
        found_img, found_lbl = pairs[0]
        assert found_img == img_file
        assert found_lbl is None


class TestHarmonizationAndAliasMapping:
    """Tests verifying Roboflow alias remapping, unmapped dropping, and line skipping."""

    def test_load_and_harmonize_synthetic_dataset(self, tmp_path: Path, config: ClassesConfig):
        """Synthetic dataset with known aliases, unmapped classes, and malformed lines."""
        data_yaml = tmp_path / "data.yaml"
        data_yaml.write_text(
            "names: ['crack', 'fastener_present', 'broken_fastener', 'rust', 'rock', 'misaligned_sleeper']",
            encoding="utf-8",
        )

        img_dir = tmp_path / "train" / "images"
        lbl_dir = tmp_path / "train" / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        # Image 1: Contains crack (0 -> rail_crack), fastener_present (1 -> unmapped/drop), broken_fastener (2 -> missing_fastener)
        im1 = img_dir / "test1.jpg"
        im1.write_bytes(b"\x00" * 10)
        (lbl_dir / "test1.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n"  # crack -> 0
            "1 0.3 0.3 0.1 0.1\n"  # fastener_present -> unmapped, should drop
            "2 0.7 0.7 0.15 0.15\n",  # broken_fastener -> 1
            encoding="utf-8",
        )

        # Image 2: Contains rust (3 -> rail_corrosion), rock (4 -> obstacle), sleeper (5 -> sleeper_misalignment), malformed line
        im2 = img_dir / "test2.jpg"
        im2.write_bytes(b"\x00" * 10)
        (lbl_dir / "test2.txt").write_text(
            "3 0.4 0.4 0.2 0.2\n"  # rust -> 2
            "4 0.8 0.8 0.1 0.1\n"  # rock -> 3
            "5 0.2 0.8 0.3 0.1\n"  # misaligned_sleeper -> 4
            "invalid malformed line\n"
            "0 0.5\n",  # incomplete line
            encoding="utf-8",
        )

        samples, stats = load_and_harmonize_dataset(tmp_path, source_tag="test_src", config=config)

        assert len(samples) == 2
        assert stats["total_boxes_loaded"] == 5  # 2 in im1 (1 dropped) + 3 in im2
        assert stats["malformed_lines_skipped"] == 2
        assert stats["dropped_unmapped_classes"].get("fastener_present") == 1

        # Check sample 1 bounding box classes
        sample1 = next(s for s in samples if s.image_path.name == "test1.jpg")
        classes_s1 = [b.class_id for b in sample1.bboxes]
        assert classes_s1 == [0, 1]  # rail_crack (0) and missing_fastener (1)

        # Check sample 2 bounding box classes
        sample2 = next(s for s in samples if s.image_path.name == "test2.jpg")
        classes_s2 = [b.class_id for b in sample2.bboxes]
        assert classes_s2 == [2, 3, 4]  # rail_corrosion, obstacle, sleeper_misalignment


class TestDeterministicSplittingAndDeduplication:
    """Tests verifying 70/20/10 split proportions, reproducibility, and collision avoidance."""

    def test_70_20_10_split_proportions(self):
        """100 samples are split into 70 train, 20 val, and 10 test."""
        synthetic_samples = [
            SampleItem(image_path=Path(f"img_{i}.jpg"), source_tag="dsa")
            for i in range(100)
        ]
        splits = split_dataset(synthetic_samples, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42)

        assert len(splits["train"]) == 70
        assert len(splits["val"]) == 20
        assert len(splits["test"]) == 10

    def test_seed_reproducibility(self):
        """Identical seed produces identical splits; different seed differs."""
        samples = [SampleItem(image_path=Path(f"img_{i}.jpg"), source_tag="dsa") for i in range(50)]
        split_a = split_dataset(samples, seed=42)
        split_b = split_dataset(samples, seed=42)
        split_c = split_dataset(samples, seed=99)

        assert [s.image_path.name for s in split_a["train"]] == [s.image_path.name for s in split_b["train"]]
        assert [s.image_path.name for s in split_a["train"]] != [s.image_path.name for s in split_c["train"]]

    def test_make_unique_stem_deduplication(self):
        """Prefixing and deduplication prevent filename collisions."""
        seen = set()
        stem1 = make_unique_stem(seen, prefix="dsa", original_stem="frame_001")
        stem2 = make_unique_stem(seen, prefix="dsb", original_stem="frame_001")
        stem3 = make_unique_stem(seen, prefix="dsa", original_stem="frame_001")

        assert stem1 == "dsa_frame_001"
        assert stem2 == "dsb_frame_001"
        assert stem3 == "dsa_frame_001_1"


class TestDroneVisionAugmentation:
    """Tests verifying Albumentations drone perturbations and bbox validity."""

    def test_drone_augmentation_pipeline(self):
        """Augmentation produces valid images and coordinates within [0.0, 1.0]."""
        augmentor = create_drone_augmentation_pipeline()

        # Create a synthetic 100x100 BGR image
        image = np.full((100, 100, 3), 120, dtype=np.uint8)
        # Create 2 bounding boxes
        boxes = [
            BBox(class_id=0, x_center=0.4, y_center=0.4, width=0.2, height=0.2),
            BBox(class_id=1, x_center=0.7, y_center=0.7, width=0.15, height=0.15),
        ]

        aug_image, aug_boxes = augment_sample(image, boxes, augmentor)

        assert aug_image.shape == (100, 100, 3)
        assert isinstance(aug_boxes, list)
        for b in aug_boxes:
            assert 0.0 <= b.x_center <= 1.0
            assert 0.0 <= b.y_center <= 1.0
            assert 0.0 < b.width <= 1.0
            assert 0.0 < b.height <= 1.0
            assert b.class_id in (0, 1)

    def test_empty_bboxes_augmentation(self):
        """Augmenting a background image with no bboxes succeeds without error."""
        augmentor = create_drone_augmentation_pipeline()
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        aug_image, aug_boxes = augment_sample(image, [], augmentor)
        assert aug_image.shape == (100, 100, 3)
        assert aug_boxes == []


class TestEndToEndDatasetWritingAndReport:
    """Tests verifying file output structure, report generation, and dataset YAML updates."""

    def test_write_processed_dataset_and_report(self, tmp_path: Path, config: ClassesConfig):
        """Writes processed images and labels, verifying directory structure and dataset_report.json."""
        out_dir = tmp_path / "processed"

        # Create a real synthetic image file on disk
        img_file = tmp_path / "input.jpg"
        dummy_img = np.full((80, 80, 3), 150, dtype=np.uint8)
        cv2.imwrite(str(img_file), dummy_img)

        sample = SampleItem(
            image_path=img_file,
            source_tag="dsa",
            bboxes=[BBox(class_id=0, x_center=0.5, y_center=0.5, width=0.2, height=0.2)],
        )

        splits = {
            "train": [sample],
            "val": [sample],
            "test": [sample],
        }

        report = write_processed_dataset(
            splits=splits,
            out_dir=out_dir,
            config=config,
            augment_factor=1.0,  # 1 augmented image in train
            seed=42,
            dry_run=False,
        )

        # Check directory structure
        assert (out_dir / "images" / "train").exists()
        assert (out_dir / "images" / "val").exists()
        assert (out_dir / "images" / "test").exists()
        assert (out_dir / "labels" / "train").exists()
        assert (out_dir / "labels" / "val").exists()
        assert (out_dir / "labels" / "test").exists()

        # Check report
        report_path = out_dir / "dataset_report.json"
        assert report_path.exists()
        loaded_report = json.loads(report_path.read_text(encoding="utf-8"))
        assert loaded_report["total_processed_images"] == 4  # 3 original + 1 aug in train
        assert loaded_report["canonical_classes"]["0"] == "rail_crack"

    def test_dry_run_mode(self, tmp_path: Path, config: ClassesConfig):
        """Dry-run returns complete report without creating folders on disk."""
        out_dir = tmp_path / "dry_run_processed"
        sample = SampleItem(image_path=Path("fake.jpg"), source_tag="dsa")
        splits = {"train": [sample], "val": [], "test": []}

        report = write_processed_dataset(
            splits=splits,
            out_dir=out_dir,
            config=config,
            dry_run=True,
        )

        assert report["dry_run"] is True
        assert not out_dir.exists()

    def test_update_railway_dataset_yaml(self, tmp_path: Path, config: ClassesConfig):
        """Updates railway_dataset.yaml with processed directory."""
        yaml_file = tmp_path / "railway_dataset.yaml"
        yaml_file.write_text("old_content: true", encoding="utf-8")

        processed_dir = tmp_path / "processed"
        update_railway_dataset_yaml(yaml_file, processed_dir, config=config)

        with open(yaml_file, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        assert data["nc"] == 5
        assert data["train"] == "images/train"
        assert data["val"] == "images/val"
        assert data["test"] == "images/test"
        assert data["names"][0] == "rail_crack"
        assert data["names"][4] == "sleeper_misalignment"


class TestLabelAuditAndNonDefectGuard:
    """Tests verifying intact/non-defect labels cannot map into defect classes and audit summaries."""

    def test_non_defect_label_rejected_in_config_aliases(self, config: ClassesConfig):
        """ClassesConfig rejects mapping fastener_present or sleeper_present to defect classes."""
        bad_payload = {
            "classes": dict(config.classes),
            "aliases": {**config.aliases, "fastener_present": "missing_fastener"},
            "non_defect_labels": list(config.non_defect_labels),
            "severity_thresholds": dict(config.severity_thresholds),
            "risk_weights": dict(config.risk_weights),
            "severity_colors": dict(config.severity_colors),
        }
        with pytest.raises(ValueError, match="must not map to defect class"):
            ClassesConfig.model_validate(bad_payload)

        bad_sleeper_payload = {
            **bad_payload,
            "aliases": {**config.aliases, "sleeper_present": "sleeper_misalignment"},
        }
        with pytest.raises(ValueError, match="must not map to defect class"):
            ClassesConfig.model_validate(bad_sleeper_payload)

    def test_audit_label_mappings_passes_and_summarizes_sources(self, tmp_path: Path, config: ClassesConfig):
        """audit_label_mappings verifies default config and builds source-to-target mappings."""
        assert config.is_non_defect_label("fastener_present") is True
        assert config.is_non_defect_label("intact_sleeper") is True
        assert config.is_non_defect_label("missing_fastener") is False

        raw_a = tmp_path / "dataset_a"
        (raw_a / "train" / "images").mkdir(parents=True)
        (raw_a / "train" / "labels").mkdir(parents=True)
        (raw_a / "data.yaml").write_text(
            "names: ['crack', 'fastener_present', 'missing_bolt']",
            encoding="utf-8",
        )
        (raw_a / "train" / "images" / "a1.jpg").write_bytes(b"\x00" * 10)
        (raw_a / "train" / "labels" / "a1.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n2 0.7 0.7 0.1 0.1\n",
            encoding="utf-8",
        )

        _, source_stats = ingest_raw_sources(
            [("dataset_a", raw_a, "dsa"), ("dataset_c", tmp_path / "missing_c", "dsc")],
            config=config,
        )
        audit = audit_label_mappings(config=config, source_stats=source_stats)

        assert audit["audit_passed"] is True
        assert audit["non_defect_guard_verified"] is True
        assert audit["violations"] == []
        assert audit["totals"]["total_mapped_boxes"] == 2
        assert audit["totals"]["total_dropped_boxes"] == 1
        assert audit["totals"]["dropped_by_label"] == {"fastener_present": 1}

        ds_a_map = audit["source_to_target_mappings"]["dataset_a"]
        assert len(ds_a_map["mapped_labels"]) == 2
        assert len(ds_a_map["dropped_labels"]) == 1
        assert ds_a_map["dropped_labels"][0]["raw_name"] == "fastener_present"
        assert ds_a_map["dropped_labels"][0]["status"] == "dropped_non_defect"


class TestOptionalDatasetCIngestionAndZeroSampleReporting:
    """Tests verifying optional dataset_c merging, zero-sample reporting, and provenance."""

    def test_ingest_optional_dataset_c_with_and_without_data_yaml(
        self, tmp_path: Path, config: ClassesConfig
    ):
        """dataset_c merges obstacle & sleeper_misalignment with data.yaml or canonical fallback IDs."""
        img = np.full((64, 64, 3), 120, dtype=np.uint8)

        # Dataset A covering classes 0, 1, 2
        raw_a = tmp_path / "dataset_a"
        (raw_a / "images").mkdir(parents=True)
        (raw_a / "labels").mkdir(parents=True)
        (raw_a / "data.yaml").write_text(
            "names: ['crack', 'broken_fastener', 'rust']",
            encoding="utf-8",
        )
        for i in range(10):
            cv2.imwrite(str(raw_a / "images" / f"a_{i}.jpg"), img)
            (raw_a / "labels" / f"a_{i}.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n2 0.7 0.7 0.15 0.15\n",
                encoding="utf-8",
            )

        # Dataset C without data.yaml: canonical IDs 3 (obstacle) and 4 (sleeper_misalignment)
        raw_c = tmp_path / "dataset_c"
        (raw_c / "images").mkdir(parents=True)
        (raw_c / "labels").mkdir(parents=True)
        for i in range(30):
            cv2.imwrite(str(raw_c / "images" / f"c_{i}.jpg"), img)
            (raw_c / "labels" / f"c_{i}.txt").write_text(
                "3 0.5 0.5 0.2 0.2\n4 0.3 0.7 0.3 0.1\n",
                encoding="utf-8",
            )

        samples, source_stats = ingest_raw_sources(
            [("dataset_a", raw_a, "dsa"), ("dataset_c", raw_c, "dsc")],
            config=config,
        )
        assert len(samples) == 40
        assert source_stats["dataset_c"]["status"] == "ingested"
        assert source_stats["dataset_c"]["class_instance_counts"]["obstacle"] == 30
        assert source_stats["dataset_c"]["class_instance_counts"]["sleeper_misalignment"] == 30

        splits = split_dataset(samples, seed=42)
        out_dir = tmp_path / "processed"
        report = write_processed_dataset(
            splits=splits,
            out_dir=out_dir,
            config=config,
            augment_factor=0.2,
            seed=42,
            dry_run=False,
            source_stats=source_stats,
            split_ratios=DEFAULT_SPLIT_RATIOS,
        )
        assert "obstacle" not in report["zero_sample_classes"]
        assert "sleeper_misalignment" not in report["zero_sample_classes"]
        assert report["zero_sample_classes"] == []
        assert report["class_coverage"]["obstacle"]["total_boxes"] >= 30
        assert report["class_coverage"]["obstacle"]["test_boxes"] > 0
        assert report["class_coverage"]["obstacle"]["evaluation_status"] == "Evaluated"
        assert report["class_coverage"]["sleeper_misalignment"]["evaluation_status"] == "Evaluated"

        # Dataset C with data.yaml aliases
        raw_c_yaml = tmp_path / "dataset_c_yaml"
        (raw_c_yaml / "images").mkdir(parents=True)
        (raw_c_yaml / "labels").mkdir(parents=True)
        (raw_c_yaml / "data.yaml").write_text(
            "names: ['foreign_object', 'misaligned_sleeper']",
            encoding="utf-8",
        )
        cv2.imwrite(str(raw_c_yaml / "images" / "cy_0.jpg"), img)
        (raw_c_yaml / "labels" / "cy_0.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n1 0.4 0.6 0.2 0.1\n",
            encoding="utf-8",
        )
        samples_cy, stats_cy = ingest_raw_sources(
            [("dataset_c", raw_c_yaml, "dsc")],
            config=config,
        )
        assert len(samples_cy) == 1
        assert stats_cy["dataset_c"]["class_instance_counts"]["obstacle"] == 1
        assert stats_cy["dataset_c"]["class_instance_counts"]["sleeper_misalignment"] == 1

    def test_zero_sample_classes_and_provenance_logged_in_report(
        self, tmp_path: Path, config: ClassesConfig
    ):
        """Report logs seed=42, split_ratios, augmentation probabilities, and 0-sample classes."""
        img_file = tmp_path / "crack.jpg"
        cv2.imwrite(str(img_file), np.full((64, 64, 3), 100, dtype=np.uint8))

        sample = SampleItem(
            image_path=img_file,
            source_tag="dsa",
            bboxes=[BBox(class_id=0, x_center=0.5, y_center=0.5, width=0.2, height=0.2)],
        )
        splits = {"train": [sample], "val": [sample], "test": [sample]}
        out_dir = tmp_path / "processed"

        report = write_processed_dataset(
            splits=splits,
            out_dir=out_dir,
            config=config,
            augment_factor=0.2,
            seed=42,
            dry_run=False,
            source_stats={},
        )

        loaded = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))
        assert loaded["reproducibility"]["seed"] == 42
        assert loaded["reproducibility"]["split_ratios"] == DEFAULT_SPLIT_RATIOS
        assert loaded["augmentation_config"]["augment_factor"] == 0.2
        assert loaded["augmentation_config"]["transforms"] == DRONE_AUGMENTATION_SPEC["transforms"]
        assert "obstacle" in loaded["zero_sample_classes"]
        assert "sleeper_misalignment" in loaded["zero_sample_classes"]
        assert loaded["class_coverage"]["obstacle"]["total_boxes"] == 0
        assert loaded["class_coverage"]["obstacle"]["evaluation_status"] == "N/A (0 test samples)"
        assert "missing_classes_ingestion_guide" in loaded
        assert get_dataset_c_ingestion_guide()["canonical_ids"] == {
            "obstacle": 3,
            "sleeper_misalignment": 4,
        }

    def test_deterministic_augmentation_with_fixed_seed(self):
        """Identical augmentation seed produces identical augmented pixels and boxes."""
        img = np.random.RandomState(7).randint(0, 255, (100, 100, 3), dtype=np.uint8)
        boxes = [BBox(class_id=0, x_center=0.5, y_center=0.5, width=0.3, height=0.3)]

        aug1, boxes1 = augment_sample(img, boxes, create_drone_augmentation_pipeline(seed=42))
        aug2, boxes2 = augment_sample(img, boxes, create_drone_augmentation_pipeline(seed=42))

        assert np.array_equal(aug1, aug2)
        assert boxes1 == boxes2


class TestZipExtractionAndRemoteDownloadHelpers:
    """Tests for ZIP --raw-c extraction, ZipSlip guards, and Roboflow/HF download helpers."""

    def test_ingest_dataset_c_from_zip_archive(self, tmp_path: Path, config: ClassesConfig):
        """A .zip archive passed to --raw-c / ingest_raw_sources is extracted and harmonized."""
        staging = tmp_path / "zip_src" / "nested_export"
        (staging / "images").mkdir(parents=True)
        (staging / "labels").mkdir(parents=True)
        (staging / "data.yaml").write_text(
            "names: ['obstacle', 'misaligned_sleeper']",
            encoding="utf-8",
        )
        img = np.full((32, 32, 3), 100, dtype=np.uint8)
        cv2.imwrite(str(staging / "images" / "obs_1.jpg"), img)
        (staging / "labels" / "obs_1.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.3 0.1\n",
            encoding="utf-8",
        )

        zip_path = tmp_path / "dataset_c.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for file_path in staging.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.relative_to(tmp_path / "zip_src"))

        samples, stats = ingest_raw_sources([("dataset_c", zip_path, "dsc")], config=config)
        assert len(samples) == 1
        assert stats["dataset_c"]["class_instance_counts"]["obstacle"] == 1
        assert stats["dataset_c"]["class_instance_counts"]["sleeper_misalignment"] == 1

    def test_safe_extract_zip_blocks_path_traversal(self, tmp_path: Path):
        """ZipSlip path traversal entries are rejected before extraction."""
        bad_zip = tmp_path / "evil.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("../../outside.txt", "malicious")

        with pytest.raises(ValueError, match="Unsafe path detected"):
            safe_extract_zip(bad_zip, tmp_path / "dest")

    def test_roboflow_and_hf_url_parsing_and_clean_failures(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """URL/repo parsers and missing-credential/network handlers fail cleanly with instructions."""
        parsed_rf = parse_roboflow_url(
            "https://universe.roboflow.com/my-ws/my-proj/dataset/3"
        )
        assert parsed_rf == {
            "workspace": "my-ws",
            "project": "my-proj",
            "version": "3",
            "is_direct": "false",
        }
        parsed_slug = parse_roboflow_url("railway-research/railway-track-obstacle-detection-gca3w")
        assert parsed_slug == {
            "workspace": "railway-research",
            "project": "railway-track-obstacle-detection-gca3w",
            "version": "1",
            "is_direct": "false",
        }

        monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
        with pytest.raises(DatasetDownloadError, match="ROBOFLOW_API_KEY"):
            download_from_roboflow_url(
                "https://universe.roboflow.com/my-ws/my-proj/dataset/3",
                tmp_path / "rf_out",
            )

        assert parse_hf_repo("https://huggingface.co/datasets/org/rail-defects") == "org/rail-defects"
        assert parse_hf_repo("org/rail-defects") == "org/rail-defects"
        with pytest.raises(DatasetDownloadError, match="Invalid Hugging Face repo"):
            parse_hf_repo("invalid-repo-no-slash")

        with pytest.raises(DatasetDownloadError, match="Specify only one"):
            download_dataset_c_source(
                tmp_path / "both",
                roboflow_url="https://universe.roboflow.com/a/b/dataset/1",
                hf_repo="org/ds",
            )

    def test_direct_zip_download_and_hf_mock_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Mocked direct ZIP download and HF snapshot download extract cleanly."""
        src_zip = tmp_path / "mock_export.zip"
        with zipfile.ZipFile(src_zip, "w") as zf:
            zf.writestr("data.yaml", "names: ['obstacle']\n")
            zf.writestr("images/a.jpg", b"\xff\xd8\xff\xd9")
            zf.writestr("labels/a.txt", "0 0.5 0.5 0.2 0.2\n")

        def fake_download(url: str, dest_file: Path, headers=None) -> None:
            dest_file.write_bytes(src_zip.read_bytes())

        monkeypatch.setattr("backend.engine.dataset_pipeline._download_url_to_file", fake_download)
        rf_root = download_from_roboflow_url(
            "https://example.com/export/rail_obstacles.zip",
            tmp_path / "rf_direct",
        )
        assert (rf_root / "data.yaml").exists()
        assert (rf_root / "labels" / "a.txt").exists()

        # Verify resolve_or_extract_raw_source handles directory containing a .zip
        zip_holder = tmp_path / "holder"
        zip_holder.mkdir()
        (zip_holder / "bundle.zip").write_bytes(src_zip.read_bytes())
        resolved_holder = resolve_or_extract_raw_source(zip_holder)
        assert (resolved_holder / "data.yaml").exists()

        # Verify HF helper succeeds cleanly when snapshot_download is available
        class FakeHfModule:
            @staticmethod
            def snapshot_download(repo_id: str, repo_type: str, local_dir: str, token=None):
                out = Path(local_dir)
                (out / "images").mkdir(parents=True, exist_ok=True)
                (out / "labels").mkdir(parents=True, exist_ok=True)
                (out / "data.yaml").write_text("names: ['sleeper_misalignment']\n", encoding="utf-8")
                (out / "images" / "s1.jpg").write_bytes(b"\xff\xd8\xff\xd9")
                (out / "labels" / "s1.txt").write_text("0 0.5 0.5 0.3 0.1\n", encoding="utf-8")
                return str(out)

        monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", FakeHfModule)
        hf_root = download_from_hf_repo("org/rail-sleepers", tmp_path / "hf_out")
        assert (hf_root / "data.yaml").exists()
        assert (hf_root / "labels" / "s1.txt").exists()


class TestAllBoxesDroppedGuardAndDatasetDIngestion:
    """Tests for skipping images with all boxes unmapped and ingesting Dataset C/D."""

    def test_drops_images_when_all_boxes_unmapped_keeps_true_background(
        self, tmp_path: Path, config: ClassesConfig
    ):
        """Images whose every raw box is unmapped/dropped are skipped instead of written as empty labels."""
        raw_src = tmp_path / "raw_src"
        (raw_src / "images").mkdir(parents=True)
        (raw_src / "labels").mkdir(parents=True)
        (raw_src / "data.yaml").write_text(
            "names: ['crack', 'fastener_present', 'sleeper']",
            encoding="utf-8",
        )

        img = np.full((64, 64, 3), 120, dtype=np.uint8)
        # Image 1: valid defect -> kept
        cv2.imwrite(str(raw_src / "images" / "valid.jpg"), img)
        (raw_src / "labels" / "valid.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        # Image 2: only unmapped/non-defect boxes ('fastener_present', 'sleeper') -> dropped!
        cv2.imwrite(str(raw_src / "images" / "only_unmapped.jpg"), img)
        (raw_src / "labels" / "only_unmapped.txt").write_text(
            "1 0.5 0.5 0.2 0.2\n2 0.3 0.3 0.1 0.1\n",
            encoding="utf-8",
        )

        # Image 3: genuinely empty background .txt -> kept as true background
        cv2.imwrite(str(raw_src / "images" / "true_bg.jpg"), img)
        (raw_src / "labels" / "true_bg.txt").write_text("", encoding="utf-8")

        samples, source_stats = ingest_raw_sources(
            [("dataset_test", raw_src, "dst")],
            config=config,
        )

        stems = sorted(s.original_stem for s in samples)
        assert stems == ["true_bg", "valid"]
        assert source_stats["dataset_test"]["dropped_all_boxes_images"] == 1
        assert source_stats["dataset_test"]["dropped_unmapped_classes"] == {
            "fastener_present": 1,
            "sleeper": 1,
        }

        splits = {"train": samples, "val": [], "test": []}
        out_dir = tmp_path / "processed"
        report = write_processed_dataset(
            splits=splits,
            out_dir=out_dir,
            config=config,
            augment_factor=0.0,
            seed=42,
            source_stats=source_stats,
        )
        assert report["dropped_all_boxes_images"] == 1
        assert not (out_dir / "labels" / "train" / "dst_only_unmapped.txt").exists()
        assert (out_dir / "labels" / "train" / "dst_true_bg.txt").exists()

    def test_dataset_c_obstacle_aliases_and_optional_dataset_d(
        self, tmp_path: Path, config: ClassesConfig
    ):
        """dataset_c obstruction classes map to obstacle and dataset_d ingests sleeper_misalignment."""
        img = np.full((64, 64, 3), 100, dtype=np.uint8)

        raw_c = tmp_path / "dataset_c"
        (raw_c / "images").mkdir(parents=True)
        (raw_c / "labels").mkdir(parents=True)
        (raw_c / "data.yaml").write_text(
            "names: ['Animal', 'Car', 'Person', 'Rock', 'Trash', 'Tree']",
            encoding="utf-8",
        )
        cv2.imwrite(str(raw_c / "images" / "obs.jpg"), img)
        (raw_c / "labels" / "obs.txt").write_text(
            "\n".join(f"{cid} 0.5 0.5 0.2 0.2" for cid in range(6)) + "\n",
            encoding="utf-8",
        )

        raw_d = tmp_path / "dataset_d"
        (raw_d / "images").mkdir(parents=True)
        (raw_d / "labels").mkdir(parents=True)
        (raw_d / "data.yaml").write_text(
            "names: ['sleeper', 'displaced_sleeper', 'misaligned_sleeper']",
            encoding="utf-8",
        )
        cv2.imwrite(str(raw_d / "images" / "slp.jpg"), img)
        (raw_d / "labels" / "slp.txt").write_text(
            "0 0.2 0.2 0.1 0.1\n1 0.5 0.5 0.2 0.2\n2 0.8 0.8 0.2 0.2\n",
            encoding="utf-8",
        )

        samples, source_stats = ingest_raw_sources(
            [("dataset_c", raw_c, "dsc"), ("dataset_d", raw_d, "dsd")],
            config=config,
        )
        assert len(samples) == 2
        assert source_stats["dataset_c"]["class_instance_counts"]["obstacle"] == 6
        assert source_stats["dataset_d"]["class_instance_counts"]["sleeper_misalignment"] == 2
        assert source_stats["dataset_d"]["dropped_unmapped_classes"] == {"sleeper": 1}
