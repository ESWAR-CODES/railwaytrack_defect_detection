"""Dataset Harmonization, Augmentation, and Splitting Pipeline.

Phase 2: Dataset Harmonization, Merging, Splitting & Drone Augmentation.
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import re
import shutil
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import albumentations as A
import cv2
import numpy as np
import yaml

from backend.engine.config_loader import (
    NON_DEFECT_GUARD_LABELS,
    ClassesConfig,
    get_default_config_path,
    load_classes_config,
)

logger = logging.getLogger("dataset_pipeline")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_SPLIT_RATIOS: Dict[str, float] = {"train": 0.7, "val": 0.2, "test": 0.1}

# Single source of truth for drone-vision augmentation transforms and probabilities.
# Both create_drone_augmentation_pipeline() and dataset_report.json read from this spec.
DRONE_AUGMENTATION_SPEC: Dict[str, Any] = {
    "bbox_format": "yolo",
    "bbox_min_visibility": 0.3,
    "applied_to_splits": ["train"],
    "transforms": [
        {
            "name": "Rotate",
            "p": 0.7,
            "params": {"limit": 15, "border_mode": "BORDER_REFLECT_101"},
        },
        {
            "name": "MotionBlur",
            "p": 0.3,
            "params": {"blur_limit": [3, 7]},
        },
        {
            "name": "RandomBrightnessContrast",
            "p": 0.4,
            "params": {"brightness_limit": 0.2, "contrast_limit": 0.2},
        },
        {
            "name": "OneOf",
            "p": 0.3,
            "transforms": [
                {"name": "RandomFog", "p": 0.5, "params": {}},
                {"name": "RandomRain", "p": 0.5, "params": {}},
            ],
        },
    ],
}


@dataclass
class BBox:
    """Normalized YOLO bounding box: class_id, x_center, y_center, width, height."""
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    def to_yolo_line(self) -> str:
        """Format as a standard YOLO text line."""
        return f"{self.class_id} {self.x_center:.6f} {self.y_center:.6f} {self.width:.6f} {self.height:.6f}"

    def to_albumentations_bbox(self) -> List[float]:
        """Convert to Albumentations [x_center, y_center, width, height] format with strict [0, 1] bounds."""
        x1 = self.x_center - self.width / 2.0
        y1 = self.y_center - self.height / 2.0
        x2 = self.x_center + self.width / 2.0
        y2 = self.y_center + self.height / 2.0

        if x1 >= 1e-5 and y1 >= 1e-5 and x2 <= 1.0 - 1e-5 and y2 <= 1.0 - 1e-5:
            return [self.x_center, self.y_center, self.width, self.height]

        x1_safe = max(1e-4, min(1.0 - 2e-4, x1))
        y1_safe = max(1e-4, min(1.0 - 2e-4, y1))
        x2_safe = max(x1_safe + 1e-4, min(1.0 - 1e-4, x2))
        y2_safe = max(y1_safe + 1e-4, min(1.0 - 1e-4, y2))
        w = max(1e-4, x2_safe - x1_safe)
        h = max(1e-4, y2_safe - y1_safe)
        xc = (x1_safe + x2_safe) / 2.0
        yc = (y1_safe + y2_safe) / 2.0
        return [xc, yc, w, h]


@dataclass
class SampleItem:
    """Represents an image and its set of normalized canonical YOLO bounding boxes."""
    image_path: Path
    source_tag: str
    bboxes: List[BBox] = field(default_factory=list)
    label_path: Optional[Path] = None
    original_stem: str = ""

    def __post_init__(self):
        if not self.original_stem:
            self.original_stem = self.image_path.stem


def clamp_and_validate_bbox(
    class_id: int,
    x_c: float,
    y_c: float,
    w: float,
    h: float,
    min_size: float = 1e-4,
) -> Optional[BBox]:
    """Validate and clamp bounding box coordinates strictly to [0.0, 1.0].
    
    Returns None if the bounding box has degenerate dimensions or is invalid.
    """
    try:
        x_c = float(x_c)
        y_c = float(y_c)
        w = float(w)
        h = float(h)
        class_id = int(class_id)
    except (ValueError, TypeError):
        return None

    if any(math.isnan(v) or math.isinf(v) for v in (x_c, y_c, w, h)):
        return None

    if w <= 0.0 or h <= 0.0:
        return None

    # Calculate corner coordinates
    x1 = x_c - w / 2.0
    y1 = y_c - h / 2.0
    x2 = x_c + w / 2.0
    y2 = y_c + h / 2.0

    # Clamp corners to [0.0, 1.0]
    x1_clamped = max(0.0, min(1.0, x1))
    y1_clamped = max(0.0, min(1.0, y1))
    x2_clamped = max(0.0, min(1.0, x2))
    y2_clamped = max(0.0, min(1.0, y2))

    clamped_w = x2_clamped - x1_clamped
    clamped_h = y2_clamped - y1_clamped

    if clamped_w < min_size or clamped_h < min_size:
        return None

    new_xc = (x1_clamped + x2_clamped) / 2.0
    new_yc = (y1_clamped + y2_clamped) / 2.0

    # Guard boundaries
    new_xc = max(0.0, min(1.0, new_xc))
    new_yc = max(0.0, min(1.0, new_yc))
    clamped_w = max(min_size, min(1.0, clamped_w))
    clamped_h = max(min_size, min(1.0, clamped_h))

    xc_rounded = round(new_xc, 6)
    yc_rounded = round(new_yc, 6)
    w_rounded = round(clamped_w, 6)
    h_rounded = round(clamped_h, 6)

    # Prevent rounding from pushing edge coordinates beyond [0.0, 1.0]
    if xc_rounded - w_rounded / 2.0 < 0.0:
        w_rounded = max(min_size, round(2.0 * xc_rounded, 6))
    if xc_rounded + w_rounded / 2.0 > 1.0:
        w_rounded = max(min_size, round(2.0 * (1.0 - xc_rounded), 6))
    if yc_rounded - h_rounded / 2.0 < 0.0:
        h_rounded = max(min_size, round(2.0 * yc_rounded, 6))
    if yc_rounded + h_rounded / 2.0 > 1.0:
        h_rounded = max(min_size, round(2.0 * (1.0 - yc_rounded), 6))

    return BBox(
        class_id=class_id,
        x_center=xc_rounded,
        y_center=yc_rounded,
        width=w_rounded,
        height=h_rounded,
    )


def find_dataset_root(raw_dir: Union[str, Path]) -> Path:
    """Detect if raw_dir has nested subfolders (e.g. from an extracted ZIP archive).

    Returns the deepest directory containing data.yaml or train/valid/test directories.
    """
    raw_dir = Path(raw_dir).resolve()
    if not raw_dir.exists():
        return raw_dir

    # Check direct directory
    if (raw_dir / "data.yaml").exists() or (raw_dir / "train").exists() or (raw_dir / "images").exists():
        return raw_dir

    # Check 1 level down
    for sub in raw_dir.iterdir():
        if sub.is_dir():
            if (sub / "data.yaml").exists() or (sub / "train").exists() or (sub / "images").exists():
                return sub

    # Check 2 levels down
    for sub in raw_dir.glob("*/*"):
        if sub.is_dir():
            if (sub / "data.yaml").exists() or (sub / "train").exists() or (sub / "images").exists():
                return sub

    return raw_dir


class DatasetDownloadError(RuntimeError):
    """Raised when a remote dataset download fails or lacks credentials/network."""


def safe_extract_zip(zip_path: Union[str, Path], extract_dir: Union[str, Path]) -> Path:
    """Safely extract a ZIP archive into extract_dir (preventing path traversal) and return dataset root."""
    src_zip = Path(zip_path).resolve()
    if not src_zip.exists() or not src_zip.is_file():
        raise FileNotFoundError(f"ZIP archive not found: {src_zip}")

    dest = Path(extract_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src_zip, "r") as zf:
        for member in zf.infolist():
            member_path = (dest / member.filename).resolve()
            if not str(member_path).startswith(str(dest)):
                raise ValueError(f"Unsafe path detected inside ZIP archive: {member.filename}")
        zf.extractall(dest)

    return find_dataset_root(dest)


def resolve_or_extract_raw_source(
    raw_source: Union[str, Path],
    extract_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Accept either a local directory or a .zip archive (or directory containing a .zip) and return dataset root."""
    raw_path = Path(raw_source).resolve()
    if not raw_path.exists():
        return raw_path

    if raw_path.is_file() and raw_path.suffix.lower() == ".zip":
        target = Path(extract_dir).resolve() if extract_dir else (raw_path.parent / raw_path.stem)
        logger.info(f"Extracting raw ZIP archive {raw_path} -> {target}")
        return safe_extract_zip(raw_path, target)

    if raw_path.is_dir():
        has_images = any(
            p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            for p in raw_path.rglob("*")
        )
        if not has_images:
            zips = sorted(raw_path.glob("*.zip"))
            if zips:
                logger.info(f"Found ZIP archive inside {raw_path}: {zips[0].name}; extracting...")
                return safe_extract_zip(zips[0], raw_path)

    return find_dataset_root(raw_path)


def parse_roboflow_url(roboflow_url: str) -> Dict[str, Optional[str]]:
    """Parse a Roboflow Universe/App/export URL or '<workspace>/<project>[/<version>]' slug."""
    cleaned = (roboflow_url or "").strip()
    if not cleaned:
        raise DatasetDownloadError("Roboflow URL cannot be empty.")

    # Support shorthand slugs such as 'railway-research/railway-track-obstacle-detection-gca3w'
    if "://" not in cleaned and "/" in cleaned:
        parts = [p for p in cleaned.strip("/").split("/") if p]
        if len(parts) in (2, 3) and all(parts):
            version = parts[2] if len(parts) == 3 and parts[2].isdigit() else "1"
            return {
                "workspace": parts[0],
                "project": parts[1],
                "version": version,
                "is_direct": "false",
            }

    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise DatasetDownloadError(
            f"Invalid Roboflow URL '{roboflow_url}'. Expected an https://universe.roboflow.com/... URL, "
            "a '<workspace>/<project>[/<version>]' slug, or a direct .zip URL."
        )

    is_direct = (
        parsed.path.lower().endswith(".zip")
        or "api.roboflow.com" in parsed.netloc.lower()
        or "api_key=" in parsed.query
    )
    match = re.search(
        r"roboflow\.com/([^/]+)/([^/]+)/(?:dataset/)?(\d+)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if match:
        return {
            "workspace": match.group(1),
            "project": match.group(2),
            "version": match.group(3),
            "is_direct": "true" if is_direct else "false",
        }
    match_no_ver = re.search(
        r"roboflow\.com/([^/]+)/([^/?#]+)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if match_no_ver:
        return {
            "workspace": match_no_ver.group(1),
            "project": match_no_ver.group(2),
            "version": "1",
            "is_direct": "true" if is_direct else "false",
        }
    return {
        "workspace": None,
        "project": None,
        "version": None,
        "is_direct": "true" if is_direct else "false",
    }


def _download_url_to_file(url: str, dest_file: Path, headers: Optional[Dict[str, str]] = None) -> None:
    """Download an HTTP/HTTPS URL to dest_file with clean error translation."""
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "RailwayDefectPipeline/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, open(dest_file, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
    except urllib.error.HTTPError as exc:
        raise DatasetDownloadError(
            f"HTTP {exc.code} downloading '{url}': {exc.reason}. "
            "Verify your URL/credentials or download the YOLO ZIP manually and pass --raw-c <path/to/export.zip>."
        ) from exc
    except urllib.error.URLError as exc:
        raise DatasetDownloadError(
            f"Network error downloading '{url}': {exc.reason}. "
            "Check connectivity or download the YOLO ZIP offline and pass --raw-c <path/to/export.zip>."
        ) from exc
    except Exception as exc:
        raise DatasetDownloadError(
            f"Failed to download '{url}': {exc}. "
            "Place an extracted YOLO dataset or .zip in backend/data/raw/dataset_c/ and pass --raw-c."
        ) from exc


def download_from_roboflow_url(
    roboflow_url: str,
    target_dir: Union[str, Path],
    api_key: Optional[str] = None,
    export_format: str = "yolov11",
) -> Path:
    """Download and extract a Roboflow YOLO dataset into target_dir.

    Fails cleanly with DatasetDownloadError and manual fallback instructions if
    ROBOFLOW_API_KEY is missing or network/HTTP access is unavailable.
    """
    info = parse_roboflow_url(roboflow_url)
    dest = Path(target_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    effective_key = api_key or os.environ.get("ROBOFLOW_API_KEY")

    if info["is_direct"] == "true":
        zip_dest = dest / "roboflow_dataset.zip"
        _download_url_to_file(roboflow_url, zip_dest)
        return safe_extract_zip(zip_dest, dest)

    if not effective_key:
        raise DatasetDownloadError(
            "ROBOFLOW_API_KEY environment variable is not set for Roboflow Universe download. "
            "Either set ROBOFLOW_API_KEY, pass a direct Roboflow export .zip URL, or download the "
            "YOLOv11/YOLOv8 ZIP manually and run: python backend/scripts/prepare_dataset.py --raw-c <path/to/dataset.zip>"
        )

    workspace, project, version = info["workspace"], info["project"], info["version"]
    if not (workspace and project and version):
        raise DatasetDownloadError(
            f"Could not parse workspace/project/version from Roboflow URL '{roboflow_url}'. "
            "Expected format: https://universe.roboflow.com/<workspace>/<project>/dataset/<version>"
        )

    # Prefer official roboflow SDK if installed; otherwise query Roboflow REST metadata/export
    try:
        from roboflow import Roboflow  # type: ignore

        rf = Roboflow(api_key=effective_key)
        ds = rf.workspace(workspace).project(project).version(int(version)).download(
            export_format, location=str(dest)
        )
        return find_dataset_root(getattr(ds, "location", dest))
    except ImportError:
        api_url = (
            f"https://api.roboflow.com/{workspace}/{project}/{version}/{export_format}"
            f"?api_key={urllib.parse.quote(effective_key)}"
        )
        meta_file = dest / "roboflow_export_meta.json"
        _download_url_to_file(api_url, meta_file)
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            export_link = (meta.get("export") or {}).get("link")
        except Exception as exc:
            raise DatasetDownloadError(f"Invalid Roboflow API response: {exc}") from exc
        if not export_link:
            raise DatasetDownloadError(
                "Roboflow API response did not include an export download link. "
                "Install `roboflow` or download the ZIP manually and pass --raw-c."
            )
        zip_dest = dest / "roboflow_dataset.zip"
        _download_url_to_file(export_link, zip_dest)
        return safe_extract_zip(zip_dest, dest)
    except DatasetDownloadError:
        raise
    except Exception as exc:
        raise DatasetDownloadError(
            f"Roboflow download failed for '{roboflow_url}': {exc}. "
            "Download the YOLO ZIP manually and pass --raw-c <path/to/dataset.zip>."
        ) from exc


def parse_hf_repo(hf_repo: str) -> str:
    """Normalize a Hugging Face dataset repo ID (<owner>/<repo>) or URL."""
    cleaned = (hf_repo or "").strip().rstrip("/")
    if not cleaned:
        raise DatasetDownloadError("Hugging Face dataset repo cannot be empty.")

    if cleaned.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(cleaned)
        if "huggingface.co" not in parsed.netloc.lower():
            raise DatasetDownloadError(f"Invalid Hugging Face URL '{hf_repo}'.")
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 3 and parts[0] == "datasets":
            return f"{parts[1]}/{parts[2]}"
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
        raise DatasetDownloadError(
            f"Could not extract <owner>/<repo> from Hugging Face URL '{hf_repo}'."
        )

    if "/" not in cleaned or len(cleaned.split("/")) != 2:
        raise DatasetDownloadError(
            f"Invalid Hugging Face repo '{hf_repo}'. Expected '<owner>/<dataset_name>'."
        )
    return cleaned


def download_from_hf_repo(
    hf_repo: str,
    target_dir: Union[str, Path],
    token: Optional[str] = None,
) -> Path:
    """Download and extract a YOLO dataset from Hugging Face Hub into target_dir."""
    repo_id = parse_hf_repo(hf_repo)
    dest = Path(target_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    effective_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise DatasetDownloadError(
            "huggingface_hub is not installed in this environment. "
            "Install it (`pip install huggingface_hub`) and set HF_TOKEN if the dataset is gated/private, "
            "or place the downloaded YOLO folder/ZIP in backend/data/raw/dataset_c/ and pass --raw-c."
        ) from exc

    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(dest),
            token=effective_token,
        )
        return resolve_or_extract_raw_source(dest)
    except Exception as exc:
        raise DatasetDownloadError(
            f"Hugging Face download failed for '{repo_id}': {exc}. "
            "Check network access and HF_TOKEN (for private/gated datasets), or download locally "
            "and pass --raw-c backend/data/raw/dataset_c."
        ) from exc


def download_dataset_c_source(
    target_dir: Union[str, Path],
    roboflow_url: Optional[str] = None,
    hf_repo: Optional[str] = None,
    roboflow_api_key: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> Path:
    """Download optional Dataset C from either Roboflow URL or Hugging Face dataset repo."""
    if roboflow_url and hf_repo:
        raise DatasetDownloadError("Specify only one of --roboflow-url or --hf-repo, not both.")
    if roboflow_url:
        return download_from_roboflow_url(roboflow_url, target_dir, api_key=roboflow_api_key)
    if hf_repo:
        return download_from_hf_repo(hf_repo, target_dir, token=hf_token)
    raise DatasetDownloadError("Either --roboflow-url or --hf-repo must be provided.")


def parse_dataset_classes(data_yaml_path: Optional[Union[str, Path]]) -> Dict[int, str]:
    """Parse class names dictionary from a raw dataset's data.yaml file."""
    if not data_yaml_path:
        return {}

    data_yaml_path = Path(data_yaml_path)
    if not data_yaml_path.exists():
        return {}

    try:
        with open(data_yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception as e:
        logger.warning(f"Failed to read data.yaml at {data_yaml_path}: {e}")
        return {}

    if not isinstance(data, dict):
        return {}

    names = data.get("names", [])
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    elif isinstance(names, dict):
        return {int(idx): str(name) for idx, name in names.items()}
    return {}


def parse_dataset_classes_txt(classes_txt_path: Optional[Union[str, Path]]) -> Dict[int, str]:
    """Parse newline-delimited YOLO class names from a classes.txt file."""
    if not classes_txt_path:
        return {}
    path = Path(classes_txt_path)
    if not path.exists():
        return {}
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    return {idx: name for idx, name in enumerate(lines)}


def _build_raw_class_mapping(
    raw_classes: Dict[int, str],
    raw_class_instance_counts: Dict[str, int],
    config: ClassesConfig,
) -> List[Dict[str, Any]]:
    """Build deterministic source-to-target label mapping entries for a raw dataset."""
    entries: List[Dict[str, Any]] = []
    seen_names: Set[str] = set()

    ordered_pairs: List[Tuple[Optional[int], str]] = [
        (cid, cname) for cid, cname in sorted(raw_classes.items(), key=lambda kv: kv[0])
    ]
    for cname in sorted(raw_class_instance_counts.keys()):
        if cname not in raw_classes.values():
            ordered_pairs.append((None, cname))

    for raw_cid, raw_cname in ordered_pairs:
        if raw_cname in seen_names:
            continue
        seen_names.add(raw_cname)
        instances = int(raw_class_instance_counts.get(raw_cname, 0))
        try:
            canonical_name = config.resolve_alias(raw_cname)
            canonical_id = config.get_class_id(canonical_name)
            entries.append(
                {
                    "raw_id": raw_cid,
                    "raw_name": raw_cname,
                    "target_class": canonical_name,
                    "target_id": canonical_id,
                    "status": "mapped",
                    "raw_instances": instances,
                }
            )
        except ValueError:
            status = "dropped_non_defect" if config.is_non_defect_label(raw_cname) else "dropped_unmapped"
            entries.append(
                {
                    "raw_id": raw_cid,
                    "raw_name": raw_cname,
                    "target_class": None,
                    "target_id": None,
                    "status": status,
                    "raw_instances": instances,
                }
            )

    return entries


def find_image_label_pairs(root_dir: Path) -> List[Tuple[Path, Optional[Path]]]:
    """Find all image files in a dataset directory paired with their corresponding .txt label files.
    
    Supports:
    - Standard YOLO split folders: split/images/ and split/labels/
    - Flat folders with images and labels side-by-side
    - Nested directory scans
    """
    pairs: List[Tuple[Path, Optional[Path]]] = []
    seen_images: Set[Path] = set()

    # Search for all image files recursively in deterministic sorted order
    for file_path in sorted(root_dir.rglob("*")):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        if file_path in seen_images:
            continue

        seen_images.add(file_path)

        # 1. Look in corresponding labels folder (standard YOLO: path/.../images/... -> path/.../labels/...)
        candidate_label: Optional[Path] = None
        parts = list(file_path.parts)
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            parts[idx] = "labels"
            label_in_labels_dir = Path(*parts).with_suffix(".txt")
            if label_in_labels_dir.exists():
                candidate_label = label_in_labels_dir

        # 2. Look in same directory as the image
        if candidate_label is None:
            same_dir_label = file_path.with_suffix(".txt")
            if same_dir_label.exists():
                candidate_label = same_dir_label

        # 3. Look in sibling labels directory
        if candidate_label is None:
            sibling_labels_dir = file_path.parent.parent / "labels" / f"{file_path.stem}.txt"
            if sibling_labels_dir.exists():
                candidate_label = sibling_labels_dir

        pairs.append((file_path, candidate_label))

    return pairs


def load_coco_annotations_fallback(
    coco_json_path: Path,
    images_dir: Path,
    source_tag: str,
    config: ClassesConfig,
) -> Tuple[List[SampleItem], Dict[str, Any]]:
    """Fallback loader for COCO JSON formatted datasets (e.g. _annotations.coco.json)."""
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco_data = json.load(f)

    # Categories
    categories = {cat["id"]: cat["name"] for cat in coco_data.get("categories", [])}

    # Images map
    images_info = {img["id"]: img for img in coco_data.get("images", [])}

    # Group annotations by image_id
    img_bboxes: Dict[int, List[BBox]] = {img_id: [] for img_id in images_info}
    img_raw_box_counts: Dict[int, int] = {img_id: 0 for img_id in images_info}
    dropped_classes: Dict[str, int] = {}
    raw_class_instance_counts: Dict[str, int] = {str(name): 0 for name in categories.values()}
    class_instance_counts: Dict[str, int] = {name: 0 for name in config.classes.values()}
    malformed_lines = 0
    total_boxes_loaded = 0
    dropped_all_boxes_images = 0

    for ann in coco_data.get("annotations", []):
        img_id = ann.get("image_id")
        if img_id not in images_info:
            continue

        img_meta = images_info[img_id]
        im_w = float(img_meta.get("width", 1.0))
        im_h = float(img_meta.get("height", 1.0))
        if im_w <= 0 or im_h <= 0:
            continue

        cat_name = categories.get(ann.get("category_id"))
        if not cat_name:
            continue

        img_raw_box_counts[img_id] += 1
        raw_class_instance_counts[cat_name] = raw_class_instance_counts.get(cat_name, 0) + 1

        try:
            canonical_name = config.resolve_alias(cat_name)
            canonical_id = config.get_class_id(canonical_name)
        except ValueError:
            dropped_classes[cat_name] = dropped_classes.get(cat_name, 0) + 1
            continue

        bbox_raw = ann.get("bbox", [])
        if len(bbox_raw) < 4:
            malformed_lines += 1
            continue

        # COCO bbox: [x_min, y_min, width, height] in pixels
        x_min, y_min, w_px, h_px = bbox_raw[:4]
        xc_norm = (x_min + w_px / 2.0) / im_w
        yc_norm = (y_min + h_px / 2.0) / im_h
        w_norm = w_px / im_w
        h_norm = h_px / im_h

        clamped = clamp_and_validate_bbox(canonical_id, xc_norm, yc_norm, w_norm, h_norm)
        if clamped:
            img_bboxes[img_id].append(clamped)
            class_instance_counts[canonical_name] += 1
            total_boxes_loaded += 1

    samples: List[SampleItem] = []
    for img_id, img_meta in images_info.items():
        file_name = img_meta.get("file_name", "")
        img_path = images_dir / file_name
        if not img_path.exists():
            # Search recursively
            found = list(images_dir.rglob(file_name))
            if found:
                img_path = found[0]
            else:
                continue

        bboxes_for_img = img_bboxes.get(img_id, [])
        if img_raw_box_counts.get(img_id, 0) > 0 and not bboxes_for_img:
            dropped_all_boxes_images += 1
            continue

        samples.append(
            SampleItem(
                image_path=img_path,
                source_tag=source_tag,
                bboxes=bboxes_for_img,
                label_path=coco_json_path,
                original_stem=img_path.stem,
            )
        )

    raw_classes_dict = {int(cid): str(cname) for cid, cname in categories.items()}
    stats = {
        "source_tag": source_tag,
        "raw_root": str(images_dir),
        "format": "coco",
        "status": "ingested" if samples else "empty",
        "total_images": len(samples),
        "total_images_found": len(samples),
        "total_labels_found": len(samples) if coco_data.get("annotations") else 0,
        "total_boxes_loaded": total_boxes_loaded,
        "dropped_unmapped_classes": dropped_classes,
        "dropped_all_boxes_images": dropped_all_boxes_images,
        "malformed_lines_skipped": malformed_lines,
        "class_instance_counts": class_instance_counts,
        "raw_class_names": {str(k): v for k, v in raw_classes_dict.items()},
        "raw_class_instance_counts": raw_class_instance_counts,
        "raw_class_mapping": _build_raw_class_mapping(
            raw_classes_dict, raw_class_instance_counts, config
        ),
    }
    return samples, stats


def load_and_harmonize_dataset(
    raw_dir: Union[str, Path],
    source_tag: str,
    config: Optional[ClassesConfig] = None,
) -> Tuple[List[SampleItem], Dict[str, Any]]:
    """Load, inspect, and harmonize a raw dataset into canonical 5-class YOLO format.
    
    Returns:
        (samples, stats_dict)
    """
    if config is None:
        config = load_classes_config()

    root_dir = find_dataset_root(raw_dir)
    logger.info(f"Loading dataset [{source_tag}] from resolved root: {root_dir}")

    # Fallback to COCO if no .txt files are present but COCO JSON exists
    coco_json_candidates = list(root_dir.rglob("_annotations.coco.json")) + list(
        root_dir.rglob("annotations.json")
    )
    yolo_pairs = find_image_label_pairs(root_dir)

    has_yolo_labels = any(lbl is not None for _, lbl in yolo_pairs)

    if not has_yolo_labels and coco_json_candidates:
        logger.info(f"YOLO labels not found, falling back to COCO JSON: {coco_json_candidates[0]}")
        return load_coco_annotations_fallback(
            coco_json_candidates[0], root_dir, source_tag, config
        )

    # Standard YOLO path
    data_yaml_path = root_dir / "data.yaml"
    raw_classes = parse_dataset_classes(data_yaml_path)
    if not raw_classes:
        classes_txt_path = root_dir / "classes.txt"
        raw_classes = parse_dataset_classes_txt(classes_txt_path)
        if raw_classes:
            logger.info(f"Parsed {len(raw_classes)} raw class names from {classes_txt_path}")
        elif yolo_pairs:
            logger.warning(
                f"No data.yaml or classes.txt found in {root_dir}; "
                "falling back to canonical class IDs 0-4 if numeric IDs match."
            )
    else:
        logger.info(f"Parsed {len(raw_classes)} raw class names from {data_yaml_path}")

    samples: List[SampleItem] = []
    dropped_classes: Dict[str, int] = {}
    malformed_lines_skipped = 0
    total_boxes_loaded = 0
    dropped_all_boxes_images = 0
    class_instance_counts: Dict[str, int] = {name: 0 for name in config.classes.values()}
    raw_class_instance_counts: Dict[str, int] = {name: 0 for name in raw_classes.values()}

    for img_path, lbl_path in yolo_pairs:
        valid_bboxes: List[BBox] = []
        raw_boxes_in_file = 0

        if lbl_path and lbl_path.exists():
            try:
                content = lbl_path.read_text(encoding="utf-8", errors="ignore")
                for line in content.splitlines():
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue

                    raw_boxes_in_file += 1
                    parts = line.split()
                    if len(parts) < 5:
                        malformed_lines_skipped += 1
                        continue

                    try:
                        raw_cid = int(parts[0])
                        xc = float(parts[1])
                        yc = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                    except (ValueError, TypeError):
                        malformed_lines_skipped += 1
                        continue

                    if raw_classes:
                        raw_cname = raw_classes.get(raw_cid, str(raw_cid))
                    elif raw_cid in config.classes:
                        # Fallback to canonical taxonomy when raw dataset omits data.yaml/classes.txt
                        raw_cname = config.get_class_name(raw_cid)
                    else:
                        raw_cname = str(raw_cid)

                    raw_class_instance_counts[raw_cname] = (
                        raw_class_instance_counts.get(raw_cname, 0) + 1
                    )

                    # Resolve alias to canonical class
                    try:
                        canonical_name = config.resolve_alias(raw_cname)
                        canonical_id = config.get_class_id(canonical_name)
                    except ValueError:
                        # Unmapped or non-defect / intact class (e.g. fastener_present)
                        dropped_classes[raw_cname] = dropped_classes.get(raw_cname, 0) + 1
                        continue

                    clamped = clamp_and_validate_bbox(canonical_id, xc, yc, w, h)
                    if clamped is None:
                        malformed_lines_skipped += 1
                        continue

                    valid_bboxes.append(clamped)
                    class_instance_counts[canonical_name] += 1
                    total_boxes_loaded += 1

            except Exception as e:
                logger.warning(f"Error reading label file {lbl_path}: {e}")

        # Skip images whose every raw box was unmapped/dropped or invalid so they are not
        # written as false empty background negatives; preserve genuinely empty raw labels.
        if raw_boxes_in_file > 0 and not valid_bboxes:
            dropped_all_boxes_images += 1
            continue

        samples.append(
            SampleItem(
                image_path=img_path,
                source_tag=source_tag,
                bboxes=valid_bboxes,
                label_path=lbl_path,
                original_stem=img_path.stem,
            )
        )

    effective_raw_classes = raw_classes or {
        idx: name for idx, name in config.classes.items() if raw_class_instance_counts.get(name, 0) > 0
    }
    raw_class_mapping = _build_raw_class_mapping(
        effective_raw_classes, raw_class_instance_counts, config
    )

    stats = {
        "source_tag": source_tag,
        "raw_root": str(root_dir),
        "format": "yolo",
        "status": "ingested" if samples else "empty",
        "total_images_found": len(samples),
        "total_labels_found": sum(1 for _, lbl in yolo_pairs if lbl is not None),
        "total_boxes_loaded": total_boxes_loaded,
        "dropped_unmapped_classes": dropped_classes,
        "dropped_all_boxes_images": dropped_all_boxes_images,
        "malformed_lines_skipped": malformed_lines_skipped,
        "class_instance_counts": class_instance_counts,
        "raw_class_names": {str(k): v for k, v in effective_raw_classes.items()},
        "raw_class_instance_counts": raw_class_instance_counts,
        "raw_class_mapping": raw_class_mapping,
    }

    logger.info(
        f"[{source_tag}] Successfully loaded {len(samples)} images, {total_boxes_loaded} valid boxes, "
        f"dropped unmapped: {dropped_classes}, dropped all-box-filtered images: {dropped_all_boxes_images}"
    )
    return samples, stats


def ingest_raw_sources(
    sources: Sequence[Tuple[str, Union[str, Path], str]],
    config: Optional[ClassesConfig] = None,
) -> Tuple[List[SampleItem], Dict[str, Any]]:
    """Ingest and harmonize multiple raw dataset directories (e.g. dataset_a, dataset_b, dataset_c, dataset_d).

    Each item in ``sources`` is a ``(source_name, raw_dir, source_tag)`` tuple.
    Missing or empty optional directories are recorded cleanly in ``source_stats`` without failing.
    """
    if config is None:
        config = load_classes_config()

    all_samples: List[SampleItem] = []
    source_stats: Dict[str, Any] = {}

    for source_name, raw_dir, source_tag in sources:
        raw_path = Path(raw_dir)
        if not raw_path.exists():
            logger.info(f"Raw source '{source_name}' not found at {raw_path} (skipping).")
            source_stats[source_name] = {
                "source_tag": source_tag,
                "raw_root": str(raw_path.resolve()),
                "format": "yolo",
                "status": "not_provided",
                "total_images_found": 0,
                "total_labels_found": 0,
                "total_boxes_loaded": 0,
                "dropped_unmapped_classes": {},
                "dropped_all_boxes_images": 0,
                "malformed_lines_skipped": 0,
                "class_instance_counts": {name: 0 for name in config.classes.values()},
                "raw_class_names": {},
                "raw_class_instance_counts": {},
                "raw_class_mapping": [],
            }
            continue

        resolved_source = resolve_or_extract_raw_source(raw_path)
        samples, stats = load_and_harmonize_dataset(resolved_source, source_tag=source_tag, config=config)
        all_samples.extend(samples)
        source_stats[source_name] = stats

    return all_samples, source_stats


def audit_label_mappings(
    config: Optional[ClassesConfig] = None,
    source_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Audit classes.yaml alias mappings and raw dataset label mappings.

    Verifies that no intact / non-defect labels (such as ``fastener_present`` or
    ``sleeper_present``) resolve into ``missing_fastener``, ``sleeper_misalignment``,
    or any canonical defect class, and produces a structured source-to-target summary.
    """
    if config is None:
        config = load_classes_config()

    non_defect_checked = sorted(
        {str(lbl).strip().lower() for lbl in list(NON_DEFECT_GUARD_LABELS) + list(config.non_defect_labels) if str(lbl).strip()}
    )
    violations: List[Dict[str, str]] = []

    for label in non_defect_checked:
        try:
            mapped_target = config.resolve_alias(label)
            violations.append(
                {
                    "non_defect_label": label,
                    "mapped_to": mapped_target,
                    "reason": "Intact/non-defect label must not resolve to a canonical defect class.",
                }
            )
        except ValueError:
            pass

    configured_aliases_by_target: Dict[str, List[str]] = {
        cname: [] for cname in config.classes.values()
    }
    for alias, target in config.aliases.items():
        if target in configured_aliases_by_target:
            configured_aliases_by_target[target].append(alias)

    source_to_target_mappings: Dict[str, Any] = {}
    total_raw_boxes = 0
    total_mapped_boxes = 0
    total_dropped_boxes = 0
    dropped_by_label: Dict[str, int] = {}

    for source_name, stats in (source_stats or {}).items():
        raw_mapping = stats.get("raw_class_mapping", [])
        mapped_labels = [entry for entry in raw_mapping if entry.get("status") == "mapped"]
        dropped_labels = [entry for entry in raw_mapping if entry.get("status") != "mapped"]

        src_mapped_boxes = int(stats.get("total_boxes_loaded", 0))
        src_dropped_map = stats.get("dropped_unmapped_classes", {}) or {}
        src_dropped_boxes = sum(int(v) for v in src_dropped_map.values())

        total_mapped_boxes += src_mapped_boxes
        total_dropped_boxes += src_dropped_boxes
        total_raw_boxes += src_mapped_boxes + src_dropped_boxes

        for lbl_name, cnt in src_dropped_map.items():
            dropped_by_label[lbl_name] = dropped_by_label.get(lbl_name, 0) + int(cnt)

        source_to_target_mappings[source_name] = {
            "source_tag": stats.get("source_tag"),
            "status": stats.get("status", "unknown"),
            "raw_root": stats.get("raw_root"),
            "mapped_labels": mapped_labels,
            "dropped_labels": dropped_labels,
        }

    return {
        "audit_passed": len(violations) == 0,
        "non_defect_guard_verified": len(violations) == 0,
        "non_defect_labels_checked": non_defect_checked,
        "violations": violations,
        "canonical_classes": {str(k): v for k, v in config.classes.items()},
        "configured_aliases_by_target": configured_aliases_by_target,
        "source_to_target_mappings": source_to_target_mappings,
        "totals": {
            "total_raw_boxes": total_raw_boxes,
            "total_mapped_boxes": total_mapped_boxes,
            "total_dropped_boxes": total_dropped_boxes,
            "dropped_by_label": dropped_by_label,
        },
    }


def get_dataset_c_ingestion_guide() -> Dict[str, Any]:
    """Return structured instructions for adding real obstacle & sleeper_misalignment YOLO labels.

    How to add real ``obstacle`` (class 3) and ``sleeper_misalignment`` (class 4) annotations:
    1. Place annotated images and YOLO ``.txt`` labels under ``backend/data/raw/dataset_c/``
       using either ``images/`` + ``labels/`` or ``train/images/`` + ``train/labels/`` layout.
    2. Include a ``data.yaml`` listing class names matching canonical names or aliases in
       ``backend/configs/classes.yaml`` (e.g. ``obstacle``, ``foreign_object``, ``rock``,
       ``debris``, ``sleeper_misalignment``, ``misaligned_sleeper``, ``broken_sleeper``,
       ``tie_misalignment``). Without ``data.yaml``, integer IDs ``3`` and ``4`` map
       directly to ``obstacle`` and ``sleeper_misalignment``.
    3. Re-run ``python backend/scripts/prepare_dataset.py --raw-c backend/data/raw/dataset_c``
       (add ``--dry-run`` to preview counts before writing ``backend/data/processed/``).
    """
    return {
        "target_directory": "backend/data/raw/dataset_c",
        "cli_flag": "--raw-c backend/data/raw/dataset_c",
        "optional_sleeper_directory": "backend/data/raw/dataset_d",
        "optional_sleeper_flag": "--raw-d backend/data/raw/dataset_d",
        "accepted_layouts": [
            "dataset_c/data.yaml + dataset_c/images/*.jpg + dataset_c/labels/*.txt",
            "dataset_c/data.yaml + dataset_c/train/images/*.jpg + dataset_c/train/labels/*.txt",
        ],
        "canonical_ids": {"obstacle": 3, "sleeper_misalignment": 4},
        "accepted_aliases": {
            "obstacle": [
                "obstacle",
                "object",
                "foreign_object",
                "rock",
                "stone",
                "debris",
                "boulder",
                "rail_obstacle",
                "track_obstacle",
                "animal",
                "car",
                "person",
                "trash",
                "tree",
            ],
            "sleeper_misalignment": [
                "sleeper_misalignment",
                "misaligned_sleeper",
                "broken_sleeper",
                "defective_sleeper",
                "damaged_sleeper",
                "cracked_sleeper",
                "skewed_sleeper",
                "displaced_sleeper",
                "tie_defect",
                "tie_misalignment",
                "sleeper_defect",
            ],
        },
        "recommended_roboflow_sources": [
            "railway-research/railway-track-obstacle-detection-gca3w",
            "model-train-np/railway-defect-detection-xomw5",
        ],
        "command": "python backend/scripts/prepare_dataset.py --raw-c backend/data/raw/dataset_c --raw-d backend/data/raw/dataset_d",
    }


def split_dataset(
    samples: List[SampleItem],
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[SampleItem]]:
    """Deterministically split samples into train (70%), val (20%), and test (10%)."""
    if not samples:
        return {"train": [], "val": [], "test": []}

    total = len(samples)
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-4:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}")

    # Deterministic shuffle
    shuffled = list(samples)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_train = int(round(total * train_ratio))
    n_val = int(round(total * val_ratio))
    n_test = total - n_train - n_val

    # Edge cases for small sample counts (e.g. unit tests)
    if total >= 3:
        if n_train == 0 and train_ratio > 0:
            n_train = 1
        if n_val == 0 and val_ratio > 0:
            n_val = 1
        if n_test == 0 and test_ratio > 0:
            n_test = 1
        # Re-balance to sum to total
        diff = (n_train + n_val + n_test) - total
        if diff > 0 and n_train > diff:
            n_train -= diff

    train_set = shuffled[:n_train]
    val_set = shuffled[n_train : n_train + n_val]
    test_set = shuffled[n_train + n_val :]

    return {"train": train_set, "val": val_set, "test": test_set}


def create_drone_augmentation_pipeline(seed: Optional[int] = 42) -> A.Compose:
    """Create an Albumentations composition for drone-vision perturbations.
    
    Includes:
    - Safe rotation within ±15 degrees with reflection border
    - Motion blur simulating drone vibration / transit
    - Illumination changes (brightness/contrast)
    - Atmospheric weather effects (fog/rain)
    - YOLO bbox bounding parameter enforcement (min_visibility=0.3)
    """
    return A.Compose(
        [
            A.Rotate(limit=15, p=0.7, border_mode=cv2.BORDER_REFLECT_101),
            A.MotionBlur(blur_limit=(3, 7), p=0.3),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
            A.OneOf(
                [
                    A.RandomFog(p=0.5),
                    A.RandomRain(p=0.5),
                ],
                p=0.3,
            ),
        ],
        bbox_params=A.BboxParams(
            format=DRONE_AUGMENTATION_SPEC["bbox_format"],
            label_fields=["class_labels"],
            min_visibility=DRONE_AUGMENTATION_SPEC["bbox_min_visibility"],
        ),
        seed=seed,
    )


def get_augmentation_config_summary(augment_factor: float, seed: int) -> Dict[str, Any]:
    """Return deterministic augmentation configuration metadata for provenance logging."""
    return {
        "augment_factor": float(augment_factor),
        "seed": int(seed),
        "applied_to_splits": list(DRONE_AUGMENTATION_SPEC["applied_to_splits"]),
        "bbox_format": DRONE_AUGMENTATION_SPEC["bbox_format"],
        "bbox_min_visibility": DRONE_AUGMENTATION_SPEC["bbox_min_visibility"],
        "transforms": DRONE_AUGMENTATION_SPEC["transforms"],
    }


def augment_sample(
    image: np.ndarray,
    bboxes: List[BBox],
    augmentor: A.Compose,
) -> Tuple[np.ndarray, List[BBox]]:
    """Apply drone vision augmentations to an image and its bounding boxes."""
    if image is None or image.size == 0:
        return image, bboxes

    alb_bboxes = [b.to_albumentations_bbox() for b in bboxes]
    class_labels = [b.class_id for b in bboxes]

    try:
        transformed = augmentor(image=image, bboxes=alb_bboxes, class_labels=class_labels)
        aug_image = transformed["image"]
        aug_bboxes_raw = transformed["bboxes"]
        aug_labels_raw = transformed["class_labels"]

        valid_aug_bboxes: List[BBox] = []
        for raw_box, cid in zip(aug_bboxes_raw, aug_labels_raw):
            clamped = clamp_and_validate_bbox(
                int(cid), raw_box[0], raw_box[1], raw_box[2], raw_box[3]
            )
            if clamped:
                valid_aug_bboxes.append(clamped)

        return aug_image, valid_aug_bboxes
    except Exception as e:
        logger.warning(f"Augmentation skipped for sample due to: {e}")
        return image, bboxes


def make_unique_stem(existing_stems: Set[str], prefix: str, original_stem: str) -> str:
    """Generate a collision-free filename stem prefixed with source tag."""
    base = f"{prefix}_{original_stem}"
    if base not in existing_stems:
        existing_stems.add(base)
        return base

    idx = 1
    while f"{base}_{idx}" in existing_stems:
        idx += 1
    unique_stem = f"{base}_{idx}"
    existing_stems.add(unique_stem)
    return unique_stem


def write_processed_dataset(
    splits: Dict[str, List[SampleItem]],
    out_dir: Union[str, Path],
    config: Optional[ClassesConfig] = None,
    augment_factor: float = 0.2,
    seed: int = 42,
    dry_run: bool = False,
    source_stats: Optional[Dict[str, Any]] = None,
    split_ratios: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Write harmonized and split dataset to backend/data/processed with optional augmentation.
    
    Generates backend/data/processed/dataset_report.json with full provenance metadata,
    label mapping audit summary, deterministic reproducibility config, and class coverage.
    """
    if config is None:
        config = load_classes_config()

    out_dir = Path(out_dir).resolve()
    logger.info(f"Target processed directory: {out_dir} (dry_run={dry_run})")

    effective_split_ratios = dict(split_ratios or DEFAULT_SPLIT_RATIOS)

    # Destination directories (clean stale files on non-dry runs so counts stay exact)
    split_names = ["train", "val", "test"]
    if not dry_run:
        for split in split_names:
            img_split_dir = out_dir / "images" / split
            lbl_split_dir = out_dir / "labels" / split
            if img_split_dir.exists():
                shutil.rmtree(img_split_dir)
            if lbl_split_dir.exists():
                shutil.rmtree(lbl_split_dir)
            cache_file = out_dir / "labels" / f"{split}.cache"
            if cache_file.exists():
                cache_file.unlink()
            img_split_dir.mkdir(parents=True, exist_ok=True)
            lbl_split_dir.mkdir(parents=True, exist_ok=True)

    augmentor = create_drone_augmentation_pipeline(seed=seed)
    rng = random.Random(seed)

    split_reports: Dict[str, Any] = {}
    used_stems: Set[str] = set()
    duplicate_stems_renamed = 0
    total_processed_images = 0
    total_augmented_images = 0

    canonical_names = {idx: name for idx, name in config.classes.items()}

    for split in split_names:
        sample_list = splits.get(split, [])
        class_instances = {name: 0 for name in canonical_names.values()}
        split_orig_count = 0
        split_aug_count = 0

        for sample in sample_list:
            base_stem = f"{sample.source_tag}_{sample.original_stem}"
            if base_stem in used_stems:
                duplicate_stems_renamed += 1
            unique_stem = make_unique_stem(used_stems, sample.source_tag, sample.original_stem)
            ext = sample.image_path.suffix.lower() if sample.image_path.suffix else ".jpg"

            dest_img = out_dir / "images" / split / f"{unique_stem}{ext}"
            dest_lbl = out_dir / "labels" / split / f"{unique_stem}.txt"

            if not dry_run:
                # Copy image
                try:
                    shutil.copy2(sample.image_path, dest_img)
                except Exception as e:
                    logger.error(f"Failed to copy image {sample.image_path} to {dest_img}: {e}")
                    continue

                # Write label file
                label_lines = [b.to_yolo_line() for b in sample.bboxes]
                dest_lbl.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

            split_orig_count += 1
            for b in sample.bboxes:
                cname = canonical_names.get(b.class_id, "unknown")
                class_instances[cname] = class_instances.get(cname, 0) + 1

        # Apply augmentations strictly to the 'train' split
        if split == "train" and augment_factor > 0 and sample_list:
            num_to_augment = (
                int(round(len(sample_list) * augment_factor))
                if augment_factor <= 1.0
                else int(augment_factor)
            )
            # Select samples to augment
            candidates = sample_list if num_to_augment >= len(sample_list) else rng.sample(sample_list, num_to_augment)

            for idx, sample in enumerate(candidates, start=1):
                ext = sample.image_path.suffix.lower() if sample.image_path.suffix else ".jpg"
                aug_stem = f"{sample.source_tag}_{sample.original_stem}_aug{idx}"
                aug_img_path = out_dir / "images" / "train" / f"{aug_stem}{ext}"
                aug_lbl_path = out_dir / "labels" / "train" / f"{aug_stem}.txt"

                if not dry_run:
                    img_mat = cv2.imread(str(sample.image_path))
                    if img_mat is None:
                        logger.warning(f"Could not load image for augmentation: {sample.image_path}")
                        continue

                    aug_img, aug_boxes = augment_sample(img_mat, sample.bboxes, augmentor)
                    cv2.imwrite(str(aug_img_path), aug_img)

                    aug_lines = [b.to_yolo_line() for b in aug_boxes]
                    aug_lbl_path.write_text("\n".join(aug_lines) + ("\n" if aug_lines else ""), encoding="utf-8")

                    for b in aug_boxes:
                        cname = canonical_names.get(b.class_id, "unknown")
                        class_instances[cname] = class_instances.get(cname, 0) + 1
                else:
                    # Simulation in dry run
                    for b in sample.bboxes:
                        cname = canonical_names.get(b.class_id, "unknown")
                        class_instances[cname] = class_instances.get(cname, 0) + 1

                split_aug_count += 1

        total_processed_images += (split_orig_count + split_aug_count)
        total_augmented_images += split_aug_count

        split_reports[split] = {
            "original_images": split_orig_count,
            "augmented_images": split_aug_count,
            "total_images": split_orig_count + split_aug_count,
            "class_instances": class_instances,
        }

    # Class coverage & zero-sample diagnostics
    class_coverage: Dict[str, Any] = {}
    zero_sample_classes: List[str] = []
    zero_test_sample_classes: List[str] = []

    for cid, cname in sorted(config.classes.items(), key=lambda kv: kv[0]):
        train_boxes = int(split_reports.get("train", {}).get("class_instances", {}).get(cname, 0))
        val_boxes = int(split_reports.get("val", {}).get("class_instances", {}).get(cname, 0))
        test_boxes = int(split_reports.get("test", {}).get("class_instances", {}).get(cname, 0))
        total_boxes = train_boxes + val_boxes + test_boxes
        if total_boxes == 0:
            zero_sample_classes.append(cname)
        if test_boxes == 0:
            zero_test_sample_classes.append(cname)
        class_coverage[cname] = {
            "class_id": cid,
            "train_boxes": train_boxes,
            "val_boxes": val_boxes,
            "test_boxes": test_boxes,
            "total_boxes": total_boxes,
            "evaluation_status": "Evaluated" if test_boxes > 0 else "N/A (0 test samples)",
        }

    label_mapping_summary = audit_label_mappings(config=config, source_stats=source_stats)

    source_contributions: Dict[str, Any] = {}
    total_dropped_all_boxes_images = 0
    total_malformed_lines_skipped = 0
    for src_name, st in (source_stats or {}).items():
        src_dropped_all = int(st.get("dropped_all_boxes_images", 0))
        src_malformed = int(st.get("malformed_lines_skipped", 0))
        total_dropped_all_boxes_images += src_dropped_all
        total_malformed_lines_skipped += src_malformed
        source_contributions[src_name] = {
            "source_tag": st.get("source_tag"),
            "status": st.get("status", "unknown"),
            "images_ingested": int(st.get("total_images_found", 0)),
            "boxes_loaded": int(st.get("total_boxes_loaded", 0)),
            "dropped_all_boxes_images": src_dropped_all,
            "malformed_lines_skipped": src_malformed,
            "dropped_unmapped_boxes": sum(
                int(v) for v in (st.get("dropped_unmapped_classes") or {}).values()
            ),
            "class_instance_counts": dict(st.get("class_instance_counts") or {}),
        }

    # Consolidated report
    report: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "processed_dir": str(out_dir),
        "dry_run": dry_run,
        "reproducibility": {
            "seed": int(seed),
            "split_ratios": effective_split_ratios,
            "deterministic_file_ordering": True,
        },
        "augmentation_config": get_augmentation_config_summary(augment_factor=augment_factor, seed=seed),
        "sources": source_stats or {},
        "source_contributions": source_contributions,
        "label_mapping_summary": label_mapping_summary,
        "dropped_all_boxes_images": total_dropped_all_boxes_images,
        "malformed_lines_skipped": total_malformed_lines_skipped,
        "duplicate_stems_renamed": duplicate_stems_renamed,
        "split_counts": split_reports,
        "class_coverage": class_coverage,
        "zero_sample_classes": zero_sample_classes,
        "zero_test_sample_classes": zero_test_sample_classes,
        "total_processed_images": total_processed_images,
        "augmented_sample_count": total_augmented_images,
        "canonical_classes": {str(k): v for k, v in config.classes.items()},
    }

    if zero_sample_classes:
        report["missing_classes_ingestion_guide"] = get_dataset_c_ingestion_guide()

    if not dry_run:
        report_file = out_dir / "dataset_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Dataset report saved successfully to {report_file}")

    return report


def update_railway_dataset_yaml(
    yaml_path: Union[str, Path],
    processed_dir: Union[str, Path],
    config: Optional[ClassesConfig] = None,
) -> Path:
    """Update or validate backend/configs/railway_dataset.yaml to point to processed splits."""
    if config is None:
        config = load_classes_config()

    yaml_path = Path(yaml_path).resolve()
    processed_dir = Path(processed_dir).resolve()

    # Determine relative path from config directory to processed directory
    try:
        rel_path = os.path.relpath(processed_dir, yaml_path.parent).replace("\\", "/")
    except ValueError:
        rel_path = str(processed_dir).replace("\\", "/")

    content = {
        "path": rel_path,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(config.classes),
        "names": {idx: name for idx, name in config.classes.items()},
    }

    header = (
        "# ==============================================================================\n"
        "# AI-Based Multi-Defect Railway Monitoring and Severity Assessment\n"
        "# Ultralytics YOLO Dataset Configuration (Auto-Generated / Validated)\n"
        "# ==============================================================================\n\n"
    )

    yaml_str = yaml.dump(content, sort_keys=False, default_flow_style=False)
    yaml_path.write_text(header + yaml_str, encoding="utf-8")
    logger.info(f"Updated YOLO dataset configuration at {yaml_path}")
    return yaml_path
