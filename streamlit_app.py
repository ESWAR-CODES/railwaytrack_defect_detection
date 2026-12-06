"""Streamlit Deployment Application for AI-Based Multi-Defect Railway Monitoring.

Provides an interactive drone-vision inspection dashboard powered by a pre-trained
YOLO defect detector, deterministic severity engine, and Track Risk Index (TRI)
scoring pipeline.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

# Ensure repository root is on sys.path for clean backend imports
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.engine.config_loader import ClassesConfig, load_classes_config  # noqa: E402
from backend.engine.inference_service import InferenceService  # noqa: E402
from backend.engine.severity_engine import FrameAnalysis  # noqa: E402

# ------------------------------------------------------------------------------
# Paths & Constants
# ------------------------------------------------------------------------------

MODEL_PATH = ROOT_DIR / "backend" / "models" / "best.pt"
METRICS_PATH = ROOT_DIR / "backend" / "models" / "evaluation_metrics.json"
DEMO_SAMPLES_DIR = ROOT_DIR / "backend" / "data" / "demo_samples"
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

NAVY = "#0B132B"
NAVY_SURFACE = "#1C2541"
GOLD = "#F5A623"
GOLD_DARK = "#D98E16"
IVORY = "#FDFBF7"
IVORY_DARK = "#F4EFE6"

SEVERITY_COLORS: Dict[str, str] = {
    "NONE": "#10B981",
    "LOW": "#D97706",
    "MEDIUM": "#EA580C",
    "HIGH": "#DC2626",
}

SEVERITY_BG_COLORS: Dict[str, str] = {
    "NONE": "#ECFDF5",
    "LOW": "#FEF3C7",
    "MEDIUM": "#FFEDD5",
    "HIGH": "#FEE2E2",
}


# ------------------------------------------------------------------------------
# Page Config & Theme Styling
# ------------------------------------------------------------------------------

st.set_page_config(
    page_title="Railway Defect Monitoring & Severity Assessment",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply Navy (#0B132B), Golden-Orange (#F5A623), and Warm Ivory (#FDFBF7) theme."""
    st.markdown(
        f"""
        <style>
        /* Global Canvas */
        .stApp {{
            background-color: {IVORY};
            color: {NAVY};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {NAVY};
            color: {IVORY};
            border-right: 3px solid {GOLD};
        }}
        section[data-testid="stSidebar"] * {{
            color: {IVORY};
        }}
        section[data-testid="stSidebar"] .stSlider label,
        section[data-testid="stSidebar"] .stCheckbox label,
        section[data-testid="stSidebar"] .stRadio label {{
            color: {IVORY} !important;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] * {{
            color: {NAVY} !important;
        }}

        /* Header Banner */
        .hero-banner {{
            background: linear-gradient(135deg, {NAVY} 0%, {NAVY_SURFACE} 100%);
            border-left: 6px solid {GOLD};
            border-radius: 10px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 18px rgba(11, 19, 43, 0.12);
        }}
        .hero-title {{
            color: {IVORY};
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.01em;
        }}
        .hero-subtitle {{
            color: #CBD5E1;
            font-size: 0.92rem;
            margin: 0;
        }}
        .hero-accent {{
            color: {GOLD};
            font-weight: 600;
        }}

        /* KPI Cards */
        .kpi-card {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid {NAVY};
            border-radius: 8px;
            padding: 0.9rem 1rem;
            box-shadow: 0 2px 8px rgba(11, 19, 43, 0.05);
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            font-weight: 600;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {NAVY};
            line-height: 1.15;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.25rem;
        }}

        /* Severity Pills & Banners */
        .severity-badge {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.85rem;
            letter-spacing: 0.04em;
            color: #FFFFFF;
        }}
        .action-banner {{
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            margin: 0.85rem 0 1.1rem 0;
            border-left: 5px solid;
            font-size: 0.92rem;
            font-weight: 500;
        }}

        /* Section Cards */
        .section-title {{
            color: {NAVY};
            font-size: 1.1rem;
            font-weight: 700;
            border-bottom: 2px solid {GOLD};
            padding-bottom: 0.3rem;
            margin: 1rem 0 0.75rem 0;
        }}
        .metrics-card {{
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid {GOLD};
            border-radius: 8px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 10px rgba(11, 19, 43, 0.05);
        }}

        /* Buttons */
        .stButton > button[kind="primary"] {{
            background-color: {GOLD};
            color: {NAVY};
            border: none;
            font-weight: 700;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {GOLD_DARK};
            color: #FFFFFF;
        }}
        .stDownloadButton > button {{
            border: 1px solid {NAVY};
            color: {NAVY};
            background-color: #FFFFFF;
            font-weight: 600;
        }}
        .stDownloadButton > button:hover {{
            border-color: {GOLD};
            background-color: {IVORY_DARK};
            color: {NAVY};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------------------
# Cached Resources & Data Loaders
# ------------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading railway defect detection model...")
def get_cached_resources() -> Tuple[InferenceService, ClassesConfig]:
    """Initialize ClassesConfig and InferenceService once per container/session."""
    classes_cfg = load_classes_config()
    service = InferenceService(model_path=MODEL_PATH, config=classes_cfg)
    return service, classes_cfg


@st.cache_data(show_spinner=False)
def load_evaluation_metrics(metrics_path_str: str) -> Optional[Dict[str, Any]]:
    """Load precomputed model evaluation metrics JSON."""
    path = Path(metrics_path_str)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _generate_synthetic_sample(sample_key: str) -> bytes:
    """Create a deterministic synthetic railway track image when demo_samples/ is empty."""
    rng = np.random.default_rng(seed=42)
    img = np.full((480, 480, 3), (115, 120, 125), dtype=np.uint8)
    noise = rng.integers(-14, 15, size=(480, 480, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    for y in range(35, 480, 75):
        cv2.rectangle(img, (50, y), (430, y + 36), (45, 38, 30), -1)
        cv2.rectangle(img, (120, y - 4), (148, y + 40), (135, 145, 150), -1)
        cv2.rectangle(img, (332, y - 4), (360, y + 40), (135, 145, 150), -1)

    cv2.rectangle(img, (128, 0), (140, 480), (185, 195, 200), -1)
    cv2.rectangle(img, (340, 0), (352, 480), (185, 195, 200), -1)

    if sample_key == "crack":
        pts = np.array([[129, 210], [134, 222], [130, 238], [138, 252]], np.int32)
        cv2.polylines(img, [pts], False, (20, 20, 20), 3)
    elif sample_key == "fastener":
        cv2.circle(img, (134, 185), 14, (70, 50, 40), -1)
    elif sample_key == "corrosion":
        for cy in range(140, 320, 10):
            cx = 346 + int(rng.integers(-3, 4))
            rad = int(rng.integers(4, 9))
            cv2.circle(img, (cx, cy), rad, (35, 80, 175), -1)

    ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return encoded.tobytes() if ok else b""


def _format_sample_display_name(filename: str, index: int) -> str:
    """Produce a concise, readable display label for a demo sample filename."""
    stem = Path(filename).stem
    clean = stem.split(".rf.")[0]
    clean = clean.replace("_jpg", "").replace("_jpeg", "").replace("_png", "")
    if len(clean) > 28:
        clean = clean[:25] + "..."
    return f"Sample {index}: {clean}"


@st.cache_data(show_spinner=False)
def list_demo_samples(samples_dir_str: str) -> List[Dict[str, Any]]:
    """List pre-loaded demo sample images or provide synthetic fallback samples."""
    samples_dir = Path(samples_dir_str)
    entries: List[Dict[str, Any]] = []

    if samples_dir.exists():
        image_files = sorted(
            p for p in samples_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        for idx, img_path in enumerate(image_files, start=1):
            entries.append(
                {
                    "id": f"demo_{idx}",
                    "filename": img_path.name,
                    "display_name": _format_sample_display_name(img_path.name, idx),
                    "path": str(img_path),
                    "is_synthetic": False,
                    "synthetic_key": "",
                }
            )

    if not entries:
        synthetic_defs = [
            ("synthetic_rail_crack.jpg", "Synthetic Fallback: Rail Crack", "crack"),
            ("synthetic_missing_fastener.jpg", "Synthetic Fallback: Missing Fastener", "fastener"),
            ("synthetic_rail_corrosion.jpg", "Synthetic Fallback: Rail Corrosion", "corrosion"),
        ]
        for idx, (fname, label, key) in enumerate(synthetic_defs, start=1):
            entries.append(
                {
                    "id": f"synthetic_{idx}",
                    "filename": fname,
                    "display_name": label,
                    "path": "",
                    "is_synthetic": True,
                    "synthetic_key": key,
                }
            )

    return entries


# ------------------------------------------------------------------------------
# Image & Report Helpers
# ------------------------------------------------------------------------------

def load_sample_bytes(sample_entry: Dict[str, Any]) -> bytes:
    """Read raw image bytes for either a disk sample or synthetic fallback."""
    if sample_entry.get("is_synthetic"):
        return _generate_synthetic_sample(sample_entry.get("synthetic_key", "crack"))
    return Path(sample_entry["path"]).read_bytes()


def decode_bytes_to_bgr(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded or sample image bytes into an OpenCV BGR array respecting EXIF."""
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        rgb = np.array(pil_img, dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        arr = np.frombuffer(raw_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image bytes.")
        return bgr


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR OpenCV image to RGB for Streamlit rendering."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def display_image_responsive(container: Any, image_rgb: np.ndarray, caption: str) -> None:
    """Render an image cleanly across Streamlit >=1.38 versions."""
    params = inspect.signature(container.image).parameters
    if "use_container_width" in params:
        container.image(image_rgb, caption=caption, use_container_width=True)
    elif "use_column_width" in params:
        container.image(image_rgb, caption=caption, use_column_width=True)
    else:
        container.image(image_rgb, caption=caption)


def build_detections_dataframe(analysis: FrameAnalysis) -> pd.DataFrame:
    """Convert FrameAnalysis detections into a clean tabular DataFrame."""
    columns = [
        "ID",
        "Defect Class",
        "Severity",
        "Confidence",
        "Area Ratio",
        "Diagonal Ratio",
        "BBox [x1, y1, x2, y2]",
        "Recommended Action",
    ]
    if not analysis.detections:
        return pd.DataFrame(columns=columns)

    rows = []
    for idx, det in enumerate(analysis.detections, start=1):
        rows.append(
            {
                "ID": idx,
                "Defect Class": det.class_name,
                "Severity": det.severity,
                "Confidence": round(det.confidence, 4),
                "Area Ratio": round(det.area_ratio, 6),
                "Diagonal Ratio": round(det.diagonal_ratio, 6),
                "BBox [x1, y1, x2, y2]": ", ".join(f"{v:.1f}" for v in det.bbox_xyxy),
                "Recommended Action": det.recommended_action,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_json_report(
    filename: str,
    image_shape: Tuple[int, int],
    analysis: FrameAnalysis,
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int,
    elapsed_ms: float,
) -> str:
    """Serialize inspection telemetry and detections into formatted JSON."""
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "filename": filename,
        "image_dimensions": {"height": int(image_shape[0]), "width": int(image_shape[1])},
        "inference_settings": {
            "confidence_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "imgsz": imgsz,
            "inference_time_ms": round(elapsed_ms, 2),
        },
        "summary": {
            "total_defects": analysis.total_defects,
            "track_risk_index": analysis.track_risk_index,
            "overall_risk_level": analysis.overall_risk_level,
            "counts_by_severity": analysis.counts_by_severity,
            "counts_by_class": analysis.counts_by_class,
            "recommended_action": analysis.recommended_action,
        },
        "detections": [d.to_dict() for d in analysis.detections],
    }
    return json.dumps(payload, indent=2)


def run_cached_inspection(
    service: InferenceService,
    raw_bytes: bytes,
    filename: str,
    conf_threshold: float,
    iou_threshold: float,
    imgsz: int,
    draw_hud: bool,
) -> Dict[str, Any]:
    """Run inspection and cache the latest result in session_state to avoid redundant reruns."""
    img_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    cache_key = (img_hash, filename, conf_threshold, iou_threshold, imgsz, draw_hud)

    cached = st.session_state.get("last_inspection")
    if cached and cached.get("cache_key") == cache_key:
        return cached

    image_bgr = decode_bytes_to_bgr(raw_bytes)
    t0 = time.perf_counter()
    analysis, annotated_bgr, annotated_jpeg = service.inspect(
        source=image_bgr,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        draw_hud=draw_hud,
        imgsz=imgsz,
        hud_title="RAIL-VISION",
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    crops = service.extract_crops(image_bgr, analysis, padding=12)

    result = {
        "cache_key": cache_key,
        "filename": filename,
        "image_bgr": image_bgr,
        "annotated_bgr": annotated_bgr,
        "annotated_jpeg": annotated_jpeg,
        "analysis": analysis,
        "crops": crops,
        "elapsed_ms": elapsed_ms,
        "imgsz": imgsz,
        "conf_threshold": conf_threshold,
        "iou_threshold": iou_threshold,
    }
    st.session_state["last_inspection"] = result
    return result


# ------------------------------------------------------------------------------
# UI Sections
# ------------------------------------------------------------------------------

def render_sidebar(service: InferenceService, classes_cfg: ClassesConfig) -> Tuple[float, float, int, bool]:
    """Render inference controls and taxonomy reference in the sidebar."""
    with st.sidebar:
        st.markdown("### Inspection Controls")

        fast_demo_mode = st.toggle(
            "Fast Demo Mode (imgsz=416)",
            value=True,
            help="Uses 416px inference resolution for faster CPU execution. Disable for 640px full resolution.",
        )
        imgsz = 416 if fast_demo_mode else 640

        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
        )
        iou_threshold = st.slider(
            "IoU NMS Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.45,
            step=0.05,
        )
        draw_hud = st.checkbox("Show Telemetry HUD Overlay", value=True)

        st.markdown("---")
        st.markdown("### Runtime Status")
        weights_ready = MODEL_PATH.exists() and service.model is not None
        weights_label = "best.pt (Active)" if weights_ready else "Fallback / Mock"
        st.markdown(f"**Weights:** `{weights_label}`")
        st.markdown(f"**Input Resolution:** `{imgsz} x {imgsz}`")
        st.markdown(f"**Defect Classes:** `{len(classes_cfg.classes)}`")

        st.markdown("---")
        st.markdown("### Canonical Classes")
        for idx, cname in classes_cfg.classes.items():
            st.markdown(f"- `{idx}`: `{cname}`")

    return conf_threshold, iou_threshold, imgsz, draw_hud


def render_model_metrics_card(metrics_data: Optional[Dict[str, Any]]) -> None:
    """Render clean Model & Evaluation Metrics summary card."""
    st.markdown('<div class="section-title">Model & Evaluation Summary</div>', unsafe_allow_html=True)

    if not metrics_data:
        st.info("Evaluation report (`backend/models/evaluation_metrics.json`) is not available.")
        return

    metrics = metrics_data.get("metrics", {})
    train_params = metrics_data.get("training_parameters", {})
    per_class = metrics.get("per_class_map", {})

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Architecture", str(train_params.get("model_name", "yolo11n.pt")).replace(".pt", "").upper())
    with col2:
        st.metric("mAP@50", f"{metrics.get('mAP50', 0.0):.4f}")
    with col3:
        st.metric("mAP@50-95", f"{metrics.get('mAP50_95', 0.0):.4f}")
    with col4:
        st.metric("Precision", f"{metrics.get('precision', 0.0):.4f}")
    with col5:
        st.metric("Recall", f"{metrics.get('recall', 0.0):.4f}")

    with st.expander("Per-Class mAP & Training Configuration", expanded=False):
        c_left, c_right = st.columns([3, 2])
        with c_left:
            if per_class:
                cls_df = pd.DataFrame(
                    [{"Defect Class": k, "mAP@50-95": round(float(v), 4)} for k, v in per_class.items()]
                )
                st.dataframe(cls_df, use_container_width=True, hide_index=True)
        with c_right:
            st.markdown(
                f"""
                <div class="metrics-card">
                    <strong>Checkpoint:</strong> <code>backend/models/best.pt</code><br/>
                    <strong>Training Epochs:</strong> {train_params.get("epochs", "-")}<br/>
                    <strong>Train Image Size:</strong> {train_params.get("imgsz", "-")} px<br/>
                    <strong>Batch Size:</strong> {train_params.get("batch", "-")}<br/>
                    <strong>Evaluation Status:</strong> <code>{metrics_data.get("status", "unknown")}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_inspection_results(result: Dict[str, Any]) -> None:
    """Render KPI metrics, side-by-side images, defect table, crops, and exports."""
    analysis: FrameAnalysis = result["analysis"]
    image_bgr: np.ndarray = result["image_bgr"]
    annotated_bgr: np.ndarray = result["annotated_bgr"]
    annotated_jpeg: bytes = result["annotated_jpeg"]
    crops = result["crops"]
    filename: str = result["filename"]
    elapsed_ms: float = result["elapsed_ms"]
    imgsz: int = result["imgsz"]
    conf_threshold: float = result["conf_threshold"]
    iou_threshold: float = result["iou_threshold"]

    risk_level = analysis.overall_risk_level
    risk_color = SEVERITY_COLORS.get(risk_level, "#10B981")
    risk_bg = SEVERITY_BG_COLORS.get(risk_level, "#ECFDF5")

    high_cnt = analysis.counts_by_severity.get("HIGH", 0)
    med_cnt = analysis.counts_by_severity.get("MEDIUM", 0)
    low_cnt = analysis.counts_by_severity.get("LOW", 0)

    # 1. KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color: {risk_color};">
                <div class="kpi-label">Track Risk Index</div>
                <div class="kpi-value">{analysis.track_risk_index:.1f} <span style="font-size:0.95rem;color:#64748B;">/ 100</span></div>
                <div class="kpi-sub">Composite severity score</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color: {risk_color};">
                <div class="kpi-label">Overall Severity</div>
                <div style="margin-top:0.35rem;">
                    <span class="severity-badge" style="background-color:{risk_color};">{risk_level}</span>
                </div>
                <div class="kpi-sub">{analysis.total_defects} total defect(s)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color: {SEVERITY_COLORS['HIGH']};">
                <div class="kpi-label">High Severity</div>
                <div class="kpi-value" style="color:{SEVERITY_COLORS['HIGH']};">{high_cnt}</div>
                <div class="kpi-sub">Immediate action</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color: {SEVERITY_COLORS['MEDIUM']};">
                <div class="kpi-label">Medium Severity</div>
                <div class="kpi-value" style="color:{SEVERITY_COLORS['MEDIUM']};">{med_cnt}</div>
                <div class="kpi-sub">Scheduled repair</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color: {SEVERITY_COLORS['LOW']};">
                <div class="kpi-label">Low Severity</div>
                <div class="kpi-value" style="color:{SEVERITY_COLORS['LOW']};">{low_cnt}</div>
                <div class="kpi-sub">Inference: {elapsed_ms:.0f} ms @ {imgsz}px</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Risk Progress Bar & Action Banner
    st.progress(min(100, max(0, int(round(analysis.track_risk_index)))) / 100.0)
    st.markdown(
        f"""
        <div class="action-banner" style="background-color:{risk_bg}; border-left-color:{risk_color}; color:{NAVY};">
            <strong>Recommended Action:</strong> {analysis.recommended_action}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Visual Comparison: Original vs Annotated
    st.markdown('<div class="section-title">Visual Inspection Overlay</div>', unsafe_allow_html=True)
    col_orig, col_ann = st.columns(2)
    with col_orig:
        display_image_responsive(col_orig, bgr_to_rgb(image_bgr), f"Original Frame — {filename}")
    with col_ann:
        display_image_responsive(col_ann, bgr_to_rgb(annotated_bgr), f"Annotated Inspection — {filename}")

    # Export / Download Action Bar
    stem = Path(filename).stem.split(".rf.")[0]
    df_defects = build_detections_dataframe(analysis)
    json_report = build_json_report(
        filename=filename,
        image_shape=image_bgr.shape[:2],
        analysis=analysis,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        imgsz=imgsz,
        elapsed_ms=elapsed_ms,
    )
    csv_report = df_defects.to_csv(index=False)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="Download Annotated Image (.jpg)",
            data=annotated_jpeg,
            file_name=f"annotated_{stem}.jpg",
            mime="image/jpeg",
            use_container_width=True,
            disabled=len(annotated_jpeg) == 0,
        )
    with dl2:
        st.download_button(
            label="Export JSON Report (.json)",
            data=json_report,
            file_name=f"inspection_report_{stem}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="Export CSV Report (.csv)",
            data=csv_report,
            file_name=f"defect_detections_{stem}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # 3. Defect Table & Extracted Crops
    st.markdown('<div class="section-title">Detected Defects & Localized Crops</div>', unsafe_allow_html=True)
    if analysis.total_defects == 0:
        st.success("No track defects detected above the current confidence threshold.")
    else:
        st.dataframe(df_defects, use_container_width=True, hide_index=True)

        if crops:
            st.markdown("**Extracted Defect Crops**")
            cols_per_row = 4
            for start_idx in range(0, len(crops), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for offset, (det, crop_bgr) in enumerate(crops[start_idx : start_idx + cols_per_row]):
                    with row_cols[offset]:
                        badge_clr = SEVERITY_COLORS.get(det.severity, "#D97706")
                        st.markdown(
                            f'<span class="severity-badge" style="background-color:{badge_clr}; '
                            f'font-size:0.72rem; padding:0.15rem 0.5rem;">{det.severity}</span> '
                            f'<strong>{det.class_name}</strong> ({det.confidence:.2f})',
                            unsafe_allow_html=True,
                        )
                        display_image_responsive(
                            row_cols[offset],
                            bgr_to_rgb(crop_bgr),
                            f"Area: {det.area_ratio:.4f} | Diag: {det.diagonal_ratio:.4f}",
                        )


# ------------------------------------------------------------------------------
# Main Application Entrypoint
# ------------------------------------------------------------------------------

def main() -> None:
    inject_custom_css()

    service, classes_cfg = get_cached_resources()
    metrics_data = load_evaluation_metrics(str(METRICS_PATH))
    demo_samples = list_demo_samples(str(DEMO_SAMPLES_DIR))

    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">AI-Based Multi-Defect Railway Monitoring & Severity Assessment</div>
            <p class="hero-subtitle">
                YOLO-Based Drone Vision Pipeline &nbsp;|&nbsp;
                <span class="hero-accent">Deterministic Severity Scoring &amp; Track Risk Index (TRI)</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    conf_threshold, iou_threshold, imgsz, draw_hud = render_sidebar(service, classes_cfg)

    # Input Mode Tabs: Pre-loaded Samples vs. Image Upload
    tab_samples, tab_upload = st.tabs(["Pre-loaded Sample Images", "Upload Track Image"])

    selected_bytes: Optional[bytes] = None
    selected_filename: Optional[str] = None

    with tab_samples:
        st.caption(
            "Click any sample frame below for instant 1-click defect inspection "
            "(sourced from `backend/data/demo_samples/`)."
        )
        if demo_samples:
            cols_per_row = min(3, len(demo_samples))
            for row_start in range(0, len(demo_samples), cols_per_row):
                row_items = demo_samples[row_start : row_start + cols_per_row]
                row_cols = st.columns(cols_per_row)
                for idx, sample in enumerate(row_items):
                    with row_cols[idx]:
                        sample_bytes = load_sample_bytes(sample)
                        sample_bgr = decode_bytes_to_bgr(sample_bytes)
                        display_image_responsive(
                            row_cols[idx],
                            bgr_to_rgb(sample_bgr),
                            sample["display_name"],
                        )
                        if st.button(
                            f"Inspect {sample['display_name'].split(':')[0]}",
                            key=f"btn_{sample['id']}",
                            type="primary",
                            use_container_width=True,
                        ):
                            st.session_state["active_source"] = {
                                "bytes": sample_bytes,
                                "filename": sample["filename"],
                                "mode": "sample",
                            }

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Upload a railway track or drone inspection image",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=False,
        )
        if uploaded_file is not None:
            raw_upload = uploaded_file.getvalue()
            upload_sig = (uploaded_file.name, len(raw_upload), hashlib.sha256(raw_upload).hexdigest()[:12])
            if st.session_state.get("last_upload_sig") != upload_sig:
                st.session_state["last_upload_sig"] = upload_sig
                st.session_state["active_source"] = {
                    "bytes": raw_upload,
                    "filename": uploaded_file.name,
                    "mode": "upload",
                }
            elif st.button("Re-inspect Uploaded Image", type="primary"):
                st.session_state["active_source"] = {
                    "bytes": raw_upload,
                    "filename": uploaded_file.name,
                    "mode": "upload",
                }

    # Auto-load first sample on initial cold start for immediate visual feedback
    if "active_source" not in st.session_state and demo_samples:
        first_sample = demo_samples[0]
        st.session_state["active_source"] = {
            "bytes": load_sample_bytes(first_sample),
            "filename": first_sample["filename"],
            "mode": "sample",
        }

    active = st.session_state.get("active_source")
    if active:
        selected_bytes = active["bytes"]
        selected_filename = active["filename"]

    if selected_bytes and selected_filename:
        try:
            with st.spinner("Running YOLO defect detection & severity assessment..."):
                inspection_result = run_cached_inspection(
                    service=service,
                    raw_bytes=selected_bytes,
                    filename=selected_filename,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    imgsz=imgsz,
                    draw_hud=draw_hud,
                )
            render_inspection_results(inspection_result)
        except Exception as exc:
            st.error(f"Inspection failed for `{selected_filename}`: {exc}")

    render_model_metrics_card(metrics_data)


if __name__ == "__main__":
    main()
