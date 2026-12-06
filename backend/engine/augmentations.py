"""Objective 4 Drone-Vision Robustness Augmentations.

Provides deterministic, configurable image transformations for simulating
real-world railway aerial inspection conditions:
- Rotation (+/- 15 degrees)
- Motion Blur
- Rain Simulation
- Fog / Haze
- Low Illumination
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import cv2
import numpy as np


AUGMENTATION_OPTIONS: List[str] = [
    "None (Original)",
    "Rotation (±15°)",
    "Motion Blur",
    "Rain Simulation",
    "Fog / Haze",
    "Low Illumination",
]

_MODE_ALIASES: Dict[str, str] = {
    "none": "None (Original)",
    "none (original)": "None (Original)",
    "original": "None (Original)",
    "rotation": "Rotation (±15°)",
    "rotation (±15°)": "Rotation (±15°)",
    "rotation (+/-15)": "Rotation (±15°)",
    "blur": "Motion Blur",
    "motion blur": "Motion Blur",
    "motion_blur": "Motion Blur",
    "rain": "Rain Simulation",
    "rain simulation": "Rain Simulation",
    "fog": "Fog / Haze",
    "fog / haze": "Fog / Haze",
    "haze": "Fog / Haze",
    "illumination": "Low Illumination",
    "low illumination": "Low Illumination",
    "low_illumination": "Low Illumination",
}


def normalize_augmentation_mode(mode: str) -> str:
    """Resolve user-facing or shorthand augmentation mode name to a canonical option."""
    if not mode:
        return "None (Original)"
    key = mode.strip().lower()
    if key in _MODE_ALIASES:
        return _MODE_ALIASES[key]
    for opt in AUGMENTATION_OPTIONS:
        if opt.lower() == key:
            return opt
    raise ValueError(
        f"Unsupported augmentation mode '{mode}'. Allowed options: {AUGMENTATION_OPTIONS}"
    )


def apply_rotation(image: np.ndarray, angle_deg: float = 15.0) -> np.ndarray:
    """Rotate BGR image around its center using reflection padding."""
    if image is None or image.size == 0:
        return image
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def apply_motion_blur(
    image: np.ndarray,
    kernel_size: int = 9,
    angle_deg: float = 15.0,
) -> np.ndarray:
    """Apply directional linear motion blur simulating UAV transit vibration."""
    if image is None or image.size == 0:
        return image
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1

    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    s = float(kernel.sum())
    if s > 0:
        kernel /= s
    return cv2.filter2D(image, -1, kernel)


def apply_rain(
    image: np.ndarray,
    drop_count: int = 450,
    drop_length: int = 18,
    slant_px: int = -4,
    seed: int = 42,
) -> np.ndarray:
    """Simulate rainfall streaks and overcast atmospheric darkening."""
    if image is None or image.size == 0:
        return image
    h, w = image.shape[:2]
    rng = np.random.default_rng(seed)

    # Slight overcast cooling/darkening
    out = (image.astype(np.float32) * 0.85).astype(np.uint8)
    rain_layer = np.zeros_like(out)

    scaled_drops = max(60, int(drop_count * (h * w) / (480.0 * 480.0)))
    xs = rng.integers(0, max(1, w), size=scaled_drops)
    ys = rng.integers(0, max(1, h), size=scaled_drops)

    for x, y in zip(xs, ys):
        x2 = int(np.clip(x + slant_px, 0, w - 1))
        y2 = int(np.clip(y + drop_length, 0, h - 1))
        cv2.line(rain_layer, (int(x), int(y)), (x2, y2), (215, 225, 235), 1, lineType=cv2.LINE_AA)

    rain_layer = cv2.blur(rain_layer, (2, 2))
    return cv2.addWeighted(out, 0.88, rain_layer, 0.35, 0)


def apply_fog(
    image: np.ndarray,
    fog_intensity: float = 0.45,
    seed: int = 42,
) -> np.ndarray:
    """Simulate atmospheric fog/haze with smooth spatial density variation."""
    if image is None or image.size == 0:
        return image
    alpha = float(np.clip(fog_intensity, 0.05, 0.85))
    h, w = image.shape[:2]
    rng = np.random.default_rng(seed)

    # Low-frequency smooth fog mask
    small_h, small_w = max(8, h // 32), max(8, w // 32)
    low_freq = rng.uniform(0.65, 1.0, size=(small_h, small_w)).astype(np.float32)
    fog_mask = cv2.resize(low_freq, (w, h), interpolation=cv2.INTER_CUBIC)
    fog_mask = np.clip(fog_mask * alpha, 0.0, 0.90)[:, :, np.newaxis]

    haze_color = np.full_like(image, (228, 232, 236), dtype=np.float32)
    blended = image.astype(np.float32) * (1.0 - fog_mask) + haze_color * fog_mask
    return np.clip(blended, 0, 255).astype(np.uint8)


def apply_illumination(
    image: np.ndarray,
    brightness_scale: float = 0.58,
    gamma: float = 1.35,
) -> np.ndarray:
    """Simulate low-illumination / dusk drone inspection lighting."""
    if image is None or image.size == 0:
        return image
    scale = float(np.clip(brightness_scale, 0.15, 2.0))
    gam = float(np.clip(gamma, 0.3, 3.0))

    norm = np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)
    adjusted = np.power(norm, gam) * scale
    return np.clip(adjusted * 255.0, 0, 255).astype(np.uint8)


def apply_robustness_augmentation(
    image: np.ndarray,
    mode: str,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply a selected Objective 4 robustness transform and return metadata."""
    canonical = normalize_augmentation_mode(mode)
    if image is None or image.size == 0 or canonical == "None (Original)":
        return image, {"mode": "None (Original)", "applied": False, "details": "Unmodified input frame"}

    if canonical == "Rotation (±15°)":
        transformed = apply_rotation(image, angle_deg=15.0)
        details = "Rotated +15.0° with reflection border"
    elif canonical == "Motion Blur":
        transformed = apply_motion_blur(image, kernel_size=9, angle_deg=15.0)
        details = "Directional 9x9 UAV motion blur"
    elif canonical == "Rain Simulation":
        transformed = apply_rain(image, seed=seed)
        details = "Synthetic rainfall streaks & overcast attenuation"
    elif canonical == "Fog / Haze":
        transformed = apply_fog(image, fog_intensity=0.45, seed=seed)
        details = "45% atmospheric haze veil"
    elif canonical == "Low Illumination":
        transformed = apply_illumination(image, brightness_scale=0.58, gamma=1.35)
        details = "Low-light dusk attenuation (gamma=1.35, gain=0.58)"
    else:
        return image, {"mode": "None (Original)", "applied": False, "details": "Unmodified input frame"}

    return transformed, {"mode": canonical, "applied": True, "details": details}
