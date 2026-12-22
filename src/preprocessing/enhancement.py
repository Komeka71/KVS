"""Illumination, brightness, and contrast enhancement functions.

Design rules:
- Prefer CLAHE over global histogram equalization when local contrast varies.
- Estimate morphological backgrounds on a downscaled copy for speed.
- Do not stack multiple aggressive enhancements blindly.
"""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np


def inspect_color_channels(bgr_image: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Inspect mean/std intensity of B, G, R channels (e.g. for colored ink or yellowed paper)."""
    if bgr_image.ndim != 3 or bgr_image.shape[2] < 3:
        gray = bgr_image if bgr_image.ndim == 2 else bgr_image[:, :, 0]
        return {"gray": {"mean": float(np.mean(gray)), "std": float(np.std(gray))}}

    names = ("blue", "green", "red")
    stats: Dict[str, Dict[str, float]] = {}
    for idx, name in enumerate(names):
        channel = bgr_image[:, :, idx]
        stats[name] = {
            "mean": round(float(np.mean(channel)), 3),
            "std": round(float(np.std(channel)), 3),
        }
    return stats


def apply_histogram_equalization(gray: np.ndarray) -> np.ndarray:
    """Global histogram equalization.

    Useful only for severely low-contrast uniform images; can amplify background
    noise on mostly white document pages, so prefer CLAHE for general documents.
    """
    return cv2.equalizeHist(gray)


def apply_clahe(
    gray: np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Enhances local contrast while capping histogram amplification so faint text
    pops out without blowing up flat-paper noise.
    """
    clahe = cv2.createCLAHE(
        clipLimit=max(0.5, float(clip_limit)),
        tileGridSize=tile_grid_size,
    )
    return clahe.apply(gray)


def estimate_background_morphological(
    gray: np.ndarray,
    *,
    kernel_size: int = 31,
    downscale_max_dim: int = 600,
) -> np.ndarray:
    """Estimate smooth uneven page illumination using morphological closing.

    Dark text strokes vanish under closing with a kernel larger than stroke width,
    leaving an approximation of the paper background lighting field. Computes on a
    downscaled copy and upscales linearly for low latency and smoother shading.
    """
    h, w = gray.shape[:2]
    longest = max(h, w)
    scale = min(1.0, downscale_max_dim / float(longest))

    if scale < 1.0:
        small_w = max(1, int(round(w * scale)))
        small_h = max(1, int(round(h * scale)))
        small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
        k = max(9, int(round(kernel_size * scale)) | 1)
    else:
        small = gray
        k = max(9, int(kernel_size) | 1)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=max(2.0, k * 0.25))

    if scale < 1.0:
        return cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return bg_small


def correct_illumination_division(
    gray: np.ndarray,
    *,
    kernel_size: int = 51,
) -> np.ndarray:
    """Correct shadows and uneven lighting via background division.

    Normalizes local lighting: ``out = clip(gray / max(background, 1) * 255)``.
    Works especially well on photographs with strong diagonal shadows or dark corners.
    """
    background = estimate_background_morphological(gray, kernel_size=kernel_size)
    bg_safe = np.maximum(background.astype(np.float32), 1.0)
    normalized = (gray.astype(np.float32) / bg_safe) * 255.0
    return np.clip(normalized, 0, 255).astype(np.uint8)


def correct_illumination_subtraction(
    gray: np.ndarray,
    *,
    kernel_size: int = 51,
    target_background: float = 240.0,
) -> np.ndarray:
    """Correct uneven lighting via background subtraction shifted to a clean paper level.

    Gentler than division on very dark shadowed regions where division can amplify noise.
    """
    background = estimate_background_morphological(gray, kernel_size=kernel_size)
    corrected = (
        gray.astype(np.float32) - background.astype(np.float32) + float(target_background)
    )
    return np.clip(corrected, 0, 255).astype(np.uint8)


def adjust_brightness_gamma(
    gray: np.ndarray,
    *,
    gamma: float,
) -> np.ndarray:
    """Apply controlled gamma correction via a 256-entry lookup table.

    - gamma < 1.0 brightens dark images while preserving bright highlights.
    - gamma > 1.0 darkens overly bright/washed-out text regions gently.
    """
    gamma = float(np.clip(gamma, 0.3, 3.0))
    if abs(gamma - 1.0) < 0.03:
        return gray
    lut = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(gray, lut)


def adjust_brightness_linear(
    gray: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> np.ndarray:
    """Linear contrast/brightness adjustment: ``out = clip(alpha * gray + beta)``."""
    return cv2.convertScaleAbs(gray, alpha=float(alpha), beta=float(beta))


def auto_brightness_adjustment(
    gray: np.ndarray,
    *,
    p50_intensity: float,
    dark_threshold: float = 85.0,
    bright_threshold: float = 235.0,
) -> Tuple[np.ndarray, bool, float]:
    """Gently correct excessively dark or washed-out images using bounded gamma.

    Returns (adjusted_image, was_adjusted, gamma_used).
    """
    if p50_intensity < dark_threshold:
        # Bring median smoothly toward ~160 without exceeding gamma bounds.
        gamma = float(np.clip(0.55 + (p50_intensity / dark_threshold) * 0.30, 0.50, 0.85))
        return adjust_brightness_gamma(gray, gamma=gamma), True, gamma
    if p50_intensity > bright_threshold:
        gamma = 1.25
        return adjust_brightness_gamma(gray, gamma=gamma), True, gamma
    return gray, False, 1.0

