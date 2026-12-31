"""Adaptive OpenCV preprocessing with measurable input quality metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path: str | Path) -> np.ndarray:
    """Load an image with explicit validation for missing, unsupported, empty, or corrupted files."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(f"Unsupported image type: {p.suffix}")
    if p.stat().st_size == 0:
        raise ValueError(f"Empty image file: {p.name}")
    # Decode the actual file, rather than trusting its extension. This catches
    # a PDF/text file renamed to .jpg and other unsupported upload contents.
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ValueError(f"Corrupted, unsupported or non-image file: {p.name}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"Invalid image dimensions: {p.name}")
    height, width = img.shape[:2]
    if width < 40 or height < 40:
        raise ValueError(f"Image is too small to read (minimum 40 x 40): {p.name}")
    if width * height > 40_000_000:
        raise ValueError(f"Image dimensions are too large to process: {p.name}")
    return img


def measure_quality(img: np.ndarray) -> dict[str, Any]:
    """Measure resolution, contrast, uneven lighting, blur (Laplacian variance), and noise."""
    h, w = img.shape[:2]
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=35)
    bg_std = round(float(np.std(background)), 2)
    contrast = round(float(np.std(gray)), 2)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    blur_var = round(float(lap.var()), 2)
    noise_est = round(float(np.std(lap)), 2)

    # Normalized quality score in [0, 1] used as a transparent signal in confidence scoring
    mean_brightness = round(float(np.mean(gray)), 2)
    res_score = min(max(h, w) / 1200.0, 1.0)
    contrast_score = min(contrast / 55.0, 1.0)
    lighting_score = max(0.0, min(1.0, 1.0 - max(0.0, bg_std - 25.0) / 60.0))
    sharp_score = min(blur_var / 250.0, 1.0)
    overall = round(0.25 * res_score + 0.25 * contrast_score + 0.25 * lighting_score + 0.25 * sharp_score, 3)

    return {
        "width": int(w),
        "height": int(h),
        "mean_brightness": mean_brightness,
        "contrast": contrast,
        "bg_std": bg_std,
        "blur_var": blur_var,
        "noise_est": noise_est,
        "is_low_res": max(h, w) < 1200,
        "is_uneven_lighting": bg_std > 25.0 and mean_brightness < 230.0,
        "is_low_contrast": contrast < 55.0,
        "is_noisy": noise_est > 18.0,
        "is_blurry": blur_var < 100.0,
        "is_overexposed": mean_brightness > 230.0 and contrast < 35.0,
        "overall_quality": overall,
    }


def preprocess_adaptive(img: np.ndarray) -> tuple[np.ndarray, dict[str, Any], list[str]]:
    """Apply ONLY the cleaning techniques justified by measured image quality."""
    quality = measure_quality(img)
    applied: list[str] = []
    work = img.copy()

    if quality["is_low_res"]:
        h, w = work.shape[:2]
        scale = 1200.0 / max(h, w)
        work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        applied.append("upscale_1200")

    # Skip contrast/lighting/denoise transforms on overexposed images
    # to avoid washing out faint text and thin characters.
    if quality["is_overexposed"]:
        return work, quality, applied or ["none"]

    gray = work if work.ndim == 2 else cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    work = gray

    if quality["is_noisy"] and not quality["is_overexposed"]:
        work = cv2.bilateralFilter(work, 5, 35, 35)
        applied.append("bilateral_denoise")

    if quality["is_uneven_lighting"] and not quality["is_overexposed"]:
        bg = cv2.GaussianBlur(work, (0, 0), sigmaX=35)
        work = cv2.divide(work, bg, scale=255)
        applied.append("shadow_flatten")

    if quality["is_low_contrast"] and not quality["is_overexposed"]:
        work = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8)).apply(work)
        applied.append("clahe_contrast")

    if not applied:
        applied.append("none")

    return work, quality, applied


def enhance_for_worst_image(img: np.ndarray) -> np.ndarray:
    """Stronger cleaning + unsharp-mask fallback for blurry, faded, or noisy inputs."""
    h, w = img.shape[:2]
    max_dim = max(h, w)
    if max_dim < 1600:
        scale = 1600.0 / max_dim
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    elif max_dim > 2200:
        # Cap oversized phone photos before fastNlMeansDenoising to keep CPU time fast without hurting OCR.
        scale = 2200.0 / max_dim
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
    bg = cv2.GaussianBlur(denoised, (0, 0), sigmaX=45)
    if float(np.std(bg)) > 30.0 and float(np.mean(denoised)) < 225.0:
        flat = cv2.divide(denoised, bg, scale=255)
        denoised = cv2.addWeighted(denoised, 0.35, flat, 0.65, 0)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(denoised)
    blur = cv2.GaussianBlur(clahe, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(clahe, 1.35, blur, -0.35, 0)


def deskew_image(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Fast OpenCV deskew on merged horizontal text lines (never flips portrait receipts 90 deg)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles: list[float] = []
    for cnt in contours:
        (_, _), (rw, rh), ang = cv2.minAreaRect(cnt)
        if rw < rh:
            rw, rh = rh, rw
            ang += 90
        if ang > 45:
            ang -= 90
        elif ang < -45:
            ang += 90
        if rw > 60 and rw > rh * 3 and abs(ang) < 15:
            angles.append(ang)

    tilt = float(np.median(angles)) if len(angles) >= 3 else 0.0
    if abs(tilt) < 0.5:
        return img, 0.0

    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
    rotated = cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, round(tilt, 2)
