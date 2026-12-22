"""Independent denoising functions for document preprocessing.

Filter guide:
- Gaussian Blur: Smooths general high-frequency/Gaussian noise; keep kernels small
  (3x3) because larger kernels soften text edges.
- Median Blur: Best for impulse (salt-and-pepper) noise while keeping edges sharper
  than Gaussian smoothing.
- Bilateral Filter: Edge-preserving smoothing for textured paper or compression noise;
  more computationally expensive, so keep it optional.
- Morphological Denoise: Removes tiny isolated foreground/background speckles on binary
  or near-binary images.
"""

from __future__ import annotations

import cv2
import numpy as np


def _ensure_odd(value: int, minimum: int = 3) -> int:
    k = max(minimum, int(value))
    return k if k % 2 == 1 else k + 1


def apply_gaussian_blur(
    image: np.ndarray,
    *,
    kernel_size: int = 3,
    sigma: float = 0.0,
) -> np.ndarray:
    """Apply a lightweight Gaussian blur to suppress general random noise."""
    k = _ensure_odd(kernel_size, minimum=3)
    return cv2.GaussianBlur(image, (k, k), sigmaX=float(sigma))


def apply_median_blur(
    image: np.ndarray,
    *,
    kernel_size: int = 3,
) -> np.ndarray:
    """Apply median filtering, ideal for isolated salt-and-pepper speckles."""
    k = _ensure_odd(kernel_size, minimum=3)
    return cv2.medianBlur(image, k)


def apply_bilateral_filter(
    image: np.ndarray,
    *,
    diameter: int = 5,
    sigma_color: float = 50.0,
    sigma_space: float = 50.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering (optional; slower than Gaussian/Median)."""
    d = max(3, int(diameter))
    return cv2.bilateralFilter(
        image,
        d=d,
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
    )


def apply_morphological_denoise(
    binary_or_gray: np.ndarray,
    *,
    kernel_size: int = 2,
    iterations: int = 1,
) -> np.ndarray:
    """Remove tiny isolated noise pixels using morphological opening."""
    k = max(2, int(kernel_size))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(
        binary_or_gray, cv2.MORPH_OPEN, kernel, iterations=max(1, int(iterations))
    )


def estimate_salt_and_pepper_ratio(gray: np.ndarray) -> float:
    """Estimate the fraction of isolated extreme pixels (0 or 255) relative to neighbors.

    Used to decide between Median Blur (impulse noise) and Gaussian Blur (general noise).
    Samples a native-resolution center crop so downscaling never averages out impulses.
    """
    if gray.ndim != 2:
        raise ValueError("estimate_salt_and_pepper_ratio expects a grayscale image.")
    h, w = gray.shape[:2]
    max_side = 600
    if h > max_side or w > max_side:
        ch, cw = min(h, max_side), min(w, max_side)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        sample = gray[y0 : y0 + ch, x0 : x0 + cw]
    else:
        sample = gray

    med = cv2.medianBlur(sample, 3)
    diff = np.abs(sample.astype(np.int16) - med.astype(np.int16))
    extremes = (sample <= 5) | (sample >= 250)
    impulses = extremes & (diff > 60)
    return float(np.mean(impulses))

