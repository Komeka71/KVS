"""Independent thresholding and binarization strategies.

When to use each strategy:
- Global binary thresholding: Clean, evenly lit documents where a fixed split cleanly
  separates dark ink from light paper.
- Inverse binary thresholding: Light text on a dark background (or inverted forms).
- Otsu thresholding: Uniformly lit documents with a bimodal intensity histogram;
  automatically finds the optimal global threshold without hard-coding a value.
- Adaptive mean thresholding: Documents with shadows or uneven lighting where local
  neighborhood averages track the varying paper background.
- Adaptive Gaussian thresholding: Documents with uneven lighting and smooth gradients;
  weights pixels closer to the center higher, often preserving thinner strokes better.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _ensure_odd_block_size(block_size: int) -> int:
    b = max(3, int(block_size))
    return b if b % 2 == 1 else b + 1


def global_binary_threshold(
    gray: np.ndarray,
    *,
    threshold: int = 127,
    max_value: int = 255,
) -> Tuple[np.ndarray, float]:
    """Fixed global binary thresholding (dark text on light background)."""
    used_t, binary = cv2.threshold(gray, threshold, max_value, cv2.THRESH_BINARY)
    return binary, float(used_t)


def inverse_binary_threshold(
    gray: np.ndarray,
    *,
    threshold: int = 127,
    max_value: int = 255,
) -> Tuple[np.ndarray, float]:
    """Inverse global binary thresholding (light text on dark background)."""
    used_t, binary = cv2.threshold(gray, threshold, max_value, cv2.THRESH_BINARY_INV)
    return binary, float(used_t)


def otsu_threshold(
    gray: np.ndarray,
    *,
    inverse: bool = False,
) -> Tuple[np.ndarray, float]:
    """Automatic global binarization using Otsu's between-class variance criterion."""
    mode = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    used_t, binary = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)
    return binary, float(used_t)


def adaptive_mean_threshold(
    gray: np.ndarray,
    *,
    block_size: int = 21,
    c: int = 10,
    inverse: bool = False,
) -> np.ndarray:
    """Adaptive local mean thresholding for documents with uneven illumination."""
    b = _ensure_odd_block_size(block_size)
    thresh_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, thresh_type, b, int(c)
    )


def adaptive_gaussian_threshold(
    gray: np.ndarray,
    *,
    block_size: int = 25,
    c: int = 12,
    inverse: bool = False,
) -> np.ndarray:
    """Adaptive Gaussian-weighted thresholding for shadowed or graded lighting."""
    b = _ensure_odd_block_size(block_size)
    thresh_type = cv2.THRESH_BINARY_INV if inverse else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, b, int(c)
    )


def select_threshold_method(
    *,
    is_dark_background: bool,
    is_uneven_lighting: bool,
    is_low_contrast: bool,
) -> str:
    """Select one suitable thresholding strategy based on image characteristics.

    Returns one of: ``"inverse_otsu"``, ``"adaptive_gaussian"``, ``"otsu"``, or
    ``"keep_grayscale"``.
    """
    if is_dark_background:
        return "inverse_otsu"
    if is_uneven_lighting:
        return "adaptive_gaussian"
    if is_low_contrast:
        return "adaptive_gaussian"
    return "otsu"


def is_binarization_sane(
    binary: np.ndarray,
    *,
    min_fg_ratio: float = 0.003,
    max_fg_ratio: float = 0.65,
) -> bool:
    """Lightweight sanity check to avoid retaining blank or solid-black binarizations.

    Assumes dark text (0) on light paper (255).
    """
    if binary.size == 0:
        return False
    fg_ratio = float(np.mean(binary < 128))
    return min_fg_ratio <= fg_ratio <= max_fg_ratio

