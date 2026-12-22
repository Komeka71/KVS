"""Optional morphological operations with configurable structuring elements.

Operation effects (assuming dark text on white paper — note OpenCV operates on
bright pixels, so on white-background text images ``erode`` thickens dark ink and
``dilate`` thins it):
- Erosion: Shrinks bright regions (on dark-on-light text, thickens strokes slightly).
- Dilation: Expands bright regions (on dark-on-light text, thins strokes / removes dots).
- Opening: Erosion followed by dilation; removes small bright speckles on dark shapes.
- Closing: Dilation followed by erosion; fills tiny bright pinholes inside dark shapes
  (for inverted white-on-black text, closing reconnects broken strokes).

Use conservatively with small kernels (2x2 or 3x3) only when noise or broken
characters actually require it.
"""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

_SHAPE_MAP = {
    "rect": cv2.MORPH_RECT,
    "ellipse": cv2.MORPH_ELLIPSE,
    "cross": cv2.MORPH_CROSS,
}


def get_structuring_element(
    kernel_size: Tuple[int, int] = (2, 2),
    shape: str = "rect",
) -> np.ndarray:
    """Build a configurable OpenCV structuring element."""
    if shape not in _SHAPE_MAP:
        raise ValueError(f"Unsupported kernel shape '{shape}'. Choose from {sorted(_SHAPE_MAP)}")
    kw = max(1, int(kernel_size[0]))
    kh = max(1, int(kernel_size[1]))
    return cv2.getStructuringElement(_SHAPE_MAP[shape], (kw, kh))


def erode(
    image: np.ndarray,
    *,
    kernel_size: Tuple[int, int] = (2, 2),
    shape: str = "rect",
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphological erosion."""
    kernel = get_structuring_element(kernel_size, shape)
    return cv2.erode(image, kernel, iterations=max(1, int(iterations)))


def dilate(
    image: np.ndarray,
    *,
    kernel_size: Tuple[int, int] = (2, 2),
    shape: str = "rect",
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphological dilation."""
    kernel = get_structuring_element(kernel_size, shape)
    return cv2.dilate(image, kernel, iterations=max(1, int(iterations)))


def opening(
    image: np.ndarray,
    *,
    kernel_size: Tuple[int, int] = (2, 2),
    shape: str = "rect",
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphological opening (erosion followed by dilation)."""
    kernel = get_structuring_element(kernel_size, shape)
    return cv2.morphologyEx(
        image, cv2.MORPH_OPEN, kernel, iterations=max(1, int(iterations))
    )


def closing(
    image: np.ndarray,
    *,
    kernel_size: Tuple[int, int] = (2, 2),
    shape: str = "rect",
    iterations: int = 1,
) -> np.ndarray:
    """Apply morphological closing (dilation followed by erosion)."""
    kernel = get_structuring_element(kernel_size, shape)
    return cv2.morphologyEx(
        image, cv2.MORPH_CLOSE, kernel, iterations=max(1, int(iterations))
    )

