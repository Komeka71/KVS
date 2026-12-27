"""Simple OpenCV image quality measurements (ready for Week 2).

These functions only MEASURE the image — they do not change the image.
In Week 2 you can use these values both to pick adaptive preprocessing steps
and as an input-quality signal for confidence scoring.
"""

from __future__ import annotations

import cv2
import numpy as np


def measure_image_quality(img: np.ndarray) -> dict[str, float]:
    """Return basic measurable quality signals for a BGR or grayscale image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape[:2]

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(np.std(gray))
    glare_ratio = float(np.mean(gray > 245))

    return {
        "width": float(w),
        "height": float(h),
        "max_dim": float(max(h, w)),
        "blur_score": round(blur_score, 2),
        "contrast": round(contrast, 2),
        "glare_ratio": round(glare_ratio, 4),
    }

