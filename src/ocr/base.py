"""Common interface for any OCR engine (RapidOCR, Tesseract, PaddleOCR)."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class OCREngine(Protocol):
    """Any OCR engine takes an image and returns (lines, avg_confidence, row_meta)."""

    name: str

    def run(
        self,
        img: np.ndarray,
        auto_deskew: bool = True,
        hard_fallback: bool = True,
        return_image: bool = False,
    ):
        ...
