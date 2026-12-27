"""Optional second OCR engine placeholder (for Week 2 multi-pass comparison).

Keep RapidOCR as the default engine. Later you can add either:
- Tesseract (pytesseract) — works easily on Python 3.14, or
- PaddleOCR — use a Python 3.12/3.13 virtual environment on Windows.

Implement the same `.run(img, auto_deskew=True, hard_fallback=True, return_image=False)` method.
"""

from __future__ import annotations

import numpy as np


class SecondaryOCREngine:
    """Placeholder class until you pick Tesseract or PaddleOCR in Week 2."""

    name = "not_configured"

    def run(
        self,
        img: np.ndarray,
        auto_deskew: bool = True,
        hard_fallback: bool = True,
        return_image: bool = False,
    ):
        raise NotImplementedError(
            "Secondary OCR engine is not configured yet. "
            "Use RapidOCREngine as the default engine."
        )
