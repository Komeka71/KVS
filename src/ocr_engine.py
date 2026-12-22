"""Lightweight Tesseract OCR engine wrapper with automatic Windows path detection."""

from __future__ import annotations

import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

DEFAULT_WINDOWS_TESSERACT_PATHS = (
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
)


@dataclass
class TextBox:
    """Single OCR word/text box with pixel coordinates."""

    text: str
    x: int
    y: int
    w: int
    h: int
    confidence: float = 100.0
    block_num: int = 0
    par_num: int = 0
    line_num: int = 0
    word_num: int = 0

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class OCRResult:
    """Structured OCR output with text boxes, timing, and confidence metrics."""

    text: str
    mean_confidence: float
    word_count: int
    ocr_time_ms: float
    boxes: List[TextBox] = field(default_factory=list)
    status: str = "success"  # "success" | "error"
    error: Optional[str] = None
    config: str = ""
    warnings: List[str] = field(default_factory=list)


def group_boxes_into_lines(
    boxes: Sequence[TextBox],
    *,
    y_tolerance: Optional[float] = None,
) -> List[List[TextBox]]:
    """Group text boxes that sit on the same visual row, sorted left to right.

    Useful for receipts where labels like ``TOTAL`` (left) and ``12.50`` (right)
    may be placed in separate OCR blocks even though they share the same row.
    """
    valid = [b for b in boxes if b.text and b.text.strip()]
    if not valid:
        return []

    if y_tolerance is None:
        heights = sorted(max(1, b.h) for b in valid)
        median_h = heights[len(heights) // 2]
        # 60% of the median line height merges words on slightly tilted receipt rows.
        tol = max(6.0, median_h * 0.6)
    else:
        tol = max(1.0, float(y_tolerance))

    ordered = sorted(valid, key=lambda b: (b.cy, b.x))
    lines: List[List[TextBox]] = []
    line_centers: List[float] = []

    for box in ordered:
        placed = False
        # Compare against the most recent line first (since boxes are sorted by cy).
        if lines and abs(box.cy - line_centers[-1]) <= tol:
            lines[-1].append(box)
            n = len(lines[-1])
            line_centers[-1] = ((line_centers[-1] * (n - 1)) + box.cy) / n
            placed = True
        if not placed:
            lines.append([box])
            line_centers.append(box.cy)

    for line in lines:
        line.sort(key=lambda b: b.x)
    return lines


def lines_to_text(lines: Sequence[Sequence[TextBox]]) -> str:
    """Join grouped text-box lines into newline-separated plain text."""
    return "\n".join(" ".join(b.text for b in line) for line in lines if line)


def locate_tesseract(explicit_path: Optional[str | Path] = None) -> Optional[str]:
    """Locate the Tesseract executable on PATH or standard Windows install paths."""
    if explicit_path:
        p = Path(explicit_path)
        return str(p) if p.exists() else None
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in DEFAULT_WINDOWS_TESSERACT_PATHS:
        if candidate.exists():
            return str(candidate)
    return None


class OCREngine:
    """Tesseract OCR wrapper supporting a single production OCR pass per image."""

    def __init__(
        self,
        *,
        tesseract_cmd: Optional[str | Path] = None,
        lang: str = "eng",
        psm: int = 3,
        oem: int = 3,
    ) -> None:
        self.lang = lang
        self.psm = psm
        self.oem = oem
        self.tesseract_cmd = locate_tesseract(tesseract_cmd)

    def _build_config(self) -> str:
        return f"--oem {self.oem} --psm {self.psm}"

    def extract_text(self, image: np.ndarray) -> OCRResult:
        """Run OCR once on an OpenCV image array (BGR or grayscale)."""
        config = self._build_config()
        if image is None or image.size == 0:
            return OCRResult(
                text="",
                mean_confidence=0.0,
                word_count=0,
                ocr_time_ms=0.0,
                status="error",
                error="Empty image provided to OCR engine.",
                config=config,
            )

        try:
            import pytesseract
        except ImportError as exc:
            return OCRResult(
                text="",
                mean_confidence=0.0,
                word_count=0,
                ocr_time_ms=0.0,
                status="error",
                error=f"pytesseract is not installed: {exc}",
                config=config,
            )

        if not self.tesseract_cmd:
            return OCRResult(
                text="",
                mean_confidence=0.0,
                word_count=0,
                ocr_time_ms=0.0,
                status="error",
                error="Tesseract executable not found on PATH or standard install locations.",
                config=config,
            )

        pytesseract.pytesseract.tesseract_cmd = self.tesseract_cmd

        # Tesseract expects RGB (or single-channel grayscale).
        if image.ndim == 3 and image.shape[2] == 3:
            ocr_input = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            ocr_input = image

        t0 = time.perf_counter()
        try:
            # Single Tesseract call: keeps word positions AND lets us build row-ordered text.
            data = pytesseract.image_to_data(
                ocr_input,
                lang=self.lang,
                config=config,
                output_type=pytesseract.Output.DICT,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return OCRResult(
                text="",
                mean_confidence=0.0,
                word_count=0,
                ocr_time_ms=elapsed_ms,
                status="error",
                error=str(exc),
                config=config,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        boxes: List[TextBox] = []
        confs: List[float] = []
        texts = data.get("text", [])
        n = len(texts)

        for i in range(n):
            word = str(texts[i]).strip()
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError, KeyError, IndexError):
                conf = -1.0
            if not word or conf < 0.0:
                continue

            boxes.append(
                TextBox(
                    text=word,
                    x=int(data["left"][i]),
                    y=int(data["top"][i]),
                    w=int(data["width"][i]),
                    h=int(data["height"][i]),
                    confidence=round(conf, 2),
                    block_num=int(data["block_num"][i]),
                    par_num=int(data["par_num"][i]),
                    line_num=int(data["line_num"][i]),
                    word_num=int(data["word_num"][i]),
                )
            )
            confs.append(conf)

        lines = group_boxes_into_lines(boxes)
        text = lines_to_text(lines)
        mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
        return OCRResult(
            text=text.strip(),
            mean_confidence=round(mean_conf, 2),
            word_count=len(boxes),
            ocr_time_ms=round(elapsed_ms, 3),
            boxes=boxes,
            status="success",
            config=config,
        )

