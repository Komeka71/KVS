"""Chunked PDF extractor: embedded text (PyMuPDF or pypdf fallback) + concurrent OCR fallback.

Automatically classifies each PDF as either a ``fee_receipt`` or a college ``notice``
and dispatches to the matching extractor and independent validator.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import pymupdf  # type: ignore[import-not-found]
except ImportError:
    pymupdf = None  # type: ignore[assignment]

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None  # type: ignore[assignment]

from ..ocr import run_ocr_lines
from ..preprocess import measure_quality, preprocess_adaptive
from ..rules import extract_fee_receipt_fields, extract_notice_fields, is_fee_receipt_text
from ..schemas import DocumentChunk, ExtractionPass, TextLine
from ..validation import validate_fee_receipt, validate_notice
from .base import BaseExtractor


def _render_pymupdf_page(page: Any, dpi: int = 200) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if pix.n == 1:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _extract_pypdf_page_image(page: Any) -> np.ndarray | None:
    """Extract the largest embedded raster image from a scanned PDF page via pypdf."""
    best_img: np.ndarray | None = None
    best_area = 0
    try:
        images = list(page.images)
    except Exception:
        return None
    for im in images:
        try:
            buf = np.frombuffer(im.data, dtype=np.uint8)
            decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if decoded is None or decoded.size == 0:
                continue
            area = decoded.shape[0] * decoded.shape[1]
            if area > best_area:
                best_area = area
                best_img = decoded
        except Exception:
            continue
    return best_img


def _extract_pypdf_lines_sorted(page: Any, page_num: int) -> list[TextLine]:
    """Extract digital PDF text grouped top-to-bottom, left-to-right using pypdf coordinates.

    Handles PDFs whose content stream is emitted bottom-to-top (e.g. rotated/inverted streams).
    """
    h = float(page.mediabox.height or 800.0)
    spans: list[tuple[float, float, str]] = []

    def visitor(text: str, cm: Any, tm: Any, _font_dict: Any, _font_size: Any) -> None:
        t = re.sub(r"\s+", " ", (text or "")).strip()
        if not t:
            return
        try:
            x = float(cm[0]) * float(tm[4]) + float(cm[2]) * float(tm[5]) + float(cm[4])
            y = float(cm[1]) * float(tm[4]) + float(cm[3]) * float(tm[5]) + float(cm[5])
        except Exception:
            x, y = 0.0, 0.0
        spans.append((h - y, x, t))

    try:
        page.extract_text(visitor_text=visitor)
    except Exception:
        spans = []

    if not spans:
        fallback_text = page.extract_text(extraction_mode="layout") or page.extract_text() or ""
        return [
            TextLine(text=re.sub(r"\s+", " ", ln.strip()), confidence=1.0, page=page_num)
            for ln in fallback_text.splitlines()
            if ln.strip()
        ]

    # Group spans into horizontal visual rows within 4.5pt vertical tolerance
    spans.sort(key=lambda s: (s[0], s[1]))
    rows: list[tuple[float, list[tuple[float, str]]]] = []
    for y, x, t in spans:
        if rows and abs(y - rows[-1][0]) <= 4.5:
            rows[-1][1].append((x, t))
        else:
            rows.append((y, [(x, t)]))

    lines: list[TextLine] = []
    for _, row_items in rows:
        row_items.sort(key=lambda it: it[0])
        joined = re.sub(r"\s+", " ", " ".join(t for _, t in row_items)).strip()
        if joined:
            lines.append(TextLine(text=joined, confidence=1.0, page=page_num))
    return lines


def _extract_pymupdf_lines_sorted(page: Any, page_num: int) -> list[TextLine]:
    """Extract embedded text lines using PyMuPDF preserving top-to-bottom order."""
    text = page.get_text("text", sort=True) or ""
    return [
        TextLine(text=re.sub(r"\s+", " ", ln.strip()), confidence=1.0, page=page_num)
        for ln in text.splitlines()
        if ln.strip()
    ]


class PDFExtractor(BaseExtractor):
    """Handles digital and scanned PDFs (fee receipts & college notices) per page chunk."""

    input_type = "pdf_document"
    supported_extensions = {".pdf"}

    def __init__(self, min_embedded_chars: int = 40, max_workers: int = 2) -> None:
        self.min_embedded_chars = min_embedded_chars
        self.max_workers = max_workers

    def _process_page_chunk(
        self,
        page_num: int,
        embedded_lines: list[TextLine],
        raw_img: np.ndarray | None,
        use_preprocessing: bool,
    ) -> DocumentChunk:
        embedded_chars = sum(len(ln.text) for ln in embedded_lines)
        if embedded_chars >= self.min_embedded_chars:
            return DocumentChunk(
                page=page_num,
                source_mode="embedded_text",
                lines=embedded_lines,
                quality={"overall_quality": 1.0, "source": "embedded_text"},
                preprocessing_applied=["none"],
            )

        if raw_img is None or raw_img.size == 0:
            raise ValueError(f"PDF page {page_num} has neither embedded text nor a readable image.")

        if use_preprocessing:
            work_img, quality, applied = preprocess_adaptive(raw_img)
        else:
            work_img = raw_img
            quality = measure_quality(raw_img)
            applied = ["none"]

        ocr_lines, avg_conf, ocr_notes = run_ocr_lines(
            work_img,
            page=page_num,
            auto_deskew=use_preprocessing,
            hard_fallback=use_preprocessing,
        )
        quality["avg_ocr_conf"] = avg_conf
        return DocumentChunk(
            page=page_num,
            source_mode="ocr_fallback",
            lines=ocr_lines,
            quality=quality,
            preprocessing_applied=applied + ocr_notes if ocr_notes else applied,
        )

    def _load_pages(self, path: Path) -> list[tuple[int, list[TextLine], np.ndarray | None]]:
        """Read embedded text and render/extract images ONLY for scanned pages."""
        if pymupdf is not None:
            try:
                doc = pymupdf.open(str(path))
            except Exception as exc:
                raise ValueError(f"Corrupted or unreadable PDF: {path.name} ({exc})") from exc
            try:
                if doc.page_count == 0:
                    raise ValueError(f"PDF has no pages: {path.name}")
                tasks: list[tuple[int, list[TextLine], np.ndarray | None]] = []
                for idx, page in enumerate(doc):
                    lines = _extract_pymupdf_lines_sorted(page, idx + 1)
                    chars = sum(len(ln.text) for ln in lines)
                    img = None if chars >= self.min_embedded_chars else _render_pymupdf_page(page)
                    tasks.append((idx + 1, lines, img))
                return tasks
            finally:
                doc.close()

        if PdfReader is None:
            raise RuntimeError("Neither 'pymupdf' nor 'pypdf' is installed for PDF reading.")

        try:
            reader = PdfReader(str(path))
            num_pages = len(reader.pages)
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable PDF: {path.name} ({exc})") from exc

        if num_pages == 0:
            raise ValueError(f"PDF has no pages: {path.name}")

        tasks = []
        for idx, page in enumerate(reader.pages):
            lines = _extract_pypdf_lines_sorted(page, idx + 1)
            chars = sum(len(ln.text) for ln in lines)
            img = None if chars >= self.min_embedded_chars else _extract_pypdf_page_image(page)
            tasks.append((idx + 1, lines, img))
        return tasks

    def extract(self, path: Path, *, use_preprocessing: bool = True) -> ExtractionPass:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Empty PDF file: {path.name}")

        tasks = self._load_pages(path)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            chunks = list(
                pool.map(
                    lambda t: self._process_page_chunk(t[0], t[1], t[2], use_preprocessing),
                    tasks,
                )
            )

        chunks.sort(key=lambda c: c.page)
        all_lines = [ln for c in chunks for ln in c.lines]
        doc_type = "fee_receipt" if is_fee_receipt_text(all_lines) else "notice"

        if doc_type == "fee_receipt":
            fields, null_reasons, evidence, ocr_scores = extract_fee_receipt_fields(all_lines)
        else:
            fields, null_reasons, evidence, ocr_scores = extract_notice_fields(all_lines)

        fields["document_type"] = doc_type
        fields["page_sources"] = {str(c.page): c.source_mode for c in chunks}

        avg_conf = round(sum(ln.confidence for ln in all_lines) / len(all_lines), 3) if all_lines else 0.0
        avg_q = round(sum(float(c.quality.get("overall_quality", 1.0)) for c in chunks) / len(chunks), 3)
        applied = sorted({step for c in chunks for step in c.preprocessing_applied})
        is_all_embedded = all(c.source_mode == "embedded_text" for c in chunks)

        return ExtractionPass(
            mode="embedded_pdf" if is_all_embedded else ("adaptive_pdf_ocr" if use_preprocessing else "raw_pdf_ocr"),
            fields=fields,
            null_reasons=null_reasons,
            evidence=evidence,
            ocr_scores=ocr_scores,
            avg_source_confidence=avg_conf,
            quality={
                "overall_quality": avg_q,
                "pages": len(chunks),
                "embedded_text": is_all_embedded,
                "pdf_backend": "pymupdf" if pymupdf is not None else "pypdf",
                "document_type": doc_type,
            },
            preprocessing_applied=applied,
            num_pages=len(chunks),
            num_lines=len(all_lines),
            document_type=doc_type,
        )

    def validate(self, fields: dict[str, Any], *, has_service_charge: bool = False) -> dict[str, Any]:
        if fields.get("document_type") == "fee_receipt" or "fee_items" in fields:
            return validate_fee_receipt(fields)
        return validate_notice(fields)
