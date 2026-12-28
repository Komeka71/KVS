"""Chunked PDF extractor: embedded text via PyMuPDF + concurrent OCR fallback for scanned pages."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import pymupdf
import numpy as np

from ..ocr import run_ocr_lines
from ..preprocess import measure_quality, preprocess_adaptive
from ..rules import extract_notice_fields
from ..schemas import DocumentChunk, ExtractionPass, TextLine
from ..validation import validate_notice
from .base import BaseExtractor


def _render_page(page: pymupdf.Page, dpi: int = 200) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    if pix.n == 1:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


class PDFExtractor(BaseExtractor):
    """Handles digital and scanned PDFs by splitting into page chunks."""

    input_type = "pdf_document"
    supported_extensions = {".pdf"}

    def __init__(self, min_embedded_chars: int = 40, max_workers: int = 2) -> None:
        self.min_embedded_chars = min_embedded_chars
        self.max_workers = max_workers

    def _process_page_chunk(self, page_num: int, embedded_text: str, raw_img: np.ndarray | None, use_preprocessing: bool) -> DocumentChunk:
        # Digital page: fast embedded text extraction (no OCR needed)
        if len(embedded_text.strip()) >= self.min_embedded_chars:
            lines = [
                TextLine(text=re.sub(r"\s+", " ", ln.strip()), confidence=1.0, page=page_num)
                for ln in embedded_text.splitlines()
                if ln.strip()
            ]
            return DocumentChunk(
                page=page_num,
                source_mode="embedded_text",
                lines=lines,
                quality={"overall_quality": 1.0, "source": "embedded_text"},
                preprocessing_applied=["none"],
            )

        # Scanned page: adaptive OpenCV preprocessing + RapidOCR fallback
        assert raw_img is not None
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

    def extract(self, path: Path, *, use_preprocessing: bool = True) -> ExtractionPass:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Empty PDF file: {path.name}")
        try:
            doc = pymupdf.open(str(path))
        except Exception as exc:
            raise ValueError(f"Corrupted or unreadable PDF: {path.name} ({exc})") from exc

        try:
            if doc.page_count == 0:
                raise ValueError(f"PDF has no pages: {path.name}")

            # Extract embedded text and render ONLY scanned pages in the main thread (fitz safety)
            tasks: list[tuple[int, str, np.ndarray | None]] = []
            for idx, page in enumerate(doc):
                text = page.get_text("text", sort=True) or ""
                img = None if len(text.strip()) >= self.min_embedded_chars else _render_page(page)
                tasks.append((idx + 1, text, img))
        finally:
            doc.close()

        # Process page chunks concurrently
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            chunks = list(pool.map(lambda t: self._process_page_chunk(t[0], t[1], t[2], use_preprocessing), tasks))

        chunks.sort(key=lambda c: c.page)
        all_lines = [ln for c in chunks for ln in c.lines]
        fields, null_reasons, evidence, ocr_scores = extract_notice_fields(all_lines)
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
            quality={"overall_quality": avg_q, "pages": len(chunks), "embedded_text": is_all_embedded},
            preprocessing_applied=applied,
            num_pages=len(chunks),
            num_lines=len(all_lines),
        )

    def validate(self, fields: dict[str, Any], *, has_service_charge: bool = False) -> dict[str, Any]:
        return validate_notice(fields)
