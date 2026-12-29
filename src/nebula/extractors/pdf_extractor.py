"""Chunked PDF fee receipt extractor: embedded text (PyMuPDF or pypdf fallback) + concurrent OCR fallback.

Every PDF is treated as a ``fee_receipt`` and validated independently with ``validate_fee_receipt``.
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
from ..rules import extract_fee_receipt_fields
from ..schemas import DocumentChunk, ExtractionPass, TextLine
from ..validation import validate_fee_receipt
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


def _extract_pypdf_lines_sorted(page: Any) -> list[TextLine]:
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
            TextLine(text=re.sub(r"\s+", " ", ln.strip()), confidence=1.0)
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
            lines.append(TextLine(text=joined, confidence=1.0))
    return lines


_MULTI_COL_HEAD_RE = re.compile(r"^(?:heads?|particulars|descriptions?|fee\s*heads?)$", re.I)
_MULTI_COL_AMT_RE = re.compile(r"^(?:amounts?|amt\.?|fees?)$", re.I)
_TABLE_FOOTER_RE = re.compile(
    r"\b(?:fees?\s*paid|total\s*(?:amount|fees?|paid)|balance\s*amount|amount\s*in\s*words|"
    r"payment\s*type|mode\s*of\s*payment|grand\s*total)\b",
    re.I,
)


def _extract_multicolumn_table_lines(page: Any) -> list[TextLine] | None:
    """Reconstruct repeated side-by-side (Head | Amount) tables using PyMuPDF coordinates.

    Returns ``None`` when the page has no multi-column repeated header row so callers keep
    the standard ``page.get_text("text", sort=True)`` path untouched.
    """
    words = page.get_text("words") or []
    if not words:
        return None

    # Group words into visual rows (3pt bucket) to locate a repeated (Head, Amount) header.
    rows: dict[int, list[tuple[Any, ...]]] = {}
    for w in words:
        rows.setdefault(round(float(w[1]) / 3.0), []).append(w)

    # Locate ALL repeated (Head, Amount) header rows so multi-table PDFs are reconstructed band by band.
    hdr_rows: list[list[tuple[Any, ...]]] = []
    for bucket in sorted(rows):
        rw = sorted(rows[bucket], key=lambda z: float(z[0]))
        heads = [z for z in rw if _MULTI_COL_HEAD_RE.match(str(z[4]).strip(" :"))]
        amts = [z for z in rw if _MULTI_COL_AMT_RE.match(str(z[4]).strip(" :"))]
        if len(heads) >= 2 and len(amts) >= 2:
            hdr_rows.append(rw)

    if not hdr_rows:
        return None

    page_w = float(page.rect.width or 612.0)

    def _merge_words_to_lines(subset: list[tuple[Any, ...]], y_tol: float = 4.0) -> list[tuple[float, str]]:
        if not subset:
            return []
        ordered = sorted(subset, key=lambda z: (float(z[1]), float(z[0])))
        grouped: list[list[tuple[Any, ...]]] = []
        for w in ordered:
            wy = float(w[1])
            if grouped and abs(wy - float(grouped[-1][0][1])) <= y_tol:
                grouped[-1].append(w)
            else:
                grouped.append([w])
        out: list[tuple[float, str]] = []
        for g in grouped:
            g.sort(key=lambda z: float(z[0]))
            text = re.sub(r"\s+", " ", " ".join(str(z[4]) for z in g)).strip()
            if text:
                out.append((float(g[0][1]), text))
        return out

    amt_token_re = re.compile(r"^(?:₹|Rs\.?|INR|\$)?(\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)$", re.I)

    first_hdr_y0 = min(float(z[1]) for z in hdr_rows[0])
    result: list[TextLine] = [
        TextLine(text=txt, confidence=1.0)
        for _, txt in _merge_words_to_lines([w for w in words if float(w[1]) < first_hdr_y0 - 1.5])
    ]
    any_band_parsed = False

    for b_idx, hdr_words in enumerate(hdr_rows):
        head_xs = sorted(
            float(z[0]) for z in hdr_words if _MULTI_COL_HEAD_RE.match(str(z[4]).strip(" :"))
        )
        amt_spans = sorted(
            (float(z[0]), float(z[2])) for z in hdr_words if _MULTI_COL_AMT_RE.match(str(z[4]).strip(" :"))
        )
        if min(len(head_xs), len(amt_spans)) < 2:
            continue

        col_pairs: list[tuple[float, float, float]] = []
        used_amt: set[int] = set()
        for hx in head_xs:
            match_idx = next(
                (idx for idx, (_, ax1) in enumerate(amt_spans) if idx not in used_amt and ax1 > hx),
                None,
            )
            if match_idx is not None:
                used_amt.add(match_idx)
                col_pairs.append((hx, amt_spans[match_idx][0], amt_spans[match_idx][1]))
        if len(col_pairs) < 2:
            continue

        any_band_parsed = True
        hdr_y1 = max(float(z[3]) for z in hdr_words)
        next_hdr_y0 = (
            min(float(z[1]) for z in hdr_rows[b_idx + 1]) - 1.5
            if b_idx + 1 < len(hdr_rows)
            else float("inf")
        )

        col_bounds: list[tuple[float, float, float]] = []
        for k in range(len(col_pairs)):
            x_min = 0.0 if k == 0 else (col_pairs[k - 1][2] + col_pairs[k][0]) / 2.0
            x_max = page_w if k == len(col_pairs) - 1 else (col_pairs[k][2] + col_pairs[k + 1][0]) / 2.0
            col_bounds.append((x_min, x_max, col_pairs[k][1]))

        below = [w for w in words if hdr_y1 + 0.5 < float(w[1]) < next_hdr_y0]
        band_end_y = next_hdr_y0
        for ly, ltxt in _merge_words_to_lines(below):
            if _TABLE_FOOTER_RE.search(ltxt):
                band_end_y = ly - 1.0
                break

        table_words = [w for w in below if float(w[1]) < band_end_y]
        between_footer_words = [w for w in below if float(w[1]) >= band_end_y]

        for x_min, x_max, amt_x0 in col_bounds:
            cwords = [w for w in table_words if x_min <= float(w[0]) < x_max]
            if not cwords:
                continue
            ordered_c = sorted(cwords, key=lambda z: (float(z[1]), float(z[0])))
            grouped_c: list[list[tuple[Any, ...]]] = []
            for w in ordered_c:
                wy = float(w[1])
                if grouped_c and abs(wy - float(grouped_c[-1][0][1])) <= 3.5:
                    grouped_c[-1].append(w)
                else:
                    grouped_c.append([w])

            priced: list[dict[str, Any]] = []
            unpriced: list[tuple[float, str]] = []
            for g in grouped_c:
                g.sort(key=lambda z: float(z[0]))
                ly = float(g[0][1])
                last = g[-1]
                last_txt = str(last[4]).strip()
                if float(last[0]) >= amt_x0 - 10.0 and amt_token_re.match(last_txt):
                    label = re.sub(r"\s+", " ", " ".join(str(z[4]) for z in g[:-1])).strip()
                    priced.append({"y": ly, "parts": [(ly, label)] if label else [], "amount": last_txt})
                else:
                    ltxt = re.sub(r"\s+", " ", " ".join(str(z[4]) for z in g)).strip()
                    if ltxt:
                        unpriced.append((ly, ltxt))

            for uy, utxt in unpriced:
                if not priced:
                    continue
                nearest = min(priced, key=lambda p: abs(p["y"] - uy))
                if abs(nearest["y"] - uy) <= 22.0:
                    nearest["parts"].append((uy, utxt))

            for p in priced:
                p["parts"].sort(key=lambda it: it[0])
                label = re.sub(r"\s+", " ", " ".join(t for _, t in p["parts"] if t)).strip()
                if label:
                    result.append(TextLine(text=f"{label} {p['amount']}", confidence=1.0))

        result.extend(
            TextLine(text=txt, confidence=1.0) for _, txt in _merge_words_to_lines(between_footer_words)
        )

    return result if any_band_parsed else None


def _extract_pymupdf_lines_sorted(page: Any) -> list[TextLine]:
    """Extract embedded text lines using PyMuPDF preserving top-to-bottom order."""
    multi_col = _extract_multicolumn_table_lines(page)
    if multi_col is not None:
        return multi_col
    text = page.get_text("text", sort=True) or ""
    return [
        TextLine(text=re.sub(r"\s+", " ", ln.strip()), confidence=1.0)
        for ln in text.splitlines()
        if ln.strip()
    ]


class PDFExtractor(BaseExtractor):
    """Handles digital and scanned fee receipt PDFs per page chunk."""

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
        forced_orientation: str | None = None,
        visual_out: dict[str, Any] | None = None,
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

        img_capture: list[Any] | None = [] if (visual_out is not None and page_num == 1) else None
        ocr_lines, avg_conf, ocr_notes = run_ocr_lines(
            work_img,
            auto_deskew=use_preprocessing,
            hard_fallback=use_preprocessing,
            forced_orientation=forced_orientation,
            unwrap_multicolumn=True,
            image_out=img_capture,
        )
        if visual_out is not None and page_num == 1:
            key = "prep" if use_preprocessing else "raw"
            visual_out[f"{key}_img"] = img_capture[0] if img_capture else work_img
            visual_out[f"{key}_lines"] = ocr_lines
            visual_out[f"{key}_notes"] = applied + ocr_notes if ocr_notes else applied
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
                    lines = _extract_pymupdf_lines_sorted(page)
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
            lines = _extract_pypdf_lines_sorted(page)
            chars = sum(len(ln.text) for ln in lines)
            img = None if chars >= self.min_embedded_chars else _extract_pypdf_page_image(page)
            tasks.append((idx + 1, lines, img))
        return tasks

    def extract(
        self,
        path: Path,
        *,
        use_preprocessing: bool = True,
        forced_orientation: str | None = None,
        visual_out: dict[str, Any] | None = None,
    ) -> ExtractionPass:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Empty PDF file: {path.name}")

        tasks = self._load_pages(path)

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            chunks = list(
                pool.map(
                    lambda t: self._process_page_chunk(
                        t[0], t[1], t[2], use_preprocessing, forced_orientation=forced_orientation, visual_out=visual_out
                    ),
                    tasks,
                )
            )

        chunks.sort(key=lambda c: c.page)
        all_lines = [ln for c in chunks for ln in c.lines]
        doc_type = "fee_receipt"
        fields, null_reasons, evidence, ocr_scores = extract_fee_receipt_fields(all_lines)

        is_all_embedded = all(c.source_mode == "embedded_text" for c in chunks)

        # Adaptive high-DPI OCR retry: only when a scanned fee receipt fails its math check.
        if (
            not is_all_embedded
            and pymupdf is not None
            and doc_type == "fee_receipt"
        ):
            orig_val = validate_fee_receipt(fields)
            needs_retry = orig_val["math_check"] == "mismatch" or (
                fields.get("total_amount") is None and bool(fields.get("fee_items"))
            )
            if needs_retry:
                retry_chunks = self._retry_ocr_pages_at_dpi(path, chunks, dpi=300, use_preprocessing=use_preprocessing)
                retry_lines = [ln for c in retry_chunks for ln in c.lines]
                r_fields, r_nulls, r_ev, r_scores = extract_fee_receipt_fields(retry_lines)
                retry_val = validate_fee_receipt(r_fields)
                if self._fee_retry_improved(fields, orig_val, r_fields, retry_val):
                    # Preserve higher-confidence (or non-null) header metadata from the primary pass
                    # so a high-DPI retry taken to fix the fee table cannot regress header fields.
                    for mk in ("college_name", "student_name", "roll_number", "receipt_no", "date", "academic_year", "course", "payment_mode"):
                        p_val, r_val = fields.get(mk), r_fields.get(mk)
                        if p_val is None:
                            continue
                        p_sc = ocr_scores.get(mk) or 0.0
                        r_sc = r_scores.get(mk) or 0.0
                        if r_val is None or p_sc > r_sc:
                            r_fields[mk] = p_val
                            r_nulls.pop(mk, None)
                            r_ev[mk] = evidence.get(mk)
                            r_scores[mk] = ocr_scores.get(mk)
                    chunks = retry_chunks
                    all_lines = retry_lines
                    fields, null_reasons, evidence, ocr_scores = r_fields, r_nulls, r_ev, r_scores

        fields["document_type"] = doc_type
        fields["page_sources"] = {str(c.page): c.source_mode for c in chunks}

        avg_conf = round(sum(ln.confidence for ln in all_lines) / len(all_lines), 3) if all_lines else 0.0
        avg_q = round(sum(float(c.quality.get("overall_quality", 1.0)) for c in chunks) / len(chunks), 3)
        applied = sorted({step for c in chunks for step in c.preprocessing_applied})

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

    def _retry_ocr_pages_at_dpi(
        self,
        path: Path,
        chunks: list[DocumentChunk],
        *,
        dpi: int,
        use_preprocessing: bool,
    ) -> list[DocumentChunk]:
        """Re-OCR only scanned ``ocr_fallback`` pages at a higher DPI (e.g. 300 DPI)."""
        doc = pymupdf.open(str(path))
        try:
            updated: list[DocumentChunk] = []
            for c in chunks:
                if c.source_mode != "ocr_fallback":
                    updated.append(c)
                    continue
                img = _render_pymupdf_page(doc[c.page - 1], dpi=dpi)
                new_chunk = self._process_page_chunk(c.page, [], img, use_preprocessing)
                new_chunk.preprocessing_applied = [*new_chunk.preprocessing_applied, f"retry_{dpi}dpi"]
                updated.append(new_chunk)
            return updated
        finally:
            doc.close()

    @staticmethod
    def _fee_retry_improved(
        orig_fields: dict[str, Any],
        orig_val: dict[str, Any],
        retry_fields: dict[str, Any],
        retry_val: dict[str, Any],
    ) -> bool:
        """Accept a high-DPI retry only when validation strictly improves."""
        if retry_val["math_check"] == "ok" and orig_val["math_check"] != "ok":
            return True
        if len(retry_val["failed_rules"]) < len(orig_val["failed_rules"]):
            return True
        if orig_val["math_check"] == "mismatch" and retry_val["math_check"] == "mismatch":
            o_sum, o_tot = orig_fields.get("fee_sum"), orig_fields.get("total_amount")
            r_sum, r_tot = retry_fields.get("fee_sum"), retry_fields.get("total_amount")
            if all(isinstance(v, (int, float)) for v in (o_sum, o_tot, r_sum, r_tot)):
                return abs(r_sum - r_tot) < abs(o_sum - o_tot) - 1.0
        return False

    def validate(self, fields: dict[str, Any], *, has_service_charge: bool = False) -> dict[str, Any]:
        return validate_fee_receipt(fields)
