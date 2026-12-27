"""PDF handler using PyMuPDF (fitz) for digital text vs scanned pages.

Install PyMuPDF to enable PDF support:
    pip install pymupdf
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from src.schemas import Document, PageUnit

PDF_EXTS = {".pdf"}
MIN_DIGITAL_WORDS = 20


class PDFHandler:
    """Detects per-page whether a PDF page has embedded text or needs OCR."""

    extensions = PDF_EXTS

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def _require_fitz(self):
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise ImportError(
                "PDF support requires PyMuPDF. Install it with: pip install pymupdf"
            ) from exc
        return fitz

    def load(self, path: str | Path) -> Document:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() not in self.extensions:
            raise ValueError(f"Unsupported file type: {path.suffix}")

        fitz = self._require_fitz()
        try:
            pdf = fitz.open(str(path))
        except Exception as exc:
            raise ValueError(f"Empty or corrupted PDF: {path.name} ({exc})") from exc

        if pdf.page_count == 0:
            pdf.close()
            raise ValueError(f"PDF has no pages: {path.name}")

        pages: list[PageUnit] = []
        try:
            for i, page in enumerate(pdf, start=1):
                words = page.get_text("words")
                is_digital = len(words) >= MIN_DIGITAL_WORDS
                pages.append(
                    PageUnit(
                        page_num=i,
                        source_type="pdf_digital" if is_digital else "pdf_scanned",
                        file_path=str(path),
                        width=int(page.rect.width),
                        height=int(page.rect.height),
                        embedded_text=page.get_text("text") if is_digital else None,
                    )
                )
        finally:
            pdf.close()

        return Document(
            file_path=str(path),
            file_name=path.name,
            input_type="pdf",
            pages=pages,
        )

    def iter_rendered_pages(
        self, path: str | Path, dpi: int = 200
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield (page_num, BGR image) one page at a time to save memory."""
        import cv2

        fitz = self._require_fitz()
        pdf = fitz.open(str(path))
        try:
            for i, page in enumerate(pdf, start=1):
                pix = page.get_pixmap(dpi=dpi)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                if pix.n == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                elif pix.n == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                yield i, img
        finally:
            pdf.close()

