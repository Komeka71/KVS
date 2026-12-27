"""Route any file path to the right InputHandler based on extension."""

from __future__ import annotations

from pathlib import Path

from src.ingestion.image_handler import IMAGE_EXTS, ImageHandler
from src.ingestion.pdf_handler import PDF_EXTS, PDFHandler

SUPPORTED_EXTS = IMAGE_EXTS | PDF_EXTS

_HANDLERS = [
    ImageHandler(),
    PDFHandler(),
]


def get_handler(path: str | Path):
    """Return the handler for a file, or raise a clear error if unsupported."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    for handler in _HANDLERS:
        if handler.can_handle(p):
            return handler
    raise ValueError(f"Unsupported file type: {p.suffix}")

