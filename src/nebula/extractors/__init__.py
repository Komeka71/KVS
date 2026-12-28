"""Dynamic extractor registry — plug in new input types without touching pipeline.py."""

from __future__ import annotations

from pathlib import Path

from .base import BaseExtractor
from .image_extractor import ImageReceiptExtractor
from .pdf_extractor import PDFExtractor

_REGISTRY: dict[str, BaseExtractor] = {}


def register_extractor(extractor: BaseExtractor) -> None:
    """Register an extractor for all of its supported extensions."""
    for ext in extractor.supported_extensions:
        _REGISTRY[ext.lower()] = extractor


def get_extractor(path: str | Path) -> BaseExtractor:
    """Return the registered extractor for a file path, or raise ValueError."""
    ext = Path(path).suffix.lower()
    if ext not in _REGISTRY:
        supported = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unsupported file type: {ext!r} (supported: {supported})")
    return _REGISTRY[ext]


def supported_extensions() -> set[str]:
    return set(_REGISTRY)


# Default built-in handlers
register_extractor(ImageReceiptExtractor())
register_extractor(PDFExtractor())
