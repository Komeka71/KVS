"""Input discovery and single-pass loading with a simple hook for future formats.

Supported today: images (.png, .jpg, .jpeg, .bmp, .tif, .tiff, .webp).
Easy to extend later: PDF (.pdf) and audio (.wav, .mp3, .m4a, .flac, .ogg).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .preprocessing.quality_assessment import (
    SUPPORTED_EXTENSIONS,
    ImageValidationResult,
    validate_and_load_image,
)

SUPPORTED_PDF_EXTENSIONS = frozenset({".pdf"})
SUPPORTED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".flac", ".ogg"})


@dataclass
class InputPayload:
    """Unified wrapper so PDF/audio loaders can plug into the same pipeline later."""

    source_path: Path
    input_type: str  # "image" | "pdf" | "audio"
    image_result: Optional[ImageValidationResult] = None
    text: Optional[str] = None


def detect_input_type(source: str | Path) -> str:
    """Classify a file path by extension: ``image``, ``pdf``, ``audio``, or raise."""
    ext = Path(source).suffix.lower()
    if ext in SUPPORTED_EXTENSIONS:
        return "image"
    if ext in SUPPORTED_PDF_EXTENSIONS:
        return "pdf"
    if ext in SUPPORTED_AUDIO_EXTENSIONS:
        return "audio"
    raise ValueError(
        f"Unsupported file format '{ext}'. "
        f"Supported images: {sorted(SUPPORTED_EXTENSIONS)}; "
        f"planned PDF: {sorted(SUPPORTED_PDF_EXTENSIONS)}; "
        f"planned audio: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}."
    )


def list_supported_images(directory: str | Path) -> List[Path]:
    """Return sorted list of supported image files directly inside ``directory``."""
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")
    return sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def load_image(source: str | Path) -> ImageValidationResult:
    """Load and validate an image once using the shared preprocessing validator."""
    return validate_and_load_image(source)


def load_input(source: str | Path) -> InputPayload:
    """Load a supported input file and wrap it in ``InputPayload``.

    PDF and audio hooks are kept here so future weeks only need to add their
    loader functions without changing preprocessing, OCR, or extraction.
    """
    path = Path(source)
    input_type = detect_input_type(path)
    if input_type == "image":
        return InputPayload(
            source_path=path,
            input_type="image",
            image_result=validate_and_load_image(path),
        )
    if input_type == "pdf":
        raise NotImplementedError(
            "PDF input is planned for a later week. Convert PDF pages to images for now."
        )
    raise NotImplementedError(
        "Audio input is planned for a later week. Plug a speech-to-text loader here."
    )
