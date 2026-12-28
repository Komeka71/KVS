"""Abstract base class for pluggable input-type extractors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from ..schemas import ExtractionPass


class BaseExtractor(ABC):
    """Any new input type (audio, CSV, DOCX, HTML, etc.) implements this interface."""

    input_type: str = "generic"
    supported_extensions: set[str] = set()

    @abstractmethod
    def extract(self, path: Path, *, use_preprocessing: bool = True) -> ExtractionPass:
        """Process one file and return an ExtractionPass."""

    def validate(self, fields: dict[str, Any], *, has_service_charge: bool = False) -> dict[str, Any]:
        """Run domain-specific validation rules for this extractor's output."""
        raise NotImplementedError
