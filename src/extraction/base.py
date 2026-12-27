"""Common interface for document field extractors."""

from __future__ import annotations

from typing import Protocol


class Extractor(Protocol):
    """Any extractor turns grouped text lines (and optional row metadata) into extracted data."""

    name: str

    def extract(self, lines: list[str], row_meta: list[dict] | None = None):
        ...
