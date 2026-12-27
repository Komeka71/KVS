"""Common interface for all input handlers."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from src.schemas import Document


class InputHandler(Protocol):
    """Any input handler checks supported extensions and loads a Document."""

    extensions: set[str]

    def can_handle(self, path: Path) -> bool:
        ...

    def load(self, path: Path) -> Document:
        ...

