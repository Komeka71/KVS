"""Image loading and validation — kept identical to Week 1 main.ipynb."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.schemas import Document, PageUnit

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path: str | Path) -> np.ndarray:
    """Load an image safely, raising clear errors for bad inputs."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    img = cv2.imread(str(path))
    if img is None or img.size == 0:
        raise ValueError(f"Empty or corrupted image: {path.name}")
    return img


class ImageHandler:
    """Treats a single image file as a 1-page Document."""

    extensions = IMAGE_EXTS

    def can_handle(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions

    def load_array(self, path: str | Path) -> np.ndarray:
        return load_image(path)

    def load(self, path: str | Path) -> Document:
        path = Path(path)
        img = load_image(path)
        h, w = img.shape[:2]
        return Document(
            file_path=str(path),
            file_name=path.name,
            input_type="image",
            pages=[
                PageUnit(
                    page_num=1,
                    source_type="image",
                    file_path=str(path),
                    width=w,
                    height=h,
                )
            ],
        )

