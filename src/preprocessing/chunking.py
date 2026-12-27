"""Simple chunking helpers for large batches or very tall images.

Kept lightweight for beginners: Week 1 receipts run as a single image,
and this helper is ready when you process multi-page PDFs or tall scans.
"""

from __future__ import annotations

from typing import Iterable, Iterator, TypeVar

import numpy as np

T = TypeVar("T")


def iter_chunks(items: Iterable[T], chunk_size: int = 8) -> Iterator[list[T]]:
    """Yield small lists of items so large datasets can be processed in batches."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    batch: list[T] = []
    for item in items:
        batch.append(item)
        if len(batch) >= chunk_size:
            yield batch
            batch = []
    if batch:
        yield batch


def split_tall_image(
    img: np.ndarray, tile_height: int = 1600, overlap: int = 120
) -> list[tuple[int, np.ndarray]]:
    """Optionally split a very tall image into overlapping vertical strips.

    Returns list of (y_offset, crop). Not enabled by default so Week 1 output
    stays identical.
    """
    h = img.shape[0]
    if h <= tile_height:
        return [(0, img)]

    step = max(1, tile_height - overlap)
    tiles: list[tuple[int, np.ndarray]] = []
    for y in range(0, h, step):
        end = min(h, y + tile_height)
        tiles.append((y, img[y:end]))
        if end >= h:
            break
    return tiles

