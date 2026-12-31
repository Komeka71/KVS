"""Bounding-box layout analysis: group OCR boxes into rows and column cells."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from .schemas import TextLine


@dataclass
class LayoutCell:
    """A contiguous horizontal text cell within a row."""

    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def width(self) -> float:
        return max(1.0, self.x1 - self.x0)


@dataclass
class LayoutRow:
    """A horizontal row of cells ordered left-to-right."""

    row_idx: int
    y0: float
    y1: float
    yc: float
    text: str
    confidence: float
    cells: list[LayoutCell] = field(default_factory=list)


def _box_bounds(box: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def _merge_adjacent_cells(cells: list[LayoutCell]) -> list[LayoutCell]:
    """Merge horizontally adjacent word boxes that belong to the same column/phrase."""
    if len(cells) <= 1:
        return cells
    ordered = sorted(cells, key=lambda c: c.x0)
    merged: list[LayoutCell] = [ordered[0]]
    for c in ordered[1:]:
        prev = merged[-1]
        gap = c.x0 - prev.x1
        # A gap smaller than ~0.75 * line height is a normal word space; larger is a column gap.
        word_gap_limit = max(10.0, 0.75 * max(prev.height, c.height))
        if gap <= word_gap_limit:
            merged[-1] = LayoutCell(
                text=f"{prev.text} {c.text}".strip(),
                x0=min(prev.x0, c.x0),
                y0=min(prev.y0, c.y0),
                x1=max(prev.x1, c.x1),
                y1=max(prev.y1, c.y1),
                confidence=round((prev.confidence + c.confidence) / 2.0, 3),
            )
        else:
            merged.append(c)
    return merged


def build_layout(text_lines: list[TextLine]) -> list[LayoutRow]:
    """Convert OCR TextLine objects into structured LayoutRow / LayoutCell objects."""
    rows: list[LayoutRow] = []
    for idx, tl in enumerate(text_lines):
        text = " ".join((tl.text or "").split())
        if not text:
            continue

        cells: list[LayoutCell] = []
        if tl.boxes and tl.box_texts and len(tl.boxes) == len(tl.box_texts):
            raw_cells: list[LayoutCell] = []
            for box, btext in zip(tl.boxes, tl.box_texts):
                bt = " ".join(str(btext or "").split())
                if not bt:
                    continue
                x0, y0, x1, y1 = _box_bounds(box)
                raw_cells.append(LayoutCell(bt, x0, y0, x1, y1, float(tl.confidence)))
            cells = _merge_adjacent_cells(raw_cells)
        elif tl.boxes:
            all_bounds = [_box_bounds(b) for b in tl.boxes]
            x0 = min(b[0] for b in all_bounds)
            y0 = min(b[1] for b in all_bounds)
            x1 = max(b[2] for b in all_bounds)
            y1 = max(b[3] for b in all_bounds)
            # If text has wide spacing (2+ spaces or tabs), synthesize column cells
            parts = [p.strip() for p in re.split(r"\s{2,}|\t+", tl.text.strip()) if p.strip()]
            if len(parts) >= 2:
                total_len = max(1, sum(len(p) for p in parts))
                cur_x = x0
                span_w = max(1.0, x1 - x0)
                for p in parts:
                    pw = span_w * (len(p) / total_len)
                    cells.append(LayoutCell(p, cur_x, y0, cur_x + pw, y1, float(tl.confidence)))
                    cur_x += pw
            else:
                cells.append(LayoutCell(text, x0, y0, x1, y1, float(tl.confidence)))
        else:
            # Synthetic / embedded text fallback without bounding boxes
            y0 = float(idx * 20)
            y1 = y0 + 16.0
            parts = [p.strip() for p in re.split(r"\s{2,}|\t+", tl.text.strip()) if p.strip()]
            if len(parts) >= 2:
                cur_x = 0.0
                for p in parts:
                    pw = max(20.0, len(p) * 8.0)
                    cells.append(LayoutCell(p, cur_x, y0, cur_x + pw, y1, float(tl.confidence)))
                    cur_x += pw + 30.0
            else:
                cells.append(LayoutCell(text, 0.0, y0, max(40.0, len(text) * 8.0), y1, float(tl.confidence)))

        if not cells:
            continue
        ry0 = min(c.y0 for c in cells)
        ry1 = max(c.y1 for c in cells)
        rows.append(
            LayoutRow(
                row_idx=idx,
                y0=ry0,
                y1=ry1,
                yc=(ry0 + ry1) / 2.0,
                text=text,
                confidence=float(tl.confidence),
                cells=cells,
            )
        )
    return rows


def cluster_columns(rows: list[LayoutRow], *, min_gap: float = 12.0) -> list[tuple[float, float]]:
    """Infer column x-intervals [(x0, x1), ...] from a set of table rows."""
    all_cells = [c for r in rows for c in r.cells]
    if not all_cells:
        return []
    # Sort by x0 and merge overlapping intervals (with small tolerance)
    intervals = sorted((c.x0, c.x1) for c in all_cells)
    cols: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
    for x0, x1 in intervals[1:]:
        if x0 <= cols[-1][1] + min_gap:
            cols[-1][1] = max(cols[-1][1], x1)
        else:
            cols.append([x0, x1])
    return [(round(a, 1), round(b, 1)) for a, b in cols]


def assign_cell_to_column(cell: LayoutCell, columns: list[tuple[float, float]]) -> int:
    """Return index of the column that best matches *cell* horizontally."""
    if not columns:
        return 0
    best_idx = 0
    best_overlap = -1.0
    for idx, (cx0, cx1) in enumerate(columns):
        overlap = min(cell.x1, cx1) - max(cell.x0, cx0)
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx
    if best_overlap > 0:
        return best_idx
    # Fallback to nearest column center
    return min(range(len(columns)), key=lambda i: abs(cell.xc - (columns[i][0] + columns[i][1]) / 2.0))
