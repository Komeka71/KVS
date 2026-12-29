"""Thread-safe RapidOCR wrapper with auto-orientation, hard-image fallback & row grouping."""

from __future__ import annotations

import threading
import re
from typing import Any

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from .preprocess import deskew_image, enhance_for_worst_image
from .schemas import TextLine

# Thread-local RapidOCR ONNX sessions allow true parallel inference across workers
# without sharing a single unlocked session or serializing threads on a global lock.
_thread_local = threading.local()
_init_lock = threading.Lock()


def _get_ocr() -> RapidOCR:
    engine = getattr(_thread_local, "ocr_engine", None)
    if engine is None:
        with _init_lock:
            engine = RapidOCR()
        _thread_local.ocr_engine = engine
    return engine


def _run_raw(img: np.ndarray) -> list[Any]:
    engine = _get_ocr()
    results, _ = engine(img)
    return results or []


_HDR_ANCHORS = (
    "university", "institute", "college", "school", "academy", "vidyapeeth",
    "mahavidyalaya", "society", "tax invoice", "fee receipt", "payment receipt",
    "bill of supply", "receipt no", "welcome to",
)
_FTR_ANCHORS = (
    "system generated", "systemgenerated", "computer generated", "computergenerated",
    "signature", "amount in words", "amounts in words", "rupees ", "thank you",
    "no signature", "visit again", "change due", "powered by",
)


def _layout_orientation_factor(results: list[Any], img_h: int) -> float:
    """Return a multiplier reflecting whether headers sit near the top and footers near the bottom.

    Coordinates are normalized against the detected text's vertical span (not full page height)
    so half-page receipts printed at the top of an A4 scan are never misclassified as upside-down.
    """
    if not results or img_h <= 0:
        return 1.0
    all_ys = [sum(p[1] for p in box) / 4.0 for box, _, _ in results]
    y_lo, y_hi = min(all_ys), max(all_ys)
    span = y_hi - y_lo
    use_span = span >= 0.25 * float(img_h)
    base_lo = y_lo if use_span else 0.0
    denom = span if use_span else float(img_h)

    hdr_ys: list[float] = []
    ftr_ys: list[float] = []
    for (box, text, _), cy_abs in zip(results, all_ys):
        low = (text or "").lower()
        cy = (cy_abs - base_lo) / denom
        if any(k in low for k in _HDR_ANCHORS):
            hdr_ys.append(cy)
        if any(k in low for k in _FTR_ANCHORS):
            ftr_ys.append(cy)
    score = 1.0
    if hdr_ys:
        m_hdr = float(np.mean(hdr_ys))
        if m_hdr < 0.45:
            score += 0.15
        elif m_hdr > 0.55:
            score -= 0.25
    if ftr_ys:
        m_ftr = float(np.mean(ftr_ys))
        if m_ftr > 0.55:
            score += 0.15
        elif m_ftr < 0.45:
            score -= 0.25
    return max(0.4, score)


def _looks_upside_down(results: list[Any], img_h: int) -> bool:
    return _layout_orientation_factor(results, img_h) < 0.90


def _ocr_quality(results: list[Any], img_h: int = 0) -> float:
    if not results:
        return 0.0
    avg_conf = float(np.mean([float(s) for _, _, s in results]))
    coverage = 0.5 + 0.5 * min(len(results) / 15.0, 1.0)
    layout = _layout_orientation_factor(results, img_h) if img_h > 0 else 1.0
    return avg_conf * coverage * layout


def _is_sideways(results: list[Any]) -> bool:
    if not results:
        return False
    ratios = []
    for box, _, _ in results:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        if bw > 0 and bh > 0:
            ratios.append(bh / bw)
    total_chars = sum(len(t) for _, t, _ in results)
    max_len = max(len(t) for _, t, _ in results)
    if len(results) <= 5 and total_chars > 80 and max_len > 40:
        return True
    return bool(ratios and float(np.median(ratios)) > 1.35)


_GRID_AMT_RE = re.compile(
    r"^(?:₹|Rs\.?|INR|\$|€|£)?\s*(?:\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d{1,6}(?:\.\d{1,2})?)(?:\s*/-)?$",
    re.IGNORECASE,
)
_GRID_FOOTER_RE = re.compile(
    r"\b(?:total|fee\s*in\s*words|amount\s*in\s*words|in\s*words|rupees|paid\s*fee|grand\s*total)\b",
    re.IGNORECASE,
)


def _group_boxes_to_lines(boxes: list[dict[str, Any]], row_gap: float) -> list[TextLine]:
    if not boxes:
        return []
    ordered_y = sorted(boxes, key=lambda b: b["y"])
    rows: list[dict[str, Any]] = []
    for b in ordered_y:
        if rows and abs(b["y"] - rows[-1]["y"]) <= row_gap:
            rows[-1]["boxes"].append(b)
            rows[-1]["y"] = float(np.mean([x["y"] for x in rows[-1]["boxes"]]))
        else:
            rows.append({"y": b["y"], "boxes": [b]})
    out: list[TextLine] = []
    for r in rows:
        ordered = sorted(r["boxes"], key=lambda x: x["x"])
        out.append(
            TextLine(
                text=" ".join(b["text"] for b in ordered),
                confidence=round(float(np.mean([b["score"] for b in ordered])), 3),
                boxes=[b["box"] for b in ordered],
            )
        )
    return out


def _unwrap_multicolumn_boxes(
    boxes: list[dict[str, Any]],
    img_w: int,
    row_gap: float,
) -> list[TextLine] | None:
    """Detect repeated [label | amount] columns in OCR boxes and emit one item per line.

    When a scanned receipt lays out fee heads in 2, 3, or 4 side-by-side columns,
    horizontal row-grouping merges them onto one line and hides cells whose single-digit
    '0' was dropped by OCR. Unwrapping column-major restores every cell cleanly.
    """
    if len(boxes) < 8 or img_w <= 0:
        return None

    # Ignore tall vertical margin watermarks.
    horiz_boxes = [
        b for b in boxes
        if not ((b["x1"] - b["x"]) > 0 and b["h"] > (b["x1"] - b["x"]) * 1.8)
    ]
    amt_boxes = [
        b for b in horiz_boxes
        if b["x1"] < 0.92 * img_w and _GRID_AMT_RE.match(b["text"].strip())
    ]
    if len(amt_boxes) < 6:
        return None

    # Cluster right-aligned numeric amount columns by right edge x1.
    x_tol = max(24.0, 0.03 * img_w)
    amt_boxes.sort(key=lambda b: b["x1"])
    clusters: list[list[dict[str, Any]]] = []
    for b in amt_boxes:
        if clusters and abs(b["x1"] - float(np.mean([c["x1"] for c in clusters[-1]]))) <= x_tol:
            clusters[-1].append(b)
        else:
            clusters.append([b])

    # Keep only true vertical amount columns (>= 3 amounts spanning >= 3 distinct rows).
    valid_cols: list[list[dict[str, Any]]] = []
    for cl in clusters:
        distinct_y: list[float] = []
        for y in sorted(c["y"] for c in cl):
            if not distinct_y or abs(y - distinct_y[-1]) > row_gap:
                distinct_y.append(y)
        if len(cl) >= 3 and len(distinct_y) >= 3:
            valid_cols.append(cl)
    if len(valid_cols) < 2:
        return None

    # Ensure amount columns are genuinely separated horizontally (multi-column fee grid).
    amt_spans = [
        (min(c["x"] for c in cl), float(np.mean([c["x1"] for c in cl])), max(c["x1"] for c in cl))
        for cl in valid_cols
    ]
    if any((amt_spans[i + 1][1] - amt_spans[i][1]) < 0.10 * img_w for i in range(len(amt_spans) - 1)):
        return None

    grid_amt_boxes = [c for cl in valid_cols for c in cl]
    med_h = float(np.median([b["h"] for b in grid_amt_boxes]))
    y_min = min(b["y"] - b["h"] / 2.0 for b in grid_amt_boxes) - 0.8 * med_h
    y_max = max(b["y"] + b["h"] / 2.0 for b in grid_amt_boxes) + 0.8 * med_h

    # Never swallow summary/footer lines into the grid.
    for b in horiz_boxes:
        if y_min < b["y"] <= y_max + med_h and _GRID_FOOTER_RE.search(b["text"]):
            y_max = min(y_max, (b["y"] - b["h"] / 2.0) - 2.0)

    if y_max <= y_min:
        return None

    above = [b for b in boxes if b["y"] < y_min]
    below = [b for b in boxes if b["y"] > y_max]
    in_grid = [b for b in horiz_boxes if y_min <= b["y"] <= y_max]

    pad_r = max(10.0, 0.012 * img_w)
    grid_lines: list[TextLine] = []
    for k, (ax0, _, ax1) in enumerate(amt_spans):
        col_min = 0.0 if k == 0 else amt_spans[k - 1][2] + 3.0
        col_max = ax1 + pad_r
        col_boxes = [
            b for b in in_grid
            if col_min <= (b["x"] + b["x1"]) / 2.0 <= col_max
            and not re.fullmatch(r"[*•.\-_\s]+", b["text"])
        ]
        if not col_boxes:
            continue
        col_boxes.sort(key=lambda b: b["y"])
        col_rows: list[dict[str, Any]] = []
        for b in col_boxes:
            if col_rows and abs(b["y"] - col_rows[-1]["y"]) <= row_gap:
                col_rows[-1]["boxes"].append(b)
                col_rows[-1]["y"] = float(np.mean([x["y"] for x in col_rows[-1]["boxes"]]))
            else:
                col_rows.append({"y": b["y"], "boxes": [b]})
        for r in col_rows:
            ordered = sorted(r["boxes"], key=lambda x: x["x"])
            joined = " ".join(b["text"] for b in ordered).strip()
            last = ordered[-1]
            has_trailing_amt = bool(
                last["x"] >= ax0 - 20.0 and _GRID_AMT_RE.match(last["text"].strip())
            )
            if not has_trailing_amt and len(joined) >= 3 and re.search(r"[A-Za-z]", joined) and not re.search(r"[:=]", joined):
                joined = f"{joined} 0"
            grid_lines.append(
                TextLine(
                    text=joined,
                    confidence=round(float(np.mean([b["score"] for b in ordered])), 3),
                    boxes=[b["box"] for b in ordered],
                )
            )

    if len(grid_lines) < 6:
        return None
    return _group_boxes_to_lines(above, row_gap) + grid_lines + _group_boxes_to_lines(below, row_gap)


def run_ocr_lines(
    img: np.ndarray,
    *,
    auto_deskew: bool = True,
    hard_fallback: bool = True,
    forced_orientation: str | None = None,
    unwrap_multicolumn: bool = False,
    image_out: list[np.ndarray] | None = None,
) -> tuple[list[TextLine], float, list[str]]:
    """Run OCR on one image/page and return grouped horizontal TextLine objects."""
    notes: list[str] = []
    work = img
    _ROT_MAP = {
        "rot_90_cw": cv2.ROTATE_90_CLOCKWISE,
        "rot_90_ccw": cv2.ROTATE_90_COUNTERCLOCKWISE,
        "rot_180": cv2.ROTATE_180,
    }
    if forced_orientation in _ROT_MAP:
        work = cv2.rotate(work, _ROT_MAP[forced_orientation])
        notes.append(forced_orientation)
    if auto_deskew:
        work, tilt = deskew_image(work)
        if abs(tilt) >= 0.5:
            notes.append(f"deskew_{tilt:+.1f}deg")

    results = _run_raw(work)

    # Auto-rotate sideways 90°/270° photos at full resolution (skipped if orientation already known)
    if auto_deskew and forced_orientation is None and _is_sideways(results):
        best_res, best_q, best_img, best_tag = (
            results,
            _ocr_quality(results, work.shape[0]) * 0.6,
            work,
            None,
        )
        for tag, rot in (("rot_90_cw", cv2.ROTATE_90_CLOCKWISE), ("rot_90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE)):
            cand_img = cv2.rotate(work, rot)
            cand_res = _run_raw(cand_img)
            cand_q = _ocr_quality(cand_res, cand_img.shape[0]) * (0.6 if _is_sideways(cand_res) else 1.0)
            if cand_q > best_q:
                best_res, best_q, best_img, best_tag = cand_res, cand_q, cand_img, tag
        results, work = best_res, best_img
        if best_tag:
            notes.append(best_tag)

    # Try 180° flip when confidence is very low OR headers/footers look upside-down
    if auto_deskew and forced_orientation is None and results:
        low_conf = float(np.mean([float(s) for _, _, s in results])) < 0.65
        if low_conf or _looks_upside_down(results, work.shape[0]):
            inv_img = cv2.rotate(work, cv2.ROTATE_180)
            inv_res = _run_raw(inv_img)
            if _ocr_quality(inv_res, inv_img.shape[0]) > _ocr_quality(results, work.shape[0]) * 1.05:
                results, work = inv_res, inv_img
                notes.append("rot_180")

    # Stronger enhancement fallback ONLY when Pass 1 struggled or missed all prices on a sparse receipt
    if hard_fallback:
        avg_c = float(np.mean([float(s) for _, _, s in results])) if results else 0.0
        has_decimal_price = any(
            len(t) >= 4 and "." in t and any(ch.isdigit() for ch in t)
            for _, t, _ in results
        )
        sparse_no_price = len(results) <= 8 and not has_decimal_price
        if not results or avg_c < 0.72 or len(results) < 5 or sparse_no_price:
            strong = enhance_for_worst_image(work)
            strong_res = _run_raw(strong)
            if _ocr_quality(strong_res) > _ocr_quality(results):
                results, work = strong_res, strong
                notes.append("hard_fallback_unsharp")

    if image_out is not None:
        image_out.append(work)

    if not results:
        return [], 0.0, notes

    boxes = [
        {
            "x": min(p[0] for p in box),
            "x1": max(p[0] for p in box),
            "y": sum(p[1] for p in box) / 4,
            "h": max(p[1] for p in box) - min(p[1] for p in box),
            "box": [[round(float(px), 1), round(float(py), 1)] for px, py in box],
            "text": text.strip(),
            "score": float(score),
        }
        for box, text, score in results
        if text and text.strip()
    ]
    if not boxes:
        return [], 0.0, notes

    row_gap = max(10.0, float(np.median([b["h"] for b in boxes])) * 0.65)
    lines: list[TextLine] | None = None
    if unwrap_multicolumn:
        lines = _unwrap_multicolumn_boxes(boxes, work.shape[1], row_gap)
        if lines is not None:
            notes.append("multicolumn_grid")
    if lines is None:
        lines = _group_boxes_to_lines(boxes, row_gap)

    avg_conf = round(float(np.mean([b["score"] for b in boxes])), 3)
    return lines, avg_conf, notes


def draw_ocr_boxes(img: np.ndarray, text_lines: list[TextLine]) -> np.ndarray:
    """Draw green polylines around every detected OCR text region (ported from main.ipynb)."""
    canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    for tl in text_lines:
        for box in tl.boxes:
            pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
    return canvas
