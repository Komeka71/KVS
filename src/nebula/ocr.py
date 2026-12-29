"""Thread-safe RapidOCR wrapper with auto-orientation, hard-image fallback & row grouping."""

from __future__ import annotations

import threading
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


def _ocr_quality(results: list[Any]) -> float:
    if not results:
        return 0.0
    avg_conf = float(np.mean([float(s) for _, _, s in results]))
    coverage = 0.5 + 0.5 * min(len(results) / 15.0, 1.0)
    return avg_conf * coverage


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


def run_ocr_lines(
    img: np.ndarray,
    *,
    auto_deskew: bool = True,
    hard_fallback: bool = True,
    forced_orientation: str | None = None,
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
        best_res, best_q, best_img, best_tag = results, _ocr_quality(results) * 0.6, work, None
        for tag, rot in (("rot_90_cw", cv2.ROTATE_90_CLOCKWISE), ("rot_90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE)):
            cand_img = cv2.rotate(work, rot)
            cand_res = _run_raw(cand_img)
            cand_q = _ocr_quality(cand_res) * (0.6 if _is_sideways(cand_res) else 1.0)
            if cand_q > best_q:
                best_res, best_q, best_img, best_tag = cand_res, cand_q, cand_img, tag
        results, work = best_res, best_img
        if best_tag:
            notes.append(best_tag)

    # Try 180° flip when confidence is still very low (upside-down receipt)
    if auto_deskew and forced_orientation is None and results and float(np.mean([float(s) for _, _, s in results])) < 0.65:
        inv_img = cv2.rotate(work, cv2.ROTATE_180)
        inv_res = _run_raw(inv_img)
        if _ocr_quality(inv_res) > _ocr_quality(results) * 1.05:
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
                results = strong_res
                notes.append("hard_fallback_unsharp")

    if not results:
        return [], 0.0, notes

    boxes = [
        {
            "x": min(p[0] for p in box),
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
    boxes.sort(key=lambda b: b["y"])

    rows: list[dict[str, Any]] = []
    for b in boxes:
        if rows and abs(b["y"] - rows[-1]["y"]) <= row_gap:
            rows[-1]["boxes"].append(b)
            rows[-1]["y"] = float(np.mean([x["y"] for x in rows[-1]["boxes"]]))
        else:
            rows.append({"y": b["y"], "boxes": [b]})

    lines: list[TextLine] = []
    for r in rows:
        ordered = sorted(r["boxes"], key=lambda x: x["x"])
        lines.append(
            TextLine(
                text=" ".join(b["text"] for b in ordered),
                confidence=round(float(np.mean([b["score"] for b in ordered])), 3),
                boxes=[b["box"] for b in ordered],
            )
        )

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
