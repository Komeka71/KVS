"""Auto-orienting RapidOCR wrapper — exact same logic as latest Week 1.

Performance win: the RapidOCR model is created once (lazy singleton) and reused
for every image instead of reloading ONNX weights each time.
"""

from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from src.preprocessing.adaptive import deskew_image, enhance_for_worst_image

_ocr_instance: Optional[RapidOCR] = None
_ocr_lock = threading.Lock()


def get_ocr() -> RapidOCR:
    """Return a single shared RapidOCR instance (loaded on first call)."""
    global _ocr_instance
    if _ocr_instance is None:
        with _ocr_lock:
            if _ocr_instance is None:
                _ocr_instance = RapidOCR()
    return _ocr_instance


def _ocr_quality(results) -> float:
    if not results:
        return 0.0
    avg_conf = float(np.mean([float(s) for _, _, s in results]))
    coverage = 0.5 + 0.5 * min(len(results) / 15.0, 1.0)
    return avg_conf * coverage


def _is_sideways(results) -> bool:
    if not results:
        return False
    ratios = []
    for box, _, _ in results:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        if bw > 0 and bh > 0:
            ratios.append(bh / bw)
    # Also detect rotated photos where OCR merged an entire column into 1-3 ultra-long boxes
    total_chars = sum(len(t) for _, t, _ in results)
    max_len = max(len(t) for _, t, _ in results)
    if len(results) <= 5 and total_chars > 80 and max_len > 40:
        return True
    return bool(ratios and float(np.median(ratios)) > 1.35)


def run_ocr(
    img: np.ndarray,
    auto_deskew: bool = True,
    hard_fallback: bool = True,
    return_image: bool = False,
):
    ocr = get_ocr()
    # Straighten tilted receipts BEFORE OCR so clean photos only run RapidOCR once
    work = deskew_image(img)[0] if auto_deskew else img
    results, _ = ocr(work)

    # Auto-fix photos stored rotated 90°/270° (text boxes are taller than wide)
    if auto_deskew and _is_sideways(results):
        best_res, best_q = results, _ocr_quality(results) * 0.6
        best_img = work
        for rot in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            cand_img = cv2.rotate(work, rot)
            cand_res, _ = ocr(cand_img)
            cand_q = _ocr_quality(cand_res) * (0.6 if _is_sideways(cand_res) else 1.0)
            if cand_q > best_q:
                best_res, best_q, best_img = cand_res, cand_q, cand_img
        results, work = best_res, best_img

    # Try 180° rotation if confidence is still very low (upside-down receipt)
    if auto_deskew and results and float(np.mean([float(s) for _, _, s in results])) < 0.65:
        inv_img = cv2.rotate(work, cv2.ROTATE_180)
        inv_res, _ = ocr(inv_img)
        if _ocr_quality(inv_res) > _ocr_quality(results) * 1.05:
            results, work = inv_res, inv_img

    # Fallback stronger enhancement ONLY when Pass 1 struggled (blurry/faded/noisy)
    if hard_fallback:
        avg_c = float(np.mean([float(s) for _, _, s in results])) if results else 0.0
        if not results or avg_c < 0.72 or len(results) < 5:
            strong = enhance_for_worst_image(work)
            strong_res, _ = ocr(strong)
            if _ocr_quality(strong_res) > _ocr_quality(results):
                results, work = strong_res, strong

    if not results:
        return ([], 0.0, [], work) if return_image else ([], 0.0, [])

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
    ]

    # Group boxes that sit on the same horizontal line
    row_gap = max(10.0, float(np.median([b["h"] for b in boxes])) * 0.65)
    boxes.sort(key=lambda b: b["y"])

    rows = []
    for b in boxes:
        if rows and abs(b["y"] - rows[-1]["y"]) <= row_gap:
            rows[-1]["boxes"].append(b)
            rows[-1]["y"] = np.mean([x["y"] for x in rows[-1]["boxes"]])
        else:
            rows.append({"y": b["y"], "boxes": [b]})

    lines, row_meta = [], []
    for r in rows:
        ordered = sorted(r["boxes"], key=lambda x: x["x"])
        text = " ".join(b["text"] for b in ordered)
        conf = round(float(np.mean([b["score"] for b in ordered])), 3)
        lines.append(text)
        row_meta.append({"text": text, "confidence": conf, "boxes": [b["box"] for b in ordered]})

    avg_conf = round(float(np.mean([b["score"] for b in boxes])), 3)
    return (lines, avg_conf, row_meta, work) if return_image else (lines, avg_conf, row_meta)


def draw_ocr_boxes(img: np.ndarray, row_meta: list[dict]) -> np.ndarray:
    """Draw green polygons around every detected OCR text box."""
    canvas = (
        cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.ndim == 2
        else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    )
    for row in row_meta:
        for box in row["boxes"]:
            pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
    return canvas


class RapidOCREngine:
    """OCREngine wrapper around RapidOCR."""

    name = "rapidocr"

    def run(
        self,
        img: np.ndarray,
        auto_deskew: bool = True,
        hard_fallback: bool = True,
        return_image: bool = False,
    ):
        return run_ocr(
            img,
            auto_deskew=auto_deskew,
            hard_fallback=hard_fallback,
            return_image=return_image,
        )
