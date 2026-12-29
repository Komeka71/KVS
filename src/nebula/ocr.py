"""Thread-safe RapidOCR wrapper with auto-orientation, hard-image fallback & row grouping."""

from __future__ import annotations

import re
import threading
from difflib import SequenceMatcher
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


_CLEAN_RE = re.compile(r"[^a-z0-9]", re.IGNORECASE)


def _should_split_box(text: str) -> bool:
    """Return True only for text boxes that are mostly letters (never dates, amounts, or IDs)."""
    stripped = text.strip()
    alpha = sum(ch.isalpha() for ch in stripped)
    digits = sum(ch.isdigit() for ch in stripped)
    alnum = alpha + digits
    if alpha < 6 or alnum == 0:
        return False
    # Skip boxes with significant digits (dates, amounts, phone numbers, roll/receipt IDs).
    if digits > 0 and (digits / alnum) > 0.20:
        return False
    if (alpha / alnum) < 0.80:
        return False
    # Skip URLs / emails / slash-heavy codes.
    if any(ch in stripped for ch in ("@", "/", "\\")):
        return False
    # Skip boxes that already look reasonably spaced (no glued word token > 12 letters).
    tokens = stripped.split()
    if len(tokens) >= 2 and max(sum(ch.isalpha() for ch in tok) for tok in tokens) <= 12:
        return False
    return True


def _perspective_crop_box(img: np.ndarray, box: Any) -> np.ndarray | None:
    """Perspective-crop a 4-point OCR polygon from the exact image that was OCR'd."""
    pts = np.array(box, dtype=np.float32).reshape(4, 2)
    w_top = float(np.linalg.norm(pts[1] - pts[0]))
    w_bot = float(np.linalg.norm(pts[2] - pts[3]))
    h_left = float(np.linalg.norm(pts[3] - pts[0]))
    h_right = float(np.linalg.norm(pts[2] - pts[1]))
    crop_w = int(round(max(w_top, w_bot)))
    crop_h = int(round(max(h_left, h_right)))
    if crop_w < 12 or crop_h < 6:
        return None
    dst = np.array(
        [[0, 0], [crop_w - 1, 0], [crop_w - 1, crop_h - 1], [0, crop_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(
        img,
        matrix,
        (crop_w, crop_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return crop if crop.size > 0 else None


def _find_word_segments(crop: np.ndarray, gap_ratio: float = 0.18) -> list[tuple[int, int]]:
    """Find horizontal [x0, x1) word segments separated by column gaps > gap_ratio * box_height."""
    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h < 6 or w < 12:
        return []
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Keep the middle 60% of the height to avoid border lines / ascender-descender noise.
    y0 = int(round(h * 0.20))
    y1 = max(y0 + 1, int(round(h * 0.80)))
    band = binary[y0:y1, :]
    col_ink = np.sum(band > 0, axis=0)

    min_gap = max(2, int(round(h * gap_ratio)))
    min_seg_w = max(3, int(round(h * 0.15)))

    raw_segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for x in range(w):
        has_ink = col_ink[x] > 0
        if has_ink and not in_seg:
            seg_start = x
            in_seg = True
        elif not has_ink and in_seg:
            raw_segments.append((seg_start, x))
            in_seg = False
    if in_seg:
        raw_segments.append((seg_start, w))

    if len(raw_segments) < 2:
        return []

    # Merge segments separated by gaps narrower than min_gap.
    merged: list[tuple[int, int]] = [raw_segments[0]]
    for start, end in raw_segments[1:]:
        prev_start, prev_end = merged[-1]
        if (start - prev_end) <= min_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    # Drop tiny stray ink specks.
    filtered = [(s, e) for s, e in merged if (e - s) >= min_seg_w]
    return filtered if len(filtered) >= 2 else []


def _recognize_segments(engine: Any, seg_crops: list[np.ndarray]) -> list[str]:
    """Run recognition only (no detection, no angle classifier) on cropped word segments."""
    # RapidOCR's text_recognizer expects 3-channel BGR arrays; preprocessed images are 2D grayscale.
    bgr_crops = [
        cv2.cvtColor(seg, cv2.COLOR_GRAY2BGR) if seg.ndim == 2 else seg
        for seg in seg_crops
    ]
    if hasattr(engine, "text_recognizer"):
        rec_res, _ = engine.text_recognizer(bgr_crops)
        return [str(item[0]).strip() for item in (rec_res or []) if item and str(item[0]).strip()]
    texts: list[str] = []
    for seg in bgr_crops:
        res, _ = engine(seg, use_det=False, use_cls=False, use_rec=True)
        if res:
            txt = str(res[0][1]).strip() if isinstance(res[0], (list, tuple)) and len(res[0]) >= 2 else str(res[0]).strip()
            if txt:
                texts.append(txt)
    return texts


def _split_glued_boxes(img: np.ndarray, results: list[Any]) -> list[Any]:
    """Restore dropped spaces in mostly-letter boxes using column-gap re-recognition.

    Keeps every box's original confidence score and only accepts the spaced text
    when it is >= 90% similar (ignoring spaces and punctuation) to the original.
    """
    if not results:
        return results
    engine = _get_ocr()
    updated: list[Any] = []

    for box, orig_text, score in results:
        text = orig_text.strip() if isinstance(orig_text, str) else str(orig_text).strip()
        if not _should_split_box(text):
            updated.append([box, orig_text, score])
            continue

        crop = _perspective_crop_box(img, box)
        if crop is None:
            updated.append([box, orig_text, score])
            continue

        segments = _find_word_segments(crop)
        if len(segments) < 2:
            updated.append([box, orig_text, score])
            continue

        h, w = crop.shape[:2]
        pad = max(2, int(round(h * 0.12)))
        seg_crops = [
            crop[:, max(0, s - pad) : min(w, e + pad)]
            for s, e in segments
            if min(w, e + pad) > max(0, s - pad)
        ]
        if len(seg_crops) < 2:
            updated.append([box, orig_text, score])
            continue

        try:
            parts = _recognize_segments(engine, seg_crops)
        except Exception:
            updated.append([box, orig_text, score])
            continue

        candidate = " ".join(parts).strip()
        if not candidate or candidate.count(" ") <= text.count(" "):
            updated.append([box, orig_text, score])
            continue

        orig_clean = _CLEAN_RE.sub("", text.lower())
        cand_clean = _CLEAN_RE.sub("", candidate.lower())
        if not orig_clean or not cand_clean:
            updated.append([box, orig_text, score])
            continue

        # Reject if any digits were dropped or altered during segment re-recognition.
        if [ch for ch in text if ch.isdigit()] != [ch for ch in candidate if ch.isdigit()]:
            updated.append([box, orig_text, score])
            continue

        similarity = SequenceMatcher(None, orig_clean, cand_clean).ratio()
        if similarity >= 0.90:
            updated.append([box, candidate, score])
        else:
            updated.append([box, orig_text, score])

    return updated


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
                work = strong
                notes.append("hard_fallback_unsharp")

    if not results:
        return [], 0.0, notes

    # Restore dropped spaces inside mostly-letter boxes from the exact OCR'd image.
    results = _split_glued_boxes(work, results)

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
