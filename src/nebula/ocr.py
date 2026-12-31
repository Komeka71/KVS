"""Thread-safe RapidOCR wrapper with auto-orientation, hard-image fallback & row grouping."""

from __future__ import annotations

import threading
import re
from typing import Any

import cv2
import numpy as np

from .preprocess import deskew_image, enhance_for_worst_image
from .schemas import TextLine

# Thread-local RapidOCR ONNX sessions allow true parallel inference across workers
# without sharing a single unlocked session or serializing threads on a global lock.
_thread_local = threading.local()
_init_lock = threading.Lock()


def _get_ocr() -> Any:
    """Create RapidOCR only when OCR is actually requested.

    Lazy loading lets validation/conflict modules and their tests run without
    importing the optional OCR runtime at package-import time.
    """
    engine = getattr(_thread_local, "ocr_engine", None)
    if engine is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise RuntimeError(
                "RapidOCR is not installed. Activate the project environment and run "
                "'pip install -r requirements.txt'."
            ) from exc
        with _init_lock:
            engine = RapidOCR()
        _thread_local.ocr_engine = engine
    return engine


def _recognize_crops(ocr: Any, crops: list[np.ndarray]) -> list[tuple[str, float]]:
    """Recognize text in cropped word/line images across RapidOCR 1.2.x and 1.4.x+ APIs."""
    if not crops:
        return []
    rec_fn = getattr(ocr, "text_recognizer", None) or getattr(ocr, "text_rec", None)
    if rec_fn is not None:
        rec_out, _ = rec_fn(crops)
        return list(rec_out or [])
    out: list[tuple[str, float]] = []
    for crop in crops:
        res, _ = ocr(crop, use_det=False, use_cls=False, use_rec=True)
        if res:
            item = res[0]
            out.append((str(item[0] if len(item) == 2 else item[1]), float(item[1] if len(item) == 2 else item[2])))
        else:
            out.append(("", 0.0))
    return out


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
    "subtotal", "sub total", "grand total", "amount due",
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
        elif m_hdr > 0.60:
            score -= 0.25
    if ftr_ys:
        m_ftr = float(np.mean(ftr_ys))
        if m_ftr > 0.55:
            score += 0.15
        elif m_ftr < 0.30:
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
                box_texts=[b["text"] for b in ordered],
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

    # Require at least 2 of the numeric columns to have alphabetic label boxes to their left,
    # so a single table with [Sr. No. | Fee Code | Amount] columns is never falsely split.
    cols_with_labels: list[int] = []
    for k, (ax0, _, _) in enumerate(amt_spans):
        left_bound = 0.0 if k == 0 else amt_spans[k - 1][2] + 3.0
        label_rows: list[float] = []
        for b in horiz_boxes:
            cx = (b["x"] + b["x1"]) / 2.0
            if left_bound <= cx < ax0 - 5.0 and sum(ch.isalpha() for ch in b["text"]) >= 3:
                if not label_rows or min(abs(b["y"] - ry) for ry in label_rows) > row_gap:
                    label_rows.append(b["y"])
        if len(label_rows) >= 2:
            cols_with_labels.append(k)
    if len(cols_with_labels) < 2:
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
                    box_texts=[b["text"] for b in ordered],
                )
            )

    if len(grid_lines) < 6:
        return None
    return _group_boxes_to_lines(above, row_gap) + grid_lines + _group_boxes_to_lines(below, row_gap)


def _restore_word_spaces(img: np.ndarray, text: str, box: list[Any]) -> str:
    """Restore missing word spaces in a glued OCR token using perspective-rectified ink gaps.

    Uses RapidOCR's recognizer-only pass on each gap-split crop separately purely to
    locate word boundaries, then projects one space per visual gap onto the original
    OCR text so characters are never altered.
    """
    if (
        " " in text
        or len(text) < 12
        or sum(c.isalpha() for c in text) < 10
        or re.search(r"[/\\@]|https?|www\.", text, re.I)
    ):
        return text
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    src = np.array(box, dtype=np.float32)
    w = int(round(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3]))))
    h = int(round(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1]))))
    if w < 120 or h < 12 or w > gray.shape[1] or h > gray.shape[0]:
        return text
    M = cv2.getPerspectiveTransform(
        src, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    )
    wp = cv2.warpPerspective(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    _, bw = cv2.threshold(wp, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    empty = bw.sum(axis=0) <= 1
    runs: list[tuple[int, int, int]] = []
    start: int | None = None
    for i, is_e in enumerate(empty):
        if is_e and start is None:
            start = i
        elif not is_e and start is not None:
            if start > 3 and i < w - 3:
                runs.append((start, i, i - start))
            start = None
    if len(runs) < 3:
        return text
    med_gap = float(np.median([r[2] for r in runs]))
    min_wg = max(6.0, h * 0.25, med_gap * 2.1)
    big = sorted((r for r in runs if r[2] >= min_wg), key=lambda r: r[0])
    if not big:
        return text
    cuts = [0] + [(r[0] + r[1]) // 2 for r in big] + [w]
    subs = [
        cv2.copyMakeBorder(
            cv2.cvtColor(wp[:, a:c], cv2.COLOR_GRAY2BGR),
            4, 4, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255),
        )
        for a, c in zip(cuts, cuts[1:])
        if c - a >= 8
    ]
    if len(subs) < 2:
        return text
    ocr = _get_ocr()
    tokens: list[str] = []
    for sub in subs:
        rec_out = _recognize_crops(ocr, [sub])
        piece = re.sub(r"\s+", "", (rec_out[0][0] if rec_out else "").strip())
        if piece:
            tokens.append(piece)
    if len(tokens) < 2 or sum(len(t) for t in tokens) != len(text):
        return text
    # Avoid breaking words on a single stray kerning gap producing a 1-letter alpha fragment (e.g. 'ELIGIBILIT Y').
    if any(len(t) == 1 and t.isalpha() and t.upper() not in ("A", "I") for t in tokens):
        return text
    # Project word boundaries directly onto the original accurate OCR string.
    out_parts: list[str] = []
    pos = 0
    for tok in tokens:
        out_parts.append(text[pos : pos + len(tok)])
        pos += len(tok)
    return " ".join(out_parts)


_QTY_SKIP_RE = re.compile(
    r"\b(sub\s*-?\s*total|total|grand|amount|tax|vat|gst|cash|change|tender|"
    r"payment|paid|balance|due|discount|card|visa|master|amex|date|time|table|tbl|chk|check|order|tip|gratuity|service)\b",
    re.I,
)
_QTY_PRICE_END_RE = re.compile(r"^[$€£R]?\s*\d{1,6}[.,]\s?\d{2}\s*[A-Za-z\-*]?$")


def _recover_left_margin_qty(img: np.ndarray, lines: list[TextLine]) -> None:
    """Recover narrow standalone quantity digits (e.g. '1', '2', '12') skipped by DBNet left of item rows."""
    if not lines:
        return
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_h, _ = gray.shape[:2]
    candidates: list[tuple[int, np.ndarray]] = []
    for idx, tl in enumerate(lines):
        if not tl.boxes or not tl.text:
            continue
        toks = tl.text.split()
        first_tok = toks[0]
        if first_tok[0].isdigit() or not first_tok[0].isalpha():
            continue
        if _QTY_SKIP_RE.search(tl.text):
            continue
        if not _QTY_PRICE_END_RE.match(toks[-1]):
            continue
        b0 = tl.boxes[0]
        xs = [p[0] for p in b0]
        ys = [p[1] for p in b0]
        x0 = int(min(xs))
        y0 = max(0, int(min(ys)) - 4)
        y1 = min(img_h, int(max(ys)) + 4)
        h = y1 - y0
        if h < 12 or x0 < int(h * 0.6):
            continue
        lx0 = max(0, x0 - int(h * 1.6))
        lx1 = max(lx0 + 4, x0 - 3)
        band = gray[y0:y1, lx0:lx1]
        if band.size == 0:
            continue
        # Guard against blank/grainy margins before Otsu binarization.
        if float(np.percentile(band, 90) - np.percentile(band, 5)) < 45.0:
            continue
        _, bw = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Keep only glyph-sized components so specks or stray dots don't distort the crop.
        num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(bw)
        fg = np.zeros_like(bw)
        for cid in range(1, num_cc):
            cw, ch, carea = stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT], stats[cid, cv2.CC_STAT_AREA]
            if carea >= 10 and ch >= h * 0.28 and not (ch >= h * 0.95 and cw <= 5):
                fg[labels == cid] = 255
        ys_i, xs_i = np.where(fg > 0)
        if len(xs_i) < 12:
            continue
        ix0, ix1 = max(0, int(xs_i.min()) - 2), min(band.shape[1], int(xs_i.max()) + 3)
        iy0, iy1 = max(0, int(ys_i.min()) - 2), min(band.shape[0], int(ys_i.max()) + 3)
        dw, dh = ix1 - ix0, iy1 - iy0
        if dh < h * 0.35 or dw < 4 or dw > h * 1.3 or (dh >= h * 0.95 and dw <= 5):
            continue
        ink = band[iy0:iy1, ix0:ix1]
        scale = 48.0 / max(1, ink.shape[0])
        ink = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(ink, 8, 8, 16, 16, cv2.BORDER_CONSTANT, value=255)
        candidates.append((idx, cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)))

    if not candidates:
        return
    crops = [c for _, c in candidates]
    rec_out = _recognize_crops(_get_ocr(), crops)
    for (idx, _), (txt, score) in zip(candidates, rec_out):
        s = (txt or "").strip()
        sc = float(score)
        # RapidOCR's crop recognizer is self-confident even on an EMPTY margin
        # band (it happily reads a blank crop as "1"), so a bare "1" is only
        # accepted at very high confidence; other digits need a solid score.
        if re.fullmatch(r"[2-9]", s) and sc >= 0.35:
            lines[idx].text = f"{s} {lines[idx].text}"
        elif re.fullmatch(r"1", s) and sc >= 0.92:
            lines[idx].text = f"{s} {lines[idx].text}"
        elif re.fullmatch(r"[1-9]\d", s) and sc >= 0.65:
            lines[idx].text = f"{s} {lines[idx].text}"


def _split_tall_merged_boxes(img: np.ndarray, results: list[Any]) -> list[Any]:
    """Split narrow tall DBNet boxes that vertically merged multiple stacked lines/prices."""
    if len(results) < 4 or _is_sideways(results):
        return results
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape[:2]
    hs = [max(p[1] for p in b) - min(p[1] for p in b) for b, _, _ in results]
    med_h = float(np.median(hs)) if hs else 0.0
    if med_h < 12.0:
        return results

    out: list[Any] = []
    min_band_h = max(8, int(med_h * 0.28))
    ocr = _get_ocr()
    for box, text, score in results:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, x1 = max(0, int(min(xs))), min(img_w, int(max(xs)))
        y0, y1 = max(0, int(min(ys))), min(img_h, int(max(ys)))
        bw, bh = x1 - x0, y1 - y0
        if not (bh >= max(40.0, med_h * 2.0) and bw > 8 and bw < bh * 1.1 and " " not in (text or "").strip()):
            out.append((box, text, score))
            continue

        core = gray[y0:y1, x0:x1]
        if core.size == 0 or float(np.percentile(core, 90) - np.percentile(core, 10)) < 25.0:
            out.append((box, text, score))
            continue
        flat_c = cv2.divide(core, cv2.GaussianBlur(core, (0, 0), sigmaX=19), scale=255)
        bw_c = cv2.adaptiveThreshold(flat_c, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12)
        row_sum = (bw_c > 0).sum(axis=1)
        in_band = row_sum >= max(3, int(bw * 0.08))
        bands: list[tuple[int, int]] = []
        st: int | None = None
        for r, active in enumerate(in_band):
            if active and st is None:
                st = r
            elif not active and st is not None:
                if r - st >= min_band_h:
                    bands.append((st, r))
                st = None
        if st is not None and bh - st >= min_band_h:
            bands.append((st, bh))

        if len(bands) < 2:
            out.append((box, text, score))
            continue

        # Expand right up to nearest neighboring box (or 0.7 * median_h) to recover faint trailing decimals.
        right_limit = min(img_w, x1 + int(med_h * 0.70))
        for ob, _, _ in results:
            if ob is box:
                continue
            ox0 = min(p[0] for p in ob)
            oy0, oy1 = min(p[1] for p in ob), max(p[1] for p in ob)
            if oy1 > y0 and oy0 < y1 and ox0 >= x1:
                right_limit = min(right_limit, max(x1, int(ox0) - 4))

        cx0 = max(0, x0 - 2)
        cx1 = max(x1, right_limit)
        strip = gray[y0:y1, cx0:cx1]
        flat_s = cv2.divide(strip, cv2.GaussianBlur(strip, (0, 0), sigmaX=19), scale=255)
        subs: list[np.ndarray] = []
        for a, c in bands:
            sub = flat_s[max(0, a - 4) : min(bh, c + 4), :]
            if sub.shape[0] < 44:
                sc = 44.0 / max(1, sub.shape[0])
                sub = cv2.resize(sub, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            pad = cv2.copyMakeBorder(sub, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=255)
            subs.append(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR))

        rec_out = _recognize_crops(ocr, subs)
        split_items: list[Any] = []
        for (a, c), (rt, rsc) in zip(bands, rec_out):
            rtxt = (rt or "").strip()
            if not rtxt:
                continue
            sub_box = [
                [float(cx0), float(y0 + a)],
                [float(cx1), float(y0 + a)],
                [float(cx1), float(y0 + c)],
                [float(cx0), float(y0 + c)],
            ]
            split_items.append((sub_box, rtxt, float(rsc)))

        if len(split_items) >= 2:
            out.extend(split_items)
        else:
            out.append((box, text, score))
    return out


_BOX_PRICE_RE = re.compile(r"\d[.,]\s?\d{2}(?!\d)")


def _split_wide_code_price_boxes(img: np.ndarray, results: list[Any]) -> list[Any]:
    """Split wide horizontal boxes where DBNet merged a long numeric SKU/barcode with a trailing decimal price."""
    if not results:
        return results
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape[:2]
    ocr = _get_ocr()
    out: list[Any] = []
    for box, text, score in results:
        txt = (text or "").strip()
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        if not (
            bw >= max(120.0, bh * 4.5)
            and bh >= 14.0
            and sum(c.isdigit() for c in txt) >= 8
            and not _BOX_PRICE_RE.search(txt)
        ):
            out.append((box, text, score))
            continue

        src = np.array(box, dtype=np.float32)
        w = int(round(max(np.linalg.norm(src[1] - src[0]), np.linalg.norm(src[2] - src[3]))))
        h = int(round(max(np.linalg.norm(src[3] - src[0]), np.linalg.norm(src[2] - src[1]))))
        if w < 100 or h < 12 or w > img_w or h > img_h:
            out.append((box, text, score))
            continue
        M = cv2.getPerspectiveTransform(
            src, np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        )
        wp = cv2.warpPerspective(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        flat = cv2.divide(wp, cv2.GaussianBlur(wp, (0, 0), sigmaX=19), scale=255)
        bw_bin = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12)
        empty = (bw_bin > 0).sum(axis=0) <= 1
        runs: list[tuple[int, int, int]] = []
        st: int | None = None
        for idx_c, is_e in enumerate(empty):
            if is_e and st is None:
                st = idx_c
            elif not is_e and st is not None:
                if st > 2 and idx_c < w - 2:
                    runs.append((st, idx_c, idx_c - st))
                st = None
        cands = sorted(
            (r for r in runs if 0.45 * w <= (r[0] + r[1]) / 2 <= 0.85 * w and r[2] >= 3),
            key=lambda r: (-r[2], -r[0]),
        )
        best: tuple[float, int, str, float, str, float] | None = None
        tried_cuts: list[int] = []
        for a, c, _ in cands:
            cut = (a + c) // 2
            if any(abs(cut - tc) < 8 for tc in tried_cuts):
                continue
            tried_cuts.append(cut)
            if len(tried_cuts) > 4:
                break
            sl = cv2.copyMakeBorder(
                cv2.divide(wp[:, :cut], cv2.GaussianBlur(wp[:, :cut], (0, 0), sigmaX=15), scale=255),
                4, 4, 8, 8, cv2.BORDER_CONSTANT, value=255,
            )
            sr = cv2.copyMakeBorder(
                cv2.divide(wp[:, cut:], cv2.GaussianBlur(wp[:, cut:], (0, 0), sigmaX=15), scale=255),
                4, 4, 8, 8, cv2.BORDER_CONSTANT, value=255,
            )
            # Recognize left/right crops separately so batch padding does not distort short price tokens.
            rl = _recognize_crops(ocr, [cv2.cvtColor(sl, cv2.COLOR_GRAY2BGR)])
            rr = _recognize_crops(ocr, [cv2.cvtColor(sr, cv2.COLOR_GRAY2BGR)])
            if not rl or not rr:
                continue
            lt, ls = (rl[0][0] or "").strip(), float(rl[0][1])
            rt, rs = (rr[0][0] or "").strip(), float(rr[0][1])
            if (
                ls >= 0.70
                and rs >= 0.45
                and sum(ch.isalnum() for ch in lt) >= 6
                and len(rt) <= 14
                and _BOX_PRICE_RE.search(rt)
            ):
                cand_score = ls + rs
                if best is None or cand_score > best[0]:
                    best = (cand_score, cut, lt, ls, rt, rs)
        if best is None:
            out.append((box, text, score))
            continue
        _, cut, lt, ls, rt, rs = best
        t_frac = cut / float(w)
        top_mid = [src[0][0] + t_frac * (src[1][0] - src[0][0]), src[0][1] + t_frac * (src[1][1] - src[0][1])]
        bot_mid = [src[3][0] + t_frac * (src[2][0] - src[3][0]), src[3][1] + t_frac * (src[2][1] - src[3][1])]
        left_box = [box[0], top_mid, bot_mid, box[3]]
        right_box = [top_mid, box[1], box[2], bot_mid]
        out.append((left_box, lt, ls))
        out.append((right_box, rt, rs))
    return out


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

    # Relax DBNet thresholds as a general fallback when initial pass is unusually sparse (e.g., dense low-res receipts).
    if auto_deskew and hard_fallback and not unwrap_multicolumn and results and len(results) <= 12:
        post = getattr(getattr(_get_ocr(), "text_detector", None), "postprocess_op", None)
        if post is not None and hasattr(post, "box_thresh"):
            orig_bt, orig_th, orig_ur = post.box_thresh, post.thresh, post.unclip_ratio
            try:
                post.box_thresh, post.thresh, post.unclip_ratio = 0.35, 0.22, 1.4
                relaxed_res = _run_raw(work)
            finally:
                post.box_thresh, post.thresh, post.unclip_ratio = orig_bt, orig_th, orig_ur
            if (
                len(relaxed_res) > len(results)
                and _ocr_quality(relaxed_res, work.shape[0]) > _ocr_quality(results, work.shape[0])
            ):
                results = relaxed_res
                notes.append("relaxed_det")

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

    results = _split_tall_merged_boxes(work, results)
    if not unwrap_multicolumn:
        results = _split_wide_code_price_boxes(work, results)

    boxes = [
        {
            "x": min(p[0] for p in box),
            "x1": max(p[0] for p in box),
            "y": sum(p[1] for p in box) / 4,
            "h": max(p[1] for p in box) - min(p[1] for p in box),
            "box": [[round(float(px), 1), round(float(py), 1)] for px, py in box],
            "text": _restore_word_spaces(work, text.strip(), box),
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
    if not unwrap_multicolumn:
        _recover_left_margin_qty(work, lines)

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
