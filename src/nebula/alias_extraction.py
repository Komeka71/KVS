"""Conservative label-alias fallback for common receipt fields.

This supplements (does not replace) the existing extraction rules. It only fills
fields that the main extractor left empty and always stores the source line.
"""
from __future__ import annotations

import re
from typing import Any

from .schemas import TextLine

_MONEY = re.compile(r"(?<![A-Za-z0-9])(?:₹|Rs\.?|INR|USD|\$|€|£)?\s*(-?\d[\d,]*(?:\.\d{1,2})?)(?:\s*/-)?\s*$", re.I)
_ALIASES = {
    "total": (r"grand\s*total|net\s*payable|amount\s*paid|amount\s*payable|total\s*amount|invoice\s*total|bill\s*total|total",),
    "subtotal": (r"sub\s*total|subtotal|taxable\s*value|before\s*tax",),
    "tax": (r"gst|cgst|sgst|igst|vat|sales\s*tax|tax\s*amount|tax",),
    "discount": (r"discount|less\s*discount|coupon",),
}
_TEXT_ALIASES = {
    "payment_mode": r"mode\s*of\s*payment|payment\s*mode|paid\s*by|payment\s*method",
    "receipt_no": r"receipt\s*(?:no|number)|invoice\s*(?:no|number)|bill\s*(?:no|number)|reference\s*(?:no|number)",
}


def _money_from_line(line: str) -> float | None:
    match = _MONEY.search(line.strip())
    if not match:
        return None
    raw = match.group(1).replace(",", "")
    try:
        return round(float(raw), 2)
    except ValueError:
        return None


def apply_receipt_alias_fallback(
    fields: dict[str, Any],
    null_reasons: dict[str, str],
    evidence: dict[str, dict[str, Any] | None],
    ocr_scores: dict[str, float | None],
    text_lines: list[TextLine],
) -> list[str]:
    """Fill missing summary amounts from common label variants; return fields filled."""
    filled: list[str] = []
    for field, patterns in _ALIASES.items():
        if fields.get(field) is not None:
            continue
        for tl in text_lines:
            text = " ".join((tl.text or "").split())
            # Avoid interpreting tax-rate or percentage-only lines as monetary values.
            if re.search(r"\b(?:rate|gstin|tax\s*id|tax\s*no)\b", text, re.I):
                continue
            label = re.match(r"^\s*(?:[-*•]\s*)?(?:" + "|".join(patterns) + r")\b\s*[:#\-]?\s+(.+?)\s*$", text, re.I)
            if not label:
                continue
            amount = _money_from_line(label.group(1))
            if amount is None:
                continue
            fields[field] = amount
            null_reasons.pop(field, None)
            evidence[field] = {"source_text": text, "extraction_method": "label_alias_fallback"}
            ocr_scores[field] = float(tl.confidence)
            filled.append(field)
            break
    for field, pattern in _TEXT_ALIASES.items():
        if fields.get(field):
            continue
        for tl in text_lines:
            text = " ".join((tl.text or "").split())
            match = re.search(r"\b(?:" + pattern + r")\b\s*[:#\-]?\s*([A-Za-z0-9][A-Za-z0-9 /_.-]{1,40})$", text, re.I)
            if not match:
                continue
            value = match.group(1).strip(" :#-.")
            if field == "receipt_no" and not any(ch.isdigit() for ch in value):
                continue
            fields[field] = value
            null_reasons.pop(field, None)
            evidence[field] = {"source_text": text, "extraction_method": "label_alias_fallback"}
            ocr_scores[field] = float(tl.confidence)
            filled.append(field)
            break
    return filled
