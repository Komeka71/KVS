"""Measurable, transparent per-field confidence scoring (never arbitrary AI guesses).

Formula for each non-null extracted field:
    confidence = round(
        0.40 * source_ocr_score
      + 0.25 * format_match_score
      + 0.20 * multi_pass_agreement_score
      + 0.15 * input_quality_score,
        3
    )

When a field is only extracted in a single pass (e.g. digital PDF embedded text),
multi_pass_agreement defaults to 1.0 if embedded text else 0.75.
Fields scoring below UNCERTAIN_THRESHOLD (0.72) are flagged as uncertain.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from .rules import MONEY_FIELDS

UNCERTAIN_THRESHOLD = 0.72


def _clean(val: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val or "").lower())


def format_score(field: str, value: Any) -> float:
    """Regex / type format validity score in [0, 1]."""
    if value is None:
        return 0.0
    if field in MONEY_FIELDS:
        if isinstance(value, (int, float)) and value >= 0:
            return 1.0
        return 0.2
    s = str(value).strip()
    if field == "date":
        return 1.0 if re.search(r"(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4}|[A-Za-z]{3,})", s) else 0.4
    if field == "time":
        return 1.0 if re.search(r"^\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp]\.?[Mm]\.?)?$", s) else 0.5
    if field == "phone":
        digits = re.sub(r"\D", "", s)
        return 1.0 if 7 <= len(digits) <= 13 else 0.4
    if field == "email":
        return 1.0 if re.match(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$", s) else 0.3
    if field == "store_name":
        return 1.0 if sum(c.isalpha() for c in s) >= 3 and len(s) <= 60 else 0.5
    if field == "store_address":
        return 1.0 if len(s) >= 6 else 0.5
    if field == "server":
        return 1.0 if sum(c.isalpha() for c in s) >= 2 and len(s.split()) <= 3 else 0.5
    if field == "table":
        return 1.0 if any(c.isdigit() for c in s) else 0.5
    return 0.9 if s else 0.0


def agreement_score(field: str, primary_val: Any, secondary_val: Any | None, has_second_pass: bool) -> float:
    """Measure agreement between two extraction passes (e.g. raw vs adaptive preprocessed)."""
    if not has_second_pass:
        return 0.75
    if primary_val is None and secondary_val is None:
        return 1.0
    if primary_val is None or secondary_val is None:
        return 0.35
    if field in MONEY_FIELDS:
        try:
            diff = abs(float(primary_val) - float(secondary_val))
            if diff <= 0.02:
                return 1.0
            if diff <= 0.50:
                return 0.65
            return 0.2
        except (TypeError, ValueError):
            return 0.2
    p, s = _clean(primary_val), _clean(secondary_val)
    if p == s:
        return 1.0
    return round(SequenceMatcher(None, p, s).ratio(), 3)


def score_fields(
    fields: dict[str, Any],
    ocr_scores: dict[str, float | None],
    quality: dict[str, Any],
    *,
    secondary_fields: dict[str, Any] | None = None,
    embedded_text: bool = False,
) -> tuple[dict[str, float | None], list[str]]:
    """Compute per-field confidence scores and list fields below UNCERTAIN_THRESHOLD."""
    q_score = 1.0 if embedded_text else float(quality.get("overall_quality", 0.75))
    has_second = secondary_fields is not None
    confidence: dict[str, float | None] = {}
    uncertain: list[str] = []

    for field, value in fields.items():
        if isinstance(value, (list, dict)) or field in ("full_text_preview", "full_text"):
            continue
        if value is None:
            confidence[field] = None
            continue

        src_score = 1.0 if embedded_text else float(ocr_scores.get(field) if ocr_scores.get(field) is not None else 0.6)
        fmt_score = format_score(field, value)
        agr_score = 1.0 if (embedded_text and not has_second) else agreement_score(
            field, value, (secondary_fields or {}).get(field), has_second
        )
        score = round(0.40 * src_score + 0.25 * fmt_score + 0.20 * agr_score + 0.15 * q_score, 3)
        score = max(0.0, min(1.0, score))
        confidence[field] = score
        if score < UNCERTAIN_THRESHOLD:
            uncertain.append(field)

    return confidence, uncertain
