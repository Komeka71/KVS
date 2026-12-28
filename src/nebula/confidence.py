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

NOTE: A high confidence score is NOT proof of correctness. Independent validation
always runs separately and can return FAILED even when confidence is 0.96.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from .rules import MONEY_FIELDS
from .schemas import ConfidenceBreakdown

UNCERTAIN_THRESHOLD = 0.72

ALL_MONEY_FIELDS = set(MONEY_FIELDS) | {
    "total_amount",
    "fee_sum",
    "transaction_charges",
    "gross_amount",
    "pending_amount",
}


def _clean(val: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val or "").lower())


def format_score(field: str, value: Any) -> float:
    """Regex / type format validity score in [0, 1]."""
    if value is None:
        return 0.0
    if field in ALL_MONEY_FIELDS:
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return 1.0
        return 0.2
    s = str(value).strip()
    if not s:
        return 0.0
    if field == "date":
        return (
            1.0
            if re.search(
                r"(\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s.,'\-]*\d{1,2})",
                s,
                re.I,
            )
            else 0.4
        )
    if field == "time":
        return 1.0 if re.search(r"^\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp]\.?[Mm]\.?)?$", s) else 0.5
    if field == "phone":
        digits = re.sub(r"\D", "", s)
        return 1.0 if 7 <= len(digits) <= 13 else 0.4
    if field == "email":
        return 1.0 if re.match(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$", s) else 0.3
    if field == "store_name":
        return 1.0 if sum(c.isalpha() for c in s) >= 3 and len(s) <= 60 else 0.5
    if field == "college_name":
        return 1.0 if sum(c.isalpha() for c in s) >= 5 and len(s) <= 120 else 0.55
    if field == "student_name":
        words = [w for w in s.split() if any(c.isalpha() for c in w)]
        has_bad_digits = sum(c.isdigit() for c in s) > 0
        if has_bad_digits:
            return 0.35
        return 1.0 if 1 <= len(words) <= 6 and len(s) >= 3 else 0.55
    if field in ("receipt_no", "roll_number", "transaction_id", "reference_no", "application_no", "cheque_no"):
        has_alnum = sum(c.isalnum() for c in s) >= 2
        has_digit = any(c.isdigit() for c in s)
        if has_alnum and has_digit and len(s) <= 45:
            return 1.0
        return 0.5 if has_alnum else 0.2
    if field == "gst_no":
        return 1.0 if re.match(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$", s.upper()) else 0.55
    if field == "website":
        return 1.0 if re.search(r"(?:https?://|www\.)\S+\.\S+", s, re.I) else 0.5
    if field == "cheque_date":
        return (
            1.0
            if re.search(
                r"(\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[\s.,'\-]*\d{1,2})",
                s,
                re.I,
            )
            else 0.4
        )
    if field in ("college_address", "department", "fee_category", "bank_name", "payment_status", "semester", "division"):
        return 1.0 if len(s) >= 2 else 0.5
    if field == "academic_year":
        return 1.0 if re.search(r"\b20\d{2}\s*[-/]\s*(?:20)?\d{2}\b", s) else 0.5
    if field == "payment_mode":
        return (
            1.0
            if re.search(
                r"\b(online|cash|upi|card|cheque|check|dd|demand\s*draft|neft|rtgs|eft|fund\s*transfer|billdesk|swipe|net\s*banking|debit|credit)\b",
                s,
                re.I,
            )
            else 0.6
        )
    if field == "store_address":
        return 1.0 if len(s) >= 6 else 0.5
    if field == "server":
        return 1.0 if sum(c.isalpha() for c in s) >= 2 and len(s.split()) <= 3 else 0.5
    if field == "table":
        return 1.0 if any(c.isdigit() for c in s) else 0.5
    if field == "currency":
        return 1.0 if re.match(r"^(INR|USD|CAD|EUR|GBP|CHF|AUD|ZAR|SEK)$", s.upper()) else 0.5
    return 0.9 if s else 0.0


def agreement_score(field: str, primary_val: Any, secondary_val: Any | None, has_second_pass: bool) -> float:
    """Measure agreement between two extraction passes (e.g. raw vs adaptive preprocessed)."""
    if not has_second_pass:
        return 0.75
    if primary_val is None and secondary_val is None:
        return 1.0
    if primary_val is None or secondary_val is None:
        return 0.35
    if field in ALL_MONEY_FIELDS:
        try:
            diff = abs(float(primary_val) - float(secondary_val))
            if diff <= 0.02:
                return 1.0
            if diff <= 1.00:
                return 0.65
            return 0.2
        except (TypeError, ValueError):
            return 0.2
    p, s = _clean(primary_val), _clean(secondary_val)
    if p == s:
        return 1.0
    return round(SequenceMatcher(None, p, s).ratio(), 3)


def _explain_confidence(
    src_score: float,
    fmt_score: float,
    agr_score: float,
    q_score: float,
    *,
    embedded_text: bool,
    has_second: bool,
) -> str:
    notes: list[str] = []
    if src_score < 0.72:
        notes.append(f"low OCR score ({src_score:.2f})")
    elif embedded_text:
        notes.append("embedded PDF text")
    if fmt_score < 0.8:
        notes.append(f"weak format match ({fmt_score:.2f})")
    if has_second and agr_score < 0.85:
        notes.append(f"multi-pass disagreement ({agr_score:.2f})")
    if q_score < 0.65:
        notes.append(f"poor input quality ({q_score:.2f})")
    return "; ".join(notes) if notes else "strong measurable signals"


def score_fields_detailed(
    fields: dict[str, Any],
    ocr_scores: dict[str, float | None],
    quality: dict[str, Any],
    *,
    secondary_fields: dict[str, Any] | None = None,
    embedded_text: bool = False,
) -> tuple[dict[str, float | None], list[str], dict[str, ConfidenceBreakdown]]:
    """Compute per-field confidence scores, uncertain fields, and full signal breakdowns."""
    q_score = 1.0 if embedded_text else max(0.0, min(1.0, float(quality.get("overall_quality", 0.75))))
    has_second = secondary_fields is not None
    confidence: dict[str, float | None] = {}
    breakdown: dict[str, ConfidenceBreakdown] = {}
    uncertain: list[str] = []

    for field, value in fields.items():
        if isinstance(value, (list, dict)) or field in ("full_text_preview", "full_text", "document_type"):
            continue
        if value is None:
            confidence[field] = None
            continue

        raw_src = ocr_scores.get(field)
        src_score = (
            1.0
            if embedded_text
            else max(0.0, min(1.0, float(raw_src if raw_src is not None else 0.6)))
        )
        fmt_score = max(0.0, min(1.0, format_score(field, value)))
        agr_score = (
            1.0
            if (embedded_text and not has_second)
            else max(0.0, min(1.0, agreement_score(field, value, (secondary_fields or {}).get(field), has_second)))
        )
        score = round(0.40 * src_score + 0.25 * fmt_score + 0.20 * agr_score + 0.15 * q_score, 3)
        score = max(0.0, min(1.0, score))
        is_unc = score < UNCERTAIN_THRESHOLD
        confidence[field] = score
        breakdown[field] = ConfidenceBreakdown(
            source_ocr=round(src_score, 3),
            format_match=round(fmt_score, 3),
            multi_pass_agreement=round(agr_score, 3),
            input_quality=round(q_score, 3),
            final_score=score,
            is_uncertain=is_unc,
            reason=_explain_confidence(
                src_score, fmt_score, agr_score, q_score, embedded_text=embedded_text, has_second=has_second
            ),
        )
        if is_unc:
            uncertain.append(field)

    return confidence, uncertain, breakdown


def score_fields(
    fields: dict[str, Any],
    ocr_scores: dict[str, float | None],
    quality: dict[str, Any],
    *,
    secondary_fields: dict[str, Any] | None = None,
    embedded_text: bool = False,
) -> tuple[dict[str, float | None], list[str]]:
    """Backward-compatible wrapper returning ``(confidence, uncertain_fields)``."""
    confidence, uncertain, _ = score_fields_detailed(
        fields,
        ocr_scores,
        quality,
        secondary_fields=secondary_fields,
        embedded_text=embedded_text,
    )
    return confidence, uncertain
