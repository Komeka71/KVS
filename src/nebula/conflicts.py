"""Conflict detection module: cross-attempt, cross-field, and cross-document conflicts."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from .rules import MONEY_FIELDS

ALL_MONEY_FIELDS = set(MONEY_FIELDS) | {
    "total_amount",
    "fee_sum",
    "transaction_charges",
    "gross_amount",
    "pending_amount",
}


def _clean(val: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val or "").lower())


EXACT_MATCH_FIELDS = {
    "roll_number",
    "receipt_no",
    "transaction_id",
    "reference_no",
    "phone",
    "date",
    "time",
    "academic_year",
}


def _values_conflict(field: str, a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a != b
    if field in ALL_MONEY_FIELDS:
        try:
            return abs(float(a) - float(b)) > 0.05
        except (TypeError, ValueError):
            return str(a) != str(b)
    ca, cb = _clean(a), _clean(b)
    if field in EXACT_MATCH_FIELDS:
        return ca != cb
    if ca == cb or ca in cb or cb in ca:
        return False
    return SequenceMatcher(None, ca, cb).ratio() < 0.85


def _pick_validation_message(rule: str, messages: list[str]) -> str:
    """Match a failed rule id to its human-readable validation message."""
    tokens = [t for t in rule.split("_") if len(t) > 2]
    for msg in messages:
        low = msg.lower()
        if rule in ("total_matches_fee_sum",) and "sum of individual fees" in low:
            return msg
        if rule in ("gross_matches_total_plus_charges",) and "gross amount" in low:
            return msg
        if tokens and tokens[0] in low:
            return msg
    return messages[0] if messages else rule


def detect_conflicts(
    primary_fields: dict[str, Any],
    primary_evidence: dict[str, dict[str, Any] | None],
    *,
    secondary_fields: dict[str, Any] | None = None,
    secondary_evidence: dict[str, dict[str, Any] | None] | None = None,
    validation: dict[str, Any] | None = None,
    primary_label: str = "preprocessed",
    secondary_label: str = "raw",
) -> list[dict[str, Any]]:
    """Return structured conflict records preserving BOTH values and evidence."""
    conflicts: list[dict[str, Any]] = []

    # 1. Cross-field / mathematical conflicts from independent validation
    if validation:
        messages = list(validation.get("messages") or [])
        for rule in validation.get("failed_rules") or []:
            is_fee = "fee_sum" in rule or "gross_matches" in rule or "total_amount" in rule
            if is_fee:
                values = {
                    "fee_sum": primary_fields.get("fee_sum"),
                    "transaction_charges": primary_fields.get("transaction_charges"),
                    "gross_amount": primary_fields.get("gross_amount"),
                    "total_amount": primary_fields.get("total_amount"),
                }
                ev = {
                    "fee_sum": primary_evidence.get("fee_sum"),
                    "total_amount": primary_evidence.get("total_amount"),
                    "gross_amount": primary_evidence.get("gross_amount"),
                }
            else:
                values = {
                    "subtotal": primary_fields.get("subtotal"),
                    "tax": primary_fields.get("tax"),
                    "discount": primary_fields.get("discount"),
                    "total": primary_fields.get("total"),
                }
                ev = {
                    "subtotal": primary_evidence.get("subtotal"),
                    "tax": primary_evidence.get("tax"),
                    "total": primary_evidence.get("total"),
                }
            conflicts.append(
                {
                    "type": "validation_rule",
                    "field": rule,
                    "explanation": _pick_validation_message(rule, messages),
                    "values": values,
                    "evidence": ev,
                }
            )

    # 2. Cross-attempt conflicts (e.g. raw vs adaptive preprocessed OCR)
    if secondary_fields is not None:
        for field, val_a in primary_fields.items():
            if isinstance(val_a, (list, dict)) or field in ("full_text_preview", "full_text", "document_type"):
                continue
            val_b = secondary_fields.get(field)
            if _values_conflict(field, val_a, val_b):
                conflicts.append(
                    {
                        "type": "cross_attempt",
                        "field": field,
                        "explanation": (
                            f"{field} differs between {primary_label} ({val_a!r}) and {secondary_label} ({val_b!r})."
                        ),
                        "values": {primary_label: val_a, secondary_label: val_b},
                        "evidence": {
                            primary_label: primary_evidence.get(field),
                            secondary_label: (secondary_evidence or {}).get(field),
                        },
                    }
                )

    return conflicts


def detect_cross_document_conflicts(
    doc_a: dict[str, Any],
    doc_b: dict[str, Any],
    *,
    fields_to_compare: tuple[str, ...] = (
        "college_name",
        "student_name",
        "roll_number",
        "date",
        "total_amount",
        "total",
        "receipt_no",
    ),
) -> list[dict[str, Any]]:
    """Detect disagreements between two processed documents while keeping both values & evidence."""
    name_a = str(doc_a.get("file", "doc_a"))
    name_b = str(doc_b.get("file", "doc_b"))
    fa = doc_a.get("fields") or {}
    fb = doc_b.get("fields") or {}
    ea = doc_a.get("evidence") or {}
    eb = doc_b.get("evidence") or {}
    conflicts: list[dict[str, Any]] = []

    for field in fields_to_compare:
        va = fa.get(field)
        vb = fb.get(field)
        if va is None and vb is None:
            continue
        if _values_conflict(field, va, vb):
            conflicts.append(
                {
                    "type": "cross_source",
                    "field": field,
                    "explanation": f"{field} differs between {name_a} ({va!r}) and {name_b} ({vb!r}).",
                    "values": {name_a: va, name_b: vb},
                    "evidence": {name_a: ea.get(field), name_b: eb.get(field)},
                }
            )
    return conflicts
