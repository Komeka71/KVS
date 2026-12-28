"""Conflict detection module: cross-attempt (raw vs preprocessed) & cross-field conflicts."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from .rules import MONEY_FIELDS


def _clean(val: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val or "").lower())


def _values_conflict(field: str, a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a != b
    if field in MONEY_FIELDS:
        try:
            return abs(float(a) - float(b)) > 0.05
        except (TypeError, ValueError):
            return str(a) != str(b)
    ca, cb = _clean(a), _clean(b)
    if ca == cb or ca in cb or cb in ca:
        return False
    return SequenceMatcher(None, ca, cb).ratio() < 0.85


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
        for rule in validation.get("failed_rules") or []:
            conflicts.append(
                {
                    "type": "validation_rule",
                    "field": rule,
                    "explanation": next((m for m in validation.get("messages", []) if rule.split("_")[0] in m.lower()), rule),
                    "values": {
                        "subtotal": primary_fields.get("subtotal"),
                        "tax": primary_fields.get("tax"),
                        "discount": primary_fields.get("discount"),
                        "total": primary_fields.get("total"),
                    },
                    "evidence": {
                        "subtotal": primary_evidence.get("subtotal"),
                        "tax": primary_evidence.get("tax"),
                        "total": primary_evidence.get("total"),
                    },
                }
            )

    # 2. Cross-attempt conflicts (e.g. raw vs adaptive preprocessed OCR)
    if secondary_fields is not None:
        for field, val_a in primary_fields.items():
            if isinstance(val_a, (list, dict)) or field in ("full_text_preview", "full_text"):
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
