"""Independent validation module — currently wraps Week 1 check_math().

In Week 2, add schema, type, logical, and missing-field rules here.
"""

from __future__ import annotations

from src.extraction.receipt_rules import check_math


def validate_fields(fields: dict) -> dict:
    """Run Week 1 math check in a Week 2-ready response format."""
    status = check_math(
        fields.get("subtotal"),
        fields.get("tax"),
        fields.get("total"),
        fields.get("items", []),
        fields.get("discount"),
    )
    if status.startswith("mismatch"):
        return {"status": "FAILED", "failed_rules": ["total_matches_components"], "messages": [status]}
    if status == "incomplete":
        return {"status": "WARNING", "failed_rules": [], "messages": [status]}
    return {"status": "PASSED", "failed_rules": [], "messages": [status]}
