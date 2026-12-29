"""Independent rule-based validation engine (never grades itself using confidence)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from .rules import MONEY_FIELDS


def _parse_date(val: Any) -> datetime | None:
    if not val:
        return None
    s = str(val).replace("'", " ").replace("\u2032", " ").replace(".", " ").strip()
    for fmt in ("%d/%m/%Y", "%m/%d/%Y", "%d/%m/%y", "%m/%d/%y", "%d-%m-%Y", "%d-%b-%Y", "%b %d %y", "%b %d %Y", "%d %b %y", "%d %b %Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def validate_receipt(fields: dict[str, Any], *, has_service_charge: bool = False) -> dict[str, Any]:
    """Run schema, type, mathematical, and logical checks on an extracted receipt.

    Returns:
        {"status": "PASSED" | "WARNING" | "FAILED", "failed_rules": [...], "warnings": [...], "messages": [...]}
    """
    failed: list[str] = []
    warnings: list[str] = []
    messages: list[str] = []

    # 1. Schema / required fields
    for req in ("store_name", "total"):
        if fields.get(req) is None:
            warnings.append(f"{req}_missing")
            messages.append(f"{req} is missing.")

    # 2. Type & non-negative money checks
    for f in MONEY_FIELDS:
        val = fields.get(f)
        if val is None:
            continue
        if not isinstance(val, (int, float)):
            failed.append(f"{f}_invalid_type")
            messages.append(f"{f} is not a number: {val!r}.")
        elif val < 0:
            failed.append(f"{f}_negative")
            messages.append(f"{f} is negative ({val}).")

    # 3. Mathematical consistency: subtotal + tax + gratuity/service_charge - discount == total
    sub = fields.get("subtotal")
    tax = fields.get("tax")
    grat = fields.get("gratuity") if isinstance(fields.get("gratuity"), (int, float)) else 0.0
    disc = fields.get("discount") or 0.0
    total = fields.get("total")
    math_status = "incomplete"

    if isinstance(sub, (int, float)) and isinstance(total, (int, float)):
        t = tax if isinstance(tax, (int, float)) else 0.0
        if (
            abs(sub + t + grat - disc - total) <= 0.05
            or abs(sub + t - disc - total) <= 0.05
            or abs(sub + t - total) <= 0.05
        ):
            math_status = "ok"
        elif t > 0 and (abs(sub - disc - total) <= 0.05 or abs(sub - total) <= 0.05):
            math_status = "tax_inclusive"
        elif has_service_charge:
            math_status = "service_charge_present"
            warnings.append("total_includes_service_charge")
            messages.append(f"Total {total} differs from subtotal {sub} + tax {t} (service charge detected).")
        else:
            math_status = "mismatch"
            failed.append("total_matches_subtotal_plus_tax")
            expected = sub + t + grat - disc
            grat_note = f" + gratuity {grat:.2f}" if grat else ""
            messages.append(
                f"Total {total:.2f} does not match subtotal {sub:.2f} + tax {t:.2f}{grat_note} - discount {disc:.2f} "
                f"(= {expected:.2f})."
            )

        if total + 0.05 < sub and disc == 0:
            failed.append("total_less_than_subtotal")
            messages.append(f"Total {total:.2f} is less than subtotal {sub:.2f} with no discount.")

    # 4. Tax reasonableness check
    if isinstance(sub, (int, float)) and isinstance(tax, (int, float)) and sub > 0:
        if tax > sub * 0.40:
            failed.append("tax_exceeds_reasonable_rate")
            messages.append(f"Tax {tax:.2f} exceeds 40% of subtotal {sub:.2f}.")

    # 5. Item sum vs subtotal check (only when items all have prices)
    items = fields.get("items") or []
    priced_items = [it for it in items if isinstance(it.get("price"), (int, float))]
    if isinstance(sub, (int, float)) and priced_items and len(priced_items) == len(items):
        item_sum = round(sum(float(it["price"]) for it in priced_items), 2)
        if abs(item_sum - sub) > 0.50:
            warnings.append("items_sum_differs_from_subtotal")
            messages.append(f"Item sum {item_sum:.2f} differs from subtotal {sub:.2f}.")

    # 6. Logical date check (not in the far future)
    dt = _parse_date(fields.get("date"))
    if dt is not None and dt.year > datetime.now().year + 1:
        failed.append("date_in_future")
        messages.append(f"Extracted date {fields.get('date')!r} is in the future.")

    # 7. Phone format check
    phone = fields.get("phone")
    if phone is not None:
        digits = re.sub(r"\D", "", str(phone))
        if not (7 <= len(digits) <= 13):
            warnings.append("phone_unusual_length")
            messages.append(f"Phone {phone!r} has unusual digit count ({len(digits)}).")

    if failed:
        status = "FAILED"
    elif warnings:
        status = "WARNING"
    else:
        status = "PASSED"

    return {
        "status": status,
        "math_check": math_status,
        "failed_rules": failed,
        "warnings": warnings,
        "messages": messages,
    }


def validate_notice(fields: dict[str, Any]) -> dict[str, Any]:
    """Validate generic PDF notice/circular extracted fields."""
    failed: list[str] = []
    warnings: list[str] = []
    messages: list[str] = []

    if not fields.get("college_name"):
        warnings.append("college_name_missing")
        messages.append("college_name is missing.")

    if not fields.get("subject"):
        warnings.append("subject_missing")
        messages.append("subject is missing.")

    if not (fields.get("content") or fields.get("full_text_preview")):
        failed.append("empty_document_text")
        messages.append("No readable text extracted from PDF.")

    for amt in fields.get("detected_amounts") or []:
        if isinstance(amt, (int, float)) and amt < 0:
            failed.append("negative_amount")
            messages.append(f"Negative amount detected: {amt}.")

    status = "FAILED" if failed else ("WARNING" if warnings else "PASSED")
    return {
        "status": status,
        "math_check": "not_applicable",
        "failed_rules": failed,
        "warnings": warnings,
        "messages": messages,
    }



def validate_fee_receipt(fields: dict[str, Any]) -> dict[str, Any]:
    """Independent rule-based validation for institutional fee receipts (PDFs).

    Checks schema/type, non-negative/non-zero amounts, mathematical fee-sum consistency,
    and logical date sanity. Never trusts confidence scores.
    """
    failed: list[str] = []
    warnings: list[str] = []
    messages: list[str] = []

    # 1. Required common fields check
    for req in ("college_name", "student_name", "total_amount"):
        if fields.get(req) is None:
            warnings.append(f"{req}_missing")
            messages.append(f"{req} is missing.")

    if not fields.get("receipt_no"):
        warnings.append("receipt_no_missing")
        messages.append("receipt_no is missing.")

    # 2. Type & non-negative money checks
    for fname in ("total_amount", "fee_sum"):
        val = fields.get(fname)
        if val is None:
            continue
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            failed.append(f"{fname}_invalid_type")
            messages.append(f"{fname} is not a number: {val!r}.")
        elif val < 0:
            failed.append(f"{fname}_negative")
            messages.append(f"{fname} is negative ({val}).")

    total = fields.get("total_amount")
    if isinstance(total, (int, float)) and total == 0:
        failed.append("total_amount_zero")
        messages.append("total_amount is 0.00; expected a positive fee amount.")

    # Validate each fee item
    fee_items = fields.get("fee_items") or []
    item_amounts: list[float] = []
    for idx, it in enumerate(fee_items):
        amt = it.get("amount") if isinstance(it, dict) else getattr(it, "amount", None)
        name = it.get("name") if isinstance(it, dict) else getattr(it, "name", f"item_{idx}")
        if amt is None:
            continue
        if not isinstance(amt, (int, float)) or isinstance(amt, bool):
            failed.append("fee_item_invalid_type")
            messages.append(f"Fee item '{name}' amount is not a number: {amt!r}.")
        elif amt < 0:
            failed.append("fee_item_negative")
            messages.append(f"Fee item '{name}' has a negative amount ({amt}).")
        else:
            item_amounts.append(float(amt))

    # 3. Mathematical rule: total_amount matches sum of individual fee items
    math_status = "incomplete"
    fee_sum = round(sum(item_amounts), 2) if item_amounts else fields.get("fee_sum")
    if isinstance(fee_sum, (int, float)) and isinstance(total, (int, float)):
        if abs(fee_sum - total) <= 1.00:
            math_status = "ok"
        else:
            math_status = "mismatch"
            failed.append("total_matches_fee_sum")
            messages.append(
                f"Total {total:,.2f} does not match sum of individual fees ({fee_sum:,.2f})."
            )

    # 4. Logical date check (not in future)
    dt = _parse_date(fields.get("date"))
    if dt is not None and dt.year > datetime.now().year + 1:
        failed.append("date_in_future")
        messages.append(f"Fee receipt date {fields.get('date')!r} is in the future.")

    status = "FAILED" if failed else ("WARNING" if warnings else "PASSED")
    return {
        "status": status,
        "math_check": math_status,
        "failed_rules": failed,
        "warnings": warnings,
        "messages": messages,
    }
