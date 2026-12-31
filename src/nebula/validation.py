"""Independent rule-based validation engine (never grades itself using confidence)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any

from .formats import parse_receipt_date, parse_receipt_time
from .rules import MONEY_FIELDS


def _parse_date(val: Any) -> datetime | None:
    """Parse every supported receipt date format (see ``formats`` module).

    Numeric ambiguity policy: day-first (``13/11/2022`` = 13 Nov 2022) unless
    the first component cannot be a day, in which case month-first is used.
    ISO ``YYYY-MM-DD`` is unambiguous and always preferred.
    """
    if not val:
        return None
    parsed = parse_receipt_date(str(val))
    if parsed is not None:
        return parsed
    # Legacy fallbacks for abbreviated forms ("13Nov22", "Nov13'22", ...).
    s = re.sub(r"\s+", " ", str(val).replace(",", " ").replace("'", " ").replace("\u2032", " ").replace(".", " ")).strip()
    for fmt in ("%b%d%y", "%b%d%Y", "%B%d%y", "%B%d%Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return None


def _parse_time(val: Any) -> Any | None:
    if not val:
        return None
    return parse_receipt_time(str(val))


# ---------------------------------------------------------------------------
# Structured validation issues
# ---------------------------------------------------------------------------
# Every rule that fires also appends a machine-readable issue so callers can
# see *which* field failed, *what* value was found, *what* was expected and
# how severe it is -- without having to parse the free-text ``messages``.
# The legacy ``failed_rules`` / ``warnings`` / ``messages`` lists are kept
# unchanged for backwards compatibility.

SEVERITY_BY_RULE: dict[str, str] = {
    "date_invalid_format": "high",
    "date_invalid_date": "high",
    "due_date_invalid_format": "high",
    "issue_date_invalid_format": "high",
    "date_in_future": "high",
    "issue_date_in_future": "high",
    "due_date_before_issue_date": "high",
    "total_matches_subtotal_plus_tax": "high",
    "total_less_than_subtotal": "high",
    "total_amount_zero": "high",
    "total_amount_negative": "high",
    "total_amount_invalid_type": "high",
}


def _record_issue(
    issues: list[dict[str, Any]],
    *,
    rule: str,
    field: str | None,
    value: Any,
    expected: str,
    explanation: str,
    severity: str | None = None,
) -> None:
    """Append one de-duplicated structured issue (no duplicate rule+field)."""
    if any(i["rule"] == rule and i["field"] == field for i in issues):
        return
    issues.append(
        {
            "rule": rule,
            "field": field,
            "value": value,
            "expected": expected,
            "explanation": explanation,
            "severity": severity or SEVERITY_BY_RULE.get(rule, "medium"),
        }
    )


def _calculation(parts: list, printed: float, status: str) -> dict[str, Any]:
    """Show the working behind a total check so a person can re-add it."""
    lines = [{"label": k, "amount": round(float(x), 2)} for k, x in parts if x or k.startswith("Subtotal")]
    expected = round(sum(line["amount"] for line in lines), 2)
    return {"lines": lines, "expected": expected, "printed": round(float(printed), 2),
            "difference": round(float(printed) - expected, 2), "status": status}


def _unwrap_fields(fields: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
    """Unwrap dynamic {value, type, raw_label, confidence} entries into flat values + money keys."""
    flat: dict[str, Any] = {}
    money_keys: set[str] = set(MONEY_FIELDS) | {"tips", "gratuity"}
    for k, v in fields.items():
        if isinstance(v, dict) and "value" in v:
            flat[k] = v["value"]
            if v.get("type") == "money":
                money_keys.add(k)
        else:
            flat[k] = v
    return flat, money_keys


def validate_receipt(fields: dict[str, Any], *, has_service_charge: bool = False) -> dict[str, Any]:
    """Run dynamic schema, type, mathematical, and logical checks on an extracted receipt.

    Checks items-to-subtotal and subtotal + tax + tips - discount == total
    only when those fields actually exist on the receipt.
    """
    failed: list[str] = []
    warnings: list[str] = []
    messages: list[str] = []
    issues: list[dict[str, Any]] = []

    raw_fields = fields
    fields, money_keys = _unwrap_fields(raw_fields)

    if not fields:
        failed.append("no_fields_extracted")
        messages.append("No fields were extracted from the receipt.")

    # 1. Type & non-negative money checks for any money-typed field present
    for f in money_keys:
        if f not in fields:
            continue
        val = fields.get(f)
        if val is None:
            continue
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            failed.append(f"{f}_invalid_type")
            messages.append(f"{f} is not a number: {val!r}.")
            _record_issue(issues, rule=f"{f}_invalid_type", field=f, value=val,
                          expected="a numeric amount",
                          explanation=f"{f} is not a number: {val!r}.",
                          severity="high")
        elif val < 0 and f not in ("discount", "rounding") and not any(
            tok in f for tok in ("saving", "cpn", "coupon", "disc", "rebate", "promo", "voucher")
        ):
            failed.append(f"{f}_negative")
            messages.append(f"{f} is negative ({val}).")
            _record_issue(issues, rule=f"{f}_negative", field=f, value=val,
                          expected="a non-negative amount",
                          explanation=f"{f} is negative ({val}).",
                          severity="high")

    # 3. Mathematical consistency: subtotal + tax + tips/gratuity + rounding - discount == total
    sub = fields.get("subtotal")
    tax = fields.get("tax")
    tips = fields.get("tips") if fields.get("tips") is not None else fields.get("gratuity")
    grat = tips if isinstance(tips, (int, float)) else 0.0
    disc = fields.get("discount") or 0.0
    rounding = fields.get("rounding") or 0.0
    total = fields.get("total")
    math_status = "not_applicable"
    calculation = None

    if isinstance(sub, (int, float)) and isinstance(total, (int, float)):
        t = tax if isinstance(tax, (int, float)) else 0.0
        d = abs(disc)  # receipts print discounts as either 50 or -50
        full = [("Subtotal", sub), ("Tax", t), ("Gratuity", grat), ("Discount", -d), ("Rounding", rounding)]
        no_grat = [p for p in full if p[0] != "Gratuity"]
        parts = full
        tol = 0.50 if float(total).is_integer() else 0.05
        close = lambda p: abs(sum(x for _, x in p) - total) <= tol
        if close(full):
            math_status = "ok"
        elif close(no_grat):
            math_status, parts = "ok", no_grat
        elif d and close([("Subtotal", sub), ("Tax", t)]):
            math_status, parts = "ok", [("Subtotal", sub), ("Tax", t)]
            warnings.append("discount_not_reflected_in_total")
            messages.append(f"Discount {d:.2f} was read but is not deducted from the total; verify it.")
        elif t > 0 and close([("Subtotal", sub), ("Discount", -d)]):
            math_status, parts = "tax_inclusive", [("Subtotal (tax included)", sub), ("Discount", -d)]
        elif has_service_charge:
            math_status = "service_charge_present"
            warnings.append("total_includes_service_charge")
            messages.append(f"Total {total:.2f} differs from the printed parts (service charge detected).")
        else:
            math_status = "mismatch"
            failed.append("total_matches_subtotal_plus_tax")
            expected = sum(x for _, x in full)
            messages.append(f"Total {total:.2f} does not match the calculated {expected:.2f} "
                            f"(difference {total - expected:+.2f}).")
            _record_issue(issues, rule="total_matches_subtotal_plus_tax", field="total",
                          value=total, expected=f"calculated total = {expected:.2f}",
                          explanation=messages[-1], severity="high")
        calculation = _calculation(parts, total, math_status)

        if total + 0.05 < sub and disc == 0:
            failed.append("total_less_than_subtotal")
            messages.append(f"Total {total:.2f} is less than subtotal {sub:.2f} with no discount.")
            _record_issue(issues, rule="total_less_than_subtotal", field="total",
                          value=total, expected=f"total >= subtotal {sub:.2f}",
                          explanation=messages[-1], severity="high")

    # 4. Tax reasonableness check
    if isinstance(sub, (int, float)) and isinstance(tax, (int, float)) and sub > 0:
        if tax > sub * 0.40:
            failed.append("tax_exceeds_reasonable_rate")
            messages.append(f"Tax {tax:.2f} exceeds 40% of subtotal {sub:.2f}.")

    # 5. Item sum vs subtotal check (only when both items and subtotal exist)
    items = fields.get("items") or []
    priced_items = [
        it for it in items
        if isinstance(it, dict) and isinstance(it.get("price") if it.get("price") is not None else it.get("amount"), (int, float))
    ]
    if isinstance(sub, (int, float)) and priced_items and len(priced_items) == len(items):
        item_sum = round(
            sum(float(it.get("price") if it.get("price") is not None else it.get("amount")) for it in priced_items),
            2,
        )
        if abs(item_sum - sub) > 0.50:
            warnings.append("items_sum_differs_from_subtotal")
            messages.append(f"Item sum {item_sum:.2f} differs from subtotal {sub:.2f}.")

    # 6. Logical date check (not in the far future)
    raw_date = fields.get("date")
    dt = _parse_date(raw_date)
    if raw_date not in (None, "") and dt is None:
        failed.append("date_invalid_format")
        messages.append(f"Date {raw_date!r} could not be parsed; check the printed date.")
        _record_issue(issues, rule="date_invalid_format", field="date", value=raw_date,
                      expected="a parseable calendar date",
                      explanation=messages[-1], severity="high")
    elif dt is not None and dt.date() > datetime.now().date():
        failed.append("date_in_future")
        messages.append(f"Receipt date {raw_date!r} is later than today; verify the date and year.")
        _record_issue(issues, rule="date_in_future", field="date", value=raw_date,
                      expected="a date that is not in the future",
                      explanation=messages[-1], severity="high")

    # 6b. Time sanity: a parsed time must be a valid 24-hour clock time.
    raw_time = fields.get("time")
    if raw_time not in (None, "") and _parse_time(raw_time) is None:
        warnings.append("time_invalid_format")
        messages.append(f"Time {raw_time!r} could not be parsed as a clock time.")
        _record_issue(issues, rule="time_invalid_format", field="time", value=raw_time,
                      expected="HH:MM[:SS] or HH:MM AM/PM",
                      explanation=messages[-1], severity="medium")

    # When both dates are present, the due date should not precede the issue date.
    issue_raw = fields.get("issue_date") or fields.get("date")
    due_raw = fields.get("due_date")
    issue_dt, due_dt = _parse_date(issue_raw), _parse_date(due_raw)
    if due_raw not in (None, "") and due_dt is None:
        failed.append("due_date_invalid_format")
        messages.append(f"Due date {due_raw!r} could not be parsed.")
        _record_issue(issues, rule="due_date_invalid_format", field="due_date", value=due_raw,
                      expected="a parseable calendar date",
                      explanation=messages[-1], severity="high")
    if issue_dt is not None and due_dt is not None and due_dt < issue_dt:
        failed.append("due_date_before_issue_date")
        messages.append(f"Due date {due_raw!r} is earlier than issue date {issue_raw!r}.")
        _record_issue(issues, rule="due_date_before_issue_date", field="due_date", value=due_raw,
                      expected=f"due date on or after issue date {issue_raw!r}",
                      explanation=messages[-1], severity="high")
    # A printed issue date far in the future is suspicious; due dates may legitimately be future.
    if fields.get("issue_date") not in (None, "") and issue_dt is None:
        failed.append("issue_date_invalid_format")
        messages.append(f"Issue date {fields.get('issue_date')!r} could not be parsed.")
    if issue_dt is not None and issue_dt.date() > datetime.now().date():
        failed.append("issue_date_in_future")
        messages.append("Issue date is later than today; verify the printed date or OCR reading.")
    if due_raw not in (None, "") and due_dt is not None and due_dt.date() < datetime.now().date() - timedelta(days=365 * 30):
        warnings.append("due_date_very_old")
        messages.append("Due date is more than 30 years in the past; verify the date.")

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
        "calculation": calculation,
        "failed_rules": failed,
        "warnings": warnings,
        "messages": messages,
        "issues": issues,
    }


def validate_fee_receipt(fields: dict[str, Any]) -> dict[str, Any]:
    """Independent rule-based validation for institutional fee receipts (PDFs).

    Checks schema/type, non-negative/non-zero amounts, mathematical fee-sum consistency,
    and logical date sanity. Never trusts confidence scores.
    """
    failed: list[str] = []
    warnings: list[str] = []
    messages: list[str] = []
    issues: list[dict[str, Any]] = []

    # 1. Required common fields check
    for req in ("college_name", "student_name", "total_amount"):
        if fields.get(req) is None:
            warnings.append(f"{req}_missing")
            messages.append(f"{req} is missing.")
            _record_issue(issues, rule=f"{req}_missing", field=req, value=None,
                          expected=f"{req} to be present",
                          explanation=f"{req} is missing.", severity="medium")

    if not fields.get("receipt_no"):
        warnings.append("receipt_no_missing")
        messages.append("receipt_no is missing.")
        _record_issue(issues, rule="receipt_no_missing", field="receipt_no", value=None,
                      expected="receipt_no to be present",
                      explanation="receipt_no is missing.", severity="low")

    # 2. Type & non-negative money checks
    for fname in ("total_amount", "fee_sum"):
        val = fields.get(fname)
        if val is None:
            continue
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            failed.append(f"{fname}_invalid_type")
            messages.append(f"{fname} is not a number: {val!r}.")
            _record_issue(issues, rule=f"{fname}_invalid_type", field=fname, value=val,
                          expected="a numeric amount",
                          explanation=messages[-1], severity="high")
        elif val < 0:
            failed.append(f"{fname}_negative")
            messages.append(f"{fname} is negative ({val}).")
            _record_issue(issues, rule=f"{fname}_negative", field=fname, value=val,
                          expected="a non-negative amount",
                          explanation=messages[-1], severity="high")

    total = fields.get("total_amount")
    if isinstance(total, (int, float)) and total == 0:
        failed.append("total_amount_zero")
        messages.append("total_amount is 0.00; expected a positive fee amount.")
        _record_issue(issues, rule="total_amount_zero", field="total_amount", value=total,
                      expected="a positive fee amount",
                      explanation=messages[-1], severity="high")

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
    calculation = None
    fee_sum = round(sum(item_amounts), 2) if item_amounts else fields.get("fee_sum")
    if isinstance(fee_sum, (int, float)) and isinstance(total, (int, float)):
        if abs(fee_sum - total) <= 0.05:
            math_status = "ok"
        else:
            math_status = "mismatch"
            failed.append("total_matches_fee_sum")
            messages.append(
                f"Total {total:,.2f} does not match sum of individual fees ({fee_sum:,.2f})."
            )
            _record_issue(issues, rule="total_matches_fee_sum", field="total_amount",
                          value=total, expected=f"sum of individual fees = {fee_sum:,.2f}",
                          explanation=messages[-1], severity="high")

    if math_status != "incomplete":
        parts = [(it.get("name") or "Fee item", it["amount"]) for it in fee_items
                 if isinstance(it, dict) and isinstance(it.get("amount"), (int, float))]
        calculation = _calculation(parts or [("Sum of fees", fee_sum)], total, math_status)

    # 4. Logical date check (not in future)
    raw_date = fields.get("date")
    dt = _parse_date(raw_date)
    if raw_date not in (None, "") and dt is None:
        failed.append("date_invalid_format")
        messages.append(f"Fee receipt date {raw_date!r} could not be parsed.")
        _record_issue(issues, rule="date_invalid_format", field="date", value=raw_date,
                      expected="a parseable calendar date",
                      explanation=messages[-1], severity="high")
    elif dt is not None and dt.date() > datetime.now().date():
        failed.append("date_in_future")
        messages.append(f"Fee receipt date {raw_date!r} is later than today; verify it.")
        _record_issue(issues, rule="date_in_future", field="date", value=raw_date,
                      expected="a date that is not in the future",
                      explanation=messages[-1], severity="high")
    # Academic-year dates are allowed to be historical, but receipt issue dates should not be future-dated.
    if fields.get("issue_date") not in (None, ""):
        issue_dt = _parse_date(fields.get("issue_date"))
        if issue_dt is None:
            failed.append("issue_date_invalid_format")
            messages.append(f"Issue date {fields.get('issue_date')!r} could not be parsed.")
        elif issue_dt.date() > datetime.now().date():
            failed.append("issue_date_in_future")
            messages.append("Issue date is later than today; verify the printed date or OCR reading.")

    issue_dt = _parse_date(fields.get("issue_date") or raw_date)
    due_raw = fields.get("due_date")
    due_dt = _parse_date(due_raw)
    if due_raw not in (None, "") and due_dt is None:
        failed.append("due_date_invalid_format")
        messages.append(f"Due date {due_raw!r} could not be parsed.")
    elif issue_dt is not None and due_dt is not None and due_dt < issue_dt:
        failed.append("due_date_before_issue_date")
        messages.append("Due date is earlier than the receipt issue date.")

    status = "FAILED" if failed else ("WARNING" if warnings else "PASSED")
    return {
        "status": status,
        "math_check": math_status,
        "calculation": calculation,
        "failed_rules": failed,
        "warnings": warnings,
        "messages": messages,
        "issues": issues,
    }
