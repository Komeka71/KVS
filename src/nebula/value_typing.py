"""Rule-based value typing for dynamic receipt extraction (no LLMs).

Detects: money, percentage, date, time, phone, id, and string (plain text).
"""

from __future__ import annotations

import re
from typing import Any

_CURRENCY_PREFIX_RE = re.compile(r"^(?:(?:USD|CAD|AUD|EUR|GBP|INR|ZAR|SGD|ECS|EC|CA|AU|US|NZ)\s*\$?|₹|Rs\.?|R|\$|€|£)\s*", re.I)
_MONEY_STRICT_RE = re.compile(
    r"^(?P<neg>-)?\s*(?:(?:USD|CAD|AUD|EUR|GBP|INR|ZAR|SGD|ECS|EC|CA|AU|US|NZ)\s*\$?|₹|Rs\.?|R|\$|€|£)\s*(?P<num>(?:\d{1,3}(?:,\d{2,3})+|\d{1,7})(?:[.,]\d{1,2})?)\s*(?:/-)?$"
    r"|^(?P<neg2>-)?\s*(?P<num2>(?:\d{1,3}(?:,\d{3})+|\d{1,7})\.\d{2})\s*(?:₹|Rs\.?|\$|€|£)?$"
    r"|^(?P<num3>\d{1,7}[.,]\d{2})\s*(?P<neg3>-)$",
    re.I,
)
_PERCENT_RE = re.compile(r"^\s*(-?\d+(?:[.,]\d+)?)\s*%\s*$")
_TIME_RE = re.compile(r"^\s*(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s*[AaPp]\.?[Mm]\.?)?\s*$")

_DATE_PATTERNS = (
    re.compile(r"^\s*(?:20\d{2}|19\d{2})[/\-]\d{1,2}[/\-]\d{1,2}\s*$"),
    re.compile(r"^\s*\d{1,2}[/\-]\d{1,2}[/\-](?:20\d{2}|19\d{2}|\d{2})\s*$"),
    re.compile(r"^\s*(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.(?:20\d{2}|19\d{2})\s*$"),
    re.compile(
        r"^\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s.,'\-]+\d{1,2}[,'\u2032\u2019 .\-\s]+(?:20\d{2}|19\d{2}|\d{2})\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*\d{1,2}[\s.\-/]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[,'\u2032\u2019 ./\-\s]+(?:20\d{2}|19\d{2}|\d{2})\s*$",
        re.I,
    ),
)

_PHONE_RE = re.compile(
    r"^\s*(?:"
    r"\(\+?\d{1,4}\)\s*\d{1,4}[\s.\-]\d{3,4}(?:[\s.\-]?\d{2,4})?"
    r"|\+\d{1,3}[\s.\-]\d{2,4}[\s.\-]\d{3,4}(?:[\s.\-]?\d{2,4})?"
    r"|\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}"
    r"|\d{2,4}[\s.\-]\d{6,8}"
    r"|\d{3,4}[\s.\-]\d{2,4}[\s.\-]\d{3,4}"
    r"|0\d{9,10}"
    r"|\d{8}"
    r")\s*$"
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-_/.#]{0,31}$")


def parse_money(raw: str) -> float | None:
    """Parse a monetary string into a float if it looks like a money amount."""
    s = " ".join(str(raw or "").split()).strip()
    if not s:
        return None
    m = _MONEY_STRICT_RE.match(s)
    if not m:
        return None
    neg = bool(m.group("neg") or m.group("neg2") or m.group("neg3"))
    num_str = m.group("num") or m.group("num2") or m.group("num3")
    if not num_str:
        return None
    # Handle European decimal comma like "14,50" when no dot is present.
    if "," in num_str and "." not in num_str:
        parts = num_str.split(",")
        if len(parts[-1]) == 2:
            num_str = "".join(parts[:-1]) + "." + parts[-1]
        else:
            num_str = num_str.replace(",", "")
    else:
        num_str = num_str.replace(",", "")
    try:
        val = round(float(num_str), 2)
        return -val if neg and val > 0 else val
    except ValueError:
        return None


def detect_value_type(raw: Any, *, key_hint: str | None = None) -> tuple[Any, str]:
    """Infer (typed_value, value_type) from a raw extracted value.

    Supported types: money, percentage, date, time, phone, id, string.
    """
    if isinstance(raw, bool):
        return str(raw), "string"
    if isinstance(raw, (int, float)):
        if key_hint in ("qty", "quantity", "count", "guests", "pax"):
            return int(raw) if float(raw).is_integer() else float(raw), "number"
        return round(float(raw), 2), "money"

    s = " ".join(str(raw or "").split()).strip()
    if not s:
        return "", "string"

    # 1. Percentage
    pm = _PERCENT_RE.match(s)
    if pm:
        num = pm.group(1).replace(",", ".")
        try:
            return round(float(num), 2), "percentage"
        except ValueError:
            pass

    # 2. Time (before ID / money)
    if _TIME_RE.match(s):
        return s, "time"

    # 3. Date (before phone / ID)
    for pat in _DATE_PATTERNS:
        if pat.match(s):
            return s, "date"

    # 4. Money (currency symbol or decimal .XX)
    money_val = parse_money(s)
    if money_val is not None:
        return money_val, "money"

    # Hint-aware integer/decimal quantity
    if key_hint in ("qty", "quantity", "count", "guests", "pax"):
        if re.fullmatch(r"\d+(?:\.\d+)?", s):
            num = float(s)
            return (int(num) if num.is_integer() else num), "number"

    # Hint-aware integer/decimal money (e.g. "TOTAL: 500", "Subtotal 120", "13-00", "43. 80", "$1.99 $0.14")
    if key_hint and key_hint in (
        "total", "subtotal", "tax", "tips", "discount", "change", "cash_tendered",
        "price", "rate", "amount", "mrp", "total_amount", "fee_sum",
    ):
        cleaned = re.sub(r"^\d+(?:[.,]\d+)?\s*%\s*", "", s)
        cleaned = _CURRENCY_PREFIX_RE.sub("", cleaned).replace(",", "").strip()
        # Collapse OCR spaces around decimal point: "43. 80" / "25 .20" -> "43.80" / "25.20"
        cleaned = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", cleaned)
        # If multiple space-separated tokens remain (e.g. "1.99 $0.14"), take the first numeric amount
        parts = cleaned.split()
        if len(parts) >= 2 and re.fullmatch(r"-?\d{1,7}(?:\.\d{1,3})?", parts[0]):
            cleaned = parts[0]
        m_hyph = re.fullmatch(r"(-?\d{1,7})-(\d{2})", cleaned)
        if m_hyph:
            cleaned = f"{m_hyph.group(1)}.{m_hyph.group(2)}"
        if re.fullmatch(r"-?\d{1,7}(?:\.\d{1,3})?", cleaned):
            try:
                return round(float(cleaned), 2), "money"
            except ValueError:
                pass

    # 5. Phone (hint or strict phone shape; avoid misclassifying long IDs unless phone-like)
    if key_hint == "phone" or (
        _PHONE_RE.match(s) and (
            any(ch in s for ch in ("-", "(", ")", "+", " "))
            or (len(re.sub(r"\D", "", s)) == 8 and key_hint in (None, "phone"))
        )
    ):
        digits = re.sub(r"\D", "", s)
        if 7 <= len(digits) <= 13:
            return s, "phone"

    # 6. ID (alphanumeric code containing at least one digit, no spaces, or short code with digits)
    if _ID_RE.match(s) and any(ch.isdigit() for ch in s):
        if key_hint in ("table", "receipt_no", "gstin", "roll_number", "id", "hsn", "sku", "code") or (
            any(ch.isalpha() for ch in s) or len(s) >= 4 or key_hint is not None
        ):
            return s, "id"

    return s, "string"
