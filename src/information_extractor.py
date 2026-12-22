"""Simple regex and text-box layout extraction for receipts (and generic key-value docs).

Rules are intentionally transparent and generic (no model training, no hard-coded store
names or filenames). Any field that cannot be found is set to ``None`` (JSON ``null``).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ocr_engine import TextBox, group_boxes_into_lines

RECEIPT_SCALAR_FIELDS: Tuple[str, ...] = (
    "store_name",
    "store_address",
    "phone",
    "date",
    "time",
    "subtotal",
    "tax",
    "tips",
    "total",
)

# Kept for backward compatibility with earlier generic document tests.
DEFAULT_FIELD_PATTERNS: Dict[str, str] = {
    "document_title": r"(MEDICAL\s+CERTIFICATE|INVOICE|RECEIPT|CERTIFICATE)",
    "candidate_name": r"Name\s+of\s+(?:the\s+)?candidate\s*[:\-]?\s*([A-Za-z][A-Za-z\s\.]{1,50}?)(?=\s+Gender|\n|$)",
    "gender": r"Gender\s*[:\-]?\s*([MF]|Male|Female)\b",
    "height_cm": r"Height\s+in\s+cm\s*[:\-]?\s*(\d{2,3})",
    "weight_kg": r"Weight\s+in\s+kg\s*[:\-]?\s*(\d{2,3})",
    "blood_group": r"Blood\s+Group\s*[:\-]?\s*([ABO]{1,2}\s*(?:[+\-]|ve|\+ve|\-ve)?)",
    "hearing": r"Hearing\s*[:\-]?\s*([A-Za-z]{3,20})",
    "registration_no": r"Reg\.?\s*No\.?\s*[:\-]?\s*([0-9A-Z]{5,20})",
    "date": r"(\d{1,2}\s*[/\-]\s*\d{1,2}\s*[/\-]\s*\d{2,4})",
}

# Matches dot or comma decimal monetary amounts with optional currency symbol/code.
_AMOUNT_RE = re.compile(
    r"(?:^|[\s:=(])"
    r"(?:[-+]?\s*(?:[$€£￡¥]|CHF|USD|EUR|GBP|CAD|AUD|ZAR|SEK|R(?=\d))?\s*)"
    r"(\d{1,7}(?:,\d{3})*\.\d{2}|\d{1,7},\d{2})(?!\d)"
)

# US/international phone patterns, allowing no space after ')' (e.g. "(360)532-7595")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[\s.\-]?)?(?:\(\s*\d{2,4}\s*\)\s*|\d{3}[\s.\-])\d{3}[\s.\-]\d{4}(?!\d)"
)
_LABELED_PHONE_RE = re.compile(
    r"\b(?:tel|telephone|phone|ph|fax)\s*(?:no\.?|number|#)?\s*[:.\-]?\s*(\+?\d[\d\s.\-()]{6,17}\d)",
    flags=re.IGNORECASE,
)

# Supports numeric (/, -, .), month-name with/without spaces, and apostrophe years.
_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*"
_DATE_RE = re.compile(
    r"(?<!\d)(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    rf"|\d{{1,2}}[\s.\-]*{_MONTH}[\s.,'\-]*\d{{2,4}}"
    rf"|{_MONTH}[\s.,\-]*\d{{1,2}}[\s.,'\-]+\d{{2,4}}"
    r")",
    flags=re.IGNORECASE,
)
_TIME_RE = re.compile(
    r"(?:(?<=\D)|^)((?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s*[AP]\.?M\.?)?)(?=\D|$)",
    flags=re.IGNORECASE,
)

# Summary label patterns (tolerating missing spaces between words in receipt OCR).
_SUBTOTAL_LABEL_RE = re.compile(
    r"(?:sub\s*[.\-]?\s*total|net\s*sub\s*total|net\s*sales)",
    flags=re.IGNORECASE,
)
_TAX_LABEL_RE = re.compile(
    r"(?:sales\s*tax|food\s*tax|b-taxable|tax\d*|vat|gst|mwst)",
    flags=re.IGNORECASE,
)
_TAX_EXCLUDE_RE = re.compile(
    r"(?:tax\s*id|tax\s*exempt|tax\s*invoice|tax\s*details|vat\s*:|vat\s*analysis|"
    r"vat\s*receipt|mwst\s*nr|gst\s*no|before\s*tax|pre[-\s]?tax)",
    flags=re.IGNORECASE,
)
_TIP_LABEL_RE = re.compile(r"\b(?:tips?|gratuity)\b", flags=re.IGNORECASE)
_TIP_EXCLUDE_RE = re.compile(r"(?:gratuity\s*calc|suggested\s*tip)", flags=re.IGNORECASE)
_TOTAL_LABEL_RE = re.compile(
    r"(?:grand\s*total|amount\s*due|balance\s*due|total\s*due|take[\s\-]*out\s*total|"
    r"summe(?:\[\d+\])?|total)",
    flags=re.IGNORECASE,
)
_TOTAL_EXCLUDE_RE = re.compile(
    r"(?:sub\s*[.\-]?\s*total|net\s*sub\s*total|discount\s*total|total\s*items?|"
    r"total\s*qty|total\s*quantity|total\s*tax|total\s*discount|total\s*savings?|"
    r"total\s*change|item\s*count|items?\s*total)",
    flags=re.IGNORECASE,
)
_TABLE_HEADER_RE = re.compile(
    r"\b(?:qty|quantity|description|item|price)\b.*\b(?:price|total|amount)\b",
    flags=re.IGNORECASE,
)

# Address patterns (tolerating missing spaces between number/street/city/ZIP).
_STREET_WORD = (
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|"
    r"Parkway|Pkwy|Highway|Hwy|Place|Pl|Court|Ct|Suite|Ste|Str)"
)
_STREET_RE = re.compile(
    rf"\d{{1,6}}\s*[A-Za-z0-9.]{{2,35}}(?:\s+[A-Za-z0-9.]{{1,20}}){{0,3}}\s*{_STREET_WORD}\b\.?",
    flags=re.IGNORECASE,
)
_CITY_STATE_RE = re.compile(
    r"[A-Za-z][A-Za-z\s.]{2,25},\s*[A-Z]{2}(?:\s*\d{5}(?:-\d{4})?)?\b"
)
_POSTAL_CITY_RE = re.compile(r"\b\d{4,5}\s*[A-Z][a-z]{3,20}\b")

_HEADER_SKIP_RE = re.compile(
    r"(?:welcome|thank\s*you|receipt|customer\s*copy|merchant\s*copy|order\s*#?|"
    r"table|tbl\d|chk\d|gst\d|server|served\s*by|cashier|date|time|tel\b|phone|fax|"
    r"www\.|http|purchase|card\s*type|\bsek\b|\busd\b|\beur\b|\bgbp\b|\bchf\b)",
    flags=re.IGNORECASE,
)
_ITEM_STOP_RE = re.compile(
    r"(?:sub\s*[.\-]?\s*total|grand\s*total|amount\s*due|total\s*due|balance\s*due|"
    r"net\s*sales|\bsumme\b|\btotal\b|\btax\b|\bvat\b|\bgst\b|\bmwst\b|"
    r"\btips?\b|\bgratuity\b|\bcash\b|\bchange\b|\bvisa\b|\bmastercard\b|"
    r"\bamex\b|\bdiscover\b|debit\s*card|credit\s*card|tender|thank\s*you|discount\s*total)",
    flags=re.IGNORECASE,
)
_NON_ITEM_META_RE = re.compile(
    r"(?:\btel\b|phone|fax|date|time|order|check|table|server|cashier|guest|"
    r"invoice|trans|auth|approval|ref|merchant|terminal|store\s*#|www\.|http|@|"
    r"abn\s*:|vat\s*:|mwst\s*nr|rech\.?\s*nr|card\s*type)",
    flags=re.IGNORECASE,
)
_LEADING_QTY_RE = re.compile(r"^\s*(\d{1,3})\s*[xX*]?\s+(.+)$")


def empty_receipt_schema() -> Dict[str, Any]:
    """Return a blank receipt dictionary matching the shared Week 1 JSON schema."""
    return {
        "store_name": None,
        "store_address": None,
        "phone": None,
        "date": None,
        "time": None,
        "items": [],
        "subtotal": None,
        "tax": None,
        "tips": None,
        "total": None,
    }


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" :;|,.*-")


def _normalize_amount_str(raw: str) -> str:
    """Convert matched amount text into dot-decimal string (e.g. '10,75' -> '10.75')."""
    s = raw.strip()
    if "," in s and "." not in s and re.search(r",\d{2}$", s):
        return s.replace(",", ".")
    return s.replace(",", "")


def _extract_last_amount(text: str) -> Optional[str]:
    matches = _AMOUNT_RE.findall(text)
    if not matches:
        return None
    return _normalize_amount_str(matches[-1])


def _extract_first_amount_after(line: str, pos: int) -> Optional[str]:
    """Extract the first monetary amount appearing after ``pos`` on the same line."""
    segment = " " + line[pos:]
    matches = _AMOUNT_RE.findall(segment)
    if not matches:
        return None
    return _normalize_amount_str(matches[0])


def _is_meaningful_header_line(line: str) -> bool:
    alpha_count = sum(1 for ch in line if ch.isalpha())
    if alpha_count < 3:
        return False
    if _HEADER_SKIP_RE.search(line):
        return False
    if _PHONE_RE.search(line) or _LABELED_PHONE_RE.search(line):
        return False
    if _DATE_RE.search(line) or _TIME_RE.search(line):
        return False
    if _STREET_RE.search(line) or _CITY_STATE_RE.search(line) or _POSTAL_CITY_RE.search(line):
        return False
    if _AMOUNT_RE.search(line):
        return False
    # Reject bare uppercase currency/code words or IDs starting with 4+ digits.
    if re.match(r"^\d{4,}", line.strip()):
        return False
    return True


def _extract_from_lines(lines: Sequence[str]) -> Dict[str, Any]:
    """Extract receipt fields from top-to-bottom text lines."""
    result = empty_receipt_schema()
    cleaned_lines = [re.sub(r"\s+", " ", line).strip() for line in lines if line.strip()]
    if not cleaned_lines:
        return result

    top_limit = min(len(cleaned_lines), 6)
    store_idx: Optional[int] = None

    # 1. Store name (first clean text line near the top).
    for i in range(top_limit):
        if _is_meaningful_header_line(cleaned_lines[i]):
            result["store_name"] = _clean_text(cleaned_lines[i])
            store_idx = i
            break

    # 2. Store address (street / city-state / postal-city lines near the top).
    addr_parts: List[str] = []
    start_addr = (store_idx + 1) if store_idx is not None else 0
    for i in range(start_addr, min(len(cleaned_lines), 10)):
        line = cleaned_lines[i]
        if _STREET_RE.search(line):
            addr_parts.append(_clean_text(line))
            if i + 1 < len(cleaned_lines):
                nxt = cleaned_lines[i + 1]
                if _CITY_STATE_RE.search(nxt) or _POSTAL_CITY_RE.search(nxt):
                    addr_parts.append(_clean_text(nxt))
            break
    if not addr_parts:
        for i in range(start_addr, min(len(cleaned_lines), 10)):
            line = cleaned_lines[i]
            if _CITY_STATE_RE.search(line) or _POSTAL_CITY_RE.search(line):
                # Strip trailing phone label if glued to city line.
                clean_line = re.split(r"\b(?:tel|phone|fax)\b", line, maxsplit=1, flags=re.IGNORECASE)[0]
                addr_parts.append(_clean_text(clean_line))
                break
    if addr_parts:
        result["store_address"] = ", ".join(p for p in addr_parts if p)

    # 3. Phone, date, time.
    for line in cleaned_lines:
        if result["phone"] is None:
            lm = _LABELED_PHONE_RE.search(line)
            if lm:
                result["phone"] = lm.group(1).strip()
            else:
                pm = _PHONE_RE.search(line)
                if pm:
                    result["phone"] = pm.group(0).strip()
        if result["date"] is None:
            dm = _DATE_RE.search(line)
            if dm:
                result["date"] = dm.group(0).strip(" .,:;")
        if result["time"] is None:
            tm = _TIME_RE.search(line)
            if tm:
                result["time"] = tm.group(1).strip()

    # 4. Summary amounts matched relative to their own label on the same line.
    summary_start_idx: Optional[int] = None
    for idx, line in enumerate(cleaned_lines):
        if _TABLE_HEADER_RE.search(line):
            continue

        # Check subtotal on this line (even if grand total also shares the same row).
        sub_m = _SUBTOTAL_LABEL_RE.search(line)
        if sub_m:
            amt = _extract_first_amount_after(line, sub_m.end())
            if amt is not None:
                result["subtotal"] = amt
                if summary_start_idx is None:
                    summary_start_idx = idx

        # Check tax on this line.
        tax_m = _TAX_LABEL_RE.search(line)
        if tax_m and not _TAX_EXCLUDE_RE.search(line):
            # Prefer the rightmost amount on lines like "Incl.7.6%MwSt 54.50 CHF: 3.85"
            amt = _extract_last_amount(" " + line[tax_m.end() :])
            if amt is not None:
                result["tax"] = amt
                if summary_start_idx is None:
                    summary_start_idx = idx

        # Check tips / gratuity.
        tip_m = _TIP_LABEL_RE.search(line)
        if tip_m and not _TIP_EXCLUDE_RE.search(line):
            amt = _extract_first_amount_after(line, tip_m.end())
            if amt is not None:
                result["tips"] = amt
                if summary_start_idx is None:
                    summary_start_idx = idx

        # Check total (while strictly excluding subtotal / discount total / item count).
        # Strip any subtotal segment before checking total so "SUBTOTAL 10.00 TOTAL 11.00" works.
        tot_line = _SUBTOTAL_LABEL_RE.sub("", line)
        tot_m = _TOTAL_LABEL_RE.search(tot_line)
        if tot_m and not _TOTAL_EXCLUDE_RE.search(tot_line):
            amt = _extract_first_amount_after(tot_line, tot_m.end())
            if amt is not None:
                result["total"] = amt
                if summary_start_idx is None:
                    summary_start_idx = idx

    # 5. Line items: lines with a trailing price before the summary block.
    item_start = (store_idx + 1) if store_idx is not None else 0
    item_end = summary_start_idx if summary_start_idx is not None else len(cleaned_lines)
    items: List[Dict[str, Optional[str]]] = []

    for line in cleaned_lines[item_start:item_end]:
        if _TABLE_HEADER_RE.search(line):
            continue
        if _ITEM_STOP_RE.search(line):
            break
        if _NON_ITEM_META_RE.search(line):
            continue
        if _PHONE_RE.search(line) or _DATE_RE.search(line) or _STREET_RE.search(line):
            continue

        amt_matches = list(_AMOUNT_RE.finditer(" " + line))
        if not amt_matches:
            continue

        price_match = amt_matches[-1]
        price_str = _normalize_amount_str(price_match.group(1))
        # Account for the single prepended space used by _AMOUNT_RE.
        start_idx = max(0, price_match.start() - 1)
        left_part = line[:start_idx].strip(" -:$€£￡¥\t")
        if sum(1 for ch in left_part if ch.isalpha()) < 2:
            continue

        qty_str: Optional[str] = None
        name_str = left_part
        qty_match = _LEADING_QTY_RE.match(left_part)
        if qty_match:
            candidate_qty = qty_match.group(1)
            candidate_name = qty_match.group(2).strip(" -:")
            if sum(1 for ch in candidate_name if ch.isalpha()) >= 2:
                qty_str = candidate_qty
                name_str = candidate_name

        items.append(
            {
                "name": _clean_text(name_str) or None,
                "quantity": qty_str,
                "price": price_str,
            }
        )

    result["items"] = items
    return result


def extract_receipt_from_boxes(
    boxes: Sequence[TextBox],
    *,
    y_tolerance: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract receipt JSON fields using text-box row layout and simple regex rules."""
    grouped = group_boxes_into_lines(boxes, y_tolerance=y_tolerance)
    lines = [" ".join(b.text for b in line) for line in grouped if line]
    return _extract_from_lines(lines)


def extract_receipt_from_text(text: str) -> Dict[str, Any]:
    """Fallback receipt extractor when only plain text is available."""
    if not text:
        return empty_receipt_schema()
    return _extract_from_lines(text.splitlines())


def extract_fields(
    text: str,
    patterns: Optional[Mapping[str, str]] = None,
) -> Dict[str, Optional[str]]:
    """Extract simple regex key-value fields (kept for generic document compatibility)."""
    active_patterns = patterns if patterns is not None else DEFAULT_FIELD_PATTERNS
    extracted: Dict[str, Optional[str]] = {}
    if not text:
        return {key: None for key in active_patterns}

    for field_name, pattern in active_patterns.items():
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = re.sub(r"\s+", " ", match.group(1)).strip(" :;-|")
            extracted[field_name] = value if value else None
        else:
            extracted[field_name] = None
    return extracted
