"""Shared number/date/time parsing helpers for international receipt formats.

Beginner-friendly and dependency-free: plain regex + ``datetime.strptime``.

Why this module exists
----------------------
Receipts from different countries group digits differently:

- international / US:      ``152,000.00``
- Indian grouping:         ``1,52,000.00``
- European (dot thousands,
  comma decimal):          ``152.000,00``
- Indonesian dot thousands: ``152.000``  (or comma grouped ``152,000``)

A single ``replace(',', '')`` breaks the European case, so every money token
is normalised by *inspecting the separators in the token itself* instead of
guessing a locale.  The original OCR string is always kept by the caller;
these helpers only produce a normalised numeric value.
"""

from __future__ import annotations

import re
from datetime import datetime, time

# A candidate money token: optional currency marker, digits with '.'/','/space
# separators, optional decimal part.  Kept conservative on purpose: a bare
# 4-digit year or a short code must never be swallowed as money.
MONEY_TOKEN_RE = re.compile(
    r"(?P<neg>-)?\s*(?P<cur>₹|Rs\.?|INR|USD|EUR|GBP|CNY|AED|SGD|MYR|IDR|[$€£])?\s*"
    r"(?P<num>\d{1,3}(?:[.,\s]\d{3})+(?:[.,]\d{1,2})?|\d{1,6}(?:[.,]\d{1,2})?)"
    r"(?![\d.,])",
    re.IGNORECASE,
)

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}

# Day + month-name + year, allowing the glued OCR form "13November2024" as
# well as separated forms.  Alternatives are ordered longest-first so a full
# month name wins over its 3-letter prefix.
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_ORDINAL = r"(?:st|nd|rd|th)?"
DATE_TEXTUAL_RE = re.compile(
    rf"(?P<day>\d{{1,2}}){_ORDINAL}\s*[.\-/\s]*"
    rf"(?P<month>{_MONTH_ALT})\.?(?![A-Za-z])\s*[.,'\s\-]*"
    rf"(?P<year>20\d{{2}}|19\d{{2}}|\d{{2}})",
    re.IGNORECASE,
)
DATE_MONTH_FIRST_RE = re.compile(
    rf"(?P<month>{_MONTH_ALT})\.?\s+(?P<day>\d{{1,2}}){_ORDINAL}\s*[.,'\s\-]*"
    rf"(?P<year>20\d{{2}}|19\d{{2}}|\d{{2}})",
    re.IGNORECASE,
)
# Numeric dates: 13/11/2022, 13-11-2022, 13.11.2022, 2022-11-13, 2022/11/13.
# Interpretation: ISO order when the year comes first; otherwise day-first
# (see ``parse_receipt_date`` for the documented ambiguity policy).
DATE_NUMERIC_RE = re.compile(
    r"(?P<a>\d{1,4})[/.\-](?P<b>\d{1,2})[/.\-](?P<c>\d{1,4})(?![\d/.\-])"
)
TIME_RE = re.compile(
    r"(?P<hour>\d{1,2}):(?P<min>\d{2})(?::(?P<sec>\d{2}))?\s*"
    r"(?P<ampm>[AaPp]\.?[Mm]\.?)?"
)


def _expand_year(year: str) -> int:
    y = int(year)
    if y < 100:
        # Two-digit years: 00-69 -> 2000-2069, 70-99 -> 1970-1999 (POSIX rule).
        y += 2000 if y < 70 else 1900
    return y


def normalise_number(token: str) -> float | None:
    """Convert a printed amount token to a float, separator-agnostically.

    Rules (applied to the token only, never to the whole document):

    * both separators present -> the *last* one is the decimal separator
      (``152,000.00`` and ``152.000,00`` both become 152000.0);
    * a single separator followed by 1-2 digits is a decimal separator
      (``34,50`` -> 34.5), while a 3-digit tail after a 1-3 digit head is a
      thousands group (``152,000`` -> 152000);
    * repeated separators are thousands groups (``1,52,000`` -> 152000);
    * spaces inside a number are thousands groups (``30 000`` -> 30000).
    """
    raw = str(token).strip().strip(" /-")
    if not raw:
        return None
    negative = raw.startswith("-")
    raw = raw.lstrip("-").replace(" ", "")
    if not re.fullmatch(r"[\d.,]+", raw) or not any(ch.isdigit() for ch in raw):
        return None

    has_dot, has_comma = "." in raw, "," in raw
    try:
        if has_dot and has_comma:
            if raw.rfind(".") > raw.rfind(","):
                value = float(raw.replace(",", ""))
            else:
                value = float(raw.replace(".", "").replace(",", "."))
        elif has_dot or has_comma:
            sep = "." if has_dot else ","
            parts = raw.split(sep)
            if len(parts) > 2:
                # Repeated separator -> thousands groups.  Only treat the last
                # group as a decimal when it is 1-2 digits long ("1.052.000"
                # -> 1052000, but "1,234,567.89" keeps its ".89").
                if len(parts[-1]) == 3:
                    value = float("".join(parts))
                else:
                    value = float("".join(parts[:-1]) + "." + parts[-1])
            elif len(parts[1]) == 3 and 1 <= len(parts[0]) <= 3:
                value = float(parts[0] + parts[1])
            else:
                value = float(raw.replace(sep, "."))
        else:
            value = float(raw)
    except ValueError:
        return None
    return -value if negative else value


def parse_money_token(token: str) -> float | None:
    """Normalise a money token and round to 2 decimal places."""
    value = normalise_number(token)
    return round(value, 2) if value is not None else None


def find_money_tokens(text: str) -> list[tuple[int, str, float]]:
    """Return ``(start, raw, value)`` for every plausible money token in *text*."""
    out: list[tuple[int, str, float]] = []
    for match in MONEY_TOKEN_RE.finditer(text or ""):
        raw = match.group("num")
        value = normalise_number(raw)
        if value is None:
            continue
        out.append((match.start(), raw, value))
    return out


def parse_receipt_date(
    text: str,
    *,
    assume_day_first: bool = True,
) -> datetime | None:
    """Parse every supported receipt date format, or return ``None``.

    Supported: ``13 November 2022``, ``13November 2022``, ``13-Nov-2022``,
    ``13/11/2022``, ``2022-11-13``, ``November 13, 2022``.

    Ambiguity policy (documented, deterministic): when a day and a month are
    both <= 12, the day-first reading is used (``13/11/2022`` = 13 Nov),
    which matches most non-US receipts.  ISO ``YYYY-MM-DD`` is never
    ambiguous.  ``assume_day_first=False`` flips the numeric reading to
    month-first for documents known to be US style.
    """
    if not text:
        return None
    s = re.sub(r"\s+", " ", str(text)).strip()

    for pattern in (DATE_TEXTUAL_RE, DATE_MONTH_FIRST_RE):
        m = pattern.search(s)
        if m:
            month = _MONTHS.get(m.group("month").lower().rstrip("."))
            if month is None:
                continue
            try:
                return datetime(_expand_year(m.group("year")), month, int(m.group("day")))
            except ValueError:
                return None  # structurally matched but not a real calendar date

    # Compact month-day-year like "Aug21-16" or "Aug21/2016"
    m_cmp = re.search(
        r"\b(?P<month>jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s*(?P<day>\d{1,2})\s*[-/,\s']+\s*(?P<year>\d{2,4})\b",
        s,
        re.I,
    )
    if m_cmp:
        month = _MONTHS.get(m_cmp.group("month").lower().rstrip("."))
        if month is not None:
            try:
                return datetime(_expand_year(m_cmp.group("year")), month, int(m_cmp.group("day")))
            except ValueError:
                return None

    m = DATE_NUMERIC_RE.search(s)
    if m:
        a, b, c = int(m.group("a")), int(m.group("b")), int(m.group("c"))
        try:
            if a >= 1000 or c >= 1000:
                year_first = a >= 1000
                year = a if year_first else c
                other1, other2 = (b, c) if year_first else (a, b)
            else:
                year_first = False
                year = _expand_year(m.group("c"))
                other1, other2 = a, b
            if year_first:
                month, day = other1, other2
            elif other1 > 12:
                day, month = other1, other2
            elif other2 > 12:
                month, day = other1, other2
            elif assume_day_first:
                day, month = other1, other2
            else:
                month, day = other1, other2
            return datetime(year, month, day)
        except ValueError:
            return None
    return None


def normalise_date(text: str) -> str | None:
    """Return the ISO ``YYYY-MM-DD`` form of a receipt date, or ``None``."""
    dt = parse_receipt_date(text)
    return dt.date().isoformat() if dt else None


def parse_receipt_time(text: str) -> time | None:
    """Parse ``10:26``, ``10:26:06``, ``10:26 AM`` or ``10:26 PM``."""
    if not text:
        return None
    m = TIME_RE.search(str(text))
    if not m:
        return None
    hour = int(m.group("hour"))
    minute = int(m.group("min"))
    second = int(m.group("sec") or 0)
    ampm = (m.group("ampm") or "").replace(".", "").lower()
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59 or second > 59:
        return None
    return time(hour, minute, second)


def normalise_time(text: str) -> str | None:
    """Return a 24-hour ``HH:MM[:SS]`` string, or ``None``."""
    t = parse_receipt_time(text)
    if t is None:
        return None
    return t.strftime("%H:%M:%S") if t.second else t.strftime("%H:%M")
