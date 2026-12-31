"""Modular rule-based extraction for receipt images and fee receipt PDFs.

Every missing field is returned as `None` with an explicit reason in `null_reasons`
(never invented or guessed silently).
"""

from __future__ import annotations

import re
from typing import Any

from .formats import normalise_number
from .schemas import TextLine

RECEIPT_FIELDS = [
    "store_name",
    "store_address",
    "phone",
    "date",
    "time",
    "server",
    "table",
    "subtotal",
    "discount",
    "tax",
    "total",
]
MONEY_FIELDS = ("subtotal", "discount", "tax", "total")

PRICE_RE = re.compile(
    r"(?:R\s*(\d{1,3}(?:\s\d{3})+[.,]\s?\d{2})|[$€£R]?\s*((?:\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d{1,3}(?:,\d{3})+\.\d{1,2}|\d{1,7})[.,]\s?\d{2})(?!\d))"
)
_PRICE_RE_LEGACY = re.compile(
    r"(?:R\s*(\d{1,3}(?:\s\d{3})+[.,]\s?\d{2})|[$€£R]?\s*((?:\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d{1,3}(?:,\d{3})+\.\d{1,2}|\d{1,7})[.,]\s?\d{2}))(?!\d)"
)
# Separate pattern for grouped whole-number prices such as 34,546, 152,000, or 30.000.
# Keeping this separate avoids treating SKUs, quantities and years as prices.
GROUPED_WHOLE_PRICE_RE = re.compile(r"(?<![\d/])(?:[$€£R]\s*)?(\d{1,3}(?:[.,]\d{3})+)(?![.,]\d)(?!\d)")

# European grouped amount with a decimal comma and NO other dot ("152.000,00"
# after the European rewrite becomes "152000.00", which PRICE_RE already
# handles) plus the plain "152.000" thousands form.  Kept separate so the
# decimal-price pattern never has to guess separator roles.
EU_PRICE_RE = re.compile(r"(?<![\d.,])(?:[$€£₹R]\s*)?(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{2})?)(?![\d.,])")

# Whole-number price at the end of a line ("Pizza 400", "$1,250 total").
WHOLE_PRICE_RE = re.compile(r"(?<![\d.,/])(?:[$€£₹R]\s*)?(\d{2,7})\s*$")
WHOLE_PRICE_MIN = 50.0
_WHOLE_PRICE_GUARD_RE = re.compile(
    r"\b(?:date|time|order|inv|ref|trans|reg|tel|phone|total|subtotal|tax|qty|"
    r"table|tbl|check|chk|no|number|id|year|page|guest|pax|bill|receipt)\b",
    re.I,
)
SIGNED_PRICE_RE = re.compile(r"(-\s*[$€£]?\s*\d{1,7}[.,]\s?\d{2}|[$€£]?\s*\d{1,7}[.,]\s?\d{2}\s*-)(?!\d)")
COLON_PRICE_RE = re.compile(r"(\d{1,4}):(\d{2})\s*$")
DISCOUNT_RE = re.compile(r"\b(discount|disc\.?|coupon|promo|rebate|voucher|savings)\b", re.I)
SUMMARY_RE = re.compile(
    r"(\b(?:su[a-z]?\s*-?\s*[tyl]ota[l!17i]|total|amount\s*due|a[mn]t\s*due|balance\s*due|balancr\s*due|grand\s*total|net\s*amount|cash|change|tender|payment)\b"
    r"|total\s*a[a-z]{0,3}ount|gr[oc][il]?ss\s*a[a-z]{0,3}ount|vat\s*amount|"
    r"^\s*items?\s*[:#]?\s*\d+\b|^\s*amount\s*[:#])",
    re.I,
)
TAX_RE = re.compile(
    r"(sales\s*tax|food\s*tax|alcohol\s*tax|total\s*tax|tax\s*total|tax\s*\d\s*amt|li[qy]uor\s*sales\s*tax|[0o]utput\s*tax|taxable\s*@"
    r"|\btax(?:es|\d)?\b|\bhst\b|\b(?:c|s|i|ut)?gst\b|gst\s*payable|includes\s*gst|\bcess\b|\bst\s*\d+(?:\.\d+)?\s*%|\bvat[a-z]*|vat\s*amount|\b[go]s[t1]\s*\d|\biet\b|\bpb[il1]\s*\d*\s*%?|service\s*tax)",
    re.I,
)
BIZ_RE = re.compile(
    r"\b(restaurant|cafe|coffee|pizza|bakery|grill|kitchen|diner|hotel|market|foods|deli|bistro|"
    r"sushi|burger|lounge|pub)\b",
    re.I,
)
BIZ_WORD_RE = re.compile(
    r"(restaurant|cafe|coffee|pizza|bakery|grill|kitchen|diner|hotel|market|foods|deli|bistro|"
    r"sushi|burger|lounge|pub)",
    re.I,
)
_STOP_LINE_RE = re.compile(
    r"\b(tel|phone|fax|order\s*(number|no|#)|register|check|chk|table|tbl|server|cashier|"
    r"served\s*by|term|trans|pos|email|www|receipt|invoice|date|time|tax|subtotal|total|tender|card)\b",
    re.I,
)
_CAMEL_RE = re.compile(r"(?<=[a-z]{2})(?=[A-Z])")
_ACRONYM_WORD_RE = re.compile(r"(?<=[A-Z]{2})(?=[A-Z][a-z]{2,})")
_URL_EMAIL_RE = re.compile(r"(?:https?://|www\.|@|\.(?:com|net|org|edu|gov|in|au|uk|co)\b)", re.I)

_ADDR_GLUED_BEFORE_RE = re.compile(
    r"(?<=[A-Za-z])(STREET|ROAD|AVENUE|BOULEVARD|DRIVE|LANE|HIGHWAY|PARKWAY|BLVD|AVE|HWY|PKWY|"
    r"UNIT|SUITE|CITY|MALL|PARK|PLAZA|CENTER|CENTRE|BRANCH|DISTRICT)(?!(?-i:[a-z]))",
    re.I,
)
_STORE_GLUED_BEFORE_RE = re.compile(
    r"(?<=[A-Za-z])(RESTAURANT|BAKESHOP|BAKERY|COFFEE|CAFE|PIZZA|EXPRESS|LUBE|HOUSE|HOTEL|"
    r"GRILL|MARKET|FOODS|STORE|(?<!BAKE)SHOP|MART|CENTER|CENTRE|DELI|BISTRO|SUSHI|BURGER|LOUNGE|INC|LTD|LLC|PVT)(?!(?-i:[a-z]))",
    re.I,
)


def unglue(line: str) -> str:
    """Split OCR-glued camelCase tokens without spaces ('BombayBluesRestaurant' -> 'Bombay Blues Restaurant')."""
    s = line.strip()
    return _CAMEL_RE.sub(" ", s) if _CAMEL_RE.search(s) else s


def normalize_spacing(text: str | None, *, mode: str = "general") -> str | None:
    """Restore missing spaces in OCR-glued addresses, names, items, and institutional headers.

    Preserves decimal numbers, thousands-separated numbers, URLs/emails, dotted acronyms
    (e.g. 'M.B.A.', 'P.G.'), and ordinal numbers (e.g. '3rd', '4th').
    """
    if text is None:
        return None
    s = re.sub(r"\s+", " ", str(text)).strip()
    if not s or _URL_EMAIL_RE.search(s):
        return s

    # Collapse spaced-out single-letter runs of 4+ uppercase letters (e.g. "D O L A R I A" -> "DOLARIA").
    s = re.sub(r"\b(?:[A-Z]\s+){3,}[A-Z]\b", lambda m: m.group(0).replace(" ", ""), s)

    # Split day-number glued to month name (e.g. "13November" -> "13 November").
    s = re.sub(
        r"\b(\d{1,2})((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*)\b",
        r"\1 \2",
        s,
        flags=re.I,
    )

    # Punctuation boundaries (safe for numbers like 4,330.00 and decimals like 1.25).
    s = re.sub(r"(?<=[A-Za-z]),(?=[A-Za-z0-9(])", ", ", s)
    s = re.sub(r"(?<=\d),(?=[A-Za-z(])", ", ", s)
    s = re.sub(r"(?<=\d),(?=\d{5}\b)", ", ", s)
    s = re.sub(r"(?<=[A-Za-z]{2})\.(?=[A-Z][a-z]{2,})", ". ", s)
    s = re.sub(r"(?<=\b[A-Z])\.(?=[A-Z][a-z]{2,})", ". ", s)
    s = re.sub(r"(?<=[A-Za-z]{2})\.(?=[A-Z]{2,}\b)", ". ", s)
    s = re.sub(r"(?<=\.[A-Za-z]\.)(?=[A-Za-z]{2,})", " ", s)
    s = re.sub(r"(?<=[A-Za-z])\(", " (", s)
    s = re.sub(r"(?<=[A-Za-z])&(?=[A-Za-z])", " & ", s)

    # CamelCase and acronym-to-word transitions.
    s = _CAMEL_RE.sub(" ", s)
    s = _ACRONYM_WORD_RE.sub(" ", s)

    if mode == "address":
        # Split leading street number from compass direction or street name (skip ordinals like 3rd/4th and leading OCR '0').
        s = re.sub(r"(?:^|(?<=, ))([1-9]\d{0,4})([NSEW]\.)(?=[A-Za-z])", r"\1 \2 ", s)
        s = re.sub(r"(?:^|(?<=, ))([1-9]\d{0,4})([NSEW]\.)(?=\s|$)", r"\1 \2", s)
        s = re.sub(r"(?:^|(?<=, ))([1-9]\d{0,4})(?!(?:st|nd|rd|th)\b)([A-Za-z]{4,})", r"\1 \2", s, flags=re.I)
        s = re.sub(r"(?<![A-Za-z])([NSEW])(?=[A-Z][a-z]{2,})", r"\1 ", s)
        # Split state/country code glued to 5-digit ZIP code.
        s = re.sub(r"(?<=[A-Za-z]{2})(\d{5})(?!\d)", r" \1", s)
        # Split glued uppercase street/branch suffixes (e.g. 'FRANKLINAVE.' -> 'FRANKLIN AVE.', 'SMMALL' -> 'SM MALL').
        s = _ADDR_GLUED_BEFORE_RE.sub(r" \1", s)
        # Keep unit/suite keyword separated from trailing code (e.g. 'UNIT103' -> 'UNIT 103').
        s = re.sub(r"\b(UNIT|SUITE|STE|APT|BOX)(\d{1,5})\b", r"\1 \2", s, flags=re.I)
    elif mode == "store":
        s = _STORE_GLUED_BEFORE_RE.sub(r" \1", s)
    elif mode == "item":
        # Separate word glued to trailing pack/weight/volume unit (e.g. 'FreshFish250g' -> 'Fresh Fish 250g').
        s = re.sub(
            r"(?<=[A-Za-z])(\d{1,4}\s?(?:g|gm|gms|kg|ml|cl|oz|lb|ltr?|pk|pcs?))\b",
            r" \1",
            s,
            flags=re.I,
        )
    elif mode == "fee":
        s = _normalize_fee_item_spacing(s)

    return re.sub(r"\s+", " ", s).strip()
DATE_RES = [
    re.compile(r"(?<!\d)((?:20\d{2}|19\d{2})[/\-]\d{1,2}[/\-]\d{1,2})(?!\d)"),
    re.compile(r"(?<!\d)(\d{1,2}[/\-]\d{1,2}[/\-](?:20\d{2}|19\d{2}|\d{2}))"),
    re.compile(r"(?<!\d)((?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|1[0-2])\.(?:20\d{2}|19\d{2}))(?!\d)"),
    re.compile(
        r"(?:^|[^A-Za-z])((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s.\-]*\d{1,2}[,'\u2032\u2019 .\-]+(?:20\d{2}|19\d{2}|(?<!\.)\d{2}))(?:(?!\d)|(?=\d{1,2}:\d{2}))",
        re.I,
    ),
    re.compile(
        r"(?<!\d)(\d{1,2}[\s.\-/]*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[,'\u2032\u2019 ./\-]*(?:20\d{2}|19\d{2}|\d{2}))(?:(?!\d)|(?=\d{1,2}:\d{2}))",
        re.I,
    ),
    re.compile(r"(\d{2}/\d{2}/\d{2})(?=\d{2}:\d{2}\s*[AaPp][Mm]\b)"),
    re.compile(r"((?:Jan|Feb|Mar|Apr|May|Jun|Ju[l1]|Aug|Sep|Oct|Nov|Dec)\s*\d{2}\s*['\u2019\u2032°]?\s*\d{2})(?=\d{2}:\d{2})", re.I),
]
TIME_RE = re.compile(r"((?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s?[AaPp]\.?[Mm]\b\.?)?)")
PHONE_RE = re.compile(
    r"(?:\(\+?\d{1,4}\)\s*\d{1,4}[\s.\-]\d{3,4}(?:[\s.\-]?\d{2,4})?"
    r"|\+\d{1,3}[\s.\-]\d{2,4}[\s.\-]\d{3,4}(?:[\s.\-]?\d{2,4})?"
    r"|\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]\d{4}"
    r"|\b\d{2,3}[\s.\-]\d{6,8}\b"
    r"|\b\d{3,4}[\s.\-]\d{2,4}[\s.\-]\d{3,4}(?:[\s.\-]\d{2,3})?"
    r"|\b0\d{9,10}\b"
    r"|\(\d{3}\)\s*[A-Z0]{3}[\- ][A-Z0]{4,5}"
    r"|\b\d{8}\b)"
)
TEL_LABEL_RE = re.compile(r"\b(tel|telephone|phone|fax|ph)\s*[:#]?\s*", re.I)
PHONE_SKIP_RE = re.compile(
    r"\b(id|trans|order|check|chk|inv|ref|pos|card|permit|licen|accr|tin|abn|auth|acct|docket|seq)\b",
    re.I,
)
ADDRESS_RE = re.compile(
    r"\d.*(street|road|avenue|ave\b|bi?vd|boulevard|drive|lane|highway|hwy|pkwy|parkway|way\b|st\.?\b|rd\.?\b|ct\.?\b|ln\.?\b|pl\.?\b|dr\.?\b|unit\b|ste\b|suite\b)"
    r"|\b(suite|ste|unit|apt|floor|flr|bldg|building|po\s*box|p\.o\.\s*box|box)\s*[#\-]?\s*[A-Za-z0-9\-]+"
    r"|\bnear\s+[a-z]+|\b(?:mall\s+of|dubai\s+mall|concourse|shopping\s+centre|green\s+park)\b"
    r"|\b(street|avenue|boulevard|highway|parkway|road|blvd|ave|hwy|pkwy|clover\s*way)\b"
    r"|[a-z]{3,}[,.]\s?[A-Z]{2}\b"
    r"|\b[A-Z]{2}\.?\s?\d{5}\b"
    r"|\b(?:NSW|VIC|QLD|WA|SA|TAS|ACT|NT)[,.\s]+\d{4}\b"
    r"|\b[A-Z][a-z]{2,10}\.?\s?\d{5}\b"
    r"|^\s*[A-Za-z][A-Za-z.'\-]{2,24}\s+(?:st|street|ave|av|avenue|rd|road|blvd|boulevard|dr|drive|sq|square|centre|center)\.?\s*$"
    r"|\b[A-Z]\d[A-Z]\s?\d[A-Z]\d\b"
    r"|\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b"
    r"|(?<=\s)#\s?[A-Z]?\d+\-\d+"
    r"|^\s*\d{1,5}\s+[A-Za-z][A-Za-z0-9.'\-]{2,15}\b"
    r"|^\s*\d{1,5}[A-Z0-9.\-' ]*?#\d{1,5}\s*$"
    r"|^\s*[A-Za-z0-9][A-Za-z0-9.'\- ]{2,24}\s+(?:st|street|ave|aye|av|avenue|rd|road|blvd|boulevard|dr|drive|way|ln|lane|pkwy|hwy|sq|square|centre|center)\.?\s*$"
    r"|^\s*\d{1,5}(?:\-\d{1,4})?\s+(?:[NSEW]\.?\s+\d|[A-Za-z0-9]+\s+(?:st|rd|ave|blvd|dr|ln|ct|way|road|street|drive|park|plaza|mall|centre|center|sq|square|hwy)\b)",
    re.I,
)
SERVER_RE = re.compile(
    r"(?:\b(?:your\s+server\s+was|server\s+was|server|served\s*by|cashier|svr|staff|waiter|waitress|operator|attendant|clerk)\s*[:#\-.]?|\b(?:emp(?:loyee)?|op)\s*[:#\-])"
    r"\s*(?:\d{2,6}\s*/\s*)?"
    r"([A-Za-z][A-Za-z0-9 .'-]{1,24}?)"
    r"(?=\s{2,}|\s+(?:\d|date|time|table|tbl|chk|check|order|pos|reg|term|trans|gst|vat|id|tel|phone|pax|station|stat|trx|trn|guest|#)\b|$)",
    re.I,
)
LEADING_NAME_ROLE_RE = re.compile(
    r"^([A-Z][A-Za-z .']{2,20}?)\s+(?:svr|server|srv|waiter|cashier|staff)[A-Za-z]*(?!\s*(?:for|to|about|in|on|with|your)\b)", re.I
)
TABLE_RE = re.compile(
    r"\b(?:table|tabel|tabs?|tab[a-z0-9#]{1,2}|tbl|tb[1l]|t[0o]1|t\.?\s*no|booth)"
    r"(?:no\.?|num(?:ber)?)?"
    r"[.:/#\-\s]{0,4}"
    r"(inside\s+\d{1,4}|[A-Za-z]?\d[\d/.\-]{0,7})",
    re.I,
)
NUM_SERVER_RE = re.compile(
    r"\b(?:srv|server|waiter|cashier|operator|clerk)\s*(?:no\.?|#)?\s*[:#\-]?\s*(\d{1,4})(?=\s|$)",
    re.I,
)
NAME_BEFORE_TABLE_RE = re.compile(
    r"^([A-Za-z1|][A-Za-z0-9.'\-]{2,15}\s+[A-Za-z][A-Za-z.'\-]{1,10})\s+(?:table|tabel|tbl|tb[1l]|check|chk|guest|ticket|order)\b",
    re.I,
)
ROLE_WAS_RE = re.compile(
    r"\b(?:server|cashier|waiter|staff|clerk|operator)(?:\s+\w+){0,3}\s+was\s+([A-Za-z][A-Za-z.\-]{2,18})\s*$",
    re.I,
)
SERVER_NAME_RE = re.compile(
    r"\b(?:server|cashier|svr|waiter|operator|clerk|staff)\s*[:#\-]\s*"
    r"([A-Za-z][A-Za-z0-9.'\-]{1,18}(?:\s+[A-Z]\.?)?)",
    re.I,
)
SERVER_INITIAL_RE = re.compile(
    r"^([A-Z][A-Za-z.'\-]{2,14})\s+([A-Z])\.?\s*(?:svr|srv|server|waiter|cashier|staff|op|wait)[a-z]*\b",
    re.I,
)
GENERIC_TOKENS = {"CUSTOMER", "RECEIPT", "COPY", "THANKS", "GUEST", "STAFF", "TERMS", "NOTICE", "INVOICE", "REGISTER", "STORE", "SHOP", "TOTAL", "SUBTOTAL", "ITEMS", "RETAIL"}
IMPERATIVE_WORDS = {"ASK", "CALL", "SCAN", "VISIT", "THANK", "THAK", "PLEASE", "SEE", "NOTE", "TELL", "WATCH", "DOWNLOAD", "USE", "GET"}
ROLE_TYPOS = {"coshler": "Cashier", "cashler": "Cashier", "cashlier": "Cashier", "cachier": "Cashier"}
EMBEDDED_ROLE_RE = re.compile(r"\b([A-Za-z0-9]{0,9}(?:cashier|cashler|cashlier|cachier)[A-Za-z0-9]{0,9})\b", re.I)


def _fix_european_amounts(text: str) -> str:
    """Rewrite European decimal-comma tokens ("152.000,00") to dot form.

    Only tokens whose *last* separator is a comma preceded by a dot are
    rewritten, so US/Indian tokens ("152,000.00", "1,52,000.00") are
    untouched.  Also repairs OCR letter-for-digit confusions inside amounts.
    """
    norm = re.sub(r"(?<=\$)O(?=\s*\.)", "0", text or "")
    norm = re.sub(r"\bO(?=\.\s?\d{2})", "0", norm)

    def _rewrite(m: "re.Match[str]") -> str:
        token = m.group(0)
        if "," in token and "." in token and token.rfind(",") > token.rfind("."):
            return token.replace(".", "").replace(",", ".")
        return token

    return re.sub(r"\d[\d.,]*\d", _rewrite, norm)


def find_all_prices(text: str) -> list[float]:
    norm = _fix_european_amounts(text)
    norm = re.sub(r"\bO(?=\.\s?\d{2})", "0", norm)
    # Repair OCR-split decimals such as '25 .20' -> '25.20', currency '$97-71' -> '$97.71', and 'S1.20' -> '$1.20'.
    norm = re.sub(r"([$€£]\d{1,5})-(\d{2})\b", r"\1.\2", norm)
    norm = re.sub(r"(?:^|(?<=\s))[Ss](?=\d{1,4}[.,]\d{2}\b)", "$", norm)
    norm = re.sub(r"(?<![\d.,])(\d{1,7})\s+([.,])(\d{2})(?!\d)", r"\1\2\3", norm)

    out: list[tuple[int, float]] = []
    occupied: list[tuple[int, int]] = []
    for match in PRICE_RE.finditer(norm):
        raw = match.group(1) or match.group(2)
        # Shared normaliser handles US / Indian / European separators correctly
        # (e.g. "152.000,00" and "1,52,000.00" both become 152000.0).
        value = normalise_number(re.sub(r"\s+", "", raw))
        if value is not None:
            out.append((match.start(), round(value, 2)))
            occupied.append((match.start(), match.end()))

    # Add grouped whole-number amounts only when they do not overlap decimal matches.
    for match in GROUPED_WHOLE_PRICE_RE.finditer(norm):
        if any(match.start() < end and match.end() > start for start, end in occupied):
            continue
        value = normalise_number(match.group(1))
        if value is not None:
            out.append((match.start(), float(value)))
            occupied.append((match.start(), match.end()))

    # European grouped amounts ("152.000,00" already rewritten above, plus
    # plain "152.000" thousands).  EU_PRICE_RE covers the remaining forms.
    for match in EU_PRICE_RE.finditer(norm):
        if any(match.start() < end and match.end() > start for start, end in occupied):
            continue
        value = normalise_number(match.group(1))
        if value is not None:
            out.append((match.start(), float(value)))
            occupied.append((match.start(), match.end()))

    return [value for _, value in sorted(out, key=lambda pair: pair[0])]


def find_price(text: str, allow_colon: bool = False) -> float | None:
    matches = find_all_prices(text)
    if matches:
        return matches[-1]
    if allow_colon and not re.search(r"\b(am|pm)\b", text, re.I):
        m = COLON_PRICE_RE.search(text)
        if m and int(m.group(1)) <= 999:
            return round(float(f"{m.group(1)}.{m.group(2)}"), 2)
    return None


def find_signed_price(text: str) -> float | None:
    m = SIGNED_PRICE_RE.findall(text)
    if m:
        num = re.sub(r"[^0-9.,]", "", m[-1].replace(" ", ""))
        value = normalise_number(num)
        if value is not None:
            return -abs(round(value, 2))
    return find_price(text)


def find_discount(lines: list[str]) -> tuple[float | None, int | None]:
    total_disc = None
    total_idx = None
    parts, idxs = [], []
    for i, line in enumerate(lines):
        low = line.lower()
        is_disc_kw = bool(DISCOUNT_RE.search(low))
        if ("%" in line or "convenience" in low or re.search(r"\d[.,]\d{2}\s*\-\s*T\b", line, re.I)) and not is_disc_kw:
            continue
        sp = find_signed_price(line)
        if sp is None or (sp == 0 and not is_disc_kw):
            continue
        if re.search(r"\b(cash|change|tender|visa|master|card|tax|gst|hst|vat|tip|total\s*amount|subtotal)\b", low) and not is_disc_kw:
            continue
        has_leading_neg = bool(re.search(r"(?:^|\s)\-\s*[$€£]?\s*\d{1,7}[.,]\s?\d{2}", line))
        is_neg = sp < 0 and (has_leading_neg or is_disc_kw)
        if not (is_disc_kw or is_neg):
            continue
        # Ignore bare negative settlement amounts right after a Total line (e.g. "Total 278.88\n-278.88").
        if not is_disc_kw and i > 0 and re.search(r"\bt[0o]t[ae1][1l7]\b", lines[i - 1], re.I):
            continue
        val = abs(sp)
        if is_disc_kw and re.search(r"\b(total|disc\.?\s*card|savings)\b", low):
            total_disc, total_idx = val, i
        else:
            parts.append(val)
            idxs.append(i)
    if total_disc is not None:
        return total_disc, total_idx
    if parts:
        return round(sum(parts), 2), idxs[0]
    return None, None


def find_date(lines: list[str]) -> tuple[str | None, int | None]:
    for i, line in enumerate(lines):
        cleaned = re.sub(r"(?:^|\s)\d{1,2}:\d{2}(?::\d{2})?", " ", line)
        for pattern in DATE_RES:
            m = pattern.search(cleaned)
            if m:
                val = m.group(1).strip()
                # Normalize OCR 'Ju1' -> 'Jul' and degree glyph -> apostrophe for glued MonDD'YY dates.
                val = re.sub(r"^Ju1(?=\s*\d)", "Jul", val, flags=re.I)
                val = val.replace("°", "'")
                return val, i
    return None, None


def find_time(lines: list[str]) -> tuple[str | None, int | None]:
    best: tuple[str | None, int | None] = (None, None)
    for i, line in enumerate(lines):
        for m in TIME_RE.finditer(line):
            val = re.sub(r"(?<=\d)([AaPp]\.?[Mm]\.?)$", r" \1", m.group(1).strip())
            has_ampm = bool(re.search(r"[ap]\.?m", val, re.I))
            has_kw = bool(re.search(r"\btime\b", line, re.I))
            if val in ("0:00", "00:00", "1:00", "01:00") and not (has_ampm or has_kw):
                continue
            if has_kw or has_ampm:
                return val, i
            if best[0] is None:
                best = (val, i)
    return best


def _balance_phone_parens(num: str) -> str:
    """Restore a missing opening '(' when a phone number contains an unmatched area-code ')'."""
    s = num.strip(" #.:-,")
    # Drop unmatched outer wrapper parens (e.g. '((415) 861-0198)' or '(555-1234').
    while s.startswith("(") and s.endswith(")") and s.count("(") == s.count(")"):
        inner = s[1:-1].strip()
        if "(" in inner or ")" in inner:
            s = inner
        else:
            break
    if ")" in s and "(" not in s and re.match(r"^\+?\d{1,4}\)", s):
        s = "(" + s
    elif s.startswith("(") and ")" not in s:
        s = s[1:].strip()
    elif s.endswith(")") and s.count(")") > s.count("("):
        s = s[:-1].strip()
    return s


def find_phone(lines: list[str]) -> tuple[str | None, int | None]:
    for i, raw_line in enumerate(lines):
        line = raw_line.replace("（", "(").replace("）", ")")
        if PHONE_SKIP_RE.search(line) and not TEL_LABEL_RE.search(line):
            continue
        if re.search(r"\b(date|time|subtotal|total|tax)\b", line, re.I) and not TEL_LABEL_RE.search(line):
            continue
        # A labelled phone line keeps its full tail ('Tel:(+971)6. 7681 888').
        m_tel = TEL_LABEL_RE.search(line)
        if m_tel:
            tail = re.split(r"\b(store|branch|fax|tel|reg|abn|date|time|email|sales)\b", line[m_tel.end():], flags=re.I)[0]
            tail = _balance_phone_parens(tail)
            digits = re.sub(r"\D", "", tail)
            if 7 <= len(digits) <= 13 and re.fullmatch(r"[\d\s().+\-]{7,}", tail):
                return tail, i
        m = PHONE_RE.search(line)
        if m:
            num = _balance_phone_parens(m.group(0))
            digits = re.sub(r"\D", "", num)
            is_vanity = bool(re.fullmatch(r"\(\d{3}\)\s*[A-Z0]{3}[\- ][A-Z0]{4,5}", num, re.I))
            if not is_vanity and (re.fullmatch(r"[^\d]*\d{1,7}[.,]\s?\d{2}", num) or re.search(r"\d+[.,]\d{2}\s+\d+[.,]\d{2}", num) or not (7 <= len(digits) <= 13)):
                continue
            if not is_vanity and len(digits) == 8 and not TEL_LABEL_RE.search(line):
                continue
            return num, i
    return None, None


_ADDR_STOP_RE = re.compile(
    r"\b(siret|siren|tva|naf|nif|cif|rcs|vat|gst|gstin|abn|acn|cin|tin|fssai|"
    r"welcome|thank|thanks|copy|guest|member|merchant|customer|served|couvert|covers?|pax)\b",
    re.I,
)


def find_store_address(lines: list[str]) -> tuple[str | None, int | None]:
    parts, idxs = [], []

    def is_locality(text: str) -> bool:
        return bool(
            re.fullmatch(r"(?:[A-Za-z]|#\s*[A-Z0-9\-]+|\d{1,6}\s*[A-Za-z])[A-Za-z0-9.,'\- #]{1,38}", text)
            and re.search(r"[A-Za-z]{2}[A-Za-z0-9.,'\- ]*[A-Za-z]", text)
            and not _ADDR_STOP_RE.search(text)
        )

    for i, line in enumerate(lines[:10]):
        ung = unglue(line)
        is_biz = bool(BIZ_RE.search(ung) and not re.match(r"^\s*\d{1,5}\s+", ung))
        has_price = find_price(line) is not None
        matched = (
            (ADDRESS_RE.search(line) or ADDRESS_RE.search(ung))
            and not is_biz
            and not has_price
            and not _STOP_LINE_RE.search(line)
            and not _ADDR_STOP_RE.search(line)
            and not (ung.isupper() and re.search(r"\b(qty|price|total|item|desc|amount|tax|date|time)\b", ung))
        )
        if matched:
            if re.fullmatch(r"\d{2,6}\s+[A-Z0-9]{3,}", ung):
                continue  # staff header such as '10100 THOMASD', not an address
            parts.append(line.strip())
            idxs.append(i)
        elif (
            parts
            and len(parts) < 4
            and ung
            and not is_biz
            and not has_price
            and not _STOP_LINE_RE.search(line)
            and find_date([line])[0] is None
            and not TIME_RE.search(line)
            and is_locality(ung)
            and len(ung.split()) <= 6
        ):
            # Locality continuation line directly below the street line (postal / city / state / country).
            parts.append(re.sub(r"^(\d{4,6})([A-Za-z]{2,})", r"\1 \2", ung))
        elif parts:
            break

    merged: list[str] = []
    for part in parts:
        norm = re.sub(r"[^a-z0-9]", "", part.lower())
        if merged:
            prev = re.sub(r"[^a-z0-9]", "", merged[-1].lower())
            if prev and norm and (prev in norm or norm in prev):
                if len(norm) > len(prev):
                    merged[-1] = part  # keep the more detailed re-print
                continue
        merged.append(part)
    if not merged:
        # Fallback for receipts carrying "<locality / branch> - TEL: <phone>" on a header line
        # (e.g., "POTAMOS LIOPETRIOY - TEL: 99658243", "CITY BRANCH | Phone: ...").
        for i, line in enumerate(lines[1:6], start=1):
            m_pre = re.match(
                r"^(.+?)\s*[\-|•·,/]\s*(?:tel|telephone|phone|ph)\b",
                line.strip(),
                re.I,
            )
            if not m_pre:
                continue
            cand = m_pre.group(1).strip(" ,.-|:/•·")
            ung_c = unglue(cand)
            alnum_c = sum(ch.isalnum() for ch in cand)
            alpha_c = sum(ch.isalpha() for ch in cand)
            if (
                alpha_c >= 5
                and find_price(cand) is None
                and find_date([cand])[0] is None
                and not _ADDR_STOP_RE.search(ung_c)
                and not re.search(
                    r"\b(tax|vat|abn|tin|gst|cashier|server|table|tbl|order|check|chk|ticket|receipt|invoice|register|date|time|total|subtotal|amount)\b",
                    ung_c,
                    re.I,
                )
            ):
                # Fix OCR digit-for-letter confusions (0/1/5 -> O/I/S) only in uppercase locality tokens without numbers.
                if (
                    alnum_c > 0
                    and alpha_c / alnum_c >= 0.60
                    and cand == cand.upper()
                    and not re.match(r"^\d", cand)
                    and not re.search(r"\b\d+\b", cand)
                ):
                    cand = cand.translate(str.maketrans("015", "OIS"))
                return cand, i
    return (", ".join(merged) or None), (idxs[0] if idxs else None)


def find_table(lines: list[str]) -> tuple[str | None, int | None]:
    label_only_re = re.compile(r"\b(?:table|tbl|t\.?\s*no|booth)\s*(?:no\.?|num(?:ber)?|#)?\s*[:#\-]?\s*$", re.I)
    for i, line in enumerate(lines):
        m = TABLE_RE.search(line)
        if m:
            val = m.group(1).strip(" :-#.,")
            if any(c.isdigit() for c in val):
                return val, i
        if label_only_re.search(line.strip()) and i + 1 < len(lines):
            m_next = re.match(r"^([A-Za-z]?\d{1,4}(?:[\-/]\d{1,3})?)(?=\s|$)", lines[i + 1].strip())
            if m_next:
                return m_next.group(1), i + 1
    if any(re.search(r"\bt\.?\s*no\s*:", ln, re.I) for ln in lines):
        for i, ln in enumerate(lines):
            if find_date([ln])[0]:
                continue
            m_ratio = re.match(r"^(\d{1,3})/\d{1,3}\b", ln.strip())
            if m_ratio:
                return m_ratio.group(1), i
    return None, None


def find_server(lines: list[str]) -> tuple[str | None, int | None]:
    """Return the server/cashier name (or numeric server id) with source line evidence."""
    skip = {"by", "name", "id", "no", "number", "receipt", "copy", "cashier", "cashler",
            "server", "statement", "total", "was", "station", "pos", "table", "tbl",
            "check", "guest", "guests", "your", "our", "the", "a", "welcome", "welcame",
            "thank", "today", "please", "served", "invoice", "ask"}
    bad_phrases = ("for details", "your app", "scan the", "thank you", "visit us",
                   "subtotal", "amount", "discount")

    def clean_name(name: str) -> str:
        name = unglue(name.strip(" :-#.,"))
        name = re.sub(r"^(?:was|is)\s+", "", name, flags=re.I)
        name = re.sub(r"\s+", " ", name)
        name = ROLE_TYPOS.get(name.lower(), name)
        # Absorb a trailing single-letter initial that OCR clipped ('Travis M' -> 'Travis M.').
        m_init = re.search(r"\s([A-Za-z])$", name)
        if m_init and len(name.split()) <= 3:
            name = name[: m_init.start()] + " " + m_init.group(1).upper() + "."
        return name

    def usable(name: str) -> bool:
        low_n = name.lower()
        return (
            len(name) >= 2
            and len(name.split()) <= 3
            and low_n not in skip
            and not any(bp in low_n for bp in bad_phrases)
            and not any(name.split()[0].upper().startswith(w) for w in IMPERATIVE_WORDS)
            and name.split()[0].upper() not in GENERIC_TOKENS
            and sum(c.isalpha() for c in name) >= 2
        )

    # 1. Explicit labelled server lines.
    for i, line in enumerate(lines):
        m_num = NUM_SERVER_RE.search(line)
        if m_num:
            return m_num.group(1), i
        m_lead = LEADING_NAME_ROLE_RE.match(line)
        if m_lead:
            cand = clean_name(m_lead.group(1))
            if usable(cand):
                return cand, i
        m = SERVER_RE.search(line)
        if m:
            cand = clean_name(m.group(1))
            if usable(cand):
                return cand, i
        m_srv = SERVER_NAME_RE.search(line)
        if m_srv:
            cand = clean_name(m_srv.group(1))
            if usable(cand) and not BIZ_WORD_RE.search(cand):
                return cand, i
        m_initial = SERVER_INITIAL_RE.search(line) if find_price(line) is None else None
        if m_initial:
            cand = clean_name(f"{m_initial.group(1)} {m_initial.group(2)}.")
            if usable(cand) and not BIZ_WORD_RE.search(cand):
                return cand, i
        m_was = ROLE_WAS_RE.search(line)
        if m_was:
            cand = clean_name(m_was.group(1))
            if usable(cand) and not BIZ_WORD_RE.search(cand):
                return cand, i

    # 2. OCR glued the role word onto the name with no separator ('CashierCoshler', 'WashCashier1').
    for i, line in enumerate(lines[:14]):
        m_embed = EMBEDDED_ROLE_RE.search(line)
        if m_embed and not re.search(r"\b(tel|phone|fax|date|time|total|subtotal)\b", line, re.I):
            token = m_embed.group(1)
            if sum(c.isalpha() for c in token) >= 5:
                m_dup = re.fullmatch(r"(?:cashier|cashler|cashlier|cachier)(.+)", token, re.I)
                if m_dup and (m_dup.group(1).lower() in ROLE_TYPOS or m_dup.group(1).lower() == "cashier"):
                    return "Cashier", i
                return ROLE_TYPOS.get(token.lower(), token), i

    # 3. Server printed before the table/check field ('Isabel Don Table:346 Check:8829').
    for i, line in enumerate(lines[:12]):
        m_tbl = NAME_BEFORE_TABLE_RE.match(line.strip())
        if m_tbl:
            raw_cand = re.sub(r"\b[1|](?=[a-z])", "I", m_tbl.group(1))
            raw_cand = re.sub(r"(?<=[a-z])1\b", "l", raw_cand)
            cand = clean_name(raw_cand)
            if usable(cand) and not BIZ_WORD_RE.search(cand):
                return cand, i

    # 4. Header-style server lines: '10100THOMAS.D' -> 'THOMAS D' or '10100 THOMASD'.
    id_name_re = re.compile(r"^\s*\d{3,6}\s*([A-Za-z]{3,15})[.\s]+([A-Za-z])\.?\s*$")
    staff_line_re = re.compile(r"^\s*\d{3,6}\s+([A-Za-z][A-Za-z.'\-]{2,19})\.?\s*$")
    addr_skip = {"street", "road", "ave", "blvd", "drive", "lane", "way", "unit", "suite", "box", "page", "order", "check", "table"}
    for i, line in enumerate(lines[:10]):
        if find_price(line) is not None:
            continue
        m_id = id_name_re.match(line.strip())
        if m_id and m_id.group(1).lower() not in skip and m_id.group(1).lower() not in addr_skip:
            return f"{m_id.group(1)} {m_id.group(2)}", i
        if not re.search("(tbl|tb1|chk|check|table|guest)", " ".join(lines[i:i + 2]), re.I):
            continue
        m_staff = staff_line_re.match(line.strip())
        if m_staff:
            cand = clean_name(m_staff.group(1))
            if cand.lower() not in skip and not BIZ_WORD_RE.search(cand):
                return cand, i
    return None, None


def find_merchant(lines: list[str]) -> tuple[str | None, int | None]:
    skip_starts = (
        "store #", "tel", "phone", "fax", "pos ", "date", "time", "order",
        "check", "chk", "qty", "item", "term ", "term id", "trans", "served by",
        "cashier", "server", "table", "station", "terminal", "guests", "staff:", "tab:", "slip:", "operator:", "cash invoice", "payment mode", "payrent mode", "bill no",
    )
    skip_contains = (
        "welcome", "purchase", "guest check", "thank", "term id", "trans#", "served by",
        "tax invoice", "taxinvoice", "buy one get one", "debit card", "credit card", "amount due", "subtotal",
        "eat in", "take out", "dine in", "to go", "pax", "op:", "chk ", "guests",
        "order number", "order#", "order no", "register", "franchisee", "receipt #", "rcpt",
        "place your", "check reprint", "heckreprint", "tell us ", "w/cheese",
        "survey code", "validation co", "expires ", "particulars", "qty rate",
    )
    website, web_idx = None, None
    for i, line in enumerate(lines[:6]):
        ung = unglue(line)
        low = line.lower().strip()
        if "www." in low and website is None:
            m = re.search(r"www\.([a-z0-9\-]+)\.", low)
            website, web_idx = (m.group(1) if m else None), i
            continue
        if low.startswith(skip_starts) or "http" in low or "@" in low:
            continue
        if low in ("amount", "price", "total", "receipt", "invoice", "bill", "visa", "mastercard", "amex", "discover", "debit", "credit") or find_price(line) is not None:
            continue
        is_biz = bool(BIZ_RE.search(ung) and not re.match(r"^\s*\d{1,5}\s+", ung))
        if not ung or (ADDRESS_RE.search(ung) and not is_biz) or TIME_RE.search(ung) or find_date([ung])[0]:
            continue
        if any(w in low for w in skip_contains):
            continue
        # A header that spills onto the next line ('Welcame To The' + 'Royal Hotel').
        if re.search(r"\b(the|a|at)\s*$", ung, re.I) and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if (
                3 <= sum(c.isalpha() for c in nxt) <= 30
                and find_price(nxt) is None
                and not ADDRESS_RE.search(nxt)
                and not TIME_RE.search(nxt)
                and find_date([nxt])[0] is None
            ):
                return f"{ung} {nxt}".strip(), i
        name = re.split(r"#|\bphone\b|\btel\b", ung, flags=re.I)[0].strip(" :-")
        if sum(c.isalpha() for c in name) < 4 or re.search(r"\d{5}", name) or re.match(r"^\d+\s*[A-Za-z]+$", name):
            continue
        if not is_biz and BIZ_RE.search(name.replace(" ", "")):
            is_biz = True  # OCR glued the business word onto the name ('BombayBluesRestaurant')
        if len(name.split()) > 6 and not is_biz:
            continue
        if (" " not in name and len(name) > 16 and not BIZ_WORD_RE.search(name)) or (
            not is_biz
            and re.search(r"\b(rd|st|ave|blvd|dr|street|road|drive|way|suite|ste|unit|floor|apt|box|fl|ca|ny|tx|il|co|ma|md|ok|ct|vic)\b", name.lower())
            and re.search(r"[.,#]|\d", line)
        ):
            continue
        if re.search(r"^[A-Za-z]+\.[A-Z]{2}$", name.strip()):
            continue
        if re.search(r"\b(?:the|a|at)\s*$", name, re.I) and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if (
                3 <= sum(c.isalpha() for c in nxt) <= 30
                and find_price(nxt) is None
                and not ADDRESS_RE.search(nxt)
                and not TIME_RE.search(nxt)
                and find_date([nxt])[0] is None
            ):
                return f"{name} {nxt}".strip(), i
        # Join a business-type subtitle directly below the brand name ('POTAMOS' + 'SEA FOOD RESTAURANT').
        if not is_biz and not re.search(r"\b(?:inc|llc|ltd|corp)\.?\s*$", name, re.I) and i + 1 < len(lines):
            nxt = unglue(lines[i + 1]).strip(" :-")
            if (
                3 <= sum(c.isalpha() for c in nxt) <= 40
                and (BIZ_RE.search(nxt) or re.search(r"\b(?:bar|catering|pte\.?\s*ltd|inc\.?|llc|ltd\.?)\b", nxt, re.I))
                and find_price(nxt) is None
                and not ADDRESS_RE.search(nxt)
                and not _STOP_LINE_RE.search(nxt)
                and not TIME_RE.search(nxt)
                and find_date([nxt])[0] is None
                and not any(w in nxt.lower() for w in skip_contains)
            ):
                return f"{name} {nxt}".strip(), i
        return name, i

    compliment_re = re.compile(
        r"(?:thank(?:s|\s+you)\s+for\s+(?:visiting|shopping\s+(?:at|with)|dining\s+(?:at|with(?:\s+us\s+at)?)|choosing|ordering\s+from)|welcome\s+to|come\s+again\s+to|download\s+(?:the\s+|our\s+)?)"
        r"\s*([A-Za-z0-9&'.,/\- ]{2,40}?)(?=\s+(?:today|again|soon|please|app)\b|[!?.\n*]|$)",
        re.I,
    )
    for i, line in enumerate(lines):
        m = compliment_re.search(line)
        if m:
            cand = m.group(1).strip(" :-,.!?")
            if sum(c.isalpha() for c in cand) >= 3 and cand.lower() not in ("us", "our store", "the store"):
                return cand, i

    if website is None:
        url_re = re.compile(r"(?:https?://)?(?:www\.?)?\s*([a-z0-9\-]{3,})\s*\.\s*(?:com|net|org|co\.uk|com\.au|co|ca|in|io|uk|asia)\b", re.I)
        for i, line in enumerate(lines):
            m = url_re.search(line)
            if m and m.group(1).lower() not in ("gmail", "yahoo", "hotmail", "outlook", "example") and not re.search(r"(survey|feedback|voice|voict|review)", m.group(1), re.I):
                website, web_idx = m.group(1), i
                break

    return website, web_idx


_ITEM_META_HEADER_RE = re.compile(
    r"\b(time|date|table|tbl|srv|server|served|cashier|chk|check|order|open|close|closed|"
    r"printed|trans|txn|trn|pos|reg|register|inv|invoice|ref|auth|approval|batch|term|terminal|"
    r"host|guest|pax|phone|tel|fax|email|receipt|bill|store|branch|clerk|operator)\b",
    re.I,
)
_ITEM_STOP_EXTRA_RE = re.compile(
    r"(?:\b(?:cgst|sgst|igst|utgst|cess|tip|gratuity|surcharge|service\s*charge|svc\s*chg|"
    r"convenience\s*fee|delivery\s*fee|packaging\s*fee|round\s*off|rounding|"
    r"amount\s*paid|amt\s*paid|card\s*paid|balance\s*paid|balance|you\s*saved|member\s*savings)\b"
    r"|sv[cr]\s*\.?\s*ch(?:a?r)?g(?:e)?)",
    re.I,
)
_NON_ITEM_PRICED_RE = re.compile(
    r"(www\.|http|eftpos|mastercard|visa|amex|discover|rupay|maestro|paypal|apple\s*pay|google\s*pay|"
    r"upi|paytm|gpay|phonepe|razorpay|debit|credit|approved|arqc|contactless|swipe|wallet|"
    r"loyalty|reward|points|gift\s*card|store\s*credit|printed|copy|merchant|customer|retain|records|"
    r"fssai|gstin|tin\s*:|abn\s*:|acn\s*:|hsn|sac\s*:|sale\s+)",
    re.I,
)
_NON_ITEM_SUB_RE = re.compile(
    r"(thank|welcome|visit|please|retain|records|account|credit|debit|card|paid|unpaid|due|"
    r"order|check|chk|table|tbl|server|cashier|date|time|tel|phone|email|www|http|"
    r"qty|item|desc|price|amount|copy|guest|store|register|receipt|invoice|bill|"
    r"merchant|customer|total|subtotal|balance|change|tender|cash|tax|gst|cgst|sgst|igst|vat|"
    r"tip|gratuity|surcharge|round|discount|coupon|promo|savings|loyalty|reward|points|"
    r"approved|auth|ref|batch|terminal|txn|trn|pos|upi|visa|master|amex|rupay|eftpos|"
    r"signature|sign|wifi|password|survey|follow|come\s*again|have\s*a|see\s*you|"
    r"address|pincode|zip|fssai|gstin|abn|tin|"
    r"medium\s*rare|well\s*done|medium\s*well|\bamount\b)",
    re.I,
)
_UNIT_WORD_RE = re.compile(
    r"^(?:oz|0z|ml|cl|l|ltr|litre|liter|litres|liters|g|gm|gms|kg|kgs|lb|lbs|"
    r"pc|pcs|piece|pieces|pack|pk|packs|inch|inches|in|cm|mm|ft|"
    r"shot|shots|slice|slices|wing|wings|roll|rolls|cup|cups|bowl|bowls|"
    r"can|cans|bottle|bottles|glass|glasses|box|boxes|set|sets|"
    r"person|people|pax|serve|serves|serving|servings|"
    r"small|medium|med|large|lrg|regular|reg|xl|xxl)\b",
    re.I,
)


_QTY_UNIT_STOP_RE = re.compile(
    r"^(?:oz|0z|ml|cl|l|ltr|litre|liter|litres|liters|g|gm|gms|kg|kgs|lb|lbs|"
    r"pc|pcs|piece|pieces|pack|pk|packs|inch|inches|in|cm|mm|ft|"
    r"shot|shots|slice|slices|roll|rolls|cup|cups|bowl|bowls|"
    r"can|cans|bottle|bottles|glass|glasses|box|boxes|set|sets|"
    r"person|people|pax|serve|serves|serving|servings)\b",
    re.I,
)


def find_items(lines: list[str]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    in_payment_section = False
    for idx, line in enumerate(lines):
        low = line.lower()
        if SUMMARY_RE.search(low) or TAX_RE.search(low) or _ITEM_STOP_EXTRA_RE.search(low):
            if items or find_price(line) is not None:
                break
        if "%" in line or re.search(r"\b(am|pm)\b|\d{1,2}:\d{2}:\d{2}|\d+\.\d+\.\d+", low) or find_date([line])[0]:
            continue
        if _NON_ITEM_PRICED_RE.search(low):
            if re.search(r"eftpos|approved|mastercard|visa|amex|rupay|terminal|customer\s*copy|merchant\s*copy", low):
                in_payment_section = True
            continue
        if DISCOUNT_RE.search(low):
            continue
        # Only skip negative lines with a LEADING minus (not trailing OCR/tax flags like "$39.99 -").
        if re.search(r"(?:^|\s)-\s*[$€£]?\s*\d{1,7}[.,]\s?\d{2}", line):
            continue

        # Never parse HH:MM timestamps on header/metadata/weekday lines as prices.
        allow_colon = not _ITEM_META_HEADER_RE.search(line) and not re.search(r"\b(?:mon|tue|wed|thu|fri|sat|sun)\b", low)
        price = find_price(line, allow_colon=allow_colon)
        if price is None or price < 0 or (price == 0 and not items):
            clean_sub = re.sub(r"\s+", " ", line.strip(" *$-:.,|"))
            compact_sub = re.sub(r"[^A-Za-z]", "", clean_sub)

            # Some receipts wrap an item's description/modifier onto the next line.
            # Attach a short textual continuation to the previous priced item,
            # UNLESS the following line is a standalone qty/price line for this line.
            next_is_qty_price = (
                idx + 1 < len(lines)
                and find_price(lines[idx + 1]) is not None
                and sum(c.isalpha() for c in re.sub(r"\d+", "", lines[idx + 1])) < 4
            )
            if (
                not next_is_qty_price
                and not in_payment_section
                and items
                and items[-1].get("price") is not None
                and 3 <= len(compact_sub) <= 32
                and len(clean_sub.split()) <= 5
                and sum(ch.isalpha() for ch in clean_sub) >= 3
                and not (clean_sub.isupper() and len(compact_sub) <= 4)
                and not re.search(r"\d|[%$€£₹]", clean_sub)
                and not _ITEM_META_HEADER_RE.search(clean_sub)
                and not _NON_ITEM_SUB_RE.search(clean_sub)
                and not SUMMARY_RE.search(clean_sub)
                and not TAX_RE.search(clean_sub)
                and not DISCOUNT_RE.search(clean_sub)
            ):
                items[-1]["name"] = (items[-1]["name"] + " " + clean_sub).strip()
                continue

            if (
                not in_payment_section
                and items
                and 4 <= len(compact_sub) <= 30
                and len(clean_sub.split()) <= 4
                and clean_sub == clean_sub.upper()
                and "$" not in clean_sub
                and not re.search(r"\\d+[.,]\\d{2}|\\d{4,}", clean_sub)
                and not _NON_ITEM_SUB_RE.search(clean_sub)
                and not _NON_ITEM_SUB_RE.search(compact_sub)
            ):
                items.append({"quantity": None, "name": clean_sub, "price": None})
            continue

        # Skip priced metadata/header lines like "Order #1234 ... 12.99" or "Table 5 ... 10.00".
        if _ITEM_META_HEADER_RE.search(line) and not re.search(r"\b(coffee|tea|cake|pie|pizza|burger|salad|soup|pasta|rice|roll|wrap|combo|meal|drink|juice|water|beer|wine)\b", low):
            continue

        # Reuse find_all_prices normalization so OCR "$4-99-" or "25 .20" also matches PRICE_RE.
        norm_line = re.sub(r"([$€£]\d{1,5})-(\d{2})\b", r"\1.\2", line)
        norm_line = re.sub(r"(?:^|(?<=\s))[Ss](?=\d{1,4}[.,]\d{2}\b)", "$", norm_line)
        norm_line = re.sub(r"(?<![\d.,])(\d{1,7})\s+([.,])(\d{2})(?!\d)", r"\1\2\3", norm_line)

        # Use the LAST price match so leading weights (e.g. "0.48 APPLES 7.92") never swallow the item name.
        all_pm = sorted(
            [
                *PRICE_RE.finditer(norm_line),
                *GROUPED_WHOLE_PRICE_RE.finditer(norm_line),
                *WHOLE_PRICE_RE.finditer(norm_line),
            ],
            key=lambda match: match.start(),
        )
        # Keep only what find_all_prices() would accept, in the same order.
        display_prices = find_all_prices(norm_line)
        if display_prices:
            last_value = display_prices[-1]
            first_price = next(
                (m for m in reversed(all_pm) if abs(float(normalise_number(m.group(1)) or 0) - last_value) < 0.005),
                all_pm[-1] if all_pm else None,
            )
        else:
            first_price = COLON_PRICE_RE.search(norm_line) if allow_colon else None
        if first_price is None:
            continue
        prefix = norm_line[: first_price.start()].strip()
        quantity = 1
        m_qty_sep = re.match(r"^(\d{1,2})\s*[@xX×]\s*(.+)$", prefix)
        if m_qty_sep:
            quantity = int(m_qty_sep.group(1))
            name = m_qty_sep.group(2).split("@")[0].strip()
        elif re.match(r"^[1-9]\d?\s+\d{8,}\s+[A-Za-z]", prefix):
            m_plu = re.match(r"^([1-9]\d?)\s+\d{8,}\s+(.+)$", prefix.split("@")[0].strip())
            quantity, name = int(m_plu.group(1)), m_plu.group(2).strip()
        elif re.match(r"^[A-Za-z0-9]{9,14}\s+[A-Za-z]", prefix) and sum(c.isdigit() for c in prefix.split()[0]) >= 6:
            name = re.sub(r"^[A-Za-z0-9]{9,14}\s+", "", prefix.split("@")[0].strip())
        else:
            name = prefix.split("@")[0].strip()
            m_qty = (
                re.match(r"^(\d{1,2})\s+(?=\d{1,2}\s*(?:oz|0z|ml|cl|g|kg|lb|in|pc|pcs|\"|\')\b)", name, re.I)
                or re.match(r"^(\d{1,2})\s*[.):\-]?\s+(?=[A-Za-z\"$])", name)
                or re.match(r"^(\d{1,2})[.):\-](?=[A-Za-z])", name)
                or re.match(r"^(\d{1,2})(?=[A-Z][A-Za-z])", name)
            )
            if m_qty:
                qty_val = int(m_qty.group(1))
                rest = name[m_qty.end() :].strip()
                is_brand_digit = bool(re.match(r"^7\s*up\b", name, re.I))
                if (
                    qty_val >= 1
                    and not is_brand_digit
                    and not _QTY_UNIT_STOP_RE.match(rest)
                    and sum(c.isalpha() for c in rest) >= 3
                ):
                    quantity, name = qty_val, rest
        name = re.sub(r"\s*\+\s*[$€£]?\s*\d{1,5}[.,]\s?\d{2}\s*:\s*.*$", "", name)
        name = re.sub(r"\s+[0-9OoSs]{8,14}(?:\s+[A-Z])?\s*$", "", name)
        name = re.sub(r"\s+\d{1,5}:\d{2}\s*$", "", name)
        name = re.sub(r"(?:\s+[$€£]?\s*\d{1,5}[.,]\s?\d{2})+\s*$", "", name)
        name = re.sub(r"\s*[$€£]?\d{1,5}[.,]{2,}\s?\d{0,2}\s*$", "", name)
        name = re.sub(r"\s+", " ", name).strip(" *$-:.,|+")
        # Two-line retail format: SKU + item name or item description on previous line, "1 pcs @ 50.00 50.00",
        # "OUR PRICE", or pure barcode/UPC + price on this line.
        is_unit_only = bool(re.fullmatch(r"\d{0,3}\s*(?:pcs?|ea|kg|gm?s?|ml|ltr?|lb|oz|pk|pack|box|btl|set)s?\.?", name, re.I))
        is_bare_code = bool(re.fullmatch(r"\d{5,16}(?:\s+[A-Z])?", name))
        is_qty_only_prefix = sum(c.isalpha() for c in name) < 3 and bool(
            re.fullmatch(r"(?:\d{1,3}\s*[@xX×]?|[@xX×]\s*\d{1,3}|)", name)
        )
        if (re.fullmatch(r"(?:our|your|sale|reg(?:ular)?)\s+price", name, re.I) or is_unit_only or is_bare_code or is_qty_only_prefix) and idx > 0:
            if is_qty_only_prefix:
                m_q_sep = re.search(r"(\d{1,3})", name)
                if m_q_sep:
                    quantity = int(m_q_sep.group(1))
            prev_ln = lines[idx - 1].strip()
            if (
                find_price(prev_ln) is None
                and sum(c.isalpha() for c in prev_ln) >= 3
                and not _STOP_LINE_RE.search(prev_ln)
                and not _ITEM_META_HEADER_RE.search(prev_ln)
                and find_phone([prev_ln])[0] is None
                and find_date([prev_ln])[0] is None
            ):
                clean_prev = re.sub(r"\s+", " ", prev_ln.strip(" *$-:.,|"))
                if items and items[-1].get("price") is None and items[-1].get("name") == clean_prev:
                    items.pop()
                name = re.sub(r"^\d{5,}\s+", "", prev_ln).strip(" *$-:.,|")

        # Restaurant receipts often print quantity after the name:
        # "Nasi Goreng 1 30,001". OCR may read the printed "1" as "st".
        m_qty_tail = re.search(r"\s+([1-9]\d?)$", name)
        m_qty_tail_ocr = re.search(r"\s+[sS][tT]$", name)
        if m_qty_tail and sum(ch.isalpha() for ch in name[:m_qty_tail.start()]) >= 3:
            quantity = int(m_qty_tail.group(1))
            name = name[:m_qty_tail.start()].strip()
        elif m_qty_tail_ocr and sum(ch.isalpha() for ch in name[:m_qty_tail_ocr.start()]) >= 3:
            quantity = 1
            name = name[:m_qty_tail_ocr.start()].strip()

        m_rq = re.search(r"\s+(\d{1,5}(?:\.\d{1,2})?)\s+(\d{1,2})$", name)
        if m_rq:
            rate_v, qty_v = float(m_rq.group(1)), int(m_rq.group(2))
            if qty_v >= 1 and abs(rate_v * qty_v - price) <= 0.5:
                quantity = qty_v
                name = name[: m_rq.start()].strip(" *$-:.,|")
        else:
            m_r = re.search(r"\s+(\d{1,5}(?:\.\d{1,2})?)$", name)
            if m_r:
                rate_v = float(m_r.group(1))
                if abs(rate_v - price) <= 0.5 or (quantity > 1 and abs(rate_v * quantity - price) <= 0.5):
                    name = name[: m_r.start()].strip(" *$-:.,|")

        # Skip bare single-word kitchen section-total headers (e.g. "Main 69.60") before actual line items.
        if re.fullmatch(r"(?:main|mains|food|drinks?|beverages?|starters?|entrees?|appetizers?|desserts?)", name, re.I) and not items:
            continue
        if sum(c.isalpha() for c in name) >= 3:
            # Never split a single item into two when the trailing token is a unit/package word (e.g. "1 Ltr", "6 Pcs").
            m_two = re.match(r"^(.+?)\s+(\d{1,2})\s+([A-Z][A-Za-z].+)$", name)
            if (
                m_two
                and sum(c.isalpha() for c in m_two.group(1)) >= 4
                and sum(c.isalpha() for c in m_two.group(3)) >= 4
                and not _UNIT_WORD_RE.match(m_two.group(3).strip())
                and not re.search(r"\b(?:oz|0z|ml|cl|kg|lb|pc|pcs|in)\b", m_two.group(3), re.I)
            ):
                items.append({"quantity": quantity, "name": m_two.group(1).strip(), "price": price})
                items.append({"quantity": int(m_two.group(2)), "name": m_two.group(3).strip(), "price": None})
            else:
                items.append({"quantity": quantity, "name": name, "price": price})
    return items


def extract_receipt_fields(text_lines: list[TextLine]) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any] | None], dict[str, float | None]]:
    """Extract receipt fields, explicit null_reasons, source evidence (with page!), and OCR scores."""
    lines = [tl.text for tl in text_lines]
    subtotal = total = payment_total = cash_total = None
    sub_idx = tax_idx = tot_idx = pay_idx = cash_idx = grat_idx = None
    tender_candidates: list[tuple[float, int]] = []
    change_candidates: list[tuple[float, int]] = []
    tax_parts: list[float] = []
    gratuity_parts: list[float] = []
    has_service_chg = False
    sub_re = re.compile(r"(su[a-z]?\.?\s*-?\s*[tyl]ota[l!17i]|sub\s*-?\s*t[o0]?tl\b|food\s*total|net\s*sales|bill\s*a[a-z]{0,3}ount|gr[oc][il]?ss\s*a[a-z]{0,3}ount|total\s*excl|^\s*items?\s*[:#]?\s*\d+\b|^\s*amount\s*[:#])", re.I)
    tot_re = re.compile(
        r"(\b(?:grand\s*t[0o]tal|amount\s*due|a[mn]t\.?\s*due|balanc[er]\s*due|balance|net\s*amount)\b"
        r"|(?:fuel|check|receipt|take[\-\s]?out|eat[\-\s]?in|order|bill|grand|net)?\s*t[0o]t[ae1][1l7](?:\s*(?:due|sale))?\b"
        r"|total\s*a[a-z]{0,3}ount)",
        re.I,
    )

    for i, line in enumerate(lines):
        low = line.lower()
        prices = find_all_prices(line)
        price = prices[-1] if prices else None
        if price is None and (sub_re.search(low) or tot_re.search(low) or TAX_RE.search(low)):
            # Recover currency summary amounts where OCR dropped the trailing '0' (e.g. 'SUBTOTAL $2.0' or 'TOTAL €12.5 T').
            m_1d = re.search(r"(?:[$€£₹]|Rs\.?)\s*(\d{1,5}\.\d)(?=\s*[A-Za-z*]?\s*$)", line, re.I)
            if m_1d:
                price = round(float(m_1d.group(1)), 2)
                prices = [price]
        if re.search(r"service\s*charge|sv[cr]\s*\.?\s*ch(?:a?r)?g(?:e)?|gratuity\s*\(", low):
            has_service_chg = True

        if "includes gst" in low and not tax_parts:
            for idx in (i, i - 1, i + 1):
                if 0 <= idx < len(lines) and find_price(lines[idx]) is not None:
                    tax_parts.append(find_price(lines[idx]))
                    tax_idx = idx
                    break
            continue
        if price is None:
            if tot_re.search(low) and total is None and i + 1 < len(lines):
                nxt_line = lines[i + 1]
                nxt_p = find_price(nxt_line)
                is_bare_bal = bool(re.search(r"\bbalance\b", low) and not re.search(r"\b(balance\s*due|grand\s*t[0o]tal|amount\s*due|t[0o]tal)\b", low))
                if (
                    nxt_p is not None
                    and nxt_p > 0
                    and sum(c.isalpha() for c in nxt_line) <= 3
                    and not (is_bare_bal and subtotal is not None and nxt_p < subtotal - 0.05)
                ):
                    total, tot_idx = nxt_p, i + 1
            continue
        if any(w in low for w in ("tip guide", "15%", "20%", "25%", "would be", "calculations", "reg no", "tax inv", "tax#", "tax #")) or re.search(r"\btax\s*[:#]\s*\d{5,}", low):
            continue
        if re.search(r"(?:\b(?:gratuity|service\s*charge|s[\-\s]*charge|(?:total\s*)?tips?)\b|sv[cr]\s*\.?\s*ch(?:a?r)?g(?:e)?)", low) and not re.search(r"\btip\s+out\b", low):
            gratuity_parts.append(min(prices) if len(prices) >= 2 else price)
            if grat_idx is None:
                grat_idx = i
            if "tax" not in low:
                continue

        is_sub = bool(sub_re.search(low))
        is_tax = (
            bool(TAX_RE.search(low))
            and "gratuity" not in low
            and "w/tax" not in low
            and "w/ tax" not in low
            and "sales tax #" not in low
            and "sales tax#" not in low
            and not re.search(r"\b(?:incl|excl)\.?\s*(?:gst|vat|tax)\b", low)
        )
        is_tot = bool(tot_re.search(low)) and "incl" not in low and "excl" not in low and not DISCOUNT_RE.search(low)
        # Prevent "Total Taxes $3.24" / "Total VAT" / "Total GST" from being misread as the grand total.
        if is_tax and is_tot and not re.search(r"\bgrand\s*t[0o]tal\b", low):
            is_tot = False
        # Prevent OCR-garbled subtotal words like 'Suototal 18.14 1.18' from matching tot_re.
        if is_sub and is_tot and not re.search(r"\b(?:grand\s*t[0o]tal|amount\s*due|balance\s*due)\b", low):
            is_tot = False

        if is_sub and is_tot and len(prices) >= 2:
            # One line carrying BOTH summaries, e.g. 'NETSALES 100.75 GRAND TOTAL 113.35'.
            if subtotal is None:
                subtotal, sub_idx = prices[0], i
            if total is None:
                total, tot_idx = prices[-1], i
            continue
        if is_sub and is_tax and len(prices) >= 2:
            if subtotal is None:
                subtotal, sub_idx = prices[0], i
            tax_parts.append(prices[-1])
            if tax_idx is None:
                tax_idx = i
            continue

        if is_sub:
            if subtotal is None:
                subtotal, sub_idx = prices[0], i
        elif is_tax:
            tax_parts.append(min(prices) if len(prices) >= 2 else price)
            if tax_idx is None:
                tax_idx = i
        elif is_tot:
            is_bare_balance = bool(re.search(r"\bbalance\b", low) and not re.search(r"\b(balance\s*due|grand\s*t[0o]tal|amount\s*due|t[0o]tal)\b", low))
            if is_bare_balance and subtotal is not None and price < subtotal - 0.05:
                continue
            if total is None:
                total, tot_idx = price, i
        elif re.search(r"\b(visa|master|eft|credit\s*card)\b", low):
            payment_total, pay_idx = price, i
        elif re.search(r"\bchange\b", low):
            change_candidates.append((price, i))
        elif re.search(r"\b(cash|exact\s*dollar|tendered|tender|pay(ment|ient)?)\b", low) and price >= 1.0:
            # Tender / payment line, recorded for reconciling an unreadable printed TOTAL.
            tender_candidates.append((price, i))
            cash_total, cash_idx = price, i

    tax = round(sum(tax_parts), 2) if tax_parts else None
    gratuity = round(sum(gratuity_parts), 2) if gratuity_parts else None
    # Deduplicate repeated tax summary lines (e.g. "ITEM TAX 0.70" + "SALES TAX AMOUNT 0.70").
    if (
        len(tax_parts) >= 2
        and subtotal is not None
        and total is not None
        and abs(subtotal + tax - total) > 0.05
        and any(abs(subtotal + tp - total) <= 0.05 for tp in tax_parts)
    ):
        tax = next(tp for tp in tax_parts if abs(subtotal + tp - total) <= 0.05)
    store_address, addr_idx = find_store_address(lines)
    addr_set = {p.strip() for p in (store_address or "").split(",") if p.strip()}
    store_name, name_idx = find_merchant(["" if ln.strip() in addr_set else ln for ln in lines])
    phone, phone_idx = find_phone(lines)
    # Prefer an explicitly labeled issue date ("Date:" / "Dated:") over the first unlabeled date in the body.
    date = date_idx = None
    for i, ln in enumerate(lines):
        if re.search(r"\b(?:date|dated)\s*[:#\-]?\s*", ln, re.I):
            d, _ = find_date([ln])
            if d:
                date, date_idx = d, i
                break
    if date is None:
        date, date_idx = find_date(lines)
    time, time_idx = find_time(lines)
    server, server_idx = find_server(lines)
    table, table_idx = find_table(lines)
    discount, disc_idx = find_discount(lines)

    # Capture explicit receipt rounding adjustments (e.g. "Rounding -5").
    rounding, rounding_idx = None, None
    for i, ln in enumerate(lines):
        if re.search(r"^\s*round(?:ing|\s+off)\b", ln, re.I):
            rm = re.search(
                r"(-?)\s*(\d{1,3}(?:,\d{3})+|\d{1,6})(?:[.,](\d{1,2}))?",
                ln,
            )
            if rm:
                token = rm.group(2) + (f".{rm.group(3)}" if rm.group(3) else "")
                value = normalise_number(token)
                if value is None:
                    break
                rounding = -value if rm.group(1) == "-" else value
                rounding = round(rounding, 2)
                rounding_idx = i
            break

    # Fallback: if Rounding had no readable number, derive it from "Before Rounding <amount>"
    # when subtotal + tax matches Before Rounding and total is present.
    if rounding is None and isinstance(subtotal, (int, float)) and isinstance(total, (int, float)):
        t_val = tax if isinstance(tax, (int, float)) else 0.0
        for i, ln in enumerate(lines):
            if re.search(r"\bbefore\s+round(?:ing|\s+off)\b", ln, re.I):
                br_val = find_price(ln)
                if br_val is not None and abs((subtotal + t_val) - br_val) <= 0.05:
                    rounding = round(total - br_val, 2)
                    rounding_idx = i
                break

    # ---- recover a missing / implausible printed TOTAL -------------------
    # Candidates: tender minus change (most trustworthy), card payment, gross tender.
    net_tender: tuple[float, int] | None = None
    for tender_val, tender_idx in tender_candidates:
        for change_val, change_idx in change_candidates:
            if change_idx > tender_idx and 0 < change_val < tender_val:
                net_tender = (round(tender_val - change_val, 2), tender_idx)
                break
        if net_tender:
            break

    total_implausible = total is None or (subtotal is not None and total < subtotal - 0.05)
    if total_implausible:
        ranked: list[tuple[float, int]] = []
        if net_tender:
            ranked.append(net_tender)
        if payment_total is not None:
            ranked.append((payment_total, pay_idx))
        if cash_total is not None:
            ranked.append((cash_total, cash_idx))
        if subtotal is not None:
            ranked = [c for c in ranked if c[0] >= subtotal - 0.05] or ranked
        if ranked:
            # Closest to subtotal (a total must at least cover the subtotal) wins.
            best = min(ranked, key=lambda c: abs(c[0] - (subtotal if subtotal is not None else c[0])))
            total, tot_idx = best

    # Repair OCR turning a leading '$' into two different digits (e.g. 'subtotal 869.60' vs 'Total 569.60').
    if discount is None and subtotal is not None and total is not None and subtotal >= 100 and total >= 100:
        s_str, t_str = f"{subtotal:.2f}", f"{total:.2f}"
        if (
            len(s_str) == len(t_str)
            and s_str[0] in "583"
            and t_str[0] in "583"
            and s_str[0] != t_str[0]
            and s_str[1:] == t_str[1:]
        ):
            repaired = round(float(s_str[1:]), 2)
            subtotal = total = repaired

    tax_derived = False
    tax_replaced_raw: float | None = None
    # If OCR read an implausible tax (>40% of subtotal, matching validation's tax_exceeds_reasonable_rate)
    # while total - subtotal (+ discount) is a plausible tax rate (<=30%), prefer the reconciled value.
    if tax is not None and subtotal is not None and total is not None and subtotal > 0 and tax > subtotal * 0.40:
        diff = round(total - subtotal + (discount or 0.0), 2)
        if 0 < diff <= round(subtotal * 0.30, 2):
            tax_replaced_raw = tax
            tax, tax_derived = diff, True
    if tax is None and subtotal is not None and total is not None:
        # VAT / tax-analysis block: 'RATE % NET TAX TOTAL' header followed by rows of numbers.
        vat_tax = None
        for h, hdr in enumerate(lines):
            if re.search(r"rate\s*%?\s*net\s*tax\s*total", hdr, re.I):
                rows: list[float] = []
                for k in range(h + 1, min(h + 12, len(lines))):
                    vals = find_all_prices(lines[k])
                    if len(vals) >= 3:
                        rows.append(vals[-2])
                    elif rows:
                        break
                if 2 <= len(rows) <= 8:
                    vat_tax = round(sum(rows), 2)
                    tax_idx = h
                break
        if vat_tax is not None and 0 < vat_tax <= round(subtotal * 0.35, 2):
            tax, tax_derived = vat_tax, True
        else:
            diff = round(total - subtotal + (discount or 0.0), 2)
            if 0 < diff <= round(subtotal * 0.30, 2):
                tax, tax_derived = diff, True

    if total is not None and subtotal is not None and has_service_chg:
        # A VAT/tax-analysis block can shadow the grand total; prefer the reading that
        # reconciles subtotal + tax when a service charge is present.
        alt = payment_total if payment_total is not None and payment_total > total else None
        if alt is not None and tax is not None and abs(subtotal + float(tax) - alt) <= 0.05:
            total, tot_idx = alt, pay_idx

    items = find_items(lines)
    store_name = normalize_spacing(store_name, mode="store")
    store_address = normalize_spacing(store_address, mode="address")
    server = normalize_spacing(server, mode="general")
    date = normalize_spacing(date, mode="general")
    for it in items:
        if it.get("name"):
            it["name"] = normalize_spacing(it["name"], mode="item")
    fields: dict[str, Any] = {
        "store_name": store_name,
        "store_address": store_address,
        "phone": phone,
        "date": date,
        "time": time,
        "server": server,
        "table": table,
        "subtotal": subtotal,
        "discount": discount,
        "tax": tax,
        "gratuity": gratuity,
        "rounding": rounding,
        "total": total,
        "items": items,
        "full_text": "\n".join(lines),
    }

    idx_map = {
        "store_name": name_idx,
        "store_address": addr_idx,
        "phone": phone_idx,
        "date": date_idx,
        "time": time_idx,
        "server": server_idx,
        "table": table_idx,
        "subtotal": sub_idx,
        "discount": disc_idx,
        "tax": tax_idx,
        "total": tot_idx,
        "rounding": rounding_idx,
    }

    evidence: dict[str, dict[str, Any] | None] = {}
    ocr_scores: dict[str, float | None] = {}
    null_reasons: dict[str, str] = {}
    for k, idx in idx_map.items():
        if fields[k] is None:
            evidence[k] = None
            ocr_scores[k] = None
            null_reasons[k] = "no_text_detected" if not lines else "not_found_in_document"
        elif k == "tax" and tax_derived:
            src_note = (
                f"derived: total - subtotal (+ discount) (replaced implausible OCR tax {tax_replaced_raw:.2f})"
                if tax_replaced_raw is not None
                else "derived: total - subtotal (+ discount)"
            )
            evidence[k] = {"source_text": src_note, "derived": True}
            ocr_scores[k] = 0.65
        elif idx is not None and 0 <= idx < len(text_lines):
            tl = text_lines[idx]
            src_txt = store_address if k == "store_address" and store_address else tl.text
            evidence[k] = {"source_text": src_txt}
            ocr_scores[k] = tl.confidence
        else:
            evidence[k] = None
            ocr_scores[k] = None

    return fields, null_reasons, evidence, ocr_scores


# ---------------------------------------------------------------------------
# Institutional / college fee receipt extraction (PDF digital + scanned OCR)
# ---------------------------------------------------------------------------

FEE_MONEY_FIELDS = {
    "total_amount",
    "fee_sum",
    "transaction_charges",
    "gross_amount",
    "pending_amount",
}

_FEE_INST_RE = re.compile(
    r"(?:institutes?\s*of\s*technology|institutes?\s*of\s*management|institutes?\s*of\s*distance|"
    r"institutes?\s*of\s*social\s*sciences|institutes?\s*of\s*business|institutes?\s*of\s*chartered|"
    r"academy\s*of\s*engineering|group\s*of\s*institutions|school\s*of\s*m[il]?anagement|"
    r"college\s*of\s*(?:arts|engineering|pharmacy|management|technologies)|"
    r"military\s*college|fergusson\s*college|new\s*college|jaysingpur\s*college|"
    r"gogate[\-\s]*jogalekar\s*college|mahavidyalaya|vidyapeeth|viswavidyalaya|medical\s*sciences|"
    r"law\s*school|jain\s*online|univ(?:er|re)[sc][il]t[yv]|un[il]v(?:er|re)s[il]t[yv]|"
    r"career\s*development\s*centre|women'?s\s*college|durham\s*college|"
    r"(?<!lead\s)(?<!study\s)college\b(?!\s*fee)|"
    r"mit[\s\-]*wpu|ignou|indira\s*gandhi\s*national\s*open|sinhgad\s*ins[tiu]{1,3}tut[eo]|simca[\s\-]*narhe|"
    r"\bins[tiu]{1,3}tut[eo]\b|education\s*society)",
    flags=re.IGNORECASE,
)
_FEE_PARENT_TRUST_RE = re.compile(
    r"(?:education\s*society(?:'?s|\s+s|,?\s*pune)?|pratishthan(?:'?s)?|trust(?:'?s)?|mandal(?:'?s)?|house(?:'?s)?)\s*$",
    flags=re.IGNORECASE,
)
_FEE_BAD_COLLEGE_RE = re.compile(
    r"^(?:http|www\.|easebuzz|billdesk|survey\s*no|a/c\s*no|student\s*copy|seal|gst\s*no|"
    r"note\s*:|this\s*receipt|received\s*and\s*credited|payment\s*made|student\s*paid|"
    r"for\s*:|prepared\s*by)|"
    r"(?:reference\s*id|ref\.?\s*no|gateway\s*ref|transaction\s*id|bank\s*ref|cash/dd/pos|"
    r"neft/rtgs|affil(?:i|ia)ted\s+to|approved\s+by|accredited\s+by|deemed\s+university\s+under|"
    r"electronic(?:ally)?\s*generated|refund\s*policy|withdrawal|exam\s*fee|tuition\s*fee|lead\s*college)",
    flags=re.IGNORECASE,
)
_FEE_AMOUNT_TOKEN_RE = re.compile(
    r"(?:(?:₹|Rs\.?|INR|USD|CAD|\$|€|£)\s*)?"
    r"(\d{1,3}(?:[,.]\d{2,3})+(?:\.\d{1,2})?|\d{1,7}(?:\.\d{1,2})?)"
    r"(?:\s*/-|\s*Cr\.?)?",
    flags=re.IGNORECASE,
)
_FEE_ITEM_HEAD_RE = re.compile(
    r"(?:fe[eo]s?|fec|\bfe\b|deposit|fund|charg[eo]s?|insurance|rent|advance|activ[il]ty|pro[\-\s]*ra[tl]e?|"
    r"relief|welfare|library|gymkhana|magazine|medical|sports|card|id[\-\s]*card|"
    r"misc(?:ellaneous)?|convocation|certificate|alumni|association|development|"
    r"tuition|tution|exam|registration|admission|eligibility|verification|"
    r"maint(?:enance|\.)?|supervision|material|disaster|dhwaj|hostel|mess|water|electricity|"
    r"establishment|comp\.?\s*rec\.?|veri\.?\s*of\s*rec\.?|gen\.?\s*maint\.?|"
    r"extra\s*curricular|adjustment|fine|excess|other|e[\-\s]*suvidha|e[\-\s]*charges|"
    r"cap\s*fee|statement\s*of\s*marks|internal\s*assessment|study\s*material|"
    r"study\s*center|study\s*centre|breakage|workshop|\bstd\.?\s+|o\.?m\.?s|skill\s*base|"
    r"l/y|ashamedh|ashwamedh|avishkar|academic|incidental|graduation|supply|outstanding|"
    r"psychology|committee|diary|co[\-\s]*curricular|prospectus|sale\s*of|cost\s*of|"
    r"e[\-\s]*facility|youth|accident|medical\s*help|computer|union|field\s*work|"
    r"modernisation|upgradation|transcript|saif|benevolent|refundable|caution|"
    r"training\s*programme|credit\s*base|college\s*facility|n\.?s\.?s|univer[cs]ity|"
    r"center|centre|news\s*bulletin|bulletin|paper|pro[\-\s]*rate|program\s*fee|"
    r"payment\s*amount|store\s*advance|digital\s*i?card|i[\-\s]*card|nidhi|"
    r"cul[t]?ural|emergency|head\s*charge|internet|placement|jubilee|f\.?n\.?d|"
    r"gimkhana|insurence|deposti|deposite|c\.?d\.?f|c\.?l\.?m|found|ashwamegha|"
    r"aptkalin|lead\s*college|self\s*finance|s\.?u\.?\s*fees?|regular\s*fees?|late\s*f[de])",
    flags=re.IGNORECASE,
)
_FEE_NON_ITEM_RE = re.compile(
    r"\b(?:total|sub\s*total|gross\s*total|net\s*total|fees?\s*paid|amount\s*paid|"
    r"balance|pending|amount\s*in\s*words|rupees|inr\s+|date|time|receipt\s*no|"
    r"rec\.?\s*no|roll\s*no|student\s*id|reg\.?\s*no|prn|gr\s*no|mobile|mob\.?\s*no|"
    r"phone|tel\.?\b|email|e-mail|transaction|txn|utr|cheque|bank|mode\s*of|"
    r"payment\s*(?:mode|type|details)|gst\s*no|sac\s*code|academic\s*year|batch|"
    r"semester|division|branch|section|printed\s*on|page\s*\d|copyright|"
    r"computer\s*generated|electronically\s*generated|signature|less\s*:|"
    r"note\s*:|instruction|withdrawals|housing|books|laptop|late\s*payment|"
    r"this\s*receipt|collected|hsn\s*no|a/c\s*no|account|remark|narration|"
    r"particulars\s+amount|heads\s+amount|sr\.?\s*no|fee\s*head\s*description|"
    r"budget|category|application\s*no|form\s*no|merchant|order\s*id|set\s*id|"
    r"university\s*ref|dd[\-\s]|installment|survey\s*no|address|campus|"
    r"in\s*words|amount\s*due|total\s*due|payable|receivable|total\s*course\s*fee|"
    r"total\s*fees\s*applicable|paid\s*to|paid\s*by|cheque\s*no|estd\.?)\b",
    flags=re.IGNORECASE,
)
_FEE_TOTAL_LABEL_RE = re.compile(
    r"(?:net\s*total\s*amount|grand\s*total|gross\s*total\s*amount|total\s*amount\s*paid|"
    r"total\s*fees?\s*paid(?:\s*by\s*student)?|total\s*fee\s*amount|total\s*fees?\s*applicable|"
    r"total\s*amount|receipt\s*total|total\s*due|fee\s*amount\s*paid|fees?\s*paid|"
    r"paid\s*amount(?:\s*\(\s*rs\.?\s*\))?|payment\s*amount|paid\s*fee|"
    r"tota[li1]\s*(?:\(\s*rs\.?\s*\)|in\s*rs\.?|\brs\.?)?\s*[:\-]?)",
    flags=re.IGNORECASE,
)
_FEE_TOTAL_EXCLUDE_RE = re.compile(
    r"(?:total\s*course\s*fee|total\s*pending|gross\s*amount\s*paid|sub\s*total|total\s*no)",
    flags=re.IGNORECASE,
)
_FEE_WORDS_RE = re.compile(
    r"(?:amount(?:s)?\s*in\s*words?|rupees\s*\(\s*in\s*words?\s*\)|fee\s*in\s*words?|in\s*words?)\s*[:\-]?\s*(.+)",
    flags=re.IGNORECASE,
)


def _parse_fee_num(raw: str) -> float | None:
    s = raw.strip(" /-:₹$€£")
    s = re.sub(r"(?:Rs\.?|INR|Cr\.?|/-)$", "", s, flags=re.IGNORECASE).strip()
    if not s:
        return None
    # Handle OCR reading a thousands separator as a dot (e.g. "36.750.00" or
    # "151.059.00"): the shared normaliser treats repeated separators as
    # thousands groups, so those become 36750.0 / 151059.0 as intended.
    val = normalise_number(s)
    if val is None or val < 0:
        return None
    return round(val, 2)


def _detect_currency(text: str) -> str | None:
    if re.search(r"\bCAD\b|Canadian\s*Dollars", text, re.I):
        return "CAD"
    if re.search(r"\bUSD\b", text, re.I):
        return "USD"
    if re.search(r"₹|\bINR\b|\bRs\.?\b|Rupees", text, re.I):
        return "INR"
    if re.search(r"€|\bEUR\b", text, re.I):
        return "EUR"
    if re.search(r"£|\bGBP\b", text, re.I):
        return "GBP"
    if "$" in text:
        return "USD"
    return None


def _find_fee_college(lines: list[str]) -> tuple[str | None, int | None]:
    # Collect valid institution candidates from the header, preferring specific college/university
    # names over parent trust/society lines (e.g. "Modern College..." over "Progressive Education Society's").
    fallback_trust: tuple[str, int] | None = None
    for i, ln in enumerate(lines[:14]):
        clean = re.sub(r"\s+", " ", ln).strip(" ,.;:|-")
        clean = re.sub(r"\s*STUDENT\s*COPY\s*$", "", clean, flags=re.I).strip(" ,.;:|-")
        # Strip right-column accreditation noise & glued dates before matching institutional headers.
        clean = re.split(
            r"\s+(?:accr?edited|acedited|declared\s*u\s*/\s*s|an\s+iso\b|affiliated\b)|\s*[A-Za-z]*\s*[:：]\s*\d{1,2}[-/]\d{1,2}[-/]\d{2,4}.*$",
            clean,
            maxsplit=1,
            flags=re.I,
        )[0].strip(" ,.;:|-")
        if len(clean) < 4 or _FEE_BAD_COLLEGE_RE.search(clean):
            continue
        # Combine 2-line online university banners like "JGIJAIN ProgramFeeReceipt" + "ONLINE AdmissionsOffice"
        if re.search(r"program\s*fee\s*receipt", clean, re.I) and i + 1 < len(lines) and re.search(r"\bonline\b", lines[i + 1], re.I):
            brand = re.sub(r"\bprogram\s*fee\s*receipt\b", "", clean, flags=re.I).strip()
            brand = re.sub(r"^JGI(?=[A-Z]{3,})", "", brand)
            clean = f"{brand} ONLINE".strip()
        if _FEE_INST_RE.search(clean):
            # Combine 2-line split headers like "VISHWAKARMA" + "UNIVERSITY" or "KRISHNA" + "INSTITUTE"
            if clean.upper() in ("UNIVERSITY", "INSTITUTE", "COLLEGE") and i > 0:
                prev = re.split(r"\s+(?:accr?edited|acedited|declared\s+u/s|an\s+iso\b)", lines[i - 1], maxsplit=1, flags=re.I)[0]
                prev = re.sub(r"\s+", " ", prev).strip(" ,.;:|-")
                if 3 <= len(prev) <= 30 and prev.replace(" ", "").isalpha():
                    clean = f"{prev} {clean}"
            # Join a dangling "Institute of" / "College of" / "College af" line with the following subject phrase.
            if re.search(r"\b(?:college|ins[tiu]{1,3}tut[eo])(?:\s+(?:of|af))?\s*$", clean, re.I) and i + 1 < len(lines):
                nxt = re.sub(r"\s+", " ", lines[i + 1]).strip(" ,.;:|-")
                if re.match(r"^(?:of\s+)?(?:engineering|engineoring|arts|science|commerce|management|pharmacy|technology|medical|oehedical)", nxt, re.I):
                    clean = re.sub(r"\s+af\s*$", " of", clean, flags=re.I)
                    m_sub = re.match(r"^((?:of\s+)?(?:engineering|engineoring|arts|science|commerce|management|pharmacy|technology|medical\s*sciences?))", nxt, re.I)
                    if m_sub:
                        clean = f"{clean} {m_sub.group(1)}"
            clean = re.split(
                r"\s{2,}|\b(?:Name|Academic\s*Year|Date|Receipt\s*No)\s*:",
                clean,
                maxsplit=1,
                flags=re.I,
            )[0]
            clean = clean.strip(" ,.;:|-")
            if len(clean) < 4:
                continue
            if _FEE_PARENT_TRUST_RE.search(clean):
                if fallback_trust is None:
                    fallback_trust = (clean, i)
                continue
            return clean, i
    if fallback_trust is not None:
        return fallback_trust
    # Fallback: check bottom lines (e.g. MIT-WPU footer when top header is logo-only)
    for i in range(max(0, len(lines) - 8), len(lines)):
        clean = re.sub(r"\s+", " ", lines[i]).strip(" ,.;:|-")
        if _FEE_INST_RE.search(clean) and not _FEE_BAD_COLLEGE_RE.search(clean):
            return clean, i
    # Final fallback: explicit college/university name mentioned inside body prose (e.g. Durham College)
    for i, ln in enumerate(lines):
        m_body = re.search(
            r"\b([A-Z][A-Za-z&'\- ]{2,35}\s+(?:College|University|Institute\s+of\s+Technology))\b",
            ln,
        )
        if m_body:
            cand = m_body.group(1).strip()
            if not re.search(r"^(?:this|the|your|our|admission\s+to)\b", cand, re.I):
                return cand, i
    return None, None


_FEE_BUDGET_CODE_RE = re.compile(
    r"\b[AE][.,]?\s*\d[\dBTI]?[.,]?\s*R[.,]?\s*[\dJ]{1,4}(?:[.,]\d{1,2})?\b",
    flags=re.IGNORECASE,
)


_FEE_GLUED_BEFORE_RE = re.compile(
    r"(?<=[A-Za-z])(FEES?|DEPOSIT|CHARGES?|FUND|SERVICE|REGISTRATION|EXAMINATION|EXAM|"
    r"ACTIVITY|DEVELOPMENT|LIBRARY|TUITION|TUTION|WELFARE|WELFAIRE|ACCIDENT|MEDICAL|INSURANCE|"
    r"HOSTEL|SPORTS?|GYMKHANA|MAGAZINE|MISCELLANEOUS|MISC|ELIGIBILITY|ADMISSION|"
    r"FACILITY|BREAKAGE|CENTRE|CENTER|CARD|NIDHI|LATE|WORKSHOP|COURSE|FORM|DUES|"
    r"COLLEGE|ACADEMY|INSTITUTE|INSTITUTIONS?|ENGINEERING|UNIVERSITY|GROUP|SCHOOL|"
    r"ADVANCE|PAYMENT|AMOUNT|IDENTITY|SUPERVISION|MATERIAL|MAINTENANCE|UPGRADATION|"
    r"MODERNISATION|ESTABLISHMENT|ELECTRICITY|WATER|(?<!PA)RENT|GRADUATE|FESTIVAL|SCHEME|"
    r"ALUMNI|CHARTERED|ACCOUNTANTS?|PROVISIONAL|CERTIFICATE|ONLINE|MODE|YEARS?|"
    r"PARENTS?|TEACHERS?|STAFF|ADMINISTRATIVE|HEAD|TECHNOLOGIES|TECHNOLOGY)(?!(?-i:[a-z]))",
    flags=re.IGNORECASE,
)
_FEE_GLUED_AFTER_RE = re.compile(
    r"(?<![a-zA-Z])(FEES?|DEPOSIT|CHARGES?|FUND|SERVICE|REGISTRATION|EXAMINATION|EXAM(?!INATION)|"
    r"STUDENTS?|LIBRARY|TUITION|TUTION|DEVELOPMENT|DIGITAL|COLLEGE|STUDY|HOSTEL|"
    r"SPORTS?|MEDICAL|ACCIDENT|LATE|SUPER(?!VISION)|CREDIT|BASE|OTHER|YOUTH|OVER|"
    r"TRINITY|ACADEMY|INSTITUTE|GROUP|STORE|PROVISIONAL|IDENTITY|MAINTENANCE|"
    r"HOSTEL|MESS|WATER|ELECTRICITY|POST|ONLINE|DISTANCE|MASTER|BACHELOR|DIPLOMA)(?=(?-i:[A-Z][A-Za-z]))",
    flags=re.IGNORECASE,
)


def _normalize_fee_item_spacing(name: str) -> str:
    """Restore readable spaces inside OCR-glued fee item names (e.g. 'TUTIONFEE' -> 'TUTION FEE')."""
    s = re.sub(r"\s+", " ", name).strip()
    if not s:
        return s
    # Split camelCase & acronym-to-word transitions (e.g. 'SUKStudentsAccident' -> 'SUK Students Accident').
    s = re.sub(r"(?<=[a-z]{2})(?=[A-Z])", " ", s)
    s = re.sub(r"(?<=[A-Z]{2})(?=[A-Z][a-z]{2,})", " ", s)
    # Spaces around '&', commas, opening parens, and after dotted abbreviations like 'S.U.FEES' / 'P.G.REGISTRATION'.
    s = re.sub(r"\s*&\s*", " & ", s)
    s = re.sub(r"(?<=[A-Za-z]),(?=[A-Za-z0-9(])", ", ", s)
    s = re.sub(r"(?<=[A-Za-z])\(", " (", s)
    s = re.sub(r"(?<=\.[A-Za-z]\.)(?=[A-Za-z]{2,})", " ", s)
    s = re.sub(r"(?<=[A-Za-z]{2})\.(?=[A-Z][a-z]{2,})", ". ", s)
    s = re.sub(r"(?<=\d)(YEAR|YEARS|MONTH|MONTHS)\b", r" \1", s, flags=re.IGNORECASE)
    # Split glued academic/fee-domain words and 'OF' between long words (e.g. 'ACADEMYOFENGINEERING').
    s = _FEE_GLUED_BEFORE_RE.sub(r" \1", s)
    s = _FEE_GLUED_AFTER_RE.sub(r"\1 ", s)
    s = re.sub(r"(?<=[A-Za-z]{4})(of)(?=[A-Za-z]{4,})", r" \1 ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[A-Za-z]{6})(of)(?=\s)", r" \1", s, flags=re.IGNORECASE)
    s = re.sub(r"(?<=[A-Za-z]{4})(OF)\b", r" \1", s)
    s = re.sub(r"\b(AND|THE)(?=[A-Z]{4,})", r"\1 ", s)
    s = re.sub(r"(?<=[A-Z]{4})(AND)(?=[A-Z\s])", r" \1", s)
    s = re.sub(r"\bDIGITAL\s*I\s*CARD\b", "DIGITAL I CARD", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def _extract_fee_items_from_lines(lines: list[str]) -> list[dict[str, Any]]:
    """Extract fee head line items (handles 1-col, 2-col, 3-col, multi-col, and zero-amount rows)."""
    items: list[dict[str, Any]] = []

    pair_re = re.compile(
        r"(?:\d{1,2}\.?\s+)?"
        r"([A-Za-z][A-Za-z0-9\s/&().\-',]{2,80}?)"
        r"\s+(?:₹|Rs\.?|INR|\$)?\s*"
        r"(\d{1,3}(?:[,.]\d{2,3})+(?:\.\d{1,2})?|\d{1,6}(?:\.\d{1,2})?)"
        r"(?:\s*/-|\s*Cr\.?)?(?=\s|$)",
        flags=re.IGNORECASE,
    )
    in_table = False

    for raw in lines:
        ln = re.sub(r"\s+", " ", raw).strip()
        if not ln:
            continue
        if re.search(r"\b(?:sr\.?\s*no|particulars|fee\s*head|fee\s*types|description)\b", ln, re.I) and re.search(r"\b(?:amount|rs\.?)\b", ln, re.I):
            in_table = True
            continue
        # Stop zero-amount row recovery once we hit the summary/total section.
        if in_table and _FEE_TOTAL_LABEL_RE.search(ln) and not _FEE_TOTAL_EXCLUDE_RE.search(ln):
            in_table = False
        # Strip a left-column "Student ID <num>" prefix on two-column fee tables with a currency amount.
        if re.search(r"(?:₹|Rs\.?|INR|USD|CAD|\$|€|£)\s*\d", ln, re.I):
            ln = re.sub(r"^\s*student\s*id\s*[:\-]?\s*[A-Za-z0-9/\-_]+\s+", "", ln, flags=re.I)
        # Skip narrative prose disclaimers that happen to mention "fees" and a calendar year.
        if re.search(r"\b(?:please\s+be\s+advised|are\s+quoted|students\s+may|not\s+yet\s+approved|must\s+accept|withdrawals|no\s+refunds|failure\s+to\s+attend|by\s+paying\s+your)\b", ln, re.I):
            continue
        # Strip trailing margin watermarks (e.g. "Copyright @") so valid rows sharing that line aren't dropped.
        if not re.match(r"^\s*copyright\b", ln, re.I):
            ln = re.sub(r"\s+copyright\b.*$", "", ln, flags=re.I).strip()
        if _FEE_NON_ITEM_RE.search(ln):
            continue
        if re.search(r"^\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}", ln):
            continue
        if re.search(r"\b20\d{2}\s*[-/]\s*(?:20)?\d{2}\b", ln) and not re.search(r"(?:fee|deposit|fund|charge|tuition|tution)", ln, re.I):
            continue
        had_budget_code = bool(_FEE_BUDGET_CODE_RE.search(ln))
        if not _FEE_ITEM_HEAD_RE.search(ln) and not (in_table and had_budget_code):
            continue

        # Remove leading serial numbers / account codes like "1. 0111 AR10101001"
        stripped = re.sub(r"^\s*\d{1,2}\s*[.)]?\s+", "", ln)
        stripped = re.sub(r"\b\d{4}\s+AR\d+[A-Z]?\s+", "", stripped)
        # Remove bracketed fee codes like "(111016)" or budget codes like "A.59.R.1.2" / "A59.R.1" / "E.3.R49"
        stripped = re.sub(r"\(\s*\d{5,8}\s*\)", "", stripped)
        stripped = _FEE_BUDGET_CODE_RE.sub("", stripped)
        # Strip trailing "/24-25" or "/ 2223" fiscal-year tags
        stripped = re.sub(r"\s*/\s*\d{2,4}(?:-\d{2})?\b", "", stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip()

        matches = list(pair_re.finditer(stripped))
        if len(matches) == 1:
            m0 = matches[0]
            tail = stripped[m0.end() :]
            m_tail_amt = re.fullmatch(
                r"\s+(?:₹|Rs\.?|INR|\$)?\s*(\d{1,3}(?:[,.]\d{2,3})+(?:\.\d{1,2})?|\d{1,6}(?:\.\d{1,2})?)(?:\s*/-|\s*Cr\.?)?\s*",
                tail,
                flags=re.IGNORECASE,
            )
            if m_tail_amt:
                # Embedded label number followed by the real trailing amount (e.g. "Psychology Fees 1 9000").
                name_part = m0.group(0).strip(" .:-|,")
                amt_raw = m_tail_amt.group(1)
            else:
                name_part = m0.group(1).strip(" .:-|,")
                amt_raw = m0.group(2)
            amt = _parse_fee_num(amt_raw)
            if amt is not None and len(name_part) >= 3 and _FEE_ITEM_HEAD_RE.search(name_part):
                if 1990 <= amt <= 2035 and not re.search(r"\.\d{2}", amt_raw) and (len(name_part) > 38 or not re.search(r"fee|deposit|charge|fund", name_part, re.I)):
                    continue
                if 0 <= amt < 10_000_000:
                    in_table = True
                    items.append({"name": _normalize_fee_item_spacing(name_part), "amount": amt})
        elif len(matches) > 1:
            for m in matches:
                name_part = m.group(1).strip(" .:-|,")
                amt = _parse_fee_num(m.group(2))
                if amt is None or len(name_part) < 3 or not _FEE_ITEM_HEAD_RE.search(name_part):
                    continue
                if 0 <= amt < 10_000_000:
                    in_table = True
                    items.append({"name": _normalize_fee_item_spacing(name_part), "amount": amt})
        elif (had_budget_code or (in_table and not re.search(r"\d", stripped))) and len(stripped) >= 3:
            # Recover zero-amount fee rows (explicit 0/NIL/O/- or OCR-dropped single-digit "0")
            # (e.g. "Examination Late Fee A.59.R.1", "Caution Money NIL", "Bils Payble Alc E.3.R24").
            clean_zero = re.sub(r"\s+(?:NIL|N/?A|O|-+)\s*$", "", stripped, flags=re.IGNORECASE).strip(" .:-|,")
            has_serial = bool(re.match(r"^\d{1,2}\s*[.)]?\s+", ln))
            if (
                (_FEE_ITEM_HEAD_RE.search(clean_zero) or (in_table and had_budget_code))
                and len(clean_zero) >= 3
                and not re.search(r"[:=]", clean_zero)
                and not re.search(r"\b(?:college|university|institute|school|academy|mahavidyalaya|received|receipt|student\s*copy|seal|remarks|words|issued)\b", clean_zero, re.I)
            ):
                # Merge short wrapped continuation lines (e.g. "Welfare Fund" below "... Administrative Staff")
                # into the previous item instead of creating a phantom $0 row.
                if (
                    not had_budget_code
                    and not has_serial
                    and items
                    and len(clean_zero.split()) <= 3
                    and len(items[-1]["name"]) >= 28
                    and not re.search(r"\b(?:fee|fees|deposit|fund|charges|form|nidhi|hostel)\s*$", items[-1]["name"], re.I)
                ):
                    items[-1]["name"] = _normalize_fee_item_spacing(f"{items[-1]['name']} {clean_zero}")
                elif had_budget_code or has_serial or len(clean_zero.split()) >= 2:
                    items.append({"name": _normalize_fee_item_spacing(clean_zero), "amount": 0.0})

    return items


def _find_labeled_value(lines: list[str], label_pattern: str) -> tuple[str | None, int | None]:
    pat = re.compile(label_pattern, flags=re.IGNORECASE)
    for i, ln in enumerate(lines):
        m = pat.search(ln)
        if m:
            val = m.group(1).strip(" :;-|,.")
            if val:
                return val, i
    return None, None


def extract_fee_receipt_fields(
    text_lines: list[TextLine],
) -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, Any] | None], dict[str, float | None]]:
    """Extract structured institutional fee receipt fields with evidence and null reasons."""
    import unicodedata

    lines = [
        re.sub(r"\s+", " ", unicodedata.normalize("NFKC", tl.text)).strip()
        for tl in text_lines
        if tl.text.strip()
    ]
    full_text = "\n".join(lines)

    college_name, college_idx = _find_fee_college(lines)

    student_name, stu_idx = _find_labeled_value(
        lines,
        r"(?:name\s*of\s*(?:the\s*)?student|student(?:'s)?\s*name|received\s*(?:with\s*thanks\s*)?from(?:\s*mr\.?/ms\.?)?|receipt\s*from|rec\.?\s*from)\s*(?:[:：\-]\s*|\s*)([A-Za-z][A-Za-z.\s]{2,55}?)(?=\s+(?:academic|student[\s\-]*id|e[nr]?roll\w*|reg|form|division|roll|adm|class|course|program|prn|fee\s*type|year|semester|date|receipt|mob|phone|email|cat|branch|paying)|$)",
    )
    if not student_name:
        # Match standalone "Name" / "1. Name" while strictly excluding "Mother Name" / "Father Name" / "Faculty Name"
        student_name, stu_idx = _find_labeled_value(
            lines,
            r"(?:^\s*(?:\d+\.\s*)?|\s)(?<!mother\s)(?<!mothers\s)(?<!mother's\s)(?<!father\s)(?<!fathers\s)(?<!father's\s)(?<!faculty\s)(?<!bank\s)(?<!branch\s)(?<!study\s)(?<!center\s)(?<!programme\s)(?<!program\s)(?<!section\s)(?<!account\s)(?<!student)name\s*(?:[:：\-]\s*|\s+)(?:H-)?([A-Za-z][A-Za-z.\s]{2,55}?)(?=\s*(?:\()|\s+(?:\d+\.\s*reg|academic|student\s*id|id\s*:|admn|e[nr]?roll\w*|reg\.?\s*id|reg\.?\s*no|paying|class|course|prn|gr/?prn|roll|date|receipt|mob|phone|year|semester|fee|tuition)|$)",
        )
    if student_name:
        student_name = re.sub(r"\s+", " ", student_name).strip(" :;-|,.")
        if re.search(
            r"^(?:tuition|fee|particulars|head|description|of\s+programme|code|price|amount|details)\b",
            student_name,
            re.I,
        ):
            student_name, stu_idx = None, None

    # First check explicit year+receipt_no glued case like "26 August, 2020801549/2021"
    receipt_no, rec_idx = _find_labeled_value(
        lines,
        r"(?:fee\s*receipt\s*number|(?:receipt|recalpt)\s*n[oa]\.{0,2}|rec\.?\s*no\.{0,2}|n[oa]\.?\s*r[eo]c[eo][il]p?t|challan\s*no\.{0,2}|bill\s*no\.{0,2}|vou\.?\s*no\.{0,2})\s*[:：\-.,]?\s*([A-Za-z0-9][A-Za-z0-9./\-_]{1,35})",
    )
    if not receipt_no:
        # Bank/gateway e-receipts sometimes label the unique receipt identifier as "REFERENCE NO".
        receipt_no, rec_idx = _find_labeled_value(
            lines,
            r"(?:reference\s*no\.?)\s*[:：\-.,]?\s*([A-Za-z0-9][A-Za-z0-9./\-_]{3,35})",
        )
    if receipt_no and not any(c.isdigit() for c in receipt_no):
        receipt_no, rec_idx = None, None
    if receipt_no is None:
        for i, ln in enumerate(lines[:10]):
            if re.search(r"(?:receipt\s*no|rec\.?\s*no)", ln, re.I):
                gm_rec = re.search(r"(?:20\d{2})(\d{4,10}/\d{2,4})", ln)
                if gm_rec:
                    receipt_no, rec_idx = gm_rec.group(1), i
                    break

    # Prefer an explicit Roll No. over generic Reg.No / PRN when both appear on the same receipt.
    roll_number, roll_idx = _find_labeled_value(
        lines,
        r"(?:roll\s*no\.?)\s*[:：\-]?\s*([A-Za-z0-9][A-Za-z0-9/\-_]{1,28})",
    )
    if roll_number and (roll_number.lower() in ("n.a", "na", "no", "number") or not any(c.isdigit() for c in roll_number)):
        roll_number, roll_idx = None, None
    if not roll_number:
        roll_number, roll_idx = _find_labeled_value(
            lines,
            r"(?:student[\s\-]*[il]d\.?|application\s*id|applicant\s*no\.?|admn\.?\s*no\.?|enrollment\s*no\.?|registration\s*number(?:/enrollment\s*number)?|n[oa]\.?\s*r[eo]g[il]strat[il]o[n]?|gr/?prn\s*no\.?|gr\s*no\.?|prn|reg\.?\s*no\.?|reg\.?\s*id|control\s*number|set\s*id|\bid\b)\s*[:：\-]?\s*([A-Za-z0-9][A-Za-z0-9/\-_]{1,28}(?:\s+(?=[A-Za-z0-9]{1,8}/)[A-Za-z0-9/\-_]{1,20})?)",
        )
        if roll_number and "/" in roll_number:
            # Rejoin single OCR space inside slash-separated registration codes (e.g. "YCCE/MTEC H/2024-2518")
            roll_number = re.sub(r"\s+", "", roll_number)
    if not roll_number:
        # Handle wrapped label where value sits on the next line (e.g. "SET ID\n: 225300016")
        for i, ln in enumerate(lines[:-1]):
            if re.search(r"(?:registration\s*number|enrollment\s*number|roll\s*no|student[\s\-]*id|set\s*id)", ln, re.I):
                nxt = lines[i + 1].strip()
                m_nxt = re.match(r"^[:\-]?\s*([A-Za-z0-9][A-Za-z0-9/\-_]{4,25})$", nxt)
                if m_nxt and any(c.isdigit() for c in m_nxt.group(1)):
                    roll_number, roll_idx = m_nxt.group(1), i + 1
                    break
    if roll_number and (roll_number.lower() in ("n.a", "na", "no", "number") or not any(c.isdigit() for c in roll_number)):
        roll_number, roll_idx = None, None

    date_val = date_idx = None
    _month_pat = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*"
    _ord_date_re = re.compile(rf"(\d{{1,2}}(?:st|nd|rd|th)?\s*\.?\s*{_month_pat},?\s*(?:20\d{{2}}|\d{{2}}))", re.I)
    _iso_glued_re = re.compile(r"(20\d{2}[-/]\d{2}[-/]\d{2})")
    _date_label_re = re.compile(
        r"(?:receipt\s*date|payment\s*date|transaction\s*date|fee\s*payment\s*date|^\s*date|\bdate\s*[:：])",
        re.I,
    )
    for i, ln in enumerate(lines):
        dm_lbl = _date_label_re.search(ln)
        if dm_lbl:
            if re.search(r"printed\s*on|due\s*date|start\s*date|completion\s*date|cheque\s*date", ln, re.I):
                continue
            # Search ONLY after the matched Date label so receipt numbers like "24-25/30" never hijack Date.
            tail = ln[dm_lbl.end() :]
            om = _ord_date_re.search(tail)
            if om:
                date_val, date_idx = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", om.group(1), flags=re.I), i
                break
            d, _ = find_date([tail])
            if not d:
                gm = _iso_glued_re.search(tail)
                if gm:
                    d = gm.group(1)
            if d:
                date_val, date_idx = d, i
                break
    if date_val is None:
        date_val, date_idx = find_date(lines)

    academic_year, ay_idx = _find_labeled_value(
        lines,
        r"(?:academic\s*year|a\.?y\.?|batch|year)\s*[:\-(\s]{1,4}\s*(20\d{2}\s*[-/]\s*(?:20)?\d{2})",
    )
    if not academic_year:
        academic_year, ay_idx = _find_labeled_value(
            lines,
            r"\b(20\d{2}\s*[-/]\s*(?:20\d{2}|2[0-9]|3[0-9]))(?!\s*[-/]\d{2})(?=\b|[A-Za-z])",
        )
    if not academic_year:
        # Compact 4-digit academic year (e.g. "Academic Yea: : 2425" or "Regular Fees / 2425" -> "2024-2025")
        for i, ln in enumerate(lines):
            mc = re.search(r"(?:academic\s*yea[r:]?|regular\s*fees\s*/)\s*[:\s]*(\d{2})(\d{2})\b", ln, re.I)
            if mc:
                y1, y2 = int(mc.group(1)), int(mc.group(2))
                if 20 <= y1 <= 35 and y2 == y1 + 1:
                    academic_year, ay_idx = f"20{y1}-20{y2}", i
                    break
    if not academic_year:
        # Fiscal/academic span such as "FROM 1-APR-24 TO 31-MAR-25"
        for i, ln in enumerate(lines):
            mf = re.search(r"from\s*\d{1,2}[-/\s]*(?:apr|april|jun|june|jul|july)[-/\s]*(\d{2,4})\s*to\s*\d{1,2}[-/\s]*(?:mar|march|may|jun|june)[-/\s]*(\d{2,4})", ln, re.I)
            if mf:
                y1 = int(mf.group(1))
                y2 = int(mf.group(2))
                y1 = y1 + 2000 if y1 < 100 else y1
                y2 = y2 + 2000 if y2 < 100 else y2
                if y2 == y1 + 1:
                    academic_year, ay_idx = f"{y1}-{y2}", i
                    break

    # Prefer explicit programme/program/degree labels before generic "class" (e.g. fee_1.pdf).
    course, course_idx = _find_labeled_value(
        lines,
        r"\b(?:program(?:me)?\s*name|name\s*of\s*programme|branch\s*/\s*std|standard|stream|degree|programm?|course)\s*[:\-]\s*([A-Za-z0-9][A-Za-z0-9.\-()/&:,\s]{1,95}?)(?=\s+(?:academic|division|roll|section|fee\s*type|semester|year|branch|faculty|student|receipt|batch|department|ref\s*no|appl|total|paying|gr\s*no|standard)|$)",
    )
    if not course:
        course, course_idx = _find_labeled_value(
            lines,
            r"\b(?:course\s*applied\s*for|program(?:me)?\s*name|name\s*of\s*programme|degree|program(?:me)?|course)\s+([A-Za-z0-9][A-Za-z0-9.\-()/&:,\s]{1,95}?)(?=\s+(?:academic|division|roll|section|fee\s*type|semester|year|branch|faculty|student|receipt|batch|department|ref\s*no|appl|total|graduation|length|code)|$)",
        )
    if not course:
        course, course_idx = _find_labeled_value(
            lines,
            r"\b(?:class|ciass)\s*[:\-]?\s*([A-Za-z0-9][A-Za-z0-9.\-()/&,\s]{1,65}?)(?=\s+(?:academic\s*year|division|roll|section|fee\s*type|semester|branch|faculty|student|receipt|batch|www\.)|$)",
        )
    if course and re.fullmatch(r"(?:FY|SY|TY|I{1,3})", course.strip(), re.I):
        br, br_idx = _find_labeled_value(
            lines,
            r"\bbranch\s*[:\-]\s*([A-Za-z][A-Za-z.\s()\-&]{3,65}?)(?=\s+(?:div|roll|sec|year|sem|date|fee)|$)",
        )
        if br and re.search(r"(?:master|bachelor|m\.?sc|m\.?tech|mba|mca|b\.?tech|b\.?sc|diploma)", br, re.I):
            course, course_idx = unglue(br), br_idx
    if course and (
        course.lower() in ("receipt", "details", "name", "code", "fee", "fees")
        or re.search(r"^(?:fee|fees|year|type)\b|\b\d{3,}\.\d{2}\b", course, re.I)
    ):
        course, course_idx = None, None
    if not course:
        for i, ln in enumerate(lines):
            mn = re.search(r"\b((?:M\.?A\.?|M\.?Sc\.?|M\.?Com\.?|M\.?Pharm|B\.?Tech\.?|B\.?Sc\.?|MBA|MCA)\b\s*(?:Part\s*\d+|I{1,3}|[A-Za-z().\- ]{0,25})?)\s+(?:Admission\s+Fees|Fee)\b", ln, re.I)
            if mn and not re.search(r"\b(?:magazine|magezire|library|gymkhana|medical|sports|misc)\b", mn.group(1), re.I):
                course, course_idx = mn.group(1).strip(), i
                break
    if not course:
        for i, ln in enumerate(lines):
            if re.search(r"\bMaster\s+of\s+[A-Za-z ]{4,40}\b", ln, re.I):
                course, course_idx = re.search(r"\b(Master\s+of\s+[A-Za-z ]{4,40})", ln, re.I).group(1).strip(), i
                break
    if not course:
        # Unlabeled degree + year + hyphenated specialization (e.g. "S1A - MSC I -ANA CHEM.")
        for i, ln in enumerate(lines):
            ms = re.search(r"\b((?:M\.?Sc\.?|B\.?Sc\.?|M\.?Com|B\.?Com|M\.?Tech|B\.?Tech|MBA|MCA)\s+(?:I{1,3}|[1-4])\s*[-–]\s*[A-Za-z][A-Za-z\s.&]{2,25}?)(?=\s*\.?\s*\b(?:roll|reg|adm|date|student)\b|$)", ln, re.I)
            if ms and not re.search(r"\b(?:fee|fees|amount|receipt|total)\b", ms.group(1), re.I):
                course, course_idx = re.sub(r"\s*-\s*", " - ", ms.group(1)).strip(" .,-"), i
                break

    payment_mode, pm_idx = _find_labeled_value(
        lines,
        r"(?:mode\s*of\s*(?:payment|instrum[ae]nt|receiving\s*the\s*fee)|payment\s*(?:mode|type)|pay\s*mode|transaction\s*type|received\s*thru)\s*[:\-]?\s*([A-Za-z][A-Za-z\s\-/]{1,28}?)(?=\s*(?:\*|,\s*transaction|\s+(?:online\s*tr|txn|utr|cheque|bank|transaction\s*num|dd|ref|date|no\.|paid\s*amount|seal))|$)",
    )
    if payment_mode and re.search(r"(?:towards\s*fees|drawn\s*on|cheque\s*no|details\s*of)", payment_mode, re.I):
        payment_mode, pm_idx = None, None
    if not payment_mode:
        for i, ln in enumerate(lines):
            if re.search(r"\b(?:by\s*dd|dd\s*no\.?\s*:)\b", ln, re.I):
                payment_mode, pm_idx = "DD", i
                break
            mpb = re.search(r"(?:paid\s*by\s*[:\-]?\s*|received\s*by\s*|fee\s*receipt\s+)(cash|online|card|cheque|upi|neft|rtgs|dd)\b|\b(cash)\s+receipt\b", ln, re.I)
            if mpb:
                payment_mode, pm_idx = (mpb.group(1) or mpb.group(2)).title(), i
                break
            if re.search(r"\bpayment\s*mode\b.*\b(?:drawn\s*on|dd\s*no|cheque\s*no|date)\b", ln, re.I) and i + 1 < len(lines):
                m_tbl_pm = re.match(r"^\s*(online|cash|card|cheque|upi|neft|rtgs|dd)\b", lines[i + 1], re.I)
                if m_tbl_pm:
                    payment_mode, pm_idx = m_tbl_pm.group(1).title(), i + 1
                    break
            if re.search(r"\beasebuzz\b", ln, re.I):
                payment_mode, pm_idx = "EASEBUZZ", i
                break
            if re.search(r"\bonline\s+(?:payment|transaction\s*receipt)\b", ln, re.I) and not re.search(r"\bonline\s+payment\s+details\b", ln, re.I):
                payment_mode, pm_idx = ("ONLINE PAYMENT" if "online payment" in ln.lower() else "Online"), i
                break
            if re.search(r"\(\s*by\s+cash\s*\)", ln, re.I):
                payment_mode, pm_idx = "Cash", i
                break
            if re.search(r"\butr\s*no\s*:", ln, re.I):
                payment_mode, pm_idx = "UTR", i
                break
            mb = re.search(r"\bby\s+(cash|card|cheque|upi|neft|rtgs|dd|online)\b", ln, re.I)
            if mb:
                payment_mode, pm_idx = mb.group(1).title(), i
                break
            if re.search(r"payment\s+made\s+through\b.*\b(?:net\s*banking|debit\s*cards?|credit\s*cards?|pg|online)\b", ln, re.I):
                payment_mode, pm_idx = "Online", i
                break

    # Fee items & calculated sum
    fee_items = _extract_fee_items_from_lines(lines)
    if not fee_items:
        # Vertical key-value bank/gateway receipts ("PURPOSE OF THE FEE Second Year Fee" + "AMOUNT Rs. 21100")
        purpose_val, _ = _find_labeled_value(lines, r"(?:purpose\s*of\s*(?:the\s*)?fee|fee\s*purpose)\s*[:\-]?\s*(.+)")
        amt_ln, _ = _find_labeled_value(lines, r"^\s*amount\s*[:\-]?\s*(?:₹|Rs\.?|INR|\$)?\s*(\d[\d,.]*)")
        if purpose_val and amt_ln:
            pv = _parse_fee_num(amt_ln)
            if pv is not None and pv > 0:
                fee_items = [{"name": purpose_val.strip(" :.-"), "amount": pv}]
    fee_sum = (
        round(sum(float(it["amount"]) for it in fee_items if isinstance(it.get("amount"), (int, float))), 2)
        if fee_items
        else None
    )

    total_amount = total_idx = None
    total_is_grand = False
    for i, ln in enumerate(lines):
        if re.search(r"(?:transaction\s*charges?|gross\s*amount\s*paid|total\s*pending\s*fee|pending\s*fee|balance\s*amount)", ln, re.I):
            continue
        if _FEE_TOTAL_LABEL_RE.search(ln) and not _FEE_TOTAL_EXCLUDE_RE.search(ln):
            # Take the FIRST amount immediately following the total label so trailing fields
            # like "Cheque No.: 001361" or "Payment Type..." never overwrite the real total!
            m = _FEE_TOTAL_LABEL_RE.search(ln)
            tail = ln[m.end() :] if m else ln
            tail = re.split(
                r"\b(?:cheque\s*no|payment\s*type|payment\s*mode|mode\s*of|bank\s*name|utr|txn|ref\s*no)\b",
                tail,
                maxsplit=1,
                flags=re.I,
            )[0]
            nums = _FEE_AMOUNT_TOKEN_RE.findall(tail)
            if not nums and i + 1 < len(lines):
                # Next-line value (e.g. "TOTAL DUE" followed by "Full-time $19,318.88")
                nums = re.findall(r"(?:₹|Rs\.?|INR|USD|CAD|\$|€|£)\s*(\d{1,3}(?:[,.]\d{2,3})+(?:\.\d{1,2})?|\d{1,7}(?:\.\d{1,2})?)", lines[i + 1], re.I)
            if nums:
                cand = _parse_fee_num(nums[0])
                # Repair OCR-split total digits like "21,85 200" -> 21852.00 when it reconciles with fee_sum
                if fee_sum is not None and len(nums) >= 2 and cand is not None and abs(cand - fee_sum) > 1.0:
                    joined = re.sub(r"[,\s]", "", nums[0] + nums[1])
                    if joined.endswith("00") and len(joined) >= 5:
                        alt = _parse_fee_num(joined[:-2] + "." + joined[-2:])
                        if alt is not None and abs(alt - fee_sum) <= 1.0:
                            cand = alt
                if cand is not None and cand > 0:
                    is_grand = bool(re.search(r"\b(?:grand\s*total|net\s*total\s*amount|total\s*fees?\s*paid|total\s*amount\s*paid)\b", ln, re.I))
                    if total_amount is None or is_grand or not total_is_grand:
                        total_amount = cand
                        total_idx = i
                        total_is_grand = is_grand

    if total_amount is None:
        for i, ln in enumerate(lines):
            if _FEE_WORDS_RE.search(ln):
                wnums = _FEE_AMOUNT_TOKEN_RE.findall(ln)
                if wnums:
                    cand = _parse_fee_num(wnums[-1])
                    if cand is not None and cand > 0:
                        total_amount, total_idx = cand, i
                        break
    if total_amount is None and fee_sum is not None and fee_items:
        # Standalone bare total cell matching fee_sum (e.g. unlabelled total row "20000.00").
        for i, ln in enumerate(lines):
            if re.fullmatch(r"\s*[:\-]?\s*(?:₹|Rs\.?|INR)?\s*(\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d{3,7}(?:\.\d{1,2})?)\s*", ln, re.I):
                cand = _parse_fee_num(ln)
                if cand is not None and abs(cand - fee_sum) <= 1.0:
                    total_amount, total_idx = cand, i
                    break
    if total_amount is None:
        for i, ln in enumerate(lines):
            mbd = re.search(r"\bby\s*(?:dd|cash|cheque|upi|neft|rtgs)\s*(?:rs\.?|₹|inr)?\s*(\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d{3,7}(?:\.\d{1,2})?)", ln, re.I)
            if mbd:
                cand = _parse_fee_num(mbd.group(1))
                if cand is not None and cand > 0:
                    total_amount, total_idx = cand, i
                    break
    if total_amount is None:
        for i, ln in enumerate(lines):
            mb = re.search(r"\b(?:bank|8ank)\s*\.?\s*[:\-]\s*(?:₹|Rs\.?|INR)?\s*(\d{3,7}(?:\.\d{2})?)", ln, re.I)
            if mb:
                cand = _parse_fee_num(mb.group(1))
                if cand is not None and cand > 0:
                    total_amount, total_idx = cand, i
                    break

    # Keep only the most common, reliable fee receipt fields (null when missing).
    college_name = normalize_spacing(college_name, mode="fee")
    student_name = normalize_spacing(student_name, mode="general")
    course = normalize_spacing(course, mode="fee")
    payment_mode = normalize_spacing(payment_mode, mode="general")
    fields: dict[str, Any] = {
        "document_type": "fee_receipt",
        "college_name": college_name,
        "student_name": student_name,
        "roll_number": roll_number,
        "receipt_no": receipt_no,
        "date": date_val,
        "academic_year": academic_year,
        "course": course,
        "payment_mode": payment_mode,
        "fee_items": fee_items,
        "fee_sum": fee_sum,
        "total_amount": total_amount,
        "full_text_preview": " ".join(lines)[:500],
        "full_text": full_text,
    }

    idx_map = {
        "college_name": college_idx,
        "student_name": stu_idx,
        "roll_number": roll_idx,
        "receipt_no": rec_idx,
        "date": date_idx,
        "academic_year": ay_idx,
        "course": course_idx,
        "payment_mode": pm_idx,
        "total_amount": total_idx,
    }

    evidence: dict[str, dict[str, Any] | None] = {}
    ocr_scores: dict[str, float | None] = {}
    null_reasons: dict[str, str] = {}

    for k, idx in idx_map.items():
        if fields[k] is None:
            evidence[k] = None
            ocr_scores[k] = None
            null_reasons[k] = "no_text_detected" if not lines else "not_found_in_document"
        elif idx is not None and 0 <= idx < len(text_lines):
            tl = text_lines[idx]
            evidence[k] = {"source_text": tl.text}
            ocr_scores[k] = tl.confidence
        else:
            evidence[k] = None
            ocr_scores[k] = None

    if fee_sum is None:
        null_reasons["fee_sum"] = "no_fee_items_detected"
        evidence["fee_sum"] = None
        ocr_scores["fee_sum"] = None
    else:
        evidence["fee_sum"] = {
            "source_text": f"sum of {len(fee_items)} fee items = {fee_sum:.2f}",
            "derived": True,
        }
        ocr_scores["fee_sum"] = (
            round(sum(tl.confidence for tl in text_lines) / len(text_lines), 3) if text_lines else 0.6
        )

    return fields, null_reasons, evidence, ocr_scores
