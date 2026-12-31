"""Dynamic, schema-free receipt extraction (no LLMs).

Discovers fields, tables, types, and normalized keys directly from each receipt's
bounding-box layout, key-value pairs, table headers/columns, and unlabelled patterns.
"""

from __future__ import annotations

import re
from typing import Any

from .key_normalizer import normalize_key, to_snake_case
from .layout import LayoutCell, LayoutRow, assign_cell_to_column, build_layout, cluster_columns
from .rules import (
    find_date,
    find_items,
    find_merchant,
    find_phone,
    find_server,
    find_store_address,
    find_table,
    find_time,
    normalize_spacing,
)
from .schemas import TextLine
from .value_typing import detect_value_type, parse_money

_TABLE_HEADER_TOKENS = {
    "item", "items", "iten", "description", "desc", "particulars", "product", "name",
    "qty", "quantity", "qnty", "wt", "weight", "unit", "uom",
    "hsn", "sac", "sku", "code", "barcode",
    "rate", "price", "mrp", "unit price", "rate/unit",
    "disc", "discount", "tax", "gst", "vat", "cgst", "sgst",
    "amt", "amount", "total", "value", "net",
}

_SUMMARY_STOP_RE = re.compile(
    r"\b(?:sub\s*-?\s*total|subtotal|grand\s*total|net\s*total|total\s*amount|"
    r"gross\s*a[mn]{1,2}[ou]{1,2}nt|gross\s*amt|"
    r"amount\s*due|amt\s*payable|amount\s*payable|balance\s*due|net\s*payable|"
    r"sales\s*tax|total\s*tax|vat\s*amount|cgst|sgst|igst|gst\s*payable|"
    r"gratuity|service\s*charge|tips?|discount|cash\s*tendered|change\s*due|"
    r"visa|mastercard|amex|debit\s*card|credit\s*card|tender|amount\s*paid|"
    r"thank\s*you|visit\s*again|amount\s*in\s*words)\b",
    re.I,
)

_INLINE_KV_RE = re.compile(
    r"(?:^|(?<=[\s\-,]))([A-Za-z][A-Za-z0-9 ./&]{1,24}?)\s*[:#]\s*([^\s:][^:]{0,60}?)(?=\s+[A-Za-z][A-Za-z0-9 ./&]{1,20}\s*[:#]|$)"
)

_TRAILING_VAL_RE = re.compile(
    r"^(?P<label>[A-Za-z][A-Za-z0-9 .&/\-%()]{1,32}?)\s+"
    r"(?P<val>(?:[₹$€£]|Rs\.?|INR)?\s*-?(?:\d{1,3}(?:,\d{2,3})+|\d{1,6})(?:[.,]\d{1,2})?\s*%?\s*(?:/-)?)$",
    re.I,
)

_HEADER_GLUED_SPLIT_RE = re.compile(r"[/|]+|(?<=[a-z])(?=[A-Z])")


def _split_header_tokens(text: str) -> list[str]:
    parts = [p.strip() for p in _HEADER_GLUED_SPLIT_RE.split(text) if p.strip()]
    out: list[str] = []
    for p in parts:
        out.extend(w for w in p.split() if w)
    return out


def _is_table_header_row(row: LayoutRow) -> bool:
    if ":" in row.text:
        return False
    tokens = {t.lower().strip(".:#-") for t in _split_header_tokens(row.text)}
    hits = len(tokens & _TABLE_HEADER_TOKENS)
    if hits >= 2:
        return True
    if len(row.cells) >= 3 and hits >= 1:
        return True
    return False


def _normalize_col_name(raw_header: str) -> str:
    low = raw_header.lower().strip(".:#- ")
    if low in ("iten", "item", "items", "description", "desc", "particulars", "product", "item name"):
        return "name"
    if low in ("qty", "quantity", "qnty"):
        return "qty"
    if low in ("amt", "amount", "total", "line total"):
        return "price"
    if low in ("unit price", "rate/unit", "rate"):
        return "rate"
    if low in ("disc", "discount"):
        return "discount"
    return to_snake_case(low)


def _extract_dynamic_table(
    rows: list[LayoutRow],
    text_lines: list[TextLine],
) -> tuple[dict[str, Any] | None, set[int]]:
    """Detect item table, extract header columns or infer columns from alignment/types."""
    used_rows: set[int] = set()
    header_idx: int | None = None
    for idx, r in enumerate(rows):
        if _is_table_header_row(r):
            header_idx = idx
            break

    if header_idx is not None:
        header_row = rows[header_idx]
        # Build header columns from cells (splitting multi-token header cells if needed)
        col_specs: list[tuple[str, float, float]] = []
        for c in header_row.cells:
            sub_toks = [t for t in _split_header_tokens(c.text) if t.lower() not in ("gr", "wt")]
            if len(sub_toks) >= 2 and any(t.lower() in _TABLE_HEADER_TOKENS for t in sub_toks):
                step = c.width / len(sub_toks)
                for k, tok in enumerate(sub_toks):
                    col_specs.append((_normalize_col_name(tok), c.x0 + k * step, c.x0 + (k + 1) * step))
            else:
                col_specs.append((_normalize_col_name(c.text), c.x0, c.x1))

        # Deduplicate column names
        seen_cols: dict[str, int] = {}
        col_names: list[str] = []
        col_bounds: list[tuple[float, float]] = []
        for cname, cx0, cx1 in col_specs:
            if cname in seen_cols:
                seen_cols[cname] += 1
                cname = f"{cname}_{seen_cols[cname]}"
            else:
                seen_cols[cname] = 1
            col_names.append(cname)
            col_bounds.append((cx0, cx1))

        body_rows: list[LayoutRow] = []
        for r in rows[header_idx + 1 :]:
            if _SUMMARY_STOP_RE.search(r.text):
                break
            # Stop if row has only a single non-numeric footer-like text after we already collected items
            if body_rows and len(r.cells) == 1 and parse_money(r.text) is None and not any(ch.isdigit() for ch in r.text):
                break
            if any(parse_money(c.text) is not None for c in r.cells) or len(r.cells) >= 2:
                body_rows.append(r)
                used_rows.add(r.row_idx)

        if body_rows:
            used_rows.add(header_row.row_idx)
            items_out: list[dict[str, Any]] = []
            col_types: dict[str, str] = {}
            confs: list[float] = []
            for br in body_rows:
                row_dict: dict[str, Any] = {}
                # If OCR glued multiple trailing numbers into the last cell, split them
                expanded_cells: list[LayoutCell] = []
                for c in br.cells:
                    nums = c.text.split()
                    if len(nums) >= 2 and all(parse_money(n) is not None or n.isdigit() for n in nums):
                        step = c.width / len(nums)
                        for k, tok in enumerate(nums):
                            expanded_cells.append(
                                LayoutCell(tok, c.x0 + k * step, c.y0, c.x0 + (k + 1) * step, c.y1, c.confidence)
                            )
                    else:
                        expanded_cells.append(c)

                for c in expanded_cells:
                    ci = assign_cell_to_column(c, col_bounds)
                    cname = col_names[ci]
                    tval, ttype = detect_value_type(c.text, key_hint=cname)
                    if cname == "qty" and isinstance(tval, (int, float)):
                        tval = int(tval) if float(tval).is_integer() else tval
                        ttype = "number"
                    if cname in row_dict and isinstance(row_dict[cname], str) and isinstance(tval, str):
                        row_dict[cname] = f"{row_dict[cname]} {tval}".strip()
                    else:
                        row_dict[cname] = tval
                    col_types.setdefault(cname, ttype)
                if row_dict:
                    items_out.append(row_dict)
                    confs.append(br.confidence)

            if items_out:
                return (
                    {
                        "value": items_out,
                        "type": "table",
                        "raw_label": header_row.text,
                        "confidence": round(sum(confs) / len(confs), 3),
                        "columns": col_types,
                    },
                    used_rows,
                )

    # Fallback: headerless table inference using existing item detector + layout columns
    raw_lines = [tl.text for tl in text_lines]
    legacy_items = find_items(raw_lines)
    if legacy_items:
        # Mark matching rows as used so KV doesn't re-parse item lines
        item_names = {str(it.get("name", "")).lower() for it in legacy_items}
        confs = []
        for r in rows:
            low = r.text.lower()
            if any(nm and nm[:8] in low for nm in item_names):
                used_rows.add(r.row_idx)
                confs.append(r.confidence)
        typed_items: list[dict[str, Any]] = []
        for it in legacy_items:
            entry: dict[str, Any] = {}
            if it.get("quantity") is not None:
                entry["qty"] = int(it["quantity"])
            if it.get("name"):
                entry["name"] = str(it["name"])
            if it.get("price") is not None:
                entry["price"] = round(float(it["price"]), 2)
            typed_items.append(entry)
        col_types = {}
        if any("qty" in x for x in typed_items):
            col_types["qty"] = "number"
        if any("name" in x for x in typed_items):
            col_types["name"] = "string"
        if any("price" in x for x in typed_items):
            col_types["price"] = "money"
        avg_c = round(sum(confs) / len(confs), 3) if confs else (
            round(sum(tl.confidence for tl in text_lines) / max(1, len(text_lines)), 3)
        )
        return (
            {
                "value": typed_items,
                "type": "table",
                "raw_label": None,
                "confidence": avg_c,
                "columns": col_types,
            },
            used_rows,
        )

    return None, used_rows


def _is_plausible_label(label: str) -> bool:
    s = label.strip()
    if len(s) < 2 or len(s) > 35:
        return False
    if sum(ch.isalpha() for ch in s) < 2:
        return False
    if parse_money(s) is not None:
        return False
    # Reject dates/times/phones being misread as a label (e.g. "July 9, 2016 at 9:43 PM")
    _, vtype = detect_value_type(s)
    if vtype in ("date", "time", "phone", "money", "percentage"):
        return False
    if re.search(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{1,2},?\s+\d{2,4}\b", s, re.I):
        return False
    return True


def _extract_kv_pairs(
    rows: list[LayoutRow],
    used_rows: set[int],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any] | None], dict[str, float | None]]:
    """Extract key-value pairs from inline 'Label: value', spatial columns, and trailing-value lines."""
    fields: dict[str, dict[str, Any]] = {}
    evidence: dict[str, dict[str, Any] | None] = {}
    ocr_scores: dict[str, float | None] = {}

    def _record(raw_label: str, raw_value: str, row: LayoutRow, method: str) -> None:
        raw_value = str(raw_value or "").lstrip("：:").strip()
        # Ignore blank/fill-in-the-blank lines like "TIP: $____" or "TOTAL: ____"
        if not raw_value or re.fullmatch(r"[$€£₹_\-\s.]+", raw_value):
            return
        canon = normalize_key(raw_label)
        if canon in ("total", "subtotal", "tax", "tips", "discount") and re.fullmatch(
            r"(?:not\s+included|included|n/?a|none|tbd|nil)", raw_value, re.I
        ):
            return
        tval, ttype = detect_value_type(raw_value, key_hint=canon)
        if tval == "" or tval is None:
            return
        if canon == "date" and ttype != "date":
            return
        if canon == "tax" and (
            ttype == "id"
            or (isinstance(tval, (int, float)) and not re.search(r"[.,$€£₹]", raw_value) and abs(float(tval)) >= 100000)
        ):
            canon = "tax_id"
            ttype = "id"
        # Accumulate multiple tax lines (e.g. CGST + SGST) into total tax
        if canon == "tax" and canon in fields and isinstance(tval, (int, float)) and isinstance(fields[canon].get("value"), (int, float)):
            fields[canon]["value"] = round(float(fields[canon]["value"]) + float(tval), 2)
            return
        # Avoid overwriting an already-found canonical key with a weaker duplicate
        if canon in fields:
            return
        fields[canon] = {
            "value": tval,
            "type": ttype,
            "raw_label": raw_label.strip(),
            "confidence": round(row.confidence, 3),
        }
        evidence[canon] = {
            "source_text": row.text,
            "raw_label": raw_label.strip(),
            "extraction_method": method,
        }
        ocr_scores[canon] = round(row.confidence, 3)

    for i, row in enumerate(rows):
        if row.row_idx in used_rows:
            continue

        # 1. Inline "Label: value" or "Label # value" (skipping time-like colons such as 9:43 PM)
        # If the row already has multiple spatial cells with ':', parse each cell independently
        # so a label on the right doesn't swallow words from the left cell.
        if len(row.cells) >= 2 and any(":" in c.text for c in row.cells):
            matched_any = False
            for cell in row.cells:
                clean_c = re.sub(r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s*[AaPp]\.?[Mm]\.?)?\b", " ", cell.text)
                for m in _INLINE_KV_RE.finditer(clean_c):
                    lbl, val = m.group(1).strip(), m.group(2).strip()
                    if not re.search(r"\b(?:at|on)\s+\d+$", lbl, re.I) and _is_plausible_label(lbl) and val:
                        _record(lbl, val, row, "inline_kv")
                        matched_any = True
            if matched_any:
                continue

        clean_for_kv = re.sub(r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s*[AaPp]\.?[Mm]\.?)?\b", " ", row.text)
        inline_matches = list(_INLINE_KV_RE.finditer(clean_for_kv))
        if inline_matches:
            for m in inline_matches:
                lbl, val = m.group(1).strip(), m.group(2).strip()
                # If label has "at <digit>" or ends in a bare digit, skip
                if re.search(r"\b(?:at|on)\s+\d+$", lbl, re.I):
                    continue
                if _is_plausible_label(lbl) and val:
                    _record(lbl, val, row, "inline_kv")
            continue

        # 2. Spatial left-label -> right-value across bounding-box columns
        if len(row.cells) == 2:
            left_c, right_c = row.cells[0], row.cells[1]
            if _is_plausible_label(left_c.text) and right_c.text.strip():
                # Skip item-like rows (e.g. "2 Burger" + "$12.50") when not a summary/KV label
                if re.match(r"^\d+\s+[A-Za-z]", left_c.text.strip()) and not _SUMMARY_STOP_RE.search(left_c.text):
                    continue
                _, rtype = detect_value_type(right_c.text.strip())
                # Only pair 2-cell rows when the right cell is a typed value (money/date/time/phone/id/percentage)
                # or the left cell is a known summary/KV label, so split address/header lines aren't turned into KV pairs.
                if rtype == "string" and not _SUMMARY_STOP_RE.search(left_c.text):
                    continue
                _record(left_c.text, right_c.text, row, "spatial_columns")
                continue

        # 3. Single-cell "Label <number/money/percent>" (only for summary/KV labels, not item rows)
        m_trail = _TRAILING_VAL_RE.match(row.text)
        if m_trail:
            lbl, val = m_trail.group("label").strip(), m_trail.group("val").strip()
            if _is_plausible_label(lbl) and (
                _SUMMARY_STOP_RE.search(lbl)
                or re.search(r"\b(?:receipt|bill|invoice|order|table|tbl|tax|gst|vat|cgst|sgst|igst|tip|gratuity|discount|total|subtotal|amount)\b", lbl, re.I)
            ):
                _record(lbl, val, row, "label_trailing_value")
                continue

        # 4. Stacked summary label (e.g. "TOTAL" on one line, "$42.40" on the next)
        if _SUMMARY_STOP_RE.search(row.text) and parse_money(row.text) is None and i + 1 < len(rows):
            nxt = rows[i + 1]
            if nxt.row_idx not in used_rows and parse_money(nxt.text) is not None and sum(ch.isalpha() for ch in nxt.text) <= 3:
                _record(row.text, nxt.text, nxt, "stacked_kv")

    return fields, evidence, ocr_scores


def extract_dynamic_receipt(
    text_lines: list[TextLine],
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, dict[str, Any] | None],
    dict[str, float | None],
]:
    """Run full schema-free dynamic extraction on OCR TextLines.

    Returns:
        (fields, generated_schema, evidence, ocr_scores)
        Only fields actually found on the receipt are included.
    """
    rows = build_layout(text_lines)
    raw_lines = [tl.text for tl in text_lines]

    # 1. Dynamic table extraction
    table_entry, used_rows = _extract_dynamic_table(rows, text_lines)

    # 2. Key-value pair extraction
    fields, evidence, ocr_scores = _extract_kv_pairs(rows, used_rows)

    # 3. Unlabelled values via position & pattern rules (store_name, store_address, phone, date, time)
    def _line_conf(idx: int | None) -> float:
        if idx is not None and 0 <= idx < len(text_lines):
            return round(float(text_lines[idx].confidence), 3)
        return round(sum(tl.confidence for tl in text_lines) / max(1, len(text_lines)), 3)

    if "store_address" not in fields:
        addr, addr_idx = find_store_address(raw_lines)
        if addr:
            addr_clean = normalize_spacing(addr, mode="address")
            fields["store_address"] = {
                "value": addr_clean,
                "type": "string",
                "raw_label": None,
                "confidence": _line_conf(addr_idx),
            }
            evidence["store_address"] = {"source_text": addr, "extraction_method": "position_pattern"}
            ocr_scores["store_address"] = _line_conf(addr_idx)

    if "store_name" not in fields:
        addr_val = (fields.get("store_address") or {}).get("value") or ""
        addr_set = {p.strip() for p in str(addr_val).split(",") if p.strip()}
        name, name_idx = find_merchant(["" if ln.strip() in addr_set else ln for ln in raw_lines])
        if name:
            name_clean = normalize_spacing(name, mode="store")
            fields["store_name"] = {
                "value": name_clean,
                "type": "string",
                "raw_label": None,
                "confidence": _line_conf(name_idx),
            }
            evidence["store_name"] = {"source_text": name, "extraction_method": "position_pattern"}
            ocr_scores["store_name"] = _line_conf(name_idx)

    if "phone" not in fields:
        phone, phone_idx = find_phone(raw_lines)
        if phone:
            fields["phone"] = {
                "value": phone,
                "type": "phone",
                "raw_label": None,
                "confidence": _line_conf(phone_idx),
            }
            evidence["phone"] = {"source_text": phone, "extraction_method": "pattern"}
            ocr_scores["phone"] = _line_conf(phone_idx)

    if "date" not in fields:
        date_val, date_idx = find_date(raw_lines)
        if date_val:
            fields["date"] = {
                "value": date_val,
                "type": "date",
                "raw_label": None,
                "confidence": _line_conf(date_idx),
            }
            evidence["date"] = {"source_text": date_val, "extraction_method": "pattern"}
            ocr_scores["date"] = _line_conf(date_idx)

    if "time" not in fields:
        time_val, time_idx = find_time(raw_lines)
        if time_val:
            fields["time"] = {
                "value": time_val,
                "type": "time",
                "raw_label": None,
                "confidence": _line_conf(time_idx),
            }
            evidence["time"] = {"source_text": time_val, "extraction_method": "pattern"}
            ocr_scores["time"] = _line_conf(time_idx)

    if "server" not in fields:
        srv_val, srv_idx = find_server(raw_lines)
        if srv_val:
            fields["server"] = {
                "value": srv_val,
                "type": "string",
                "raw_label": None,
                "confidence": _line_conf(srv_idx),
            }
            evidence["server"] = {"source_text": srv_val, "extraction_method": "pattern"}
            ocr_scores["server"] = _line_conf(srv_idx)

    if "table" not in fields:
        tbl_val, tbl_idx = find_table(raw_lines)
        if tbl_val:
            fields["table"] = {
                "value": tbl_val,
                "type": "id",
                "raw_label": None,
                "confidence": _line_conf(tbl_idx),
            }
            evidence["table"] = {"source_text": tbl_val, "extraction_method": "pattern"}
            ocr_scores["table"] = _line_conf(tbl_idx)

    if table_entry is not None:
        fields["items"] = table_entry
        evidence["items"] = {
            "source_text": f"{len(table_entry['value'])} rows",
            "extraction_method": "dynamic_table",
        }
        ocr_scores["items"] = table_entry["confidence"]

    # 4. Build the generated schema for this receipt from discovered fields only
    generated_schema: dict[str, Any] = {}
    for k, entry in fields.items():
        if k == "items":
            generated_schema[k] = entry.get("columns", {})
        else:
            generated_schema[k] = entry.get("type", "string")

    return fields, generated_schema, evidence, ocr_scores
