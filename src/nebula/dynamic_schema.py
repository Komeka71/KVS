"""Configuration-driven dynamic schema for different receipt layouts.

Edit ``config/receipt_schema.json`` to add optional fields or a new receipt
profile without touching the extraction pipeline.  Each field entry can be
either the legacy string form (``"total": "money"``) or the richer object
form::

    {
      "field": "total_amount",
      "aliases": ["Grand Total", "Net Payable", "Amount Paid"],
      "type": "money",
      "required": true
    }

Aliases are the *labels printed on the document*; they let unfamiliar labels
be mapped onto canonical fields (see ``alias_extraction``).  Unknown fields
found in a document are always preserved -- never discarded -- so new receipt
types keep their extra data even before a schema entry exists.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .formats import normalise_date

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "receipt_schema.json"

# Canonical field -> printed-label aliases.  Keep entries short and general:
# these are *labels*, not receipt-specific phrases.
FIELD_ALIASES: dict[str, list[str]] = {
    "total": ["grand total", "net payable", "amount payable", "amount paid",
              "total amount", "invoice total", "bill total", "amount due",
              "total"],
    "subtotal": ["sub total", "subtotal", "taxable value", "before tax", "net amount"],
    "tax": ["gst", "cgst", "sgst", "igst", "vat", "sales tax", "tax amount", "tax"],
    "discount": ["discount", "less discount", "coupon", "promo"],
    "student_name": ["student name", "candidate name", "name of student", "student"],
    "receipt_no": ["receipt no", "receipt number", "invoice no", "invoice number",
                   "bill no", "reference no"],
    "payment_mode": ["mode of payment", "payment mode", "paid by", "payment method"],
    "date": ["date", "dated", "bill date", "invoice date"],
    "time": ["time", "timing"],
    "phone": ["phone", "telephone", "tel", "mobile"],
    "store_name": ["merchant", "store name", "business name"],
    "store_address": ["address", "store address", "location"],
    "total_amount": ["grand total", "net payable", "amount paid", "total amount", "total"],
}


def load_profiles(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict) or not data:
        raise ValueError("Receipt schema config must contain at least one profile.")
    return data


def _valid_date(value: Any) -> bool:
    """True when *value* parses in any supported receipt date format."""
    if value in (None, ""):
        return False
    return normalise_date(str(value)) is not None


def aliases_for(field: str, profile: dict[str, Any] | None = None) -> list[str]:
    """Return the printed-label aliases configured for *field*.

    Order: profile-specific aliases (from the JSON config) first, then the
    built-in ``FIELD_ALIASES`` defaults.  Case-insensitive and de-duplicated.
    """
    out: list[str] = []
    if profile:
        for name, spec in (profile.get("fields") or {}).items():
            if name != field:
                continue
            if isinstance(spec, dict):
                for alias in spec.get("aliases") or []:
                    if alias not in out:
                        out.append(str(alias))
    for alias in FIELD_ALIASES.get(field, []):
        if alias not in out:
            out.append(alias)
    return out


def schema_fields(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalise a profile's ``fields`` into ``{name: {type, required, aliases}}``.

    Accepts both the legacy ``"name": "money"`` form and the object form with
    ``type`` / ``required`` / ``aliases`` keys.
    """
    normalised: dict[str, dict[str, Any]] = {}
    required = set(profile.get("required") or [])
    for name, spec in (profile.get("fields") or {}).items():
        if isinstance(spec, str):
            normalised[name] = {"type": spec, "required": name in required, "aliases": []}
        elif isinstance(spec, dict):
            normalised[name] = {
                "type": spec.get("type", "string"),
                "required": bool(spec.get("required", name in required)),
                "aliases": list(spec.get("aliases") or []),
            }
        else:
            normalised[name] = {"type": "string", "required": name in required, "aliases": []}
    return normalised


def validate_dynamic_fields(fields: dict[str, Any], profile: str = "default",
                            config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Validate configured fields; unknown fields are preserved, never discarded."""
    profiles = load_profiles(config_path)
    selected = profiles.get(profile, profiles.get("default"))
    if selected is None:
        raise ValueError(f"No schema profile named {profile!r} and no default profile.")
    errors: list[str] = []
    warnings: list[str] = []

    for name in selected.get("required", []):
        if fields.get(name) in (None, "", []):
            errors.append(f"{name}_missing")

    for name, kind in selected.get("fields", {}).items():
        value = fields.get(name)
        if value is None or value == "":
            continue
        valid = True
        if kind == "string":
            valid = isinstance(value, str) and bool(value.strip())
        elif kind == "money":
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
        elif kind == "list":
            valid = isinstance(value, list)
        elif kind == "date":
            valid = _valid_date(value)
        elif kind == "phone":
            digits = re.sub(r"\D", "", str(value))
            valid = 7 <= len(digits) <= 13
        else:
            errors.append(f"{name}_unknown_schema_type")
            continue
        if not valid:
            errors.append(f"{name}_invalid_{kind}")

    return {"status": "FAILED" if errors else ("WARNING" if warnings else "PASSED"),
            "failed_rules": errors, "warnings": warnings,
            "messages": [f"Schema check failed: {rule.replace('_', ' ')}." for rule in errors]}
