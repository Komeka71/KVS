"""Key normalization using a JSON synonym dictionary + fuzzy matching + snake_case fallback."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

SYNONYMS_PATH = Path(__file__).resolve().parents[2] / "config" / "key_synonyms.json"

_CACHE: dict[str, Any] | None = None


def load_synonyms(path: Path = SYNONYMS_PATH) -> dict[str, list[str]]:
    global _CACHE
    if path == SYNONYMS_PATH and _CACHE is not None:
        return _CACHE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if path == SYNONYMS_PATH:
        _CACHE = data
    return data


def to_snake_case(label: str) -> str:
    """Convert an arbitrary label string into a clean snake_case identifier."""
    s = str(label or "").strip()
    # Insert space before camelCase transitions
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = s.strip("_")
    return s or "unknown_field"


def _clean_label(label: str) -> str:
    s = str(label or "").lower().strip()
    s = re.sub(r"^\d+(?:[.,]\d+)?\s*%\s*(?=[a-z])", "", s)
    s = re.sub(r"^\d+(?:[.,]\d+)?\s+(?=[a-z])", "", s)
    s = re.sub(r"\(\s*\d+(?:[.,]\d+)?\s*%?\s*\)", "", s)
    s = re.sub(r"@\s*\d+(?:[.,]\d+)?\s*%?", "", s)
    s = re.sub(r"[:#\-\.\*]+$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_key(
    raw_label: str,
    *,
    synonyms_path: Path = SYNONYMS_PATH,
    fuzzy_threshold: float = 0.80,
) -> str:
    """Map a raw receipt label to a canonical key via synonyms + fuzzy match, or snake_case.

    Examples:
        "Grand Total" -> "total"
        "Amt Payable" -> "total"
        "GSTIN"       -> "gstin"
        "Loyalty ID"  -> "loyalty_id"
    """
    cleaned = _clean_label(raw_label)
    if not cleaned:
        return "unknown_field"

    synonyms = load_synonyms(synonyms_path)
    # 1. Exact synonym match
    for canonical, variants in synonyms.items():
        if cleaned == canonical.replace("_", " "):
            return canonical
        for v in variants:
            if cleaned == _clean_label(v):
                return canonical

    # 2. Fuzzy match against synonym variants (skip short acronyms <= 4 chars like 'hst' vs 'host')
    if len(cleaned) >= 5:
        best_canon: str | None = None
        best_ratio = 0.0
        for canonical, variants in synonyms.items():
            for v in variants:
                vc = _clean_label(v)
                if len(vc) < 5 or abs(len(vc) - len(cleaned)) > max(4, len(vc) // 2):
                    continue
                ratio = SequenceMatcher(None, cleaned, vc).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_canon = canonical
        if best_canon is not None and best_ratio >= fuzzy_threshold:
            return best_canon

    # 3. Unknown label -> snake_case
    return to_snake_case(cleaned)
