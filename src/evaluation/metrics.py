"""Evaluation matching helpers — exact same logic as latest Week 1 (commit 37c7366)."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

import pandas as pd

FIELDS = [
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
MONEY = ("subtotal", "discount", "tax", "total")


def clean_text(val) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val or "").lower())


def is_match(field: str, pred, truth) -> bool:
    if pred is None and truth is None:
        return True
    if pred is None or truth is None:
        return False
    if field in MONEY:
        truth_num = re.sub(r"[^0-9.]", "", str(truth).replace(",", "."))
        return abs(float(pred) - float(truth_num)) <= 0.02
    p, t = clean_text(pred), clean_text(truth)
    if p == t or t in p or p in t:
        return True
    if field == "date":
        d1 = pd.to_datetime(pred.replace("'", " ").replace(".", " "), errors="coerce")
        d2 = pd.to_datetime(truth.replace("'", " ").replace(".", " "), errors="coerce")
        return bool(pd.notna(d1) and pd.notna(d2) and d1.date() == d2.date())
    if field == "time":
        t1 = pd.to_datetime(pred, errors="coerce")
        t2 = pd.to_datetime(truth, errors="coerce")
        return bool(
            pd.notna(t1)
            and pd.notna(t2)
            and t1.time().replace(second=0) == t2.time().replace(second=0)
        )
    return SequenceMatcher(None, p, t).ratio() >= 0.80


def item_matches(pred_item: dict, true_item: dict) -> bool:
    # Match on price (±0.02, or both None for unpriced combo sub-items) AND fuzzy cleaned name
    pp, tp = pred_item.get("price"), true_item.get("price")
    if pp is None and tp is None:
        pass
    else:
        try:
            p_price = float(pp)
            t_price = float(re.sub(r"[^0-9.]", "", str(tp).replace(",", ".")))
        except (TypeError, ValueError):
            return False
        if abs(p_price - t_price) > 0.02:
            return False
    pn, tn = clean_text(pred_item["name"]), clean_text(true_item["name"])
    return bool(
        pn
        and tn
        and (pn == tn or tn in pn or pn in tn or SequenceMatcher(None, pn, tn).ratio() >= 0.80)
    )


def count_items(pred_items: list[dict], true_items: list[dict]) -> int:
    remaining = list(true_items)
    correct = 0
    for item in pred_items:
        for i, truth_item in enumerate(remaining):
            if item_matches(item, truth_item):
                remaining.pop(i)
                correct += 1
                break
    return correct
