"""Evaluation harness: Baseline (Raw) vs Adaptive Preprocessed + high-confidence error report."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from .formats import normalise_date, parse_receipt_time
from .rules import MONEY_FIELDS, RECEIPT_FIELDS


def clean_text(val: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val or "").lower())


def _unwrap_val(entry: Any) -> Any:
    if isinstance(entry, dict) and "value" in entry:
        return entry["value"]
    return entry


def is_match(field: str, pred: Any, truth: Any) -> bool:
    pred = _unwrap_val(pred)
    if pred is None and truth is None:
        return True
    if pred is None or truth is None:
        return False
    if field in MONEY_FIELDS or field == "total_amount" or isinstance(pred, (int, float)):
        try:
            truth_num = re.sub(r"[^0-9.\-]", "", str(truth).replace(",", ""))
            if truth_num:
                return abs(float(pred) - float(truth_num)) <= 0.05
        except (TypeError, ValueError):
            pass
    p, t = clean_text(pred), clean_text(truth)
    if p == t or t in p or p in t:
        return True
    if field in ("date", "issue_date", "due_date"):
        # Same calendar day in any supported format counts as a match.
        return normalise_date(str(pred)) is not None and normalise_date(str(pred)) == normalise_date(str(truth))
    if field == "time":
        t1, t2 = parse_receipt_time(str(pred)), parse_receipt_time(str(truth))
        if t1 is None or t2 is None:
            return False
        # Compare to the minute so a seconds difference alone is not an error.
        return (t1.hour, t1.minute) == (t2.hour, t2.minute)
    return SequenceMatcher(None, p, t).ratio() >= 0.80


# ---------------------------------------------------------------------------
# Text-quality metrics (character / word error rate)
# ---------------------------------------------------------------------------

def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance used for CER/WER (stdlib only, no pandas)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def character_error_rate(pred: str, truth: str) -> float:
    """CER = edit distance / reference length (0.0 when both are empty)."""
    p, t = clean_text(pred), clean_text(truth)
    if not t:
        return 0.0 if not p else 1.0
    return _edit_distance(p, t) / max(len(t), 1)


def word_error_rate(pred: str, truth: str) -> float:
    """WER = word-level edit distance / reference word count."""
    p, t = str(pred or "").lower().split(), str(truth or "").lower().split()
    if not t:
        return 0.0 if not p else 1.0
    return _edit_distance(" ".join(p), " ".join(t)) / max(len(t), 1) if p else 1.0


def text_quality_summary(
    results: list[dict[str, Any]],
    labels: dict[str, Any],
    fields: tuple[str, ...] = ("store_name", "store_address"),
) -> dict[str, Any]:
    """Mean CER/WER over the free-text fields that have ground truth."""
    cers: list[float] = []
    wers: list[float] = []
    for r in results:
        if r.get("status") == "ERROR":
            continue
        truth = labels.get(r["file"])
        if not truth:
            continue
        for f in fields:
            if f not in truth or truth[f] is None:
                continue
            cers.append(character_error_rate(_unwrap_val(r["fields"].get(f)), truth[f]))
            wers.append(word_error_rate(_unwrap_val(r["fields"].get(f)), truth[f]))
    return {
        "cer_mean": round(float(np.mean(cers)), 4) if cers else 0.0,
        "wer_mean": round(float(np.mean(wers)), 4) if wers else 0.0,
        "samples": len(cers),
    }


def item_matches(pred_item: dict[str, Any], true_item: dict[str, Any]) -> bool:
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
    pn, tn = clean_text(pred_item.get("name")), clean_text(true_item.get("name"))
    return bool(pn and tn and (pn == tn or tn in pn or pn in tn or SequenceMatcher(None, pn, tn).ratio() >= 0.80))


def count_items(pred_items: list[dict[str, Any]], true_items: list[dict[str, Any]]) -> int:
    remaining = list(true_items)
    correct = 0
    for item in pred_items:
        for i, truth_item in enumerate(remaining):
            if item_matches(item, truth_item):
                remaining.pop(i)
                correct += 1
                break
    return correct


def evaluate_results(results: list[dict[str, Any]], labels_path: str | Path, label_name: str = "adaptive") -> dict[str, Any]:
    """Score receipt predictions against ground-truth JSON labels with key precision/recall and value accuracy."""
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    val_correct = val_matched = val_total_truth = 0
    tp_keys = fp_keys = fn_keys = 0
    items_ok = items_total = docs_scored = predicted_items = 0
    high_conf_errors: list[dict[str, Any]] = []
    val_counts = {"PASSED": 0, "WARNING": 0, "FAILED": 0}
    total_conflicts = 0
    source_confs = []

    for r in results:
        if r.get("status") == "ERROR" or r.get("input_type") != "receipt_image":
            continue
        truth = labels.get(r["file"])
        if not truth:
            continue
        docs_scored += 1
        source_confs.append(float(r.get("avg_source_confidence", 0.0)))
        val_status = (r.get("validation") or {}).get("status")
        if val_status in val_counts:
            val_counts[val_status] += 1
        total_conflicts += len(r.get("conflicts") or [])

        raw_fields = r.get("fields") or {}
        pred_keys = {
            k for k, v in raw_fields.items()
            if k not in ("full_text", "full_text_preview", "document_type", "page_sources")
            and _unwrap_val(v) not in (None, "", [])
        }
        true_keys = {
            k for k, v in truth.items()
            if v not in (None, "", [])
        }

        tp_keys += len(pred_keys & true_keys)
        fp_keys += len(pred_keys - true_keys)
        fn_keys += len(true_keys - pred_keys)

        for f in sorted(true_keys - {"items"}):
            val_total_truth += 1
            if f not in pred_keys:
                continue
            val_matched += 1
            pred_val = _unwrap_val(raw_fields.get(f))
            true_val = truth[f]
            ok = is_match(f, pred_val, true_val)
            val_correct += int(ok)
            conf = (r.get("confidence") or {}).get(f)
            if not ok and conf is not None and conf >= 0.80:
                high_conf_errors.append(
                    {
                        "file": r["file"],
                        "field": f,
                        "pred": pred_val,
                        "true": true_val,
                        "confidence": conf,
                        "validation_status": val_status,
                    }
                )

        pred_items = _unwrap_val(raw_fields.get("items")) or []
        if not isinstance(pred_items, list):
            pred_items = []
        predicted_items += len(pred_items)
        items_ok += count_items(pred_items, truth.get("items") or [])
        items_total += len(truth.get("items") or [])

    key_p = round(tp_keys / (tp_keys + fp_keys) * 100, 1) if (tp_keys + fp_keys) else 0.0
    key_r = round(tp_keys / (tp_keys + fn_keys) * 100, 1) if (tp_keys + fn_keys) else 0.0
    key_f1 = round(2 * key_p * key_r / (key_p + key_r), 1) if (key_p + key_r) else 0.0
    val_acc_matched = round(val_correct / val_matched * 100, 1) if val_matched else 0.0
    acc = round(val_correct / val_total_truth * 100, 1) if val_total_truth else 0.0

    return {
        "mode": label_name,
        "docs_scored": docs_scored,
        "avg_source_conf": round(float(np.mean(source_confs)), 3) if source_confs else 0.0,
        "key_precision_%": key_p,
        "key_recall_%": key_r,
        "key_f1_%": key_f1,
        "keys_tp_fp_fn": f"{tp_keys}/{fp_keys}/{fn_keys}",
        "value_accuracy_on_matched_%": val_acc_matched,
        "field_accuracy_%": acc,
        "fields_correct": f"{val_correct}/{val_total_truth}",
        "items_correct": f"{items_ok}/{items_total}",
        "items_accuracy_%": round(items_ok / items_total * 100, 1) if items_total else 0.0,
        "items_recall_%": round(items_ok / items_total * 100, 1) if items_total else 0.0,
        "items_precision_%": round(items_ok / predicted_items * 100, 1) if predicted_items else 0.0,
        "items_predicted": predicted_items,
        "text_quality": text_quality_summary(results, labels),
        "validation_counts": val_counts,
        "total_conflicts": total_conflicts,
        "high_conf_errors_count": len(high_conf_errors),
        "high_conf_errors_sample": high_conf_errors[:15],
    }


FEE_FIELDS = [
    "college_name",
    "student_name",
    "roll_number",
    "receipt_no",
    "date",
    "academic_year",
    "course",
    "payment_mode",
    "fee_sum",
    "total_amount",
]


def evaluate_fee_results(results: list[dict[str, Any]], labels_path: str | Path) -> dict[str, Any]:
    """Score PDF fee receipt extractions against ground-truth JSON labels.

    Reports per-field accuracy, overall accuracy, validation status counts,
    math-check status counts, and high-confidence errors.
    """
    labels = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    correct = {f: 0 for f in FEE_FIELDS}
    totals = {f: 0 for f in FEE_FIELDS}
    scored = docs_scored = 0
    val_counts = {"PASSED": 0, "WARNING": 0, "FAILED": 0}
    math_counts = {"ok": 0, "mismatch": 0, "incomplete": 0}
    high_conf_errors: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for r in results:
        if r.get("status") == "ERROR" or r.get("document_type") != "fee_receipt":
            continue
        truth = labels.get(r["file"])
        if not truth:
            continue
        docs_scored += 1
        val = r.get("validation") or {}
        vs = val.get("status")
        if vs in val_counts:
            val_counts[vs] += 1
        ms = val.get("math_check")
        if ms in math_counts:
            math_counts[ms] += 1

        for f in FEE_FIELDS:
            if f not in truth:
                continue
            pred_val = r["fields"].get(f)
            true_val = truth[f]
            if f in ("total_amount", "fee_sum"):
                if pred_val is None and true_val is None:
                    ok = True
                elif pred_val is None or true_val is None:
                    ok = False
                else:
                    try:
                        ok = abs(float(pred_val) - float(true_val)) <= 1.00
                    except (TypeError, ValueError):
                        ok = False
            else:
                ok = is_match(f, pred_val, true_val)
            correct[f] += int(ok)
            totals[f] += 1
            scored += 1
            if not ok:
                conf = (r.get("confidence") or {}).get(f)
                mismatches.append({"file": r["file"], "field": f, "pred": pred_val, "true": true_val, "confidence": conf})
                if conf is not None and conf >= 0.80:
                    high_conf_errors.append(
                        {"file": r["file"], "field": f, "pred": pred_val, "true": true_val, "confidence": conf, "validation_status": vs}
                    )

    return {
        "mode": "fee_receipt_pdf",
        "docs_scored": docs_scored,
        "field_accuracy_%": round(sum(correct.values()) / scored * 100, 1) if scored else 0.0,
        "fields_correct": f"{sum(correct.values())}/{scored}",
        "per_field": {f: f"{correct[f]}/{totals[f]}" for f in FEE_FIELDS},
        "validation_counts": val_counts,
        "math_check_counts": math_counts,
        "high_conf_errors_count": len(high_conf_errors),
        "high_conf_errors_sample": high_conf_errors[:15],
        "mismatches_sample": mismatches[:20],
    }
