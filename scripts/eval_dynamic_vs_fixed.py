"""Comprehensive evaluation of the dynamic schema pipeline vs the old fixed-schema extractor.

Does NOT modify any pipeline code or ground-truth labels.
Saves per-receipt dynamic JSONs to outputs/dynamic_eval/<stem>.json and prints/saves
all metrics requested.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nebula.evaluate import clean_text, is_match
from nebula.ocr import run_ocr_lines
from nebula.pipeline import process_file
from nebula.preprocess import load_image, preprocess_adaptive
from nebula.rules import extract_receipt_fields
from nebula.validation import validate_receipt


def unwrap_dynamic_fields(raw_fields: dict[str, Any]) -> dict[str, Any]:
    """Map dynamic {value, type, raw_label, confidence} format to flat ground-truth shape."""
    flat: dict[str, Any] = {}
    for k, v in (raw_fields or {}).items():
        if k in ("full_text", "full_text_preview", "document_type", "page_sources"):
            continue
        if isinstance(v, dict) and "value" in v:
            val = v["value"]
        else:
            val = v
        if k == "items" and isinstance(val, list):
            norm_items = []
            for it in val:
                if not isinstance(it, dict):
                    continue
                norm_items.append({
                    "name": it.get("name"),
                    "quantity": it.get("qty") if it.get("qty") is not None else it.get("quantity", 1),
                    "price": it.get("price") if it.get("price") is not None else it.get("amount"),
                })
            flat["items"] = norm_items
        else:
            flat[k] = val
    return flat


def exact_value_match(field: str, pred: Any, truth: Any) -> bool:
    if pred is None or truth is None:
        return False
    if isinstance(pred, (int, float)) or field in ("subtotal", "tax", "discount", "total", "tips"):
        try:
            t_num = float(re.sub(r"[^0-9.\-]", "", str(truth).replace(",", "")))
            return abs(float(pred) - t_num) <= 0.01
        except (TypeError, ValueError):
            pass
    return str(pred).strip().lower() == str(truth).strip().lower()


def item_name_match(p_name: Any, t_name: Any) -> bool:
    pn, tn = clean_text(p_name), clean_text(t_name)
    return bool(pn and tn and (pn == tn or tn in pn or pn in tn or SequenceMatcher(None, pn, tn).ratio() >= 0.80))


def item_price_match(p_price: Any, t_price: Any) -> bool:
    if p_price is None and t_price is None:
        return True
    try:
        pp = float(p_price)
        tp = float(re.sub(r"[^0-9.]", "", str(t_price).replace(",", ".")))
        return abs(pp - tp) <= 0.02
    except (TypeError, ValueError):
        return False


def match_items_detailed(pred_items: list[dict[str, Any]], true_items: list[dict[str, Any]]) -> dict[str, int]:
    remaining = list(true_items)
    found = qty_ok = name_ok = price_ok = 0
    for pi in pred_items:
        best_i = None
        for i, ti in enumerate(remaining):
            if item_name_match(pi.get("name"), ti.get("name")) and item_price_match(pi.get("price"), ti.get("price")):
                best_i = i
                break
        if best_i is None:
            for i, ti in enumerate(remaining):
                if item_name_match(pi.get("name"), ti.get("name")):
                    best_i = i
                    break
        if best_i is not None:
            ti = remaining.pop(best_i)
            found += 1
            if item_name_match(pi.get("name"), ti.get("name")):
                name_ok += 1
            if item_price_match(pi.get("price"), ti.get("price")):
                price_ok += 1
            try:
                pq = int(float(pi.get("quantity", 1)))
                tq = int(float(ti.get("quantity", 1)))
                if pq == tq:
                    qty_ok += 1
            except (TypeError, ValueError):
                pass
    missed = len(remaining)
    wrongly_added = max(0, len(pred_items) - found)
    return {
        "found": found,
        "missed": missed,
        "wrongly_added": wrongly_added,
        "qty_ok": qty_ok,
        "name_ok": name_ok,
        "price_ok": price_ok,
        "true_total": len(true_items),
        "pred_total": len(pred_items),
    }


def score_dataset(preds_by_file: dict[str, dict[str, Any]], labels: dict[str, Any]) -> dict[str, Any]:
    tp_keys = fp_keys = fn_keys = 0
    field_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"truth": 0, "matched_key": 0, "exact": 0, "fuzzy": 0})
    item_totals = Counter()
    items_sub_ok = items_sub_total = 0
    math_ok = math_total = 0
    extra_field_samples: dict[str, list[Any]] = defaultdict(list)
    per_receipt_scores: list[dict[str, Any]] = []

    for fname, truth in sorted(labels.items()):
        pred = preds_by_file.get(fname) or {}
        true_keys = {k for k, v in truth.items() if v not in (None, "", [])}
        pred_keys = {k for k, v in pred.items() if v not in (None, "", [])}

        tp = len(pred_keys & true_keys)
        fp = len(pred_keys - true_keys)
        fn = len(true_keys - pred_keys)
        tp_keys += tp
        fp_keys += fp
        fn_keys += fn

        for ek in sorted(pred_keys - true_keys):
            if len(extra_field_samples[ek]) < 5:
                extra_field_samples[ek].append((fname, pred[ek]))

        r_correct = 0
        r_total = len(true_keys - {"items"})
        for f in sorted(true_keys - {"items"}):
            field_stats[f]["truth"] += 1
            if f in pred_keys:
                field_stats[f]["matched_key"] += 1
                ex = exact_value_match(f, pred[f], truth[f])
                fz = is_match(f, pred[f], truth[f])
                field_stats[f]["exact"] += int(ex)
                field_stats[f]["fuzzy"] += int(fz)
                r_correct += int(fz)

        p_items = pred.get("items") or []
        t_items = truth.get("items") or []
        idet = match_items_detailed(p_items, t_items)
        for k, v in idet.items():
            item_totals[k] += v

        # Math checks on predicted values
        sub = pred.get("subtotal")
        tax = pred.get("tax")
        tips = pred.get("tips") if pred.get("tips") is not None else pred.get("gratuity")
        disc = pred.get("discount") or 0.0
        tot = pred.get("total")
        if isinstance(sub, (int, float)) and p_items and all(isinstance(it.get("price"), (int, float)) for it in p_items):
            items_sub_total += 1
            if abs(sum(float(it["price"]) for it in p_items) - float(sub)) <= 0.50:
                items_sub_ok += 1
        if isinstance(sub, (int, float)) and isinstance(tot, (int, float)):
            math_total += 1
            t_v = float(tax) if isinstance(tax, (int, float)) else 0.0
            tips_v = float(tips) if isinstance(tips, (int, float)) else 0.0
            d_v = abs(float(disc)) if isinstance(disc, (int, float)) else 0.0
            if abs(float(sub) + t_v + tips_v - d_v - float(tot)) <= 0.05 or abs(float(sub) + t_v - d_v - float(tot)) <= 0.05:
                math_ok += 1

        per_receipt_scores.append({
            "file": fname,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "scalar_correct": r_correct,
            "scalar_total": r_total,
            "items_found": idet["found"],
            "items_true": idet["true_total"],
            "items_wrong": idet["wrongly_added"],
            "score": (r_correct + idet["found"]) / max(1, r_total + idet["true_total"]),
        })

    kp = round(tp_keys / (tp_keys + fp_keys) * 100, 1) if (tp_keys + fp_keys) else 0.0
    kr = round(tp_keys / (tp_keys + fn_keys) * 100, 1) if (tp_keys + fn_keys) else 0.0
    kf1 = round(2 * kp * kr / (kp + kr), 1) if (kp + kr) else 0.0

    return {
        "key_precision_%": kp,
        "key_recall_%": kr,
        "key_f1_%": kf1,
        "keys_tp_fp_fn": f"{tp_keys}/{fp_keys}/{fn_keys}",
        "field_stats": dict(field_stats),
        "item_stats": dict(item_totals),
        "items_sum_matches_subtotal": f"{items_sub_ok}/{items_sub_total}",
        "subtotal_plus_tax_tips_matches_total": f"{math_ok}/{math_total}",
        "extra_field_samples": {k: v for k, v in sorted(extra_field_samples.items(), key=lambda x: -len(x[1]))},
        "worst_5": sorted(per_receipt_scores, key=lambda x: x["score"])[:5],
    }


def main() -> None:
    img_dir = ROOT / "dataset" / "test" / "img"
    labels = json.loads((ROOT / "labels" / "test_labels.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "outputs" / "dynamic_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in img_dir.iterdir() if p.is_file())
    crashes: list[tuple[str, str]] = []
    empty_outputs: list[str] = []
    dyn_flat: dict[str, dict[str, Any]] = {}
    old_flat: dict[str, dict[str, Any]] = {}

    for p in images:
        try:
            res = process_file(p, use_cache=False)
            (out_dir / f"{p.stem}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            flat = unwrap_dynamic_fields(res.get("fields") or {})
            if not flat:
                empty_outputs.append(p.name)
            dyn_flat[p.name] = flat
        except Exception as exc:
            crashes.append((p.name, f"{type(exc).__name__}: {exc}"))

        try:
            raw_img = load_image(p)
            work_img, _, _ = preprocess_adaptive(raw_img)
            lines, _, _ = run_ocr_lines(work_img)
            fields, _, _, _ = extract_receipt_fields(lines)
            old_flat[p.name] = {k: v for k, v in fields.items() if v not in (None, "", [])}
        except Exception:
            old_flat[p.name] = {}

    dyn_report = score_dataset(dyn_flat, labels)
    old_report = score_dataset(old_flat, labels)

    summary = {
        "total_images": len(images),
        "crashes": crashes,
        "empty_outputs": empty_outputs,
        "dynamic": dyn_report,
        "old_fixed": old_report,
    }
    report_path = ROOT / "outputs" / "dynamic_vs_fixed_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report to {report_path}")
    print("Crashes:", len(crashes), "Empty:", len(empty_outputs))
    print("Dynamic:", dyn_report["key_precision_%"], dyn_report["key_recall_%"], dyn_report["key_f1_%"], dyn_report["keys_tp_fp_fn"])
    print("Old Fixed:", old_report["key_precision_%"], old_report["key_recall_%"], old_report["key_f1_%"], old_report["keys_tp_fp_fn"])


if __name__ == "__main__":
    main()
