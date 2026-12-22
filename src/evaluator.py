"""Benchmarking and evaluation workflow comparing original vs preprocessed OCR.

Supports:
1. Legacy flat key-value evaluation (``score_extraction``, ``evaluate_sample``,
   ``evaluate_dataset``, ``benchmark_candidates_on_image``, ``format_markdown_report``).
2. Week 1 Receipt evaluation (``score_receipt``, ``evaluate_receipt_dataset``,
   and CLI ``python -m src.evaluator``):
   - Runs every image WITH and WITHOUT preprocessing using the same rules.
   - Optionally runs the SAME rules on ground-truth text boxes (no OCR) to
     separate OCR errors from extraction-rule errors.
   - Counts missing, wrong, invented (predicted when GT is null), and crashed
     images (all fields counted as errors).
   - Saves JSON + CSV reports honestly, flagging any regressions.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .information_extractor import (
    RECEIPT_SCALAR_FIELDS,
    empty_receipt_schema,
    extract_fields,
    extract_receipt_from_boxes,
)
from .ocr_engine import OCREngine, TextBox
from .preprocessing.preprocessing_pipeline import (
    PreprocessingConfig,
    PreprocessingPipeline,
    ProcessingMode,
    generate_evaluation_candidates,
)
from .preprocessing.quality_assessment import validate_and_load_image

ALL_RECEIPT_FIELDS: Tuple[str, ...] = RECEIPT_SCALAR_FIELDS + ("items",)


# ---------------------------------------------------------------------------
# Field normalization and matching rules (documented in README.md)
# ---------------------------------------------------------------------------


def _normalize_value(value: Optional[str]) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def normalize_text(value: Optional[str]) -> Optional[str]:
    """Lowercase, strip surrounding/extra punctuation, collapse whitespace."""
    if value is None:
        return None
    cleaned = re.sub(r"[^a-z0-9\s]", " ", str(value).lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or None


def normalize_phone(value: Optional[str]) -> Optional[str]:
    """Keep digits only; drop leading US country code '1' on 11-digit numbers."""
    if value is None:
        return None
    digits = re.sub(r"\D", "", str(value))
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return digits or None


def normalize_amount(value: Optional[Any]) -> Optional[Decimal]:
    """Parse monetary amounts like '$12.50', 'R201150.00', or '10,75' into a 2-decimal Decimal."""
    if value is None:
        return None
    raw = str(value).strip()
    # Handle European comma decimals such as "10,75" (no dot present, 2 trailing digits).
    if "," in raw and "." not in raw and re.search(r",\d{2}\D*$", raw):
        raw = raw.replace(",", ".")
    else:
        raw = raw.replace(",", "")
    cleaned = re.sub(r"[^0-9.\-]", "", raw)
    if not cleaned:
        return None
    try:
        return Decimal(cleaned).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None


def normalize_date(value: Optional[str]) -> Optional[str]:
    """Normalize common date strings to canonical YYYY-MM-DD when parseable."""
    if value is None:
        return None
    raw = re.sub(r"\s+", " ", str(value).strip()).strip(" ./,;:")
    if not raw:
        return None
    # Remove trailing weekday tags like "(Sat)" and normalize apostrophe years like "Jul17'15".
    raw = re.sub(r"\([A-Za-z]{2,9}\)$", "", raw).strip()
    compact = re.sub(r"(\d{1,2})([A-Za-z]{3,9})(\d{2,4})", r"\1 \2 \3", raw)
    compact = re.sub(r"([A-Za-z]{3,9})\.?(\d{1,2})['\s\-]*(\d{2,4})", r"\1 \2 \3", compact)
    candidates = [raw, compact]
    for cand in candidates:
        for fmt in (
            "%Y-%m-%d",
            "%Y/%m/%d",
            "%m/%d/%Y",
            "%m-%d-%Y",
            "%m/%d/%y",
            "%m-%d-%y",
            "%d/%m/%Y",
            "%d-%m-%Y",
            "%d.%m.%Y",
            "%d.%m.%y",
            "%d %b %Y",
            "%d %b %y",
            "%d %B %Y",
            "%d %B %y",
            "%d-%b-%Y",
            "%b %d, %Y",
            "%b %d %Y",
            "%b %d %y",
            "%B %d, %Y",
            "%B %d %Y",
        ):
            try:
                dt = datetime.strptime(cand.replace(".", "."), fmt)
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                continue
    return raw.lower()


def normalize_time(value: Optional[str]) -> Optional[str]:
    """Normalize common times (12h/24h, optional seconds) to 24-hour HH:MM."""
    if value is None:
        return None
    raw = re.sub(r"\s+", " ", str(value).strip().upper().replace(".", ""))
    if not raw:
        return None
    for fmt in ("%H:%M:%S", "%H:%M", "%I:%M:%S %p", "%I:%M %p", "%I:%M%p"):
        try:
            dt = datetime.strptime(raw, fmt)
            return dt.strftime("%H:%M")
        except ValueError:
            continue
    return raw.lower()


def _normalize_quantity(value: Optional[Any]) -> Optional[Decimal]:
    if value is None:
        return None
    cleaned = re.sub(r"[^0-9.]", "", str(value))
    if not cleaned:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _item_matches(pred_item: Mapping[str, Any], gt_item: Mapping[str, Any]) -> bool:
    """Two items match when normalized name, price, and quantity all match."""
    name_ok = normalize_text(pred_item.get("name")) == normalize_text(gt_item.get("name"))
    price_pred = normalize_amount(pred_item.get("price"))
    price_gt = normalize_amount(gt_item.get("price"))
    price_ok = (price_pred == price_gt)
    qty_pred = _normalize_quantity(pred_item.get("quantity"))
    qty_gt = _normalize_quantity(gt_item.get("quantity"))
    qty_ok = (qty_pred == qty_gt)
    return name_ok and price_ok and qty_ok


def score_items(
    predicted_items: Optional[Sequence[Mapping[str, Any]]],
    gt_items: Optional[Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Order-independent 1-to-1 matching for receipt line items."""
    pred_list = list(predicted_items or [])
    gt_list = list(gt_items or [])

    if not gt_list and not pred_list:
        return {
            "status": "true_null",
            "matched": 0,
            "gt_count": 0,
            "pred_count": 0,
            "missing": 0,
            "invented": 0,
            "f1": 1.0,
        }
    if not gt_list and pred_list:
        return {
            "status": "invented",
            "matched": 0,
            "gt_count": 0,
            "pred_count": len(pred_list),
            "missing": 0,
            "invented": len(pred_list),
            "f1": 0.0,
        }
    if gt_list and not pred_list:
        return {
            "status": "missing",
            "matched": 0,
            "gt_count": len(gt_list),
            "pred_count": 0,
            "missing": len(gt_list),
            "invented": 0,
            "f1": 0.0,
        }

    used_pred = set()
    matched = 0
    for gt_item in gt_list:
        for idx, pred_item in enumerate(pred_list):
            if idx in used_pred:
                continue
            if _item_matches(pred_item, gt_item):
                used_pred.add(idx)
                matched += 1
                break

    missing = len(gt_list) - matched
    invented = len(pred_list) - matched
    precision = matched / len(pred_list) if pred_list else 0.0
    recall = matched / len(gt_list) if gt_list else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    status = "correct" if (missing == 0 and invented == 0) else "wrong"
    return {
        "status": status,
        "matched": matched,
        "gt_count": len(gt_list),
        "pred_count": len(pred_list),
        "missing": missing,
        "invented": invented,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _match_scalar_field(field_name: str, predicted: Any, expected: Any) -> str:
    """Return one of: 'correct', 'true_null', 'missing', 'wrong', 'invented'."""
    if expected is None or (isinstance(expected, str) and not expected.strip()):
        if predicted is None or (isinstance(predicted, str) and not predicted.strip()):
            return "true_null"
        return "invented"

    if predicted is None or (isinstance(predicted, str) and not predicted.strip()):
        return "missing"

    if field_name in ("subtotal", "tax", "tips", "total"):
        p_amt = normalize_amount(predicted)
        e_amt = normalize_amount(expected)
        return "correct" if (p_amt is not None and p_amt == e_amt) else "wrong"
    if field_name == "phone":
        return "correct" if normalize_phone(predicted) == normalize_phone(expected) else "wrong"
    if field_name == "date":
        return "correct" if normalize_date(predicted) == normalize_date(expected) else "wrong"
    if field_name == "time":
        return "correct" if normalize_time(predicted) == normalize_time(expected) else "wrong"
    return "correct" if normalize_text(predicted) == normalize_text(expected) else "wrong"


def score_receipt(
    predicted: Optional[Mapping[str, Any]],
    ground_truth: Mapping[str, Any],
    *,
    crashed: bool = False,
) -> Dict[str, Any]:
    """Score one receipt across all 10 shared fields with strict error accounting.

    - ``correct``: GT present and predicted matches under documented normalization rules.
    - ``true_null``: GT absent (null/empty) and predicted is null/empty.
    - ``missing``: GT present and predicted is null/empty (error).
    - ``wrong``: GT present and predicted does not match (error).
    - ``invented``: GT absent and predicted is non-null (error).
    - ``crashed``: Image/OCR failed; all 10 fields count as errors (``status='crashed'``).
    """
    per_field: Dict[str, str] = {}
    counts = {"correct": 0, "true_null": 0, "missing": 0, "wrong": 0, "invented": 0, "crashed": 0}

    if crashed or predicted is None:
        for fname in ALL_RECEIPT_FIELDS:
            per_field[fname] = "crashed"
            counts["crashed"] += 1
        return {
            "total_fields": len(ALL_RECEIPT_FIELDS),
            "counts": counts,
            "accuracy_all": 0.0,
            "accuracy_present_only": 0.0,
            "per_field": per_field,
            "items_detail": score_items([], ground_truth.get("items")),
        }

    for fname in RECEIPT_SCALAR_FIELDS:
        status = _match_scalar_field(fname, predicted.get(fname), ground_truth.get(fname))
        per_field[fname] = status
        counts[status] += 1

    items_detail = score_items(predicted.get("items"), ground_truth.get("items"))
    per_field["items"] = items_detail["status"]
    counts[items_detail["status"]] += 1

    total = len(ALL_RECEIPT_FIELDS)
    acc_all = (counts["correct"] + counts["true_null"]) / total if total else 0.0
    present_total = counts["correct"] + counts["missing"] + counts["wrong"]
    acc_present = (counts["correct"] / present_total) if present_total > 0 else 1.0

    return {
        "total_fields": total,
        "counts": counts,
        "accuracy_all": round(acc_all, 4),
        "accuracy_present_only": round(acc_present, 4),
        "per_field": per_field,
        "items_detail": items_detail,
    }


def _aggregate_receipt_scores(records: Sequence[Mapping[str, Any]], score_key: str) -> Dict[str, Any]:
    """Aggregate per-field and overall accuracy across all evaluated receipts."""
    if not records:
        return {"total_images": 0, "overall_accuracy_all": 0.0, "overall_accuracy_present": 0.0, "per_field": {}}

    per_field_counts: Dict[str, Dict[str, int]] = {
        fname: {"correct": 0, "true_null": 0, "missing": 0, "wrong": 0, "invented": 0, "crashed": 0}
        for fname in ALL_RECEIPT_FIELDS
    }
    total_counts = {"correct": 0, "true_null": 0, "missing": 0, "wrong": 0, "invented": 0, "crashed": 0}
    crashed_images = 0

    for rec in records:
        score = rec.get(score_key)
        if not score:
            continue
        if rec.get("crashed"):
            crashed_images += 1
        for fname in ALL_RECEIPT_FIELDS:
            st = score["per_field"][fname]
            per_field_counts[fname][st] += 1
            total_counts[st] += 1

    per_field_summary: Dict[str, Any] = {}
    for fname, c in per_field_counts.items():
        n = sum(c.values()) or 1
        present_n = c["correct"] + c["missing"] + c["wrong"] + c["crashed"]
        per_field_summary[fname] = {
            "accuracy_all": round((c["correct"] + c["true_null"]) / n, 4),
            "accuracy_present_only": round(c["correct"] / present_n, 4) if present_n > 0 else 1.0,
            **c,
        }

    total_n = sum(total_counts.values()) or 1
    present_total = (
        total_counts["correct"]
        + total_counts["missing"]
        + total_counts["wrong"]
        + total_counts["crashed"]
    )
    return {
        "total_images": len(records),
        "crashed_images": crashed_images,
        "overall_accuracy_all": round(
            (total_counts["correct"] + total_counts["true_null"]) / total_n, 4
        ),
        "overall_accuracy_present_only": round(
            total_counts["correct"] / present_total, 4
        )
        if present_total > 0
        else 1.0,
        "totals": total_counts,
        "per_field": per_field_summary,
    }


def evaluate_receipt_dataset(
    entries: Sequence[Mapping[str, Any]],
    *,
    mode: ProcessingMode = ProcessingMode.BALANCED,
    preprocessing_config: Optional[PreprocessingConfig] = None,
    ocr_engine: Optional[OCREngine] = None,
) -> Dict[str, Any]:
    """Evaluate a list of receipts WITH and WITHOUT preprocessing + optional GT-box oracle.

    Each entry dict expects:
      - ``image_path``: path to receipt image
      - ``ground_truth_path``: path to expected-output JSON
      - optional ``gt_boxes_path`` or ``gt_boxes`` inside expected JSON: list of
        ``{text, x, y, w, h}`` dictionaries for the no-OCR rule-only check.
    """
    engine = ocr_engine or OCREngine()
    cfg = preprocessing_config or PreprocessingConfig(mode=mode)
    preprocessor = PreprocessingPipeline(cfg)

    records: List[Dict[str, Any]] = []
    for item in entries:
        img_path = Path(item["image_path"])
        gt_path = Path(item["ground_truth_path"])
        gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
        # Allow expected JSON to wrap ground truth under "expected" or sit at root.
        gt_fields = gt_data.get("expected", gt_data)

        record: Dict[str, Any] = {
            "image_file": img_path.name,
            "tag": gt_data.get("tag", item.get("tag", "untagged")),
            "crashed": False,
            "error": None,
            "operations_applied": [],
            "preprocessing_time_ms": 0.0,
            "without_prep_ocr_ms": 0.0,
            "with_prep_ocr_ms": 0.0,
            "without_prep_predicted": empty_receipt_schema(),
            "with_prep_predicted": empty_receipt_schema(),
            "gt_oracle_predicted": None,
            "without_prep_score": None,
            "with_prep_score": None,
            "gt_oracle_score": None,
        }

        # Optional ground-truth text-box oracle (separates rule errors from OCR errors).
        raw_gt_boxes = item.get("gt_boxes") or gt_data.get("gt_boxes")
        if raw_gt_boxes is None and item.get("gt_boxes_path"):
            bp = Path(item["gt_boxes_path"])
            if bp.exists():
                raw_gt_boxes = json.loads(bp.read_text(encoding="utf-8"))
        if raw_gt_boxes:
            gt_boxes = [
                TextBox(
                    text=str(b["text"]),
                    x=int(b["x"]),
                    y=int(b["y"]),
                    w=int(b["w"]),
                    h=int(b["h"]),
                )
                for b in raw_gt_boxes
            ]
            oracle_pred = extract_receipt_from_boxes(gt_boxes)
            record["gt_oracle_predicted"] = oracle_pred
            record["gt_oracle_score"] = score_receipt(oracle_pred, gt_fields)

        # Load original image once (never modified).
        try:
            validation = validate_and_load_image(img_path)
        except Exception as exc:
            record["crashed"] = True
            record["error"] = str(exc)
            record["without_prep_score"] = score_receipt(None, gt_fields, crashed=True)
            record["with_prep_score"] = score_receipt(None, gt_fields, crashed=True)
            records.append(record)
            continue

        if not validation.is_valid or validation.image is None:
            record["crashed"] = True
            record["error"] = "; ".join(validation.errors) or "Invalid image."
            record["without_prep_score"] = score_receipt(None, gt_fields, crashed=True)
            record["with_prep_score"] = score_receipt(None, gt_fields, crashed=True)
            records.append(record)
            continue

        # A. WITHOUT preprocessing
        try:
            ocr_base = engine.extract_text(validation.image)
            if ocr_base.status != "success":
                raise RuntimeError(ocr_base.error or "Baseline OCR failed.")
            pred_base = extract_receipt_from_boxes(ocr_base.boxes)
            record["without_prep_ocr_ms"] = ocr_base.ocr_time_ms
            record["without_prep_predicted"] = pred_base
            record["without_prep_score"] = score_receipt(pred_base, gt_fields)
        except Exception as exc:
            record["crashed"] = True
            record["error"] = f"without_prep: {exc}"
            record["without_prep_score"] = score_receipt(None, gt_fields, crashed=True)

        # B. WITH preprocessing
        try:
            prep_res = preprocessor.process(
                validation.image.copy(), file_label=img_path.name, mode=mode
            )
            prep_img = prep_res.image if prep_res.image is not None else validation.image
            ocr_prep = engine.extract_text(prep_img)
            if ocr_prep.status != "success":
                raise RuntimeError(ocr_prep.error or "Preprocessed OCR failed.")
            pred_prep = extract_receipt_from_boxes(ocr_prep.boxes)
            record["operations_applied"] = list(prep_res.operations_applied)
            record["preprocessing_time_ms"] = round(prep_res.processing_time_ms, 3)
            record["with_prep_ocr_ms"] = ocr_prep.ocr_time_ms
            record["with_prep_predicted"] = pred_prep
            record["with_prep_score"] = score_receipt(pred_prep, gt_fields)
        except Exception as exc:
            record["crashed"] = True
            record["error"] = (f"{record['error']}; " if record["error"] else "") + f"with_prep: {exc}"
            record["with_prep_score"] = score_receipt(None, gt_fields, crashed=True)

        records.append(record)

    summary_without = _aggregate_receipt_scores(records, "without_prep_score")
    summary_with = _aggregate_receipt_scores(records, "with_prep_score")
    oracle_records = [r for r in records if r.get("gt_oracle_score") is not None]
    summary_oracle = (
        _aggregate_receipt_scores(oracle_records, "gt_oracle_score")
        if oracle_records
        else None
    )

    return {
        "mode": mode.value,
        "summary": {
            "without_preprocessing": summary_without,
            "with_preprocessing": summary_with,
            "accuracy_delta_all": round(
                summary_with["overall_accuracy_all"] - summary_without["overall_accuracy_all"], 4
            ),
            "accuracy_delta_present": round(
                summary_with["overall_accuracy_present_only"]
                - summary_without["overall_accuracy_present_only"],
                4,
            ),
            "gt_box_oracle": summary_oracle,
        },
        "images": records,
    }


def save_receipt_report(report: Mapping[str, Any], output_dir: str | Path) -> Dict[str, Path]:
    """Save full JSON report plus summary & per-image CSV tables."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "eval_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_csv = out / "eval_summary.csv"
    without = report["summary"]["without_preprocessing"]
    with_p = report["summary"]["with_preprocessing"]
    oracle = report["summary"].get("gt_box_oracle")

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "field",
                "without_prep_acc_all",
                "with_prep_acc_all",
                "delta_all",
                "without_prep_acc_present",
                "with_prep_acc_present",
                "oracle_acc_all",
                "with_prep_missing",
                "with_prep_wrong",
                "with_prep_invented",
                "with_prep_crashed",
            ]
        )
        for fname in ALL_RECEIPT_FIELDS:
            wo = without["per_field"].get(fname, {})
            wp = with_p["per_field"].get(fname, {})
            oc = oracle["per_field"].get(fname, {}) if oracle else {}
            writer.writerow(
                [
                    fname,
                    wo.get("accuracy_all", 0.0),
                    wp.get("accuracy_all", 0.0),
                    round(wp.get("accuracy_all", 0.0) - wo.get("accuracy_all", 0.0), 4),
                    wo.get("accuracy_present_only", 0.0),
                    wp.get("accuracy_present_only", 0.0),
                    oc.get("accuracy_all", "") if oc else "",
                    wp.get("missing", 0),
                    wp.get("wrong", 0),
                    wp.get("invented", 0),
                    wp.get("crashed", 0),
                ]
            )
        writer.writerow(
            [
                "OVERALL",
                without["overall_accuracy_all"],
                with_p["overall_accuracy_all"],
                report["summary"]["accuracy_delta_all"],
                without["overall_accuracy_present_only"],
                with_p["overall_accuracy_present_only"],
                oracle["overall_accuracy_all"] if oracle else "",
                with_p["totals"]["missing"],
                with_p["totals"]["wrong"],
                with_p["totals"]["invented"],
                with_p["totals"]["crashed"],
            ]
        )

    per_image_csv = out / "eval_per_image.csv"
    with per_image_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_file",
                "tag",
                "crashed",
                "without_prep_acc_all",
                "with_prep_acc_all",
                "delta_all",
                "oracle_acc_all",
                "prep_ms",
                "without_prep_ocr_ms",
                "with_prep_ocr_ms",
                "operations_applied",
                "error",
            ]
        )
        for rec in report["images"]:
            wo_acc = rec["without_prep_score"]["accuracy_all"]
            wp_acc = rec["with_prep_score"]["accuracy_all"]
            oc_acc = rec["gt_oracle_score"]["accuracy_all"] if rec.get("gt_oracle_score") else ""
            writer.writerow(
                [
                    rec["image_file"],
                    rec["tag"],
                    rec["crashed"],
                    wo_acc,
                    wp_acc,
                    round(wp_acc - wo_acc, 4),
                    oc_acc,
                    rec["preprocessing_time_ms"],
                    rec["without_prep_ocr_ms"],
                    rec["with_prep_ocr_ms"],
                    ";".join(rec["operations_applied"]),
                    rec["error"] or "",
                ]
            )

    return {
        "json": json_path,
        "summary_csv": summary_csv,
        "per_image_csv": per_image_csv,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: ``python -m src.evaluator --manifest <json> --output <dir>``."""
    parser = argparse.ArgumentParser(description="Evaluate receipt extraction with and without preprocessing.")
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to JSON list of {image_path, ground_truth_path, optional gt_boxes_path}.",
    )
    parser.add_argument("--output", default="eval_outputs", help="Directory for JSON and CSV reports.")
    parser.add_argument(
        "--mode",
        choices=[m.value for m in ProcessingMode],
        default=ProcessingMode.BALANCED.value,
        help="Preprocessing mode (default: balanced).",
    )
    args = parser.parse_args(argv)

    entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    report = evaluate_receipt_dataset(entries, mode=ProcessingMode(args.mode))
    paths = save_receipt_report(report, args.output)
    wo = report["summary"]["without_preprocessing"]
    wp = report["summary"]["with_preprocessing"]
    print(f"Evaluated {wo['total_images']} images (mode={args.mode})")
    print(f"Without preprocessing accuracy (all/present): {wo['overall_accuracy_all']:.2%} / {wo['overall_accuracy_present_only']:.2%}")
    print(f"With    preprocessing accuracy (all/present): {wp['overall_accuracy_all']:.2%} / {wp['overall_accuracy_present_only']:.2%}")
    if report["summary"].get("gt_box_oracle"):
        oc = report["summary"]["gt_box_oracle"]
        print(f"GT-box oracle (no OCR) accuracy (all/present): {oc['overall_accuracy_all']:.2%} / {oc['overall_accuracy_present_only']:.2%}")
    print(f"Saved: {paths['json']}, {paths['summary_csv']}, {paths['per_image_csv']}")
    return 0


# ---------------------------------------------------------------------------
# Existing flat key-value evaluation helpers (kept for backward compatibility)
# ---------------------------------------------------------------------------


def score_extraction(
    predicted: Mapping[str, Optional[str]],
    ground_truth: Mapping[str, Optional[str]],
) -> Dict[str, Any]:
    """Compare extracted fields against ground-truth JSON dictionary."""
    correct = 0
    incorrect = 0
    missing = 0
    per_field: Dict[str, str] = {}

    for key, expected in ground_truth.items():
        exp_norm = _normalize_value(expected)
        pred_norm = _normalize_value(predicted.get(key))
        if not pred_norm:
            missing += 1
            per_field[key] = "missing"
        elif pred_norm == exp_norm:
            correct += 1
            per_field[key] = "correct"
        else:
            incorrect += 1
            per_field[key] = "incorrect"

    total = len(ground_truth)
    accuracy = (correct / total) if total > 0 else 0.0
    return {
        "total_fields": total,
        "correct": correct,
        "incorrect": incorrect,
        "missing": missing,
        "accuracy": round(accuracy, 4),
        "per_field": per_field,
    }


@dataclass
class SampleComparison:
    """Side-by-side baseline vs preprocessed evaluation for a single document."""

    sample_file: str
    mode: str
    baseline_ocr_text: str
    preprocessed_ocr_text: str
    baseline_mean_confidence: float
    preprocessed_mean_confidence: float
    baseline_word_count: int
    preprocessed_word_count: int
    baseline_fields: Dict[str, Optional[str]]
    preprocessed_fields: Dict[str, Optional[str]]
    baseline_score: Dict[str, Any]
    preprocessed_score: Dict[str, Any]
    accuracy_delta: float
    outcome: str  # "improved" | "unchanged" | "regressed"
    preprocessing_time_ms: float
    baseline_ocr_time_ms: float
    preprocessed_ocr_time_ms: float
    baseline_total_time_ms: float
    preprocessed_total_time_ms: float
    operations_applied: List[str] = field(default_factory=list)
    operations_skipped: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_sample(
    image_path: str | Path,
    ground_truth: Mapping[str, Optional[str]],
    *,
    mode: ProcessingMode = ProcessingMode.BALANCED,
    config: Optional[PreprocessingConfig] = None,
    ocr_engine: Optional[OCREngine] = None,
    field_patterns: Optional[Mapping[str, str]] = None,
) -> SampleComparison:
    """Run Baseline (A) and Preprocessed (B) on a single labelled image."""
    path = Path(image_path)
    engine = ocr_engine or OCREngine()
    cfg = config or PreprocessingConfig(mode=mode)
    preprocessor = PreprocessingPipeline(cfg)

    validation = validate_and_load_image(path)
    if not validation.is_valid or validation.image is None:
        raise ValueError(f"Invalid image '{path}': {validation.errors}")

    base_ocr = engine.extract_text(validation.image)
    base_fields = extract_fields(base_ocr.text, patterns=field_patterns)
    base_score = score_extraction(base_fields, ground_truth)

    prep_result = preprocessor.process(
        validation.image, file_label=path.name, mode=mode
    )
    prep_img = prep_result.image if prep_result.image is not None else validation.image
    prep_ocr = engine.extract_text(prep_img)
    prep_fields = extract_fields(prep_ocr.text, patterns=field_patterns)
    prep_score = score_extraction(prep_fields, ground_truth)

    acc_delta = round(prep_score["accuracy"] - base_score["accuracy"], 4)
    if acc_delta > 0:
        outcome = "improved"
    elif acc_delta < 0:
        outcome = "regressed"
    else:
        outcome = "unchanged"

    return SampleComparison(
        sample_file=path.name,
        mode=mode.value,
        baseline_ocr_text=base_ocr.text,
        preprocessed_ocr_text=prep_ocr.text,
        baseline_mean_confidence=base_ocr.mean_confidence,
        preprocessed_mean_confidence=prep_ocr.mean_confidence,
        baseline_word_count=base_ocr.word_count,
        preprocessed_word_count=prep_ocr.word_count,
        baseline_fields=base_fields,
        preprocessed_fields=prep_fields,
        baseline_score=base_score,
        preprocessed_score=prep_score,
        accuracy_delta=acc_delta,
        outcome=outcome,
        preprocessing_time_ms=round(prep_result.processing_time_ms, 3),
        baseline_ocr_time_ms=round(base_ocr.ocr_time_ms, 3),
        preprocessed_ocr_time_ms=round(prep_ocr.ocr_time_ms, 3),
        baseline_total_time_ms=round(base_ocr.ocr_time_ms, 3),
        preprocessed_total_time_ms=round(
            prep_result.processing_time_ms + prep_ocr.ocr_time_ms, 3
        ),
        operations_applied=list(prep_result.operations_applied),
        operations_skipped=list(prep_result.operations_skipped),
    )


def evaluate_dataset(
    samples: List[Dict[str, Any]],
    *,
    mode: ProcessingMode = ProcessingMode.BALANCED,
    config: Optional[PreprocessingConfig] = None,
    ocr_engine: Optional[OCREngine] = None,
    field_patterns: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Evaluate a list of samples: ``[{"image_path": ..., "ground_truth_path": ...}]``."""
    engine = ocr_engine or OCREngine()
    comparisons: List[SampleComparison] = []

    for item in samples:
        gt_path = Path(item["ground_truth_path"])
        ground_truth = json.loads(gt_path.read_text(encoding="utf-8"))
        comp = evaluate_sample(
            item["image_path"],
            ground_truth,
            mode=mode,
            config=config,
            ocr_engine=engine,
            field_patterns=field_patterns,
        )
        comparisons.append(comp)

    total_samples = len(comparisons)
    if total_samples == 0:
        return {"summary": {}, "samples": []}

    avg_base_acc = sum(c.baseline_score["accuracy"] for c in comparisons) / total_samples
    avg_prep_acc = (
        sum(c.preprocessed_score["accuracy"] for c in comparisons) / total_samples
    )
    regressions = [c.sample_file for c in comparisons if c.outcome == "regressed"]
    improvements = [c.sample_file for c in comparisons if c.outcome == "improved"]
    unchanged = [c.sample_file for c in comparisons if c.outcome == "unchanged"]

    return {
        "summary": {
            "mode": mode.value,
            "total_samples": total_samples,
            "avg_baseline_accuracy": round(avg_base_acc, 4),
            "avg_preprocessed_accuracy": round(avg_prep_acc, 4),
            "avg_accuracy_delta": round(avg_prep_acc - avg_base_acc, 4),
            "improved_samples": improvements,
            "unchanged_samples": unchanged,
            "regressed_samples": regressions,
            "avg_preprocessing_time_ms": round(
                sum(c.preprocessing_time_ms for c in comparisons) / total_samples, 3
            ),
            "avg_baseline_ocr_time_ms": round(
                sum(c.baseline_ocr_time_ms for c in comparisons) / total_samples, 3
            ),
            "avg_preprocessed_ocr_time_ms": round(
                sum(c.preprocessed_ocr_time_ms for c in comparisons) / total_samples, 3
            ),
        },
        "samples": [c.to_dict() for c in comparisons],
    }


def benchmark_candidates_on_image(
    image_path: str | Path,
    ground_truth: Mapping[str, Optional[str]],
    *,
    ocr_engine: Optional[OCREngine] = None,
    field_patterns: Optional[Mapping[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Controlled evaluation experiment comparing alternative preprocessing candidates."""
    engine = ocr_engine or OCREngine()
    candidates = generate_evaluation_candidates(image_path)
    results: List[Dict[str, Any]] = []

    for name, img in candidates.items():
        ocr_res = engine.extract_text(img)
        fields = extract_fields(ocr_res.text, patterns=field_patterns)
        score = score_extraction(fields, ground_truth)
        results.append(
            {
                "candidate": name,
                "accuracy": score["accuracy"],
                "correct": score["correct"],
                "incorrect": score["incorrect"],
                "missing": score["missing"],
                "mean_confidence": ocr_res.mean_confidence,
                "word_count": ocr_res.word_count,
                "ocr_time_ms": ocr_res.ocr_time_ms,
            }
        )

    return sorted(
        results,
        key=lambda r: (r["accuracy"], r["mean_confidence"], r["word_count"]),
        reverse=True,
    )


def format_markdown_report(report: Mapping[str, Any]) -> str:
    """Format an evaluation dictionary into a concise Markdown comparison report."""
    summary = report.get("summary", {})
    samples = report.get("samples", [])
    lines = [
        "# Preprocessing Evaluation Report",
        "",
        f"- **Mode**: `{summary.get('mode', 'unknown')}`",
        f"- **Samples**: {summary.get('total_samples', 0)}",
        f"- **Avg Baseline Field Accuracy**: {summary.get('avg_baseline_accuracy', 0.0):.2%}",
        f"- **Avg Preprocessed Field Accuracy**: {summary.get('avg_preprocessed_accuracy', 0.0):.2%}",
        f"- **Avg Accuracy Delta**: {summary.get('avg_accuracy_delta', 0.0):+.2%}",
        f"- **Avg Preprocessing Time**: {summary.get('avg_preprocessing_time_ms', 0.0):.2f} ms",
        f"- **Avg Baseline OCR Time**: {summary.get('avg_baseline_ocr_time_ms', 0.0):.2f} ms",
        f"- **Avg Preprocessed OCR Time**: {summary.get('avg_preprocessed_ocr_time_ms', 0.0):.2f} ms",
        "",
        f"- **Improved**: {summary.get('improved_samples', [])}",
        f"- **Unchanged**: {summary.get('unchanged_samples', [])}",
        f"- **Regressed**: {summary.get('regressed_samples', [])}",
        "",
        "| Sample | Outcome | Base Acc | Prep Acc | Base Conf | Prep Conf | Prep ms | Base OCR ms | Prep OCR ms | Ops Applied |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in samples:
        lines.append(
            f"| {s['sample_file']} | {s['outcome']} | "
            f"{s['baseline_score']['accuracy']:.2%} | {s['preprocessed_score']['accuracy']:.2%} | "
            f"{s['baseline_mean_confidence']:.1f} | {s['preprocessed_mean_confidence']:.1f} | "
            f"{s['preprocessing_time_ms']:.1f} | {s['baseline_ocr_time_ms']:.1f} | "
            f"{s['preprocessed_ocr_time_ms']:.1f} | {', '.join(s['operations_applied'])} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
