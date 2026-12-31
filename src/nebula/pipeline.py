"""Optimized concurrent + streaming processing pipeline for any registered input type."""

from __future__ import annotations

import copy
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator

from .confidence import score_fields_detailed
from .alias_extraction import apply_receipt_alias_fallback
from .dynamic_schema import validate_dynamic_fields
from .conflicts import detect_conflicts
from .extractors import get_extractor
from .extractors.image_extractor import ImageReceiptExtractor
from .schemas import OutputRecord

# Thread-safe in-memory cache keyed by (resolved_path, mtime_ns, use_preprocessing, multi_pass).
_RESULT_CACHE: dict[tuple[str, int, bool, bool], dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()


def _pass_score_breakdown(pass_obj: Any, validation: dict[str, Any]) -> dict[str, Any]:
    """Explainable per-signal score breakdown for one OCR pass.

    The score is *not* a raw field count: a pass that invents many fields but
    fails its own math checks must not outrank a pass with fewer, consistent
    fields.  Every signal is reported separately so the selection reason can
    be shown to the user.
    """
    from .formats import parse_receipt_date

    fields = pass_obj.fields or {}
    def _u(val: Any) -> Any:
        return val["value"] if isinstance(val, dict) and "value" in val else val

    non_null = sum(
        1 for k, v in fields.items()
        if k not in ("items", "full_text") and _u(v) is not None
    )
    items = _u(fields.get("items")) or []
    if not isinstance(items, list):
        items = []
    priced = [
        it for it in items
        if isinstance(it, dict) and isinstance(it.get("price") if it.get("price") is not None else it.get("amount"), (int, float))
    ]
    named = [it for it in items if isinstance(it, dict) and str(it.get("name") or "").strip()]
    # Only give credit for items that are actually usable (named + priced).
    usable_items = min(len([it for it in items if it in priced and it in named]), 12)
    ocr_conf = float(pass_obj.avg_source_confidence or 0.0)
    math_check = validation.get("math_check")
    date_value = _u(fields.get("date"))
    date_ok = date_value is None or parse_receipt_date(str(date_value)) is not None
    fail_count = len(validation.get("failed_rules") or [])
    warn_count = len(validation.get("warnings") or [])

    breakdown = {
        "ocr_confidence": round(ocr_conf * 2.0, 3),
        "field_completeness": round(non_null * 0.5, 3),
        "line_items": round(usable_items * 0.6, 3),
        "math_check": 2.0 if math_check == "ok" else (-1.5 if math_check == "mismatch" else 0.0),
        "date_validity": 0.5 if date_ok else -1.0,
        "failed_rule_penalty": round(-fail_count * 2.5, 3),
        "warning_penalty": round(-warn_count * 0.5, 3),
    }
    breakdown["total"] = round(sum(breakdown.values()), 3)
    breakdown["non_null_fields"] = non_null
    breakdown["priced_items"] = len(priced)
    breakdown["math_check_status"] = math_check
    breakdown["failed_rules"] = fail_count
    breakdown["warnings"] = warn_count
    breakdown["date_valid"] = bool(date_ok)
    return breakdown


def _score_extraction_pass(pass_obj: Any, validation: dict[str, Any]) -> float:
    """Total score from :func:`_pass_score_breakdown` (kept for compatibility)."""
    return _pass_score_breakdown(pass_obj, validation)["total"]


def clear_cache() -> None:
    """Clear the in-memory pipeline result cache."""
    with _CACHE_LOCK:
        _RESULT_CACHE.clear()


def process_file(
    path: str | Path,
    *,
    use_preprocessing: bool = True,
    multi_pass: bool = True,
    use_cache: bool = True,
    visual_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run extraction -> confidence scoring -> independent validation -> conflict detection."""
    t0 = time.perf_counter()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    cache_key = (
        str(p.resolve()),
        p.stat().st_mtime_ns,
        bool(use_preprocessing),
        bool(multi_pass),
    )
    if use_cache and visual_out is None:
        with _CACHE_LOCK:
            cached = _RESULT_CACHE.get(cache_key)
        if cached is not None:
            return copy.deepcopy(cached)

    # Reject empty/oversized or obviously malformed files before OCR/PDF parsing.
    if p.stat().st_size == 0:
        raise ValueError(f"Empty input file: {p.name}")
    if p.stat().st_size > 25 * 1024 * 1024:
        raise ValueError(f"Input is too large (25 MB limit): {p.name}")
    extractor = get_extractor(p)
    if p.suffix.lower() == ".pdf":
        with p.open("rb") as handle:
            if handle.read(5) != b"%PDF-":
                raise ValueError(f"Invalid PDF file signature: {p.name}")
    if visual_out is not None and extractor.input_type in ("receipt_image", "pdf_document"):
        primary = extractor.extract(p, use_preprocessing=use_preprocessing, visual_out=visual_out)
    else:
        primary = extractor.extract(p, use_preprocessing=use_preprocessing)

    # Second pass (raw) for multi-pass agreement & cross-attempt conflict detection on:
    #   - image receipts
    #   - scanned PDFs that used OCR fallback (digital embedded PDFs don't benefit from OCR pass 2)
    secondary = None
    is_ocr_pdf = primary.mode == "adaptive_pdf_ocr"
    # Fast path: when a scanned fee PDF already passes its math check at >=0.80 OCR confidence
    # (and the caller did not request visual_out for side-by-side comparison), skip the redundant Pass 2.
    skip_pdf_pass2 = (
        is_ocr_pdf
        and visual_out is None
        and primary.document_type == "fee_receipt"
        and primary.avg_source_confidence >= 0.80
        and extractor.validate(primary.fields).get("math_check") == "ok"
    )
    if multi_pass and use_preprocessing and (extractor.input_type == "receipt_image" or is_ocr_pdf) and not skip_pdf_pass2:
        if primary.preprocessing_applied == ["none"] and visual_out is None:
            secondary = primary
        elif extractor.input_type == "receipt_image":
            # Reuse orientation detected in Pass 1 so rotated images aren't probed 3-4x again.
            rot_tag = next(
                (t for t in primary.preprocessing_applied if t in ("rot_90_cw", "rot_90_ccw", "rot_180")),
                None,
            )
            if visual_out is not None:
                secondary = extractor.extract(
                    p, use_preprocessing=False, forced_orientation=rot_tag, visual_out=visual_out
                )
            else:
                secondary = extractor.extract(p, use_preprocessing=False, forced_orientation=rot_tag)
        else:
            # Reuse orientation detected in Pass 1 so rotated PDFs aren't re-probed on Pass 2.
            rot_tag = next(
                (t for t in primary.preprocessing_applied if t in ("rot_90_cw", "rot_90_ccw", "rot_180")),
                None,
            )
            if visual_out is not None:
                secondary = extractor.extract(
                    p, use_preprocessing=False, forced_orientation=rot_tag, visual_out=visual_out
                )
            else:
                secondary = extractor.extract(p, use_preprocessing=False, forced_orientation=rot_tag)

    def _has_sc(ev: dict[str, Any], fields_d: dict[str, Any]) -> bool:
        if extractor.input_type != "receipt_image":
            return False
        return ImageReceiptExtractor.detect_service_charge(ev) or bool(
            re.search(
                r"service\s*charge|s[\-\s]*charge|sv[cr]\s*\.?\s*ch(?:a?r)?g(?:e)?|\bgratuity\b(?!\s+calculations)",
                fields_d.get("full_text") or "",
                re.I,
            )
        )

    has_sc = _has_sc(primary.evidence, primary.fields)
    validation = extractor.validate(primary.fields, has_service_charge=has_sc)

    # Explainable pass selection & null backfill for receipt images (secondary raw pass already ran).
    pass_comparison: dict[str, Any] | None = None
    merged_fields: list[str] = []
    if secondary is not None and secondary is not primary and extractor.input_type == "receipt_image":
        sec_has_sc = _has_sc(secondary.evidence, secondary.fields)
        sec_val = extractor.validate(secondary.fields, has_service_charge=sec_has_sc)
        prim_break = _pass_score_breakdown(primary, validation)
        sec_break = _pass_score_breakdown(secondary, sec_val)
        prim_score = prim_break["total"]
        sec_score = sec_break["total"]
        pass_comparison = {
            "selected_pass": primary.mode,
            "selection_margin": 0.5,
            "primary": {"mode": primary.mode, "score": prim_score, "breakdown": prim_break,
                        "fields": copy.deepcopy(primary.fields)},
            "secondary": {"mode": secondary.mode, "score": sec_score, "breakdown": sec_break,
                          "fields": copy.deepcopy(secondary.fields)},
            "reason": "",
            "merged_fields": [],
        }
        if sec_score > prim_score + 1.0:
            # Raw pass is genuinely better: promote it and backfill its nulls
            # from the preprocessed pass (never overwriting a real value).
            pass_reason = (
                f"Raw pass scored {sec_score} vs preprocessed {prim_score} "
                f"(margin {sec_score - prim_score:.3f} > 0.5): more usable line items, "
                "higher OCR confidence and/or a passing math check."
            )
            for mk, mv in primary.fields.items():
                if mk in ("items", "full_text") or mv is None:
                    continue
                if secondary.fields.get(mk) is None:
                    secondary.fields[mk] = mv
                    secondary.null_reasons.pop(mk, None)
                    secondary.evidence[mk] = primary.evidence.get(mk)
                    secondary.ocr_scores[mk] = primary.ocr_scores.get(mk)
                    merged_fields.append(mk)
            secondary.preprocessing_applied = [*primary.preprocessing_applied, "promoted_raw_on_score"]
            primary, secondary = secondary, primary
            has_sc, validation = sec_has_sc, sec_val
        else:
            # Preprocessed pass stays.  Fill *only* fields the winner missed
            # from the losing pass -- genuine complementary information --
            # and record that they were merged.  Conflicting values are never
            # merged; they are reported by conflict detection instead.
            pass_reason = (
                f"Preprocessed pass kept: score {prim_score} vs raw {sec_score} "
                f"(margin {sec_score - prim_score:.3f} <= 0.5 threshold)."
            )
            for mk, mv in secondary.fields.items():
                if mk in ("items", "full_text") or mv is None:
                    continue
                if primary.fields.get(mk) is None:
                    primary.fields[mk] = mv
                    primary.null_reasons.pop(mk, None)
                    primary.evidence[mk] = secondary.evidence.get(mk)
                    primary.ocr_scores[mk] = secondary.ocr_scores.get(mk)
                    if mk in (secondary.generated_schema or {}):
                        primary.generated_schema[mk] = secondary.generated_schema[mk]
                    merged_fields.append(mk)
            if merged_fields:
                validation = extractor.validate(primary.fields, has_service_charge=has_sc)
        pass_comparison["selected_pass"] = primary.mode
        pass_comparison["reason"] = pass_reason
        pass_comparison["merged_fields"] = list(merged_fields)
        if validation["status"] == "FAILED" or primary.fields.get("total") is None or "items_sum_differs_from_subtotal" in validation.get("warnings", []):
            # Reconcile corrupted $->5/8 total/subtotal using item_sum when raw pass agrees cleanly.
            raw_p_items = primary.fields.get("items")
            p_items = raw_p_items["value"] if isinstance(raw_p_items, dict) and "value" in raw_p_items else (raw_p_items or [])
            priced = [
                float(it["price"] if it.get("price") is not None else it.get("amount"))
                for it in p_items
                if isinstance(it, dict) and isinstance(it.get("price") if it.get("price") is not None else it.get("amount"), (int, float))
            ]
            if priced and len(priced) == len(p_items):
                isum = round(sum(priced), 2)
                def _num_val(fdict: dict[str, Any], key: str) -> float | None:
                    e = fdict.get(key)
                    v = e["value"] if isinstance(e, dict) and "value" in e else e
                    return float(v) if isinstance(v, (int, float)) else None
                sec_tot = _num_val(secondary.fields, "total")
                sec_sub = _num_val(secondary.fields, "subtotal")
                prim_tot = _num_val(primary.fields, "total")
                prim_sub = _num_val(primary.fields, "subtotal")
                reconciled = False
                if sec_tot is not None and abs(sec_tot - isum) <= 0.50 and prim_tot != sec_tot:
                    primary.fields["total"] = secondary.fields["total"]
                    primary.evidence["total"] = secondary.evidence.get("total")
                    primary.ocr_scores["total"] = secondary.ocr_scores.get("total")
                    reconciled = True
                if sec_sub is not None and abs(sec_sub - isum) <= 0.50 and prim_sub != sec_sub:
                    primary.fields["subtotal"] = secondary.fields["subtotal"]
                    primary.evidence["subtotal"] = secondary.evidence.get("subtotal")
                    primary.ocr_scores["subtotal"] = secondary.ocr_scores.get("subtotal")
                    reconciled = True
                if reconciled:
                    validation = extractor.validate(primary.fields, has_service_charge=has_sc)
    # Run config-driven checks only for fixed-profile fee receipts.
    if primary.document_type == "fee_receipt":
        schema_result = validate_dynamic_fields(
            primary.fields,
            profile="fee_receipt",
        )
    else:
        schema_result = {"status": "PASSED", "failed_rules": [], "warnings": [], "messages": []}
    validation["failed_rules"] = list(dict.fromkeys(
        validation.get("failed_rules", []) + schema_result["failed_rules"]
    ))
    validation["warnings"] = list(dict.fromkeys(
        validation.get("warnings", []) + schema_result["warnings"]
    ))
    validation["messages"] = list(dict.fromkeys(
        validation.get("messages", []) + schema_result["messages"]
    ))
    validation["status"] = (
        "FAILED" if validation["failed_rules"] else
        "WARNING" if validation["warnings"] else "PASSED"
    )

    is_embedded = bool(primary.quality.get("embedded_text", False))
    confidence, uncertain, breakdown = score_fields_detailed(
        primary.fields,
        primary.ocr_scores,
        primary.quality,
        secondary_fields=secondary.fields if secondary else None,
        embedded_text=is_embedded,
    )

    conflicts = detect_conflicts(
        primary.fields,
        primary.evidence,
        secondary_fields=secondary.fields if secondary else None,
        secondary_evidence=secondary.evidence if secondary else None,
        validation=validation,
        primary_label=primary.mode,
        secondary_label=secondary.mode if secondary else "raw",
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    scored_vals = [v for v in confidence.values() if isinstance(v, (int, float))]
    overall_conf = round(sum(scored_vals) / len(scored_vals), 3) if scored_vals else None

    record = OutputRecord(
        file=p.name,
        input_type=extractor.input_type,
        document_type=primary.document_type,
        mode=primary.mode,
        num_pages=primary.num_pages,
        num_lines=primary.num_lines,
        elapsed_ms=elapsed_ms,
        avg_source_confidence=primary.avg_source_confidence,
        input_quality=primary.quality,
        preprocessing_applied=primary.preprocessing_applied,
        fields=primary.fields,
        generated_schema=primary.generated_schema,
        null_reasons=primary.null_reasons,
        confidence=confidence,
        overall_confidence=overall_conf,
        confidence_breakdown=breakdown,
        uncertain_fields=uncertain,
        validation=validation,
        conflicts=conflicts,
        evidence=primary.evidence,
    ).model_dump()
    # Keep the three confidence layers explicitly separate in the output:
    # OCR confidence describes recognition, extraction confidence describes
    # the parse, and validation/conflict status describe consistency.
    record["pass_comparison"] = pass_comparison
    record["extraction_confidence"] = overall_conf
    record["ocr_confidence"] = primary.avg_source_confidence

    if use_cache:
        with _CACHE_LOCK:
            _RESULT_CACHE[cache_key] = record
    return copy.deepcopy(record)


def stream_batch(
    paths: list[str | Path],
    *,
    use_preprocessing: bool = True,
    multi_pass: bool = True,
    use_cache: bool = True,
    max_workers: int = 3,
    jsonl_out: str | Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Process files concurrently and yield each enriched result AS SOON as it completes."""
    out_file = None
    if jsonl_out is not None:
        out_path = Path(jsonl_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_file = out_path.open("w", encoding="utf-8")

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(
                    process_file,
                    p,
                    use_preprocessing=use_preprocessing,
                    multi_pass=multi_pass,
                    use_cache=use_cache,
                ): Path(p)
                for p in paths
            }
            for fut in as_completed(future_map):
                src_path = future_map[fut]
                try:
                    result = fut.result()
                except Exception as exc:
                    result = {
                        "file": src_path.name,
                        "status": "ERROR",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                if out_file is not None:
                    out_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    out_file.flush()
                yield result
    finally:
        if out_file is not None:
            out_file.close()
