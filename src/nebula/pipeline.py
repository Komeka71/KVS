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
from .conflicts import detect_conflicts
from .extractors import get_extractor
from .extractors.image_extractor import ImageReceiptExtractor
from .schemas import OutputRecord

# Thread-safe in-memory cache keyed by (resolved_path, mtime_ns, use_preprocessing, multi_pass).
_RESULT_CACHE: dict[tuple[str, int, bool, bool], dict[str, Any]] = {}
_CACHE_LOCK = threading.Lock()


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

    extractor = get_extractor(p)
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
        if primary.preprocessing_applied == ["none"]:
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

    # Validation-guided pass selection & null backfill for receipt images (secondary raw pass already ran).
    if secondary is not None and secondary is not primary and extractor.input_type == "receipt_image":
        if validation["status"] == "FAILED" or primary.fields.get("total") is None or "items_sum_differs_from_subtotal" in validation.get("warnings", []):
            sec_has_sc = _has_sc(secondary.evidence, secondary.fields)
            sec_val = extractor.validate(secondary.fields, has_service_charge=sec_has_sc)
            prim_items = primary.fields.get("items") or []
            sec_items = secondary.fields.get("items") or []
            loses_all_items = bool(prim_items and not sec_items)
            trades_mismatch_for_incomplete = (
                validation.get("math_check") == "mismatch" and sec_val.get("math_check") == "incomplete"
            )
            sec_better = not loses_all_items and not trades_mismatch_for_incomplete and (
                (validation["status"] == "FAILED" and sec_val["status"] != "FAILED")
                or (validation.get("math_check") == "mismatch" and sec_val.get("math_check") == "ok")
                or (len(sec_val["failed_rules"]) < len(validation["failed_rules"]))
                or (primary.fields.get("total") is None and secondary.fields.get("total") is not None and sec_val["status"] != "FAILED")
            )
            if sec_better:
                for mk, mv in primary.fields.items():
                    if mk in ("items", "full_text") or mv is None:
                        continue
                    if secondary.fields.get(mk) is None:
                        secondary.fields[mk] = mv
                        secondary.null_reasons.pop(mk, None)
                        secondary.evidence[mk] = primary.evidence.get(mk)
                        secondary.ocr_scores[mk] = primary.ocr_scores.get(mk)
                secondary.preprocessing_applied = [*primary.preprocessing_applied, "promoted_raw_on_validation"]
                primary, secondary = secondary, primary
                has_sc, validation = sec_has_sc, sec_val
            else:
                # Reconcile corrupted $->5/8 total/subtotal using item_sum when raw pass agrees cleanly.
                p_items = primary.fields.get("items") or []
                priced = [float(it["price"]) for it in p_items if isinstance(it.get("price"), (int, float))]
                if priced and len(priced) == len(p_items):
                    isum = round(sum(priced), 2)
                    sec_tot = secondary.fields.get("total")
                    sec_sub = secondary.fields.get("subtotal")
                    reconciled = False
                    if isinstance(sec_tot, (int, float)) and abs(float(sec_tot) - isum) <= 0.50 and primary.fields.get("total") != sec_tot:
                        primary.fields["total"] = sec_tot
                        primary.evidence["total"] = secondary.evidence.get("total")
                        primary.ocr_scores["total"] = secondary.ocr_scores.get("total")
                        reconciled = True
                    if isinstance(sec_sub, (int, float)) and abs(float(sec_sub) - isum) <= 0.50 and primary.fields.get("subtotal") != sec_sub:
                        primary.fields["subtotal"] = sec_sub
                        primary.evidence["subtotal"] = secondary.evidence.get("subtotal")
                        primary.ocr_scores["subtotal"] = secondary.ocr_scores.get("subtotal")
                        reconciled = True
                    elif isinstance(primary.fields.get("subtotal"), (int, float)) and abs(float(primary.fields["subtotal"]) - isum) > 1.0 and reconciled:
                        primary.fields["subtotal"] = isum
                    if reconciled:
                        validation = extractor.validate(primary.fields, has_service_charge=has_sc)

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
        null_reasons=primary.null_reasons,
        confidence=confidence,
        overall_confidence=overall_conf,
        confidence_breakdown=breakdown,
        uncertain_fields=uncertain,
        validation=validation,
        conflicts=conflicts,
        evidence=primary.evidence,
    ).model_dump()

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
