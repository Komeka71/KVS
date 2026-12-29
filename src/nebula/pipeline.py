"""Optimized concurrent + streaming processing pipeline for any registered input type."""

from __future__ import annotations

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
    if use_cache:
        with _CACHE_LOCK:
            cached = _RESULT_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    extractor = get_extractor(p)
    primary = extractor.extract(p, use_preprocessing=use_preprocessing)

    # Second pass (raw) for multi-pass agreement & cross-attempt conflict detection on:
    #   - image receipts
    #   - scanned PDFs that used OCR fallback (digital embedded PDFs don't benefit from OCR pass 2)
    secondary = None
    is_ocr_pdf = primary.mode == "adaptive_pdf_ocr"
    if multi_pass and use_preprocessing and (extractor.input_type == "receipt_image" or is_ocr_pdf):
        if primary.preprocessing_applied == ["none"]:
            secondary = primary
        else:
            secondary = extractor.extract(p, use_preprocessing=False)

    is_embedded = bool(primary.quality.get("embedded_text", False))
    confidence, uncertain, breakdown = score_fields_detailed(
        primary.fields,
        primary.ocr_scores,
        primary.quality,
        secondary_fields=secondary.fields if secondary else None,
        embedded_text=is_embedded,
    )

    has_sc = (
        (
            ImageReceiptExtractor.detect_service_charge(primary.evidence)
            or bool(
                re.search(
                    r"service\s*charge|s[\-\s]*charge|\bgratuity\b(?!\s+calculations)",
                    primary.fields.get("full_text") or "",
                    re.I,
                )
            )
        )
        if extractor.input_type == "receipt_image"
        else False
    )
    validation = extractor.validate(primary.fields, has_service_charge=has_sc)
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
    return dict(record)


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
