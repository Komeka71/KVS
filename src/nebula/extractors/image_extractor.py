"""Receipt image extractor using adaptive OpenCV preprocessing + RapidOCR."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..ocr import run_ocr_lines
from ..alias_extraction import apply_receipt_alias_fallback
from ..preprocess import IMAGE_EXTS, load_image, measure_quality, preprocess_adaptive
from ..rules import extract_receipt_fields
from ..schemas import ExtractionPass
from ..validation import validate_receipt
from .base import BaseExtractor


class ImageReceiptExtractor(BaseExtractor):
    """Handles receipt/form photos (.jpg, .jpeg, .png, .bmp, .webp)."""

    input_type = "receipt_image"
    supported_extensions = set(IMAGE_EXTS)

    def extract(
        self,
        path: Path,
        *,
        use_preprocessing: bool = True,
        forced_orientation: str | None = None,
        visual_out: dict[str, Any] | None = None,
    ) -> ExtractionPass:
        raw_img = load_image(path)
        if use_preprocessing:
            work_img, quality, applied = preprocess_adaptive(raw_img)
        else:
            work_img = raw_img
            quality = measure_quality(raw_img)
            applied = ["none"]

        img_capture: list[Any] | None = [] if visual_out is not None else None
        text_lines, avg_conf, ocr_notes = run_ocr_lines(
            work_img,
            auto_deskew=use_preprocessing,
            hard_fallback=use_preprocessing,
            forced_orientation=forced_orientation,
            image_out=img_capture,
        )
        if visual_out is not None:
            key = "prep" if use_preprocessing else "raw"
            visual_out[f"{key}_img"] = img_capture[0] if img_capture else work_img
            visual_out[f"{key}_lines"] = text_lines
            visual_out[f"{key}_notes"] = applied + ocr_notes if ocr_notes else applied
        all_applied = applied + ocr_notes if ocr_notes else applied
        fields, null_reasons, evidence, ocr_scores = extract_receipt_fields(text_lines)
        alias_fields = apply_receipt_alias_fallback(fields, null_reasons, evidence, ocr_scores, text_lines)
        if alias_fields:
            ocr_notes = [*ocr_notes, "label_alias_fallback:" + ",".join(alias_fields)]

        return ExtractionPass(
            mode="adaptive_preprocessed" if use_preprocessing else "baseline_raw",
            fields=fields,
            null_reasons=null_reasons,
            evidence=evidence,
            ocr_scores=ocr_scores,
            avg_source_confidence=avg_conf,
            quality=quality,
            preprocessing_applied=all_applied,
            num_pages=1,
            num_lines=len(text_lines),
        )

    def validate(self, fields: dict[str, Any], *, has_service_charge: bool = False) -> dict[str, Any]:
        return validate_receipt(fields, has_service_charge=has_service_charge)

    @staticmethod
    def detect_service_charge(evidence: dict[str, dict[str, Any] | None]) -> bool:
        for ev in evidence.values():
            if ev and re.search(r"service\s*charge|sv[cr]\s*\.?\s*ch(?:a?r)?g(?:e)?|gratuity\s*\(", str(ev.get("source_text", "")), re.I):
                return True
        return False
