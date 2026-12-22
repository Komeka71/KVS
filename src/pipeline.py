"""Production single-pass document pipeline connecting preprocessing, OCR, and extraction.

Keeps preprocessing metadata strictly separate from extracted document fields.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .information_extractor import (
    empty_receipt_schema,
    extract_fields,
    extract_receipt_from_boxes,
)
from .ocr_engine import OCREngine
from .preprocessing.preprocessing_pipeline import (
    PreprocessingConfig,
    PreprocessingPipeline,
    ProcessingMode,
)


class DocumentPipeline:
    """Runs exactly one conditional preprocessing path followed by one OCR pass."""

    def __init__(
        self,
        *,
        mode: ProcessingMode = ProcessingMode.BALANCED,
        preprocessing_config: Optional[PreprocessingConfig] = None,
        ocr_engine: Optional[OCREngine] = None,
        field_patterns: Optional[Mapping[str, str]] = None,
    ) -> None:
        cfg = preprocessing_config or PreprocessingConfig(mode=mode)
        self.preprocessor = PreprocessingPipeline(cfg)
        self.ocr_engine = ocr_engine or OCREngine()
        self.field_patterns = field_patterns

    def run(self, image_path: str | Path) -> Dict[str, Any]:
        """Process one document image and return fields + separate metadata."""
        t0 = time.perf_counter()
        prep_result = self.preprocessor.process(image_path)
        metadata = prep_result.to_metadata_dict()

        if prep_result.image is None or prep_result.status == "error":
            return {
                "input_file": prep_result.input_file,
                "status": "error",
                "extracted_fields": (
                    {k: None for k in self.field_patterns}
                    if self.field_patterns is not None
                    else empty_receipt_schema()
                ),
                "ocr": {
                    "text": "",
                    "mean_confidence": 0.0,
                    "word_count": 0,
                    "box_count": 0,
                    "ocr_time_ms": 0.0,
                    "status": "skipped",
                },
                "metadata": metadata,
                "total_time_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        ocr_result = self.ocr_engine.extract_text(prep_result.image)
        if self.field_patterns is not None:
            extracted_fields: Dict[str, Any] = extract_fields(
                ocr_result.text, patterns=self.field_patterns
            )
        else:
            extracted_fields = extract_receipt_from_boxes(ocr_result.boxes)
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "input_file": prep_result.input_file,
            "status": "success" if ocr_result.status == "success" else "partial_success",
            "extracted_fields": extracted_fields,
            "ocr": {
                "text": ocr_result.text,
                "mean_confidence": ocr_result.mean_confidence,
                "word_count": ocr_result.word_count,
                "box_count": len(ocr_result.boxes),
                "ocr_time_ms": ocr_result.ocr_time_ms,
                "status": ocr_result.status,
                "error": ocr_result.error,
            },
            "metadata": metadata,
            "total_time_ms": round(total_ms, 3),
        }

