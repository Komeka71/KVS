"""Tests for KVS->Nebula upgrades: Pydantic schemas, cache, thread-local OCR, and PDF reading order."""

from __future__ import annotations

import threading
import pytest
from pathlib import Path

from nebula.ocr import _get_ocr
from nebula.pipeline import clear_cache, process_file
from nebula.schemas import OutputRecord, ReceiptFields

PDF_DIR = Path(__file__).resolve().parent.parent / "dataset" / "test" / "pdf"


def test_pydantic_output_record_and_receipt_fields():
    rf = ReceiptFields(store_name="Test Cafe", total=12.5, items=[{"name": "Tea", "price": 12.5}])
    assert rf.store_name == "Test Cafe"
    assert rf.items[0].quantity == 1

    rec = OutputRecord(
        file="sample.jpeg",
        input_type="receipt_image",
        mode="adaptive_preprocessed",
        fields=rf.model_dump(),
        validation={"status": "PASSED", "math_check": "ok"},
    )
    dumped = rec.model_dump()
    assert dumped["validation"]["status"] == "PASSED"
    assert dumped["conflicts"] == []


def test_pipeline_cache_hit_and_clear():
    clear_cache()
    pdf = PDF_DIR / "fee_1.pdf"
    first = process_file(pdf, use_cache=True)
    second = process_file(pdf, use_cache=True)
    assert first["file"] == second["file"]
    # Exact cached payload (same elapsed_ms) returned on cache hit
    assert first["elapsed_ms"] == second["elapsed_ms"]
    clear_cache()


def test_thread_local_ocr_engine_instances():
    main_engine = _get_ocr()
    assert _get_ocr() is main_engine

    other_id = []

    def worker():
        other_id.append(id(_get_ocr()))

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert len(other_id) == 1
    assert other_id[0] != id(main_engine)


def test_multicolumn_pdf_event_subject_and_order():
    notice_pdf = PDF_DIR / "pdf_03.pdf"
    if not notice_pdf.exists():
        pytest.skip("legacy notice pdf_03.pdf replaced by fee receipt dataset")
    clear_cache()
    res = process_file(notice_pdf)
    assert res["fields"]["subject"] == "Expert Talk"
    assert "Department of Mechanical Engineering" in res["fields"]["full_text"]
