"""Tests for Week 2 PDF fee receipt extraction, Pydantic schemas, confidence, validation & conflicts."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from nebula.confidence import UNCERTAIN_THRESHOLD, score_fields_detailed
from nebula.conflicts import detect_conflicts, detect_cross_document_conflicts
from nebula.extractors import get_extractor
from nebula.rules import extract_fee_receipt_fields
from nebula.schemas import ConfidenceBreakdown, FeeItem, FeeReceiptFields, TextLine
from nebula.validation import validate_fee_receipt

FEE_DIR = Path(__file__).resolve().parent.parent / "dataset" / "test" / "pdf"


def _sample_fee_lines() -> list[TextLine]:
    return [
        TextLine("ABC Institute of Technology, Pune", 0.96, 1),
        TextLine("FEE RECEIPT", 0.98, 1),
        TextLine("Receipt No: 2024/101 Date: 15/08/2024", 0.95, 1),
        TextLine("Student Name: Jane Doe Student-ID: 24CS001", 0.94, 1),
        TextLine("Academic Year: 2024-2025", 0.96, 1),
        TextLine("1 Tuition Fee 8000", 0.94, 1),
        TextLine("2 Lab Fee 1000", 0.91, 1),
        TextLine("3 Library Fee 1000", 0.93, 1),
        TextLine("Total Amount: Rs. 10,000.00", 0.96, 1),
    ]


def test_fee_pydantic_models_and_rounding():
    item = FeeItem(name="  Tuition Fee : ", amount=8000.129)
    assert item.name == "Tuition Fee"
    assert item.amount == 8000.13

    rec = FeeReceiptFields(
        college_name="ABC Institute of Technology",
        student_name="Jane Doe",
        total_amount=10000.0,
        fee_items=[item],
    )
    assert rec.document_type == "fee_receipt"
    assert rec.fee_items[0].amount == 8000.13

    with pytest.raises(ValidationError):
        ConfidenceBreakdown(
            source_ocr=1.5,  # invalid > 1.0
            format_match=1.0,
            multi_pass_agreement=1.0,
            input_quality=1.0,
            final_score=1.0,
        )


def test_every_pdf_routes_to_fee_receipt():
    from nebula.extractors.pdf_extractor import PDFExtractor

    pdf = FEE_DIR / "fee_26.pdf"
    if not pdf.exists():
        pytest.skip("fee_26.pdf not present")
    extraction = PDFExtractor().extract(pdf, use_preprocessing=True)
    assert extraction.document_type == "fee_receipt"
    assert extraction.fields["document_type"] == "fee_receipt"
    assert extraction.fields["total_amount"] == 5200.0


def test_fee_extraction_handles_stamp_cheque_and_dot_thousands():
    # Cheque number trailing after Fees Paid must NOT hijack total_amount
    lines = _sample_fee_lines()[:-1] + [
        TextLine("Fees Paid: 10000 Payment Type: Cheque Cheque No.: 001361", 0.95, 1),
    ]
    fields, null_reasons, evidence, _ = extract_fee_receipt_fields(lines)
    assert fields["student_name"] == "Jane Doe"
    assert fields["roll_number"] == "24CS001"
    assert fields["receipt_no"] == "2024/101"
    assert fields["date"] == "15/08/2024"
    assert fields["total_amount"] == 10000.0
    assert fields["fee_sum"] == 10000.0
    assert "page" not in evidence["total_amount"]
    assert "course" in null_reasons

    # OCR reading thousands comma as dot: "36.750.00" -> 36750.0
    dot_lines = [
        TextLine("National Institute of Technology Goa", 0.95, 1),
        TextLine("Receipt No: R123 Date: 03/01/2025", 0.95, 1),
        TextLine("Net Total Amount: 36.750.00", 0.95, 1),
    ]
    dot_fields, *_ = extract_fee_receipt_fields(dot_lines)
    assert dot_fields["total_amount"] == 36750.0


def test_high_confidence_wrong_total_fails_validation_and_creates_conflict():
    # Deliberate Week 2 scenario: total=9500 while fee sum=10000 with high OCR confidence
    fields = {
        "document_type": "fee_receipt",
        "college_name": "ABC Institute of Technology",
        "student_name": "Jane Doe",
        "receipt_no": "R-100",
        "date": "15/08/2024",
        "fee_items": [
            {"name": "Tuition Fee", "amount": 8000.0},
            {"name": "Lab Fee", "amount": 1000.0},
            {"name": "Library Fee", "amount": 1000.0},
        ],
        "fee_sum": 10000.0,
        "total_amount": 9500.0,
    }
    conf, uncertain, breakdown = score_fields_detailed(
        fields,
        {"college_name": 0.96, "student_name": 0.95, "receipt_no": 0.96, "date": 0.95, "fee_sum": 0.94, "total_amount": 0.96},
        {"overall_quality": 0.92},
        embedded_text=True,
    )
    assert conf["total_amount"] >= 0.90
    assert breakdown["total_amount"].final_score == conf["total_amount"]
    assert "total_amount" not in uncertain

    val = validate_fee_receipt(fields)
    assert val["status"] == "FAILED"
    assert "total_matches_fee_sum" in val["failed_rules"]

    conflicts = detect_conflicts(
        fields,
        {"fee_sum": {"source_text": "sum=10000"}, "total_amount": {"source_text": "Total: 9,500"}},
        validation=val,
    )
    assert len(conflicts) == 1
    assert conflicts[0]["type"] == "validation_rule"
    assert "9,500" in conflicts[0]["explanation"]


def test_fee_validation_negative_zero_future_and_missing():
    val = validate_fee_receipt(
        {
            "college_name": None,
            "student_name": None,
            "total_amount": -50.0,
            "date": "01/01/2035",
        }
    )
    assert val["status"] == "FAILED"
    assert "total_amount_negative" in val["failed_rules"]
    assert "date_in_future" in val["failed_rules"]
    assert "college_name_missing" in val["warnings"]
    assert "student_name_missing" in val["warnings"]


def test_cross_document_conflict_keeps_both_values():
    doc_a = {
        "file": "receipt_a.pdf",
        "fields": {"roll_number": "2026-A14", "total_amount": 10000.0},
        "evidence": {"roll_number": {"source_text": "2026-A14"}},
    }
    doc_b = {
        "file": "receipt_b.pdf",
        "fields": {"roll_number": "2026-A74", "total_amount": 10000.0},
        "evidence": {"roll_number": {"source_text": "2026-A74"}},
    }
    conflicts = detect_cross_document_conflicts(doc_a, doc_b)
    assert len(conflicts) == 1
    assert conflicts[0]["type"] == "cross_source"
    assert conflicts[0]["field"] == "roll_number"
    assert conflicts[0]["values"] == {"receipt_a.pdf": "2026-A14", "receipt_b.pdf": "2026-A74"}


def test_digital_fee_pdf_end_to_end():
    fee_1 = FEE_DIR / "fee_1.pdf"
    if not fee_1.exists():
        pytest.skip("fee_1.pdf not present")
    extraction = get_extractor(fee_1).extract(fee_1, use_preprocessing=True)
    assert extraction.document_type == "fee_receipt"
    assert extraction.fields["total_amount"] == 100000.0
    assert extraction.fields["fee_sum"] == 100000.0
    assert extraction.fields["receipt_no"] == "957"
    assert extraction.mode == "embedded_pdf"


def test_fee_row_strips_trailing_copyright_watermark():
    lines = [
        TextLine("ABC Institute of Technology, Pune", 0.96, 1),
        TextLine("Receipt No: 266 Date: 12/09/2024", 0.95, 1),
        TextLine("Comp. Rec. 100 Registration Fe 100 O.M.S Fee Copyright @", 0.90, 1),
        TextLine("Copyright @ 2024 Vendor Pvt. Ltd.", 0.90, 1),
        TextLine("Fee In Words: Rupees Two Hundred Only Paid Fee 200", 0.95, 1),
    ]
    fields, *_ = extract_fee_receipt_fields(lines)
    assert fields["fee_sum"] == 200.0
    assert len(fields["fee_items"]) == 2


def test_fee_ocr_trust_possessive_and_double_dot_receipt_no():
    lines = [
        TextLine("Deccan EducationSociety s", 0.85, 1),
        TextLine("FERGUSSON COLLEGE (AUTONOMOUS)", 0.90, 1),
        TextLine("Rec. No.. FCP.821/SFC/24-25/3084 Date: 30/07/2024", 0.88, 1),
        TextLine("Tuition Fee 4330.00", 0.88, 1),
        TextLine("Total: 4330.00", 0.90, 1),
    ]
    fields, *_ = extract_fee_receipt_fields(lines)
    assert fields["college_name"] == "FERGUSSON COLLEGE (AUTONOMOUS)"
    assert fields["receipt_no"] == "FCP.821/SFC/24-25/3084"


def test_multicolumn_digital_fee_pdf_preserves_exact_sum():
    fee_18 = Path(__file__).resolve().parent.parent / "dataset" / "test" / "pdf" / "fee_18.pdf"
    if not fee_18.exists():
        pytest.skip("dataset/test/pdf/fee_18.pdf not present")
    extraction = get_extractor(fee_18).extract(fee_18, use_preprocessing=True)
    if extraction.mode != "embedded_pdf":
        pytest.skip("fee_18.pdf was replaced with a scanned PDF in the current dataset")
    assert extraction.fields["total_amount"] == 35000.0
    assert extraction.fields["fee_sum"] == 35000.0
    assert validate_fee_receipt(extraction.fields)["math_check"] == "ok"


def test_fee_retry_improved_prefers_ok_math_check():
    from nebula.extractors.pdf_extractor import PDFExtractor

    orig_f = {"fee_sum": 83816.0, "total_amount": 88146.0}
    orig_v = {"math_check": "mismatch", "failed_rules": ["total_matches_fee_sum"]}
    retry_f = {"fee_sum": 88146.0, "total_amount": 88146.0}
    retry_v = {"math_check": "ok", "failed_rules": []}
    assert PDFExtractor._fee_retry_improved(orig_f, orig_v, retry_f, retry_v) is True
    assert PDFExtractor._fee_retry_improved(retry_f, retry_v, orig_f, orig_v) is False

