"""Exact-string tests for OCR word-gap re-recognition and wrapped fee class/course extraction."""

from __future__ import annotations

from unittest.mock import patch

import cv2
import numpy as np

from nebula.ocr import (
    _find_word_segments,
    _perspective_crop_box,
    _should_split_box,
    _split_glued_boxes,
)
from nebula.rules import extract_fee_receipt_fields
from nebula.schemas import TextLine


def _render_spaced_box(text: str, width: int = 560, height: int = 60) -> tuple[np.ndarray, list[list[float]]]:
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    cv2.putText(img, text, (14, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (15, 15, 15), 2, cv2.LINE_AA)
    # Match RapidOCR's tight vertical polygon around the glyphs (~26px tall).
    box = [[10.0, 16.0], [float(width - 10), 16.0], [float(width - 10), 42.0], [10.0, 42.0]]
    return img, box


def test_should_split_box_skips_digits_dates_amounts_and_ids():
    # Mostly letters -> eligible
    assert _should_split_box("JADHAVAADITIDILIP") is True
    assert _should_split_box("RajarambapuInstituteofTechnology") is True
    # Dates, amounts, phone numbers, roll IDs -> MUST be skipped
    assert _should_split_box("12/09/2024") is False
    assert _should_split_box("2024-08-01") is False
    assert _should_split_box("21,852.00") is False
    assert _should_split_box("Rs.10000") is False
    assert _should_split_box("2425/NSIM/02969") is False
    assert _should_split_box("22ECE1035") is False
    assert _should_split_box("STMIOM24157") is False
    assert _should_split_box("020-24356592") is False
    assert _should_split_box("123456") is False
    # Already-spaced short words -> skip to avoid over-splitting inside a word
    assert _should_split_box("RISHITA VINAY JAIN") is False


def test_split_glued_boxes_rejects_dropped_digit():
    img, box = _render_spaced_box("THERAPY (1 YEAR)", width=420, height=60)
    results = [[box, "THERAPY(1YEAR)", "0.94"]]

    class _DropsDigit:
        def text_recognizer(self, crops):
            return [("THERAPY", 0.99), ("(", 0.9), ("YEAR)", 0.99)], 0.01

    with patch("nebula.ocr._get_ocr", return_value=_DropsDigit()):
        out = _split_glued_boxes(img, results)

    assert out[0][1] == "THERAPY(1YEAR)"
    assert out[0][2] == "0.94"


def test_course_applications_not_truncated():
    lines = [
        TextLine("IGNOU", 0.95, 1),
        TextLine("Course MCAOL: Master of Computer Applications", 0.95, 1),
        TextLine("Total amount 13200.00", 0.95, 1),
    ]
    fields, *_ = extract_fee_receipt_fields(lines)
    assert fields["course"] == "MCAOL: Master of Computer Applications"


def test_find_word_segments_detects_real_word_gaps():
    img, box = _render_spaced_box("JADHAV AADITI DILIP", width=520, height=60)
    crop = _perspective_crop_box(img, box)
    assert crop is not None
    segments = _find_word_segments(crop)
    assert len(segments) == 3


def test_split_glued_boxes_restores_spaces_and_keeps_confidence():
    img, box = _render_spaced_box("JADHAV AADITI DILIP", width=520, height=60)
    results = [[box, "JADHAVAADITIDILIP", "0.931"]]

    class _FakeEngine:
        def text_recognizer(self, crops):
            assert len(crops) == 3
            return [("JADHAV", 0.99), ("AADITI", 0.98), ("DILIP", 0.97)], 0.01

    with patch("nebula.ocr._get_ocr", return_value=_FakeEngine()):
        out = _split_glued_boxes(img, results)

    assert len(out) == 1
    assert out[0][1] == "JADHAV AADITI DILIP"
    # Original confidence score MUST be preserved unchanged
    assert out[0][2] == "0.931"


def test_split_glued_boxes_rejects_low_similarity_result():
    img, box = _render_spaced_box("JADHAV AADITI DILIP", width=520, height=60)
    results = [[box, "JADHAVAADITIDILIP", "0.91"]]

    class _BadEngine:
        def text_recognizer(self, crops):
            return [("XYZ", 0.9), ("QRS", 0.9), ("ABC", 0.9)], 0.01

    with patch("nebula.ocr._get_ocr", return_value=_BadEngine()):
        out = _split_glued_boxes(img, results)

    # Low similarity (< 0.90) -> must keep original glued text untouched
    assert out[0][1] == "JADHAVAADITIDILIP"
    assert out[0][2] == "0.91"


def test_split_glued_boxes_leaves_dates_amounts_and_ids_untouched():
    img, box = _render_spaced_box("12/09/2024", width=320, height=60)
    results = [
        [box, "12/09/2024", "0.99"],
        [box, "22ECE1035", "0.97"],
        [box, "Rs.21,852.00", "0.95"],
    ]

    class _FailIfCalled:
        def text_recognizer(self, crops):
            raise AssertionError("Must not re-recognize digit-heavy boxes")

    with patch("nebula.ocr._get_ocr", return_value=_FailIfCalled()):
        out = _split_glued_boxes(img, results)

    assert [row[1] for row in out] == ["12/09/2024", "22ECE1035", "Rs.21,852.00"]
    assert [row[2] for row in out] == ["0.99", "0.97", "0.95"]


def test_fee_class_regex_captures_full_wrapped_line_exact_string():
    lines = [
        TextLine("Rajarambapu Institute of Technology", 0.95, 1),
        TextLine("Receipt No: R-101 Date: 12/08/2024", 0.95, 1),
        TextLine("Student Name: JADHAV AADITI DILIP", 0.95, 1),
        TextLine("Roll No: 24MBA017", 0.95, 1),
        TextLine("Class : First Year M.B.A. Master of Business", 0.95, 1),
        TextLine("Administration", 0.95, 1),
        TextLine("Tuition Fee 50000.00", 0.95, 1),
        TextLine("Total: 50000.00", 0.95, 1),
    ]
    fields, *_ = extract_fee_receipt_fields(lines)
    assert fields["course"] == "First Year M.B.A. Master of Business Administration"
    assert fields["student_name"] == "JADHAV AADITI DILIP"
    assert fields["college_name"] == "Rajarambapu Institute of Technology"
    assert fields["date"] == "12/08/2024"
    assert fields["roll_number"] == "24MBA017"
    assert fields["total_amount"] == 50000.0


def test_fee_class_regex_preserves_other_formats_and_stops_at_labels():
    lines_mca = [
        TextLine("ABC Institute of Technology", 0.95, 1),
        TextLine("Class: MCA First Year", 0.95, 1),
        TextLine("Division: A", 0.95, 1),
        TextLine("Total: 15201.00", 0.95, 1),
    ]
    fields_mca, *_ = extract_fee_receipt_fields(lines_mca)
    assert fields_mca["course"] == "MCA First Year"

    lines_mba = [
        TextLine("XYZ Institute of Management", 0.95, 1),
        TextLine("Class: MBA I   Year: 2024-25", 0.95, 1),
        TextLine("Total: 89930.00", 0.95, 1),
    ]
    fields_mba, *_ = extract_fee_receipt_fields(lines_mba)
    assert fields_mba["course"] == "MBA I"
