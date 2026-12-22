"""Small pytest tests for receipt input handling, OCR boxes, extraction, and evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluator import (
    ALL_RECEIPT_FIELDS,
    evaluate_receipt_dataset,
    normalize_amount,
    normalize_date,
    normalize_phone,
    normalize_text,
    normalize_time,
    save_receipt_report,
    score_items,
    score_receipt,
)
from src.information_extractor import (
    empty_receipt_schema,
    extract_receipt_from_boxes,
    extract_receipt_from_text,
)
from src.input_handler import detect_input_type, list_supported_images, load_input
from src.ocr_engine import OCREngine, OCRResult, TextBox, group_boxes_into_lines, lines_to_text
from src.pipeline import DocumentPipeline


def _sample_boxes() -> list[TextBox]:
    return [
        TextBox("CORNER CAFE", 50, 20, 180, 22),
        TextBox("123 Main St", 50, 50, 160, 18),
        TextBox("Austin, TX 78701", 50, 74, 180, 18),
        TextBox("Tel: (512) 555-0199", 50, 100, 190, 18),
        TextBox("03/15/2025", 50, 130, 100, 18),
        TextBox("14:32", 220, 131, 60, 18),
        TextBox("2", 50, 170, 14, 18),
        TextBox("Coffee", 72, 170, 80, 18),
        TextBox("$8.50", 260, 170, 60, 18),
        TextBox("Muffin", 50, 196, 80, 18),
        TextBox("$3.25", 260, 196, 60, 18),
        TextBox("SUBTOTAL", 50, 240, 100, 18),
        TextBox("11.75", 260, 241, 60, 18),
        TextBox("TAX", 50, 266, 50, 18),
        TextBox("0.97", 270, 266, 50, 18),
        TextBox("TOTAL", 50, 294, 70, 20),
        TextBox("12.72", 260, 295, 60, 20),
    ]


def test_input_handler_types_and_errors(tmp_path: Path) -> None:
    assert detect_input_type("receipt.jpg") == "image"
    assert detect_input_type("receipt.pdf") == "pdf"
    assert detect_input_type("note.wav") == "audio"

    with pytest.raises(ValueError, match="Unsupported file format"):
        detect_input_type("receipt.xyz")

    with pytest.raises(NotImplementedError, match="PDF"):
        load_input(tmp_path / "doc.pdf")

    with pytest.raises(NotImplementedError, match="Audio"):
        load_input(tmp_path / "clip.mp3")

    with pytest.raises(FileNotFoundError):
        list_supported_images(tmp_path / "missing_dir")


def test_ocr_box_grouping_and_empty_error() -> None:
    # Slightly different y values on the same visual row still group left-to-right.
    boxes = [
        TextBox("12.72", 260, 202, 60, 20),
        TextBox("TOTAL", 50, 200, 70, 20),
        TextBox("SUBTOTAL", 50, 160, 100, 18),
        TextBox("11.75", 260, 161, 60, 18),
    ]
    lines = group_boxes_into_lines(boxes)
    assert len(lines) == 2
    assert lines_to_text(lines) == "SUBTOTAL 11.75\nTOTAL 12.72"

    empty_res = OCREngine().extract_text(np.array([], dtype=np.uint8))
    assert empty_res.status == "error"
    assert "Empty image" in (empty_res.error or "")


def test_receipt_extractor_schema_and_subtotal_vs_total() -> None:
    extracted = extract_receipt_from_boxes(_sample_boxes())
    assert set(extracted.keys()) == set(ALL_RECEIPT_FIELDS)
    assert extracted["store_name"] == "CORNER CAFE"
    assert extracted["store_address"] == "123 Main St, Austin, TX 78701"
    assert extracted["phone"] == "(512) 555-0199"
    assert extracted["date"] == "03/15/2025"
    assert extracted["time"] == "14:32"
    assert extracted["subtotal"] == "11.75"
    assert extracted["tax"] == "0.97"
    assert extracted["tips"] is None
    assert extracted["total"] == "12.72"
    assert extracted["items"] == [
        {"name": "Coffee", "quantity": "2", "price": "8.50"},
        {"name": "Muffin", "quantity": None, "price": "3.25"},
    ]

    assert extract_receipt_from_text("") == empty_receipt_schema()


def test_evaluator_normalization_and_item_matching() -> None:
    assert normalize_text("Corner Cafe.") == "corner cafe"
    assert normalize_phone("+1 (512) 555-0199") == "5125550199"
    assert str(normalize_amount("$1,234.5")) == "1234.50"
    assert normalize_date("03/15/2025") == "2025-03-15"
    assert normalize_date("Mar 15, 2025") == "2025-03-15"
    assert normalize_time("2:32 PM") == "14:32"

    # Order-independent exact match
    gt_items = [
        {"name": "Coffee", "quantity": "2", "price": "8.50"},
        {"name": "Muffin", "quantity": None, "price": "3.25"},
    ]
    pred_items = list(reversed(gt_items))
    assert score_items(pred_items, gt_items)["status"] == "correct"

    # Invented extra item
    assert score_items([{"name": "Water", "quantity": "1", "price": "1.00"}], [])["status"] == "invented"
    # Missing expected item
    assert score_items([], gt_items)["status"] == "missing"


def test_evaluator_strict_errors_oracle_and_csv_json(tmp_path: Path) -> None:
    import cv2

    # Valid synthetic image
    img_path = tmp_path / "r1.png"
    cv2.imwrite(str(img_path), np.full((200, 200, 3), 245, dtype=np.uint8))

    gt_fields = {
        "store_name": "CORNER CAFE",
        "store_address": "123 Main St, Austin, TX 78701",
        "phone": "512-555-0199",
        "date": "2025-03-15",
        "time": "14:32",
        "items": [
            {"name": "Coffee", "quantity": "2", "price": "8.50"},
            {"name": "Muffin", "quantity": None, "price": "3.25"},
        ],
        "subtotal": "11.75",
        "tax": "0.97",
        "tips": None,
        "total": "12.72",
    }
    gt_path = tmp_path / "r1.json"
    gt_path.write_text(
        json.dumps(
            {
                "tag": "clean",
                "expected": gt_fields,
                "gt_boxes": [
                    {"text": b.text, "x": b.x, "y": b.y, "w": b.w, "h": b.h}
                    for b in _sample_boxes()
                ],
            }
        ),
        encoding="utf-8",
    )

    # Crashed (missing) image
    bad_gt_path = tmp_path / "bad.json"
    bad_gt_path.write_text(json.dumps({"tag": "difficult", "expected": gt_fields}), encoding="utf-8")

    class _FakeOCR:
        def extract_text(self, image: np.ndarray) -> OCRResult:
            return OCRResult(
                text="",
                mean_confidence=90.0,
                word_count=len(_sample_boxes()),
                ocr_time_ms=10.0,
                boxes=_sample_boxes(),
                status="success",
            )

    entries = [
        {"image_path": str(img_path), "ground_truth_path": str(gt_path)},
        {"image_path": str(tmp_path / "missing.png"), "ground_truth_path": str(bad_gt_path)},
    ]
    report = evaluate_receipt_dataset(entries, ocr_engine=_FakeOCR())  # type: ignore[arg-type]
    assert report["summary"]["gt_box_oracle"]["overall_accuracy_all"] == 1.0
    assert report["summary"]["with_preprocessing"]["crashed_images"] == 1
    assert report["summary"]["with_preprocessing"]["totals"]["crashed"] == 10

    out_files = save_receipt_report(report, tmp_path / "out")
    assert out_files["json"].exists()
    assert out_files["summary_csv"].exists()
    assert out_files["per_image_csv"].exists()
    with out_files["summary_csv"].open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[-1][0] == "OVERALL"


def test_pipeline_error_cases(tmp_path: Path) -> None:
    pipe = DocumentPipeline()

    # Missing file
    res_missing = pipe.run(tmp_path / "missing.jpg")
    assert res_missing["status"] == "error"
    assert res_missing["extracted_fields"] == empty_receipt_schema()

    # Empty file
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    assert pipe.run(empty_file)["status"] == "error"

    # Corrupted file
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-an-image")
    assert pipe.run(corrupt)["status"] == "error"

    # Unsupported format
    unsupported = tmp_path / "doc.bmp2"
    unsupported.write_bytes(b"abc")
    assert pipe.run(unsupported)["status"] == "error"

    # Invented value detection check
    gt = empty_receipt_schema()
    pred = empty_receipt_schema()
    pred["tips"] = "5.00"
    assert score_receipt(pred, gt)["per_field"]["tips"] == "invented"

