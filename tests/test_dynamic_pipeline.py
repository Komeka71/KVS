"""Unit tests for the schema-free dynamic receipt pipeline (stdlib unittest + pytest compatible)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nebula.dynamic_extractor import extract_dynamic_receipt
from nebula.evaluate import evaluate_results
from nebula.key_normalizer import normalize_key
from nebula.schemas import TextLine
from nebula.validation import validate_receipt
from nebula.value_typing import detect_value_type


class TestValueTyping(unittest.TestCase):
    def test_detects_all_supported_types(self):
        self.assertEqual(detect_value_type("$42.40"), (42.4, "money"))
        self.assertEqual(detect_value_type("18%"), (18.0, "percentage"))
        self.assertEqual(detect_value_type("05/04/2015"), ("05/04/2015", "date"))
        self.assertEqual(detect_value_type("13:33:23"), ("13:33:23", "time"))
        self.assertEqual(detect_value_type("916-333-1186"), ("916-333-1186", "phone"))
        self.assertEqual(detect_value_type("INV-2024-09"), ("INV-2024-09", "id"))
        self.assertEqual(detect_value_type("Cashier"), ("Cashier", "string"))


class TestKeyNormalizer(unittest.TestCase):
    def test_synonyms_fuzzy_and_snake_case(self):
        self.assertEqual(normalize_key("Grand Total:"), "total")
        self.assertEqual(normalize_key("Amt Payable"), "total")
        self.assertEqual(normalize_key("Discount Ancunt"), "discount")
        self.assertEqual(normalize_key("Loyalty Points"), "loyalty_points")


class TestDynamicExtractor(unittest.TestCase):
    def test_kv_dynamic_table_with_header_and_generated_schema(self):
        def _box(x0: float, y0: float, x1: float, y1: float):
            return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

        lines = [
            TextLine("ACME BAKERY", 0.95, [_box(100, 10, 300, 30)], ["ACME BAKERY"]),
            TextLine("123 Main Street", 0.92, [_box(100, 40, 300, 60)], ["123 Main Street"]),
            TextLine("GSTIN: 27AABCU9603R1ZM", 0.90, [_box(20, 70, 300, 90)], ["GSTIN: 27AABCU9603R1ZM"]),
            TextLine("Loyalty ID: LOY-882", 0.89, [_box(20, 100, 260, 120)], ["Loyalty ID: LOY-882"]),
            TextLine(
                "Item HSN Qty Rate Discount Amount",
                0.91,
                [_box(20, 140, 90, 160), _box(130, 140, 180, 160), _box(210, 140, 250, 160),
                 _box(280, 140, 330, 160), _box(360, 140, 430, 160), _box(460, 140, 530, 160)],
                ["Item", "HSN", "Qty", "Rate", "Discount", "Amount"],
            ),
            TextLine(
                "Croissant 1905 2 3.00 10% 5.40",
                0.90,
                [_box(20, 170, 100, 190), _box(130, 170, 180, 190), _box(215, 170, 235, 190),
                 _box(280, 170, 330, 190), _box(365, 170, 410, 190), _box(465, 170, 520, 190)],
                ["Croissant", "1905", "2", "3.00", "10%", "5.40"],
            ),
            TextLine("Subtotal $5.40", 0.93, [_box(20, 210, 110, 230), _box(460, 210, 525, 230)], ["Subtotal", "$5.40"]),
            TextLine("Tips $1.00", 0.91, [_box(20, 240, 80, 260), _box(460, 240, 525, 260)], ["Tips", "$1.00"]),
            TextLine("Amt Payable $6.40", 0.94, [_box(20, 270, 140, 290), _box(460, 270, 525, 290)], ["Amt Payable", "$6.40"]),
        ]

        fields, schema, _, _ = extract_dynamic_receipt(lines)
        self.assertEqual(fields["gstin"]["value"], "27AABCU9603R1ZM")
        self.assertEqual(fields["gstin"]["type"], "id")
        self.assertEqual(fields["loyalty_id"]["value"], "LOY-882")
        self.assertEqual(fields["total"]["value"], 6.40)
        self.assertEqual(fields["total"]["raw_label"], "Amt Payable")
        self.assertEqual(fields["tips"]["value"], 1.00)
        self.assertIn("items", fields)
        row0 = fields["items"]["value"][0]
        self.assertEqual(row0["name"], "Croissant")
        self.assertEqual(row0["hsn"], "1905")
        self.assertEqual(row0["qty"], 2)
        self.assertEqual(row0["rate"], 3.0)
        self.assertEqual(row0["discount"], 10.0)
        self.assertEqual(row0["price"], 5.4)
        self.assertEqual(schema["total"], "money")
        self.assertIn("hsn", schema["items"])
        # Only found fields are included (no None placeholders)
        for v in fields.values():
            self.assertIsNotNone(v["value"])


class TestDynamicValidationAndEvaluation(unittest.TestCase):
    def test_validation_only_checks_present_fields(self):
        # Receipt with only store_name and date -> no missing-total failure
        res = validate_receipt({
            "store_name": {"value": "Cafe", "type": "string", "raw_label": None, "confidence": 0.9},
            "date": {"value": "05/04/2015", "type": "date", "raw_label": "Date", "confidence": 0.9},
        })
        self.assertEqual(res["status"], "PASSED")
        self.assertEqual(res["math_check"], "not_applicable")

        # Math check with tips
        ok = validate_receipt({
            "subtotal": {"value": 10.0, "type": "money", "raw_label": "Subtotal", "confidence": 0.9},
            "tax": {"value": 1.0, "type": "money", "raw_label": "Tax", "confidence": 0.9},
            "tips": {"value": 2.0, "type": "money", "raw_label": "Tips", "confidence": 0.9},
            "total": {"value": 13.0, "type": "money", "raw_label": "Total", "confidence": 0.9},
        })
        self.assertEqual(ok["status"], "PASSED")
        self.assertEqual(ok["math_check"], "ok")

    def test_evaluation_reports_key_precision_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            lbl_path = Path(tmp) / "labels.json"
            lbl_path.write_text(
                json.dumps({
                    "r1.jpeg": {"store_name": "Cafe", "total": 10.0, "date": "05/04/2015"},
                }),
                encoding="utf-8",
            )
            results = [{
                "file": "r1.jpeg",
                "input_type": "receipt_image",
                "avg_source_confidence": 0.9,
                "validation": {"status": "PASSED"},
                "conflicts": [],
                "fields": {
                    "store_name": {"value": "Cafe", "type": "string", "raw_label": None, "confidence": 0.9},
                    "total": {"value": 10.0, "type": "money", "raw_label": "Total", "confidence": 0.9},
                    "extra_field": {"value": "XYZ", "type": "string", "raw_label": "Extra", "confidence": 0.9},
                },
                "confidence": {"store_name": 0.9, "total": 0.9, "extra_field": 0.9},
            }]
            ev = evaluate_results(results, lbl_path)
            # TP=2 (store_name, total), FP=1 (extra_field), FN=1 (date)
            self.assertEqual(ev["keys_tp_fp_fn"], "2/1/1")
            self.assertEqual(ev["key_precision_%"], 66.7)
            self.assertEqual(ev["key_recall_%"], 66.7)
            self.assertEqual(ev["value_accuracy_on_matched_%"], 100.0)


if __name__ == "__main__":
    unittest.main()
