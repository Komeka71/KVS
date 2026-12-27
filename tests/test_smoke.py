"""Simple starter tests for core helpers and error handling.

Run with pytest (if installed):
    pytest

Or run directly with plain Python:
    python tests/test_smoke.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import count_items, is_match
from src.extraction.receipt_rules import check_math, find_price
from src.pipeline.runner import process_receipt


def test_find_price():
    assert find_price("Total $12.50") == 12.5
    assert find_price("Coffee 17:30", allow_colon=True) == 17.3
    assert find_price("Time 17:30 PM", allow_colon=True) is None
    assert find_price("No price here") is None


def test_check_math():
    assert check_math(10.0, 1.0, 11.0, [{"name": "A", "price": 10.0}]) == "ok"
    assert check_math(10.0, 1.0, 10.0, [{"name": "A", "price": 10.0}]) == "tax_inclusive"
    assert check_math(10.0, 1.0, 15.0, [{"name": "A", "price": 10.0}]).startswith("mismatch")
    assert check_math(None, None, None, []) == "incomplete"


def test_is_match():
    assert is_match("total", 19.92, "19.92") is True
    assert is_match("total", 19.92, 19.94) is True
    assert is_match("total", 19.92, 25.00) is False
    assert is_match("store_name", "Subway", "Subway#24037-0") is True
    assert is_match("time", "13:46", "01:46 PM") is True
    assert is_match("total", None, 10.0) is False


def test_count_items():
    pred = [{"quantity": 1, "name": "Burger", "price": 5.0}]
    truth = [{"quantity": 1, "name": "Burger", "price": 5.0}]
    assert count_items(pred, truth) == 1


def test_bad_inputs_raise():
    with tempfile.TemporaryDirectory() as tmp:
        empty_img = Path(tmp) / "empty.jpeg"
        empty_img.write_bytes(b"")
        corrupt_img = Path(tmp) / "corrupt.jpeg"
        corrupt_img.write_bytes(b"not a real image")

        for expected, bad_path in [
            (FileNotFoundError, "does_not_exist.jpeg"),
            (ValueError, ROOT / "labels" / "test_labels.json"),
            (ValueError, empty_img),
            (ValueError, corrupt_img),
        ]:
            try:
                process_receipt(bad_path)
                raise AssertionError(f"Expected {expected.__name__} for {bad_path}")
            except expected:
                pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")
    print("All smoke tests passed.")
