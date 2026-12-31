from nebula.validation import validate_receipt


def test_wrong_total_fails_even_with_high_confidence():
    result = validate_receipt({"subtotal": 10.0, "tax": 1.0, "discount": 0.0, "total": 50.0})
    assert result["status"] == "FAILED"
    assert "total_matches_subtotal_plus_tax" in result["failed_rules"]
    assert any("total" in msg.lower() for msg in result["messages"])


def test_negative_money_is_flagged():
    result = validate_receipt({"subtotal": -10.0, "tax": 1.0, "discount": 0.0, "total": -9.0})
    assert result["status"] == "FAILED"
    assert "subtotal_negative" in result["failed_rules"]


def test_consistent_receipt_passes():
    result = validate_receipt({"subtotal": 10.0, "tax": 1.0, "discount": 0.0, "total": 11.0, "store_name": "Test Store"})
    assert result["status"] == "PASSED"


def test_gratuity_is_included_in_total_math_check():
    result = validate_receipt({"subtotal": 37.0, "tax": 3.28, "gratuity": 6.66, "discount": 0.0, "total": 46.94, "store_name": "Farfasha"})
    assert result["status"] == "PASSED"
    assert result["math_check"] == "ok"


def test_empty_items_on_sparse_receipt_warns_instead_of_passing():
    result = validate_receipt({
        "store_name": "Sample Store",
        "store_address": None,
        "date": None,
        "subtotal": 2.0,
        "tax": 0.13,
        "total": 2.13,
        "items": [],
    })
    assert result["status"] == "WARNING"
    assert "no_items_extracted" in result["warnings"]
    assert "sparse_receipt_extraction" in result["warnings"]


def test_unreadable_receipt_with_no_core_fields_fails():
    result = validate_receipt({
        "store_name": None,
        "total": None,
        "items": [],
    })
    assert result["status"] == "FAILED"
    assert "insufficient_receipt_fields" in result["failed_rules"]
