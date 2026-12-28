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
