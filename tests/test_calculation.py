from nebula.validation import validate_fee_receipt, validate_receipt


def test_negative_printed_discount_is_subtracted():
    r = validate_receipt({"store_name": "A", "subtotal": 100.0, "discount": -10.0, "total": 90.0})
    assert r["math_check"] == "ok" and r["calculation"]["expected"] == 90.0


def test_ignored_discount_is_flagged():
    r = validate_receipt({"store_name": "A", "subtotal": 100.0, "discount": 10.0, "total": 100.0})
    assert "discount_not_reflected_in_total" in r["warnings"]


def test_one_rupee_fee_error_fails():
    r = validate_fee_receipt({"total_amount": 9999.0, "fee_items": [{"name": "Tuition", "amount": 10000.0}]})
    assert r["status"] == "FAILED" and r["calculation"]["difference"] == -1.0
