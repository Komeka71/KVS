from nebula.validation import validate_receipt, validate_fee_receipt


def test_invalid_receipt_date_is_reported():
    result = validate_receipt({"store_name": "Shop", "total": 100, "date": "32/19/2026"})
    assert "date_invalid_format" in result["failed_rules"]
    assert any("could not be parsed" in message for message in result["messages"])


def test_due_date_before_issue_date_is_reported():
    result = validate_receipt({
        "store_name": "Shop", "total": 100,
        "issue_date": "20/12/2026", "due_date": "10/12/2026",
    })
    assert "due_date_before_issue_date" in result["failed_rules"]


def test_fee_receipt_invalid_date_is_reported():
    result = validate_fee_receipt({
        "college_name": "College", "student_name": "Student",
        "total_amount": 100, "date": "not-a-date",
    })
    assert "date_invalid_format" in result["failed_rules"]
