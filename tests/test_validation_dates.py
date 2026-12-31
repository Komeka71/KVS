from nebula.validation import validate_receipt


def test_invalid_calendar_date_is_flagged():
    result = validate_receipt({"date": "31/02/2026", "total": 10.0})
    assert "date_invalid_format" in result["failed_rules"]


def test_due_date_before_issue_date_is_flagged():
    result = validate_receipt({"issue_date": "10/12/2026", "due_date": "01/12/2026", "total": 10.0})
    assert "due_date_before_issue_date" in result["failed_rules"]


def test_boolean_is_not_accepted_as_money():
    result = validate_receipt({"total": True})
    assert "total_invalid_type" in result["failed_rules"]
