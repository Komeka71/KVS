from pathlib import Path

from nebula.dynamic_schema import validate_dynamic_fields


def test_dynamic_schema_flags_missing_required_total():
    result = validate_dynamic_fields({"store_name": "Cafe"})
    assert result["status"] == "FAILED"
    assert "total_missing" in result["failed_rules"]


def test_dynamic_schema_accepts_new_unconfigured_fields():
    result = validate_dynamic_fields({"total": 120.0, "loyalty_id": "ABC-12"})
    assert result["status"] == "PASSED"


def test_dynamic_schema_checks_money_and_date_types():
    result = validate_dynamic_fields({"total": -20, "date": "not-a-date"})
    assert "total_invalid_money" in result["failed_rules"]
    assert "date_invalid_date" in result["failed_rules"]


def test_fee_profile_requires_total_amount():
    result = validate_dynamic_fields({"college_name": "Example College"}, profile="fee_receipt")
    assert "total_amount_missing" in result["failed_rules"]
