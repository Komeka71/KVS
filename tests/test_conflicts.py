from nebula.conflicts import detect_conflicts


def test_cross_attempt_conflict_preserves_values_and_provenance():
    conflicts = detect_conflicts(
        {"total": 10.0},
        {"total": {"page": 1, "source_text": "Total 10.00"}},
        secondary_fields={"total": 12.0},
        secondary_evidence={"total": {"page": 2, "source_text": "Total 12.00"}},
    )
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict["field"] == "total"
    assert conflict["type"] == "cross_attempt"
    assert {conflict["values"]["preprocessed"], conflict["values"]["raw"]} == {10.0, 12.0}
    assert conflict["evidence"]["preprocessed"]["page"] == 1
    assert conflict["evidence"]["raw"]["page"] == 2


def test_agreeing_values_produce_no_conflict():
    conflicts = detect_conflicts(
        {"total": 10.0},
        {"total": {"page": 1}},
        secondary_fields={"total": 10.0},
        secondary_evidence={"total": {"page": 1}},
    )
    assert conflicts == []


def test_validation_failure_becomes_conflict_record():
    validation = {
        "status": "FAILED",
        "failed_rules": ["total_matches_subtotal_plus_tax"],
        "messages": ["Total 50.00 does not match subtotal 10.00."],
    }
    conflicts = detect_conflicts(
        {"subtotal": 10.0, "tax": 1.0, "discount": 0.0, "total": 50.0},
        {"total": {"page": 1}},
        validation=validation,
    )
    assert conflicts[0]["type"] == "validation_rule"
    assert conflicts[0]["values"]["total"] == 50.0
