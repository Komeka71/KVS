from nebula.conflicts import detect_conflicts


def test_cross_attempt_conflict_explains_cause_and_keeps_evidence():
    conflicts = detect_conflicts(
        {"total": 1250}, {"total": {"source_text": "Total 1,250"}},
        secondary_fields={"total": 1258},
        secondary_evidence={"total": {"source_text": "Total 1,258"}},
    )
    assert len(conflicts) == 1
    conflict = conflicts[0]
    assert conflict["reason_code"] == "ocr_pass_disagreement"
    assert "OCR attempts" in conflict["why_it_happened"]
    assert conflict["values"] == {"preprocessed": 1250, "raw": 1258}
    assert conflict["evidence"]["preprocessed"]["source_text"] == "Total 1,250"
