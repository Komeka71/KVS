from nebula.alias_extraction import apply_receipt_alias_fallback
from nebula.schemas import TextLine


def test_total_aliases_fill_only_missing_fields_and_keep_evidence():
    fields = {"total": None, "tax": None, "subtotal": 100.0, "discount": None}
    reasons = {"total": "not_found_in_document"}
    evidence = {"total": None, "tax": None, "subtotal": {"source_text": "Subtotal 100.00"}, "discount": None}
    scores = {"total": None, "tax": None, "subtotal": 0.9, "discount": None}
    lines = [TextLine("Net Payable: Rs. 118.00", 0.91), TextLine("GST: 18.00", 0.88)]

    filled = apply_receipt_alias_fallback(fields, reasons, evidence, scores, lines)

    assert fields["total"] == 118.0
    assert fields["tax"] == 18.0
    assert set(filled) == {"total", "tax"}
    assert evidence["total"]["source_text"] == "Net Payable: Rs. 118.00"
    assert scores["total"] == 0.91
    assert "total" not in reasons


def test_alias_fallback_does_not_overwrite_existing_extraction():
    fields = {"total": 50.0}
    reasons, evidence, scores = {}, {"total": {"source_text": "Total 50.00"}}, {"total": 0.95}
    apply_receipt_alias_fallback(fields, reasons, evidence, scores, [TextLine("Grand Total 80.00", 0.99)])
    assert fields["total"] == 50.0
