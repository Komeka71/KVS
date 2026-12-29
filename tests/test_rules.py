from nebula.rules import extract_receipt_fields, find_date, find_discount, find_items
from nebula.schemas import TextLine


def test_discount_is_stored_positive():
    fields, _, _, _ = extract_receipt_fields([TextLine("Discount -5.00", 0.9), TextLine("Total 20.00", 0.9)])
    assert fields["discount"] == 5.0


def test_glued_date_is_extracted():
    value, _ = find_date(["31Jan'18 18:45"])
    assert value == "31Jan'18"


def test_quantity_marker_is_split_from_item_name():
    items = find_items(["2 x Coffee 5.00", "Total 10.00"])
    assert len(items) == 1
    assert items[0]["quantity"] == 2
    assert items[0]["name"] == "Coffee"
    assert items[0]["price"] == 5.0


def test_rate_column_is_not_part_of_item_name():
    items = find_items(["Chapati Thali 110 110.00", "Total 110.00"])
    assert items[0]["name"] == "Chapati Thali"
    assert items[0]["price"] == 110.0


def test_missing_fields_get_explicit_reasons():
    fields, reasons, _, _ = extract_receipt_fields([TextLine("Nothing useful here", 0.4)])
    assert fields["total"] is None
    assert reasons["total"]
