from nebula.rules import extract_receipt_fields, find_items, find_server, find_table, unglue
from nebula.schemas import TextLine


def test_ocr_glued_store_words_are_split():
    assert unglue("BombayBluesRestaurant") == "Bombay Blues Restaurant"


def test_table_number_printed_under_the_label():
    value, idx = find_table(["Table no.", "5", "Samosa 16.00"])
    assert value == "5"
    assert idx == 1


def test_table_and_server_share_one_header_line():
    assert find_table(["Tb1 33/1 Chk 8377 Gst"])[0] == "33/1"
    assert find_server(["10100 THOMASD", "Tb1 33/1 Chk 8377 Gst"])[0] == "THOMASD"


def test_cashier_with_initial_is_normalized():
    fields, *_ = extract_receipt_fields([
        TextLine("Server: Travis M. 06/01/2015", 0.9),
        TextLine("Subtotal 16.50", 0.9),
        TextLine("Total 17.80", 0.9),
    ])
    assert fields["server"] == "Travis M."


def test_merged_summary_line_splits_subtotal_and_total():
    fields, *_ = extract_receipt_fields([
        TextLine("NETSALES 100.75 GRAND T0TAL 113.35", 0.9),
    ])
    assert fields["subtotal"] == 100.75
    assert fields["total"] == 113.35


def test_missing_total_is_reconciled_from_tender_and_change():
    fields, *_ = extract_receipt_fields([
        TextLine("Sut Total 383.00", 0.9),
        TextLine("Cash 500.00", 0.9),
        TextLine("Change Due 117.00", 0.9),
    ])
    assert fields["total"] == 383.0


def test_vat_analysis_block_yields_derived_tax():
    fields, *_ = extract_receipt_fields([
        TextLine("NETSALES 100.75 GRAND T0TAL 113.35", 0.9),
        TextLine("RATE % NET TAX TOTAL", 0.9),
        TextLine("17.500 66.37 11.63 78.00", 0.9),
        TextLine("17.500 16.60 2.90 19.50", 0.9),
    ])
    assert fields["tax"] == 14.53


def test_promo_headline_is_not_a_store_name():
    fields, *_ = extract_receipt_fields([
        TextLine("BUY ONE GET ONE FREE CHEESEBURGER", 0.9),
        TextLine("91-19 Queen Blvd", 0.9),
        TextLine("Total 3.03", 0.9),
    ])
    assert fields["store_name"] != "BUY ONE GET ONE FREE CHEESEBURGER"


def test_rate_column_is_not_part_of_item_name():
    items = find_items(["Chapati Thali 110 110.00", "Total 110.00"])
    assert items[0]["name"] == "Chapati Thali"
    assert items[0]["price"] == 110.0


def test_glued_staff_id_and_initial_from_notebook():
    assert find_server(["10100THOMAS.D", "Subtotal 10.00"])[0] == "THOMAS D"


def test_receipt_includes_full_detected_text():
    fields, *_ = extract_receipt_fields([TextLine("Cafe One", 0.9), TextLine("Total 12.00", 0.9)])
    assert fields["full_text"] == "Cafe One\nTotal 12.00"
