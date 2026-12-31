"""Regression tests for external receipt item extraction and filtering."""

from __future__ import annotations

from nebula.rules import find_items


def test_colon_timestamp_on_header_line_not_parsed_as_item():
    items = find_items(["SRV 80 TABLE 123/1 TIME 22:55", "Burger 12.00", "Total 12.00"])
    assert len(items) == 1
    assert items[0]["name"] == "Burger"
    assert items[0]["price"] == 12.0


def test_unit_words_not_split_into_fake_items():
    items = find_items(["Mineral Water 1 Ltr 20.00", "Chicken Wings 6 Pieces 240.00", "Total 260.00"])
    assert len(items) == 2
    assert items[0]["name"] == "Mineral Water 1 Ltr"
    assert items[1]["name"] == "Chicken Wings 6 Pieces"


def test_glued_footer_and_payment_lines_skipped():
    items = find_items([
        "Pancake Stack 14.50",
        "ACCOUNT TYPE CREDIT",
        "PLEASERETAINRECEIPT",
        "FOR YOUR RECORDS",
        "VISA 14.50",
        "UPI PAYMENT 14.50",
        "Total 14.50",
    ])
    assert len(items) == 1
    assert items[0]["name"] == "Pancake Stack"


def test_tax_tip_and_rounding_lines_stop_items():
    items = find_items([
        "Masala Dosa 120.00",
        "CGST 3.00",
        "SGST 3.00",
        "Tip 10.00",
        "Round Off 0.50",
        "Grand Total 136.50",
    ])
    assert len(items) == 1
    assert items[0]["name"] == "Masala Dosa"


def test_brand_digit_not_peeled_as_quantity():
    items = find_items(["7Up Soda 2.50", "Total 2.50"])
    assert len(items) == 1
    assert items[0]["quantity"] == 1
    assert items[0]["name"] == "7Up Soda"


def test_short_ocr_noise_unpriced_line_skipped():
    items = find_items(["Pizza 15.00", "OOS", "Total 15.00"])
    assert len(items) == 1
    assert items[0]["name"] == "Pizza"


def test_inline_pos_modifier_is_stripped_from_item_name():
    items = find_items([
        "2 × Paan + $0.99: Adult $4.00",
        "Coffee + $0.75: Oat Milk $5.25",
        "Total $9.25",
    ])
    assert len(items) == 2
    assert items[0] == {"quantity": 2, "name": "Paan", "price": 4.0}
    assert items[1] == {"quantity": 1, "name": "Coffee", "price": 5.25}


def test_trailing_duplicate_price_is_stripped_from_item_name():
    items = find_items(["1 S. O. Meat Balls $14.50 $9.00", "Total $23.50"])
    assert len(items) == 1
    assert items[0] == {"quantity": 1, "name": "S. O. Meat Balls", "price": 9.0}



def test_indonesian_receipt_grouped_whole_amounts_and_wrapped_item_names():
    items = find_items([
        "Nasi + Ayam Katsu 1 34,546",
        "Teriyaki Saos",
        "Nasi Goreng 1 30,001",
        "Cookies n Cream Iced 1 23,637",
        "Blend",
        "Lychee Tea 1 13,637",
        "Bihun Goreng Ayam st 36,365",
        "ITEMS: 5 138,186",
        "Pb1 10% 13,819",
        "Before Rounding 152,005",
        "Rounding -5",
        "Total 152,000",
        "Cash 200,000",
        "Change 48,000",
    ])

    assert items == [
        {"quantity": 1, "name": "Nasi + Ayam Katsu Teriyaki Saos", "price": 34546.0},
        {"quantity": 1, "name": "Nasi Goreng", "price": 30001.0},
        {"quantity": 1, "name": "Cookies n Cream Iced Blend", "price": 23637.0},
        {"quantity": 1, "name": "Lychee Tea", "price": 13637.0},
        {"quantity": 1, "name": "Bihun Goreng Ayam", "price": 36365.0},
    ]


def test_comma_decimal_and_comma_thousands_are_distinguished():
    from nebula.rules import find_all_prices

    assert find_all_prices("Amount 34,50") == [34.5]
    assert find_all_prices("Amount 34,546") == [34546.0]
    assert find_all_prices("Amount 152,000") == [152000.0]



def test_indonesian_receipt_extracts_subtotal_tax_and_rounding_consistently():
    from nebula.rules import extract_receipt_fields
    from nebula.schemas import TextLine
    from nebula.validation import validate_receipt

    raw_lines = [
        "DOLARIA",
        "Nasi + Ayam Katsu 1 34,546",
        "Teriyaki Saos",
        "Nasi Goreng 1 30,001",
        "Cookies n Cream Iced 1 23,637",
        "Blend",
        "Lychee Tea 1 13,637",
        "Bihun Goreng Ayam 1 36,365",
        "ITEMS: 5 138,186",
        "Pb1 10% 13,819",
        "Before Rounding 152,005",
        "Rounding -5",
        "Total 152,000",
    ]
    fields, *_ = extract_receipt_fields([TextLine(line, 0.95) for line in raw_lines])

    assert fields["subtotal"] == 138186.0
    assert fields["tax"] == 13819.0
    assert fields["rounding"] == -5.0
    assert fields["total"] == 152000.0
    assert len(fields["items"]) == 5
    assert sum(item["price"] for item in fields["items"]) == fields["subtotal"]
    assert validate_receipt(fields)["math_check"] == "ok"
