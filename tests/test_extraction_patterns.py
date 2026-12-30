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


def test_abbreviated_service_charge_reconciles_total():
    from nebula.validation import validate_receipt

    for sc_line, amt in (("10%SVCCHG 10.03", 10.03), ("10% Svr Chrg $18. 55", 18.55)):
        fields, *_ = extract_receipt_fields([
            TextLine("Cafe Test", 0.9),
            TextLine("Dish 100.30" if amt == 10.03 else "Dish $185.50", 0.9),
            TextLine("SUBTOTAL 100.30" if amt == 10.03 else "SUBTOTAL $185.50", 0.9),
            TextLine(sc_line, 0.9),
            TextLine("7%GST 7.72" if amt == 10.03 else "7% GST $14. 28", 0.9),
            TextLine("TOTAL 118.05" if amt == 10.03 else "TOTAL $218. 33", 0.9),
        ])
        assert fields["gratuity"] == amt
        val = validate_receipt(fields, has_service_charge=True)
        assert val["status"] == "PASSED"
        assert val["math_check"] == "ok"


def test_two_line_retail_sku_and_unit_price_line():
    items = find_items([
        "3156420 SPL BREAD-APPLE RAISIN",
        "1 pcs @ 50.00 50.00",
        "3560305 CAKE ROLL SLICE-DOUBLE DUTCH",
        "1 pcs @ 46.00 46.00",
    ])
    assert [(it["name"], it["price"]) for it in items] == [
        ("SPL BREAD-APPLE RAISIN", 50.0),
        ("CAKE ROLL SLICE-DOUBLE DUTCH", 46.0),
    ]


def test_trailing_dash_zero_price_and_size_prefix_items():
    items = find_items([
        "1 Bacon Cheeseburger $8.69",
        "Bacon $0.00",
        "1 Regular Soda $2.39",
        "Mix Grill Platter + $18.99: HALF $39.99 -",
        "Chicken Samosa $4-99-",
        "Total $56.06",
    ])
    names_prices = [(it["name"], it["price"]) for it in items]
    assert ("Bacon Cheeseburger", 8.69) in names_prices
    assert ("Bacon", 0.0) in names_prices
    assert ("Regular Soda", 2.39) in names_prices
    assert ("Mix Grill Platter", 39.99) in names_prices
    assert ("Chicken Samosa", 4.99) in names_prices


def test_corroborated_currency_digit_ocr_repair():
    fields, *_ = extract_receipt_fields([
        TextLine("Royal Hotel", 0.9),
        TextLine("Subtotal 869.60", 0.9),
        TextLine("Total 569.60", 0.9),
    ])
    assert fields["subtotal"] == 69.6
    assert fields["total"] == 69.6


def test_glued_dates_before_timestamp_and_ocr_digit_server():
    from nebula.rules import find_date, find_store_address

    assert find_date(["*1493440/058/002/5304/18/1505:47PM"])[0] == "04/18/15"
    assert find_date(["Chk6652 Ju1171505:53PM Gst 1"])[0] == "Jul1715"
    assert find_server(["1sabe1 Don Table:346 Check:8829"])[0] == "Isabel Don"
    assert find_server(["CashierCoshler"])[0] == "Cashier"
    assert find_server(["Cashier :Cashier"])[0] == "Cashier"
    assert find_server(["WashCashier1"])[0] == "WashCashier1"
    assert "Saint Kitts and Nevis,0" in find_store_address(
        ["Zenway Blvd", "Frigate Bay.", "Saint Kitts and Nevis,0", "Tel:869-466-0166"]
    )[0]


def test_implausible_ocr_tax_reconciles_from_subtotal_and_total():
    fields, _, evidence, _ = extract_receipt_fields([
        TextLine("Pizza Place", 0.9),
        TextLine("SUB TOTAL: 15.98", 0.9),
        TextLine("Tax1: 8.86", 0.9),
        TextLine("TOTAL: $16.94", 0.9),
    ])
    assert fields["tax"] == 0.96
    assert evidence["tax"]["derived"] is True
    assert "8.86" in evidence["tax"]["source_text"]


def test_multiline_store_address_includes_postal_and_stops_at_tax_id():
    from nebula.rules import find_store_address

    fields, _, evidence, _ = extract_receipt_fields([
        TextLine("DRUGSTORE PUBLICIS", 0.95),
        TextLine("133 AUENUE DES CHAMPS ELYSEES", 0.92),
        TextLine("75008PARIS FRANCE", 0.90),
        TextLine("SIRET:39151732300013 NAF:5610A TVA:FR30391517323", 0.91),
        TextLine("TABLE 211", 0.94),
        TextLine("2 COUVERT Janiec christop", 0.90),
    ])
    assert fields["store_address"] == "133 AUENUE DES CHAMPS ELYSEES, 75008 PARIS FRANCE"
    assert evidence["store_address"]["source_text"] == fields["store_address"]

    addr_4line, _ = find_store_address([
        "ACME DINER",
        "123 Main Street",
        "Suite 400",
        "Austin, TX 78701",
        "USA",
        "Tel: 512-555-0100",
    ])
    assert addr_4line == "123 Main Street, Suite 400, Austin, TX 78701, USA"

    addr_unit, _ = find_store_address([
        "FOOD HALL",
        "290 Orchard Road",
        "#B1-41 Paragon",
        "Singapore 238859",
        "Tel: 67359882",
    ])
    assert addr_unit == "290 Orchard Road, #B1-41 Paragon, Singapore 238859"


def test_multiline_store_name_joins_business_subtitle():
    from nebula.rules import find_merchant

    assert find_merchant(["POTAMOS", "SEA FOOD RESTAURANT", "POTAMOS LIOPETRIOY - TEL: 99658243"])[0] == "POTAMOS SEA FOOD RESTAURANT"
    assert find_merchant(["TABOO", "GREY GOOSE BAR", "24 FREDMAN DRIVE"])[0] == "TABOO GREY GOOSE BAR"
    assert find_merchant(["SARI RATU", "Restaurant & Catering PTE LTD", "Tel: 6299"])[0] == "SARI RATU Restaurant & Catering PTE LTD"
    # Must NOT append an address line containing a business word or a stop-line.
    assert find_merchant(["ACME", "123 Market Street"])[0] == "ACME"


def test_left_margin_qty_recovery_general_synthetic():
    import cv2
    import numpy as np
    from nebula.ocr import _recover_left_margin_qty

    canvas = np.full((260, 520), 255, dtype=np.uint8)
    # Row 0: standalone '2' left of single-box priced item
    cv2.putText(canvas, "2", (58, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Latte 4.50", (95, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)
    # Row 1: blank margin (must stay unchanged)
    cv2.putText(canvas, "Muffin 3.25", (95, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)
    # Row 2: vertical table border '|' (must NOT become '1')
    cv2.line(canvas, (82, 168), (82, 212), 0, 2)
    cv2.putText(canvas, "Bagel 2.50", (95, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)

    lines = [
        TextLine("Latte 4.50", 0.95, boxes=[[[95, 54], [260, 54], [260, 84], [95, 84]]]),
        TextLine("Muffin 3.25", 0.95, boxes=[[[95, 114], [260, 114], [260, 144], [95, 144]]]),
        TextLine("Bagel 2.50", 0.95, boxes=[[[95, 174], [260, 174], [260, 204], [95, 204]]]),
    ]
    _recover_left_margin_qty(canvas, lines)
    assert lines[0].text == "2 Latte 4.50"
    assert lines[1].text == "Muffin 3.25"
    assert lines[2].text == "Bagel 2.50"


def test_split_tall_merged_boxes_synthetic():
    import cv2
    import numpy as np
    from nebula.ocr import _split_tall_merged_boxes

    canvas = np.full((340, 420), 255, dtype=np.uint8)
    for y, amt in [(90, "$2.00"), (145, "$0.18"), (200, "$2.18")]:
        cv2.putText(canvas, amt, (295, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 0, 2, cv2.LINE_AA)

    results = [
        ([[20, 30], [200, 30], [200, 62], [20, 62]], "SUBTOTAL", 0.95),
        ([[20, 70], [180, 70], [180, 100], [20, 100]], "TAX", 0.95),
        ([[20, 125], [180, 125], [180, 155], [20, 155]], "TOTAL", 0.95),
        ([[290, 62], [365, 62], [365, 212], [290, 212]], "83383", 0.65),
    ]
    split_res = _split_tall_merged_boxes(canvas, results)
    texts = [t for _, t, _ in split_res]
    assert "83383" not in texts
    assert len(split_res) >= 5
    assert any("2.0" in t for t in texts) and any("0.18" in t for t in texts) and any("2.18" in t for t in texts)

    # Also test high-resolution shadowed receipt with 4 stacked EUR rows & a neighbor on the right
    hi = np.full((600, 700), 210, dtype=np.uint8)
    for y in range(600):
        hi[y, :] = max(130, 225 - y // 6)
    for y, amt in [(180, "12.50"), (260, "1.25"), (340, "13.75"), (420, "20.00")]:
        cv2.putText(hi, amt, (360, y), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 25, 3, cv2.LINE_AA)
    hi_res = [
        ([[30, 120], [220, 120], [220, 185], [30, 185]], "SUBTOTAL", 0.95),
        ([[30, 200], [180, 200], [180, 265], [30, 265]], "VAT", 0.95),
        ([[30, 280], [200, 280], [200, 345], [30, 345]], "TOTAL", 0.95),
        ([[355, 130], [500, 130], [500, 435], [355, 435]], "121320", 0.60),
    ]
    hi_split = _split_tall_merged_boxes(hi, hi_res)
    hi_texts = [t for _, t, _ in hi_split]
    assert "121320" not in hi_texts
    assert len(hi_split) == 7
    assert any("12.50" in t for t in hi_texts) and any("13.75" in t for t in hi_texts) and any("20.00" in t for t in hi_texts)


def test_left_margin_qty_recovery_on_test_03():
    from pathlib import Path
    from nebula.pipeline import process_file

    img = Path(__file__).resolve().parent.parent / "dataset" / "test" / "img" / "test_03.jpeg"
    if not img.exists():
        return
    res = process_file(img, use_cache=False)
    assert [it["quantity"] for it in res["fields"]["items"]] == [1, 2, 2, 1, 1, 1]


def test_two_line_upc_barcode_item_recovery():
    items = find_items([
        "SPARKLING WATER 12PK",
        "049000012345 4.99",
        "ORGANIC CHIPS 8OZ",
        "028400516464 3.50 T",
    ])
    assert [(it["name"], it["price"]) for it in items] == [
        ("SPARKLING WATER 12PK", 4.99),
        ("ORGANIC CHIPS 8OZ", 3.50),
    ]


def test_low_res_retail_receipt_test_41_recovery():
    from pathlib import Path
    from nebula.pipeline import process_file

    img = Path(__file__).resolve().parent.parent / "dataset" / "test" / "img" / "test_41.jpeg"
    if not img.exists():
        return
    res = process_file(img, use_cache=False)
    fields = res["fields"]
    assert fields["subtotal"] == 2.0
    assert fields["total"] == 2.18
    assert fields["store_address"] is not None
    assert len(fields["items"]) == 2
    assert sum(it["price"] for it in fields["items"]) == 2.0
    assert res["validation"]["status"] == "FAILED"  # 2.00 + 0.13 != 2.18 must still be flagged honestly


def test_locality_before_tel_header_address():
    from nebula.rules import find_store_address

    addr, idx = find_store_address([
        "HARBOR GRILL",
        "SEA FOOD RESTAURANT",
        "HARBOR DISTRICT - TEL: 55512345",
        "Cashier: Sam",
    ])
    assert addr == "HARBOR DISTRICT"
    assert idx == 2

    # Ensure OCR digit-for-letter confusions inside uppercase locality tokens are normalized cleanly.
    addr_ocr, _ = find_store_address([
        "POTAMOS",
        "SEA FOOD RESTAURANT",
        "POTAM05L10PETR10Y-TEL:99658243",
    ])
    assert addr_ocr == "POTAMOSLIOPETRIOY"


def test_visual_word_spacing_test_01_store_address():
    from pathlib import Path
    from nebula.pipeline import process_file

    img = Path(__file__).resolve().parent.parent / "dataset" / "test" / "img" / "test_01.jpeg"
    if not img.exists():
        return
    res = process_file(img, use_cache=False)
    assert res["fields"]["store_address"] == "POTAMOS LIOPETRIOY"
    assert res["validation"]["status"] == "PASSED"


def test_normalize_spacing_general_patterns():
    from nebula.rules import normalize_spacing

    assert normalize_spacing("198 Guerrero Street, SanFrancisco,CA 94132", mode="address") == (
        "198 Guerrero Street, San Francisco, CA 94132"
    )
    assert normalize_spacing("13097 S.Parker Rd.Unit B, Parker,C0,80134", mode="address") == (
        "13097 S. Parker Rd. Unit B, Parker, C0, 80134"
    )
    assert normalize_spacing("2431W.MONTROSE,CHICAGO,IL", mode="address") == "2431 W. MONTROSE, CHICAGO, IL"
    assert normalize_spacing("567ServiceRoad, Autotown,USA33333", mode="address") == (
        "567 Service Road, Autotown, USA 33333"
    )
    assert normalize_spacing("822FRANKLINAVE., UNIT103", mode="address") == "822 FRANKLIN AVE., UNIT 103"
    assert normalize_spacing("GOLDILOCKS BAKESHOP,INC", mode="store") == "GOLDILOCKS BAKESHOP, INC"
    assert normalize_spacing("QUICKLUBEEXPRESS", mode="store") == "QUICK LUBE EXPRESS"
    assert normalize_spacing("FreshFish250g", mode="item") == "Fresh Fish 250g"
    assert normalize_spacing("The Instituteof CharteredAccountants of India", mode="fee") == (
        "The Institute of Chartered Accountants of India"
    )
    assert normalize_spacing("PARENTS,TEACHERAND STAFFWELFAREFUND", mode="fee") == (
        "PARENTS, TEACHER AND STAFF WELFARE FUND"
    )
    # Preserve decimals, thousands commas, and URLs untouched.
    assert normalize_spacing("Total 4,330.00", mode="general") == "Total 4,330.00"
    assert normalize_spacing("www.example.com", mode="general") == "www.example.com"


def test_find_phone_preserves_and_restores_opening_paren():
    from nebula.rules import find_phone

    assert find_phone(["Tel:(+971)6. 7681 888"])[0] == "(+971)6. 7681 888"
    assert find_phone(["Phone (604)231-9383"])[0] == "(604)231-9383"
    assert find_phone(["Tel :(416) 977-0999"])[0] == "(416) 977-0999"
    assert find_phone(["（415)861-0198"])[0] == "(415)861-0198"
    assert find_phone(["pro# 3456 r(<617)254-0153"])[0] == "(617)254-0153"
