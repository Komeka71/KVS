from nebula.rules import find_items, find_price, find_all_prices

# Example A: columns
print(find_items(["Pizza       2       400.00", "Coffee      1       150.00"]))
# Example B: multiline
print(find_items(["Pizza", "2 x 400.00", "Coffee", "1 x 150.00"]))
# Example C: qty x name
print(find_items(["2 x Pizza 400.00", "1 x Coffee 150.00"]))
# Example D: whole-number prices, no quantity
print(find_items(["Pizza                 400", "Coffee                150"]))
# European + indirect separators
from nebula.rules import PRICE_RE, GROUPED_WHOLE_PRICE_RE, WHOLE_PRICE_RE
for s in ["Total 152.000,00", "Total 1,52,000.00", "Total 152,000.00", "Pizza 400.00", "Total 550.00", "Item 30.000", "A 1.052.000", "Total 34,50"]:
    print(repr(s), "->", find_all_prices(s),
          "PRICE:", [(m.group(0), m.group(1), m.group(2)) for m in PRICE_RE.finditer(s)],
          "GRP:", [m.group(0) for m in GROUPED_WHOLE_PRICE_RE.finditer(s)],
          "WHOLE:", [m.group(0) for m in WHOLE_PRICE_RE.finditer(s)])
print(find_all_prices("Total 152.000,00"), find_price("Total 1,52,000.00"))
# lines that must NOT become items
print(find_items(["Date 13 November 2022", "Phone 5551234567", "Invoice 998877", "Subtotal 550.00", "Total 550.00"]))
print(find_items(["DOLARIA", "Nasi + Ayam Katsu Teriyaki Saos", "1 x 35.000", "Nasi Goreng 1 30.000", "Cookies n Cream Iced Blend", "2 x 25.000", "Lychee Tea 18.000", "Bihun Goreng Ayam 1 30.000", "Total 163.000"]))
