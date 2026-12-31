from nebula.formats import normalise_number, normalise_date, normalise_time, parse_receipt_date

for t in ["152,000.00", "1,52,000.00", "152.000,00", "34,50", "34,546", "152.000", "30.000", "1.052.000", "30 000", "400"]:
    print(t, "->", normalise_number(t))
for d in ["13 November 2022", "13November 2022", "13-Nov-2022", "13/11/2022", "2022-11-13", "November 13, 2022", "31/02/2022", "99/99/9999"]:
    print(d, "->", normalise_date(d))
for tm in ["10:26", "10:26:06", "10:26 AM", "10:26 PM", "12:00 AM", "25:61"]:
    print(tm, "->", normalise_time(tm))
print("month-first:", parse_receipt_date("11/13/2022", assume_day_first=False))
