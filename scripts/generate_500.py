"""Generate 500 fictional B&W documents (300 fee receipt PDFs + 200 retail receipt PNGs).

Draws input fields from the project's extracted-field specification plus realistic
official receipt fields (for authentic B&W appearance):
  - Receipt image (PNG) : store_name, address, phone, date, time, server, table,
                          items, subtotal, discount, tax, gratuity, total
                          (+ optional tax_id / bill_no)
  - Fee receipt PDF     : college, student_name, roll_number, receipt_no, date,
                          academic_year, course, payment_mode, fee_items,
                          fee_sum (computed by pipeline), total
                          (+ optional adm_no, division, category, bank_ref)

Optional fields are varied across documents so receipts look realistic
(e.g. server & table, table only, server only, neither; optional phone, time,
tax_id, bill_no, discount, tax, gratuity on retail PNGs; optional roll_number,
academic_year, course, payment_mode, adm_no, division, category, bank_ref on PDFs).

Default mix (500 files total in ``dataset/batch_500/``):
  - 300 PDFs : 270 valid, 10 wrong_total, 5 missing_student_name, 10 duplicates, 5 corrupted/empty
  - 200 PNGs : 178 valid, 12 wrong_total, 7 duplicates, 3 corrupted/empty

Writes a ground-truth generation manifest to ``outputs/batch_500_manifest.json``
(outside the document folder so the batch folder contains only the 500 documents).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "dataset" / "batch_500"
DEFAULT_MANIFEST = ROOT / "outputs" / "batch_500_manifest.json"

# Monochrome palette
B = (0.04, 0.04, 0.04)
D = (0.22, 0.22, 0.22)
M = (0.42, 0.42, 0.42)
L = (0.72, 0.72, 0.72)
TINT = (0.94, 0.94, 0.94)

COLLEGES = [
    ("CRESTVIEW EDUCATION SOCIETY'S", "Crestview College of Engineering & Technology", "Survey No. 42, Academic Enclave, Pune - 411004", "CCET"),
    ("SILVER OAK TRUST'S", "Silver Oak Institute of Science & Commerce", "14 Ring Road, Ahmedabad - 380009", "SOIS"),
    ("HORIZON ACADEMIC FOUNDATION'S", "Horizon College of Computer Applications", "88 Knowledge Park, Noida - 201301", "HCCA"),
    ("WESTERN HILLS SOCIETY'S", "Western Hills College of Management", "23 Hillview Road, Nashik - 422005", "WHCM"),
    ("NORTHSTAR EDUCATION TRUST'S", "Northstar Institute of Applied Sciences", "7 Tech Corridor, Bengaluru - 560066", "NIAS"),
]
FIRST_NAMES = ["Aarav", "Priya", "Rohan", "Ananya", "Kabir", "Meera", "Ishaan", "Neha", "Vikram", "Kavya", "Arjun", "Diya", "Siddharth", "Tanvi", "Aditya", "Riya"]
MIDDLE_NAMES = ["Rajesh", "Suresh", "Anil", "Sanjay", "Vijay", "Mahesh", "Kiran", "Prakash", "Deepak", "Mohan"]
LAST_NAMES = ["Sharma", "Patel", "Verma", "Nair", "Iyer", "Gupta", "Joshi", "Kulkarni", "Mehta", "Reddy", "Rao", "Deshmukh"]
COURSES = [
    "B.Tech Computer Science",
    "B.Tech Electronics",
    "M.Sc Data Science",
    "B.Sc Information Technology",
    "MBA Finance",
    "MCA Applied Computing",
]
PAYMENT_MODES = ["UPI", "Online", "NEFT", "Card", "Cash", "Cheque", "DD"]
OPTIONAL_FEE_HEADS = [
    ("Admission Fee", (1500, 4000)),
    ("Development Fund", (2000, 5000)),
    ("Laboratory Fee", (1500, 4500)),
    ("Library Fee", (800, 2500)),
    ("Gymkhana & Sports Fee", (300, 1200)),
    ("Identity Card Fee", (150, 400)),
    ("Examination Fee", (1000, 3000)),
]

STORES = [
    ("SUNRISE CAFE & BAKERY", "18 MG Road, Bengaluru 560001", "080-22334455"),
    ("FRESH MART GROCERY", "42 Oak Street, Pune 411001", "020-26112233"),
    ("HARBOR BISTRO & GRILL", "7 Marina Drive, Mumbai 400001", "022-44556677"),
    ("GREEN LEAF KITCHEN", "9 Park Lane, Hyderabad 500034", "040-23334466"),
    ("CORNERSTONE BAKERS", "51 Civil Lines, Jaipur 302006", "0141-2228899"),
    ("METRO PHARMACY & STORES", "12 Station Road, Chennai 600001", "044-25551122"),
]
SERVERS = ["Ravi", "Asha", "Sam", "Neha", "Karan", "Maya", "Amit", "Pooja"]
RETAIL_ITEMS = [
    ("Cheese Sandwich", 6.25),
    ("Cold Brew Coffee", 5.00),
    ("Cappuccino Large", 4.50),
    ("Pasta Alfredo", 12.50),
    ("Blueberry Muffin", 3.75),
    ("Sparkling Water", 2.50),
    ("Veg Club Toast", 5.50),
    ("Chocolate Brownie", 4.25),
    ("Fresh Lime Soda", 2.75),
    ("Margherita Slice", 4.75),
    ("Masala Chai", 2.25),
    ("Garlic Bread", 3.50),
]


# ---------------------------------------------------------------------------
# Indian English number-to-words helper (exact Amount in Words)
# ---------------------------------------------------------------------------
_ONES = [
    "", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
    "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen",
    "Seventeen", "Eighteen", "Nineteen",
]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _below_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return f"{_TENS[n // 10]} {_ONES[n % 10]}".strip()


def _below_1000(n: int) -> str:
    if n < 100:
        return _below_100(n)
    rem = _below_100(n % 100)
    return f"{_ONES[n // 100]} Hundred {rem}".strip()


def amount_to_indian_words(amount: float) -> str:
    n = int(round(amount))
    if n == 0:
        return "Rupees Zero Only"
    parts: list[str] = []
    if n >= 10000000:
        parts.append(f"{_below_1000(n // 10000000)} Crore")
        n %= 10000000
    if n >= 100000:
        parts.append(f"{_below_100(n // 100000)} Lakh")
        n %= 100000
    if n >= 1000:
        parts.append(f"{_below_100(n // 1000)} Thousand")
        n %= 1000
    if n > 0:
        parts.append(_below_1000(n))
    return f"Rupees {' '.join(parts)} Only"


def _random_date_2026(rng: random.Random) -> date:
    return date(2026, 1, 5) + timedelta(days=rng.randint(0, 345))


# ---------------------------------------------------------------------------
# Randomized record builders using ONLY the specified extracted fields
# ---------------------------------------------------------------------------
def make_fee_data(
    rng: random.Random,
    idx: int,
    *,
    wrong_total: bool = False,
    omit_student: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Fee receipt PDF fields:
    college, student_name, roll_number, receipt_no, date, academic_year,
    course, payment_mode, fee_items, fee_sum, total.
    """
    trust, college, address, short = rng.choice(COLLEGES)
    n_extra = rng.randint(2, 7)  # 3 to 8 fee items (Tuition Fee always included)
    extras = rng.sample(OPTIONAL_FEE_HEADS, k=n_extra)
    items: list[tuple[str, float]] = [("Tuition Fee", float(rng.randrange(15000, 42001, 500)))]
    for head, (lo, hi) in extras:
        items.append((head, float(rng.randrange(lo, hi + 1, 100))))
    rng.shuffle(items)

    fee_sum = round(sum(a for _, a in items), 2)
    total = round(fee_sum + rng.choice([500.0, 1000.0, 1500.0, 2000.0, -500.0]), 2) if wrong_total else fee_sum
    if total <= 0:
        total = fee_sum + 1000.0

    # Vary optional fields (reference table fields + authentic official receipt fields)
    show_roll = rng.random() < 0.80
    show_ay = rng.random() < 0.75
    show_course = rng.random() < 0.80
    show_pm = rng.random() < 0.75
    show_adm = rng.random() < 0.60
    show_div = rng.random() < 0.55
    show_cat = rng.random() < 0.50
    show_ref = rng.random() < 0.65
    show_fee_sum = False

    name = (
        f"{rng.choice(FIRST_NAMES)} {rng.choice(MIDDLE_NAMES)} {rng.choice(LAST_NAMES)}"
        if rng.random() < 0.65
        else f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
    )
    dt = _random_date_2026(rng)
    pm_val = rng.choice(PAYMENT_MODES)
    ref_prefix = {"UPI": "UPI", "Online": "TXN", "NEFT": "UTR", "Card": "POS", "Cheque": "CHQ", "DD": "DD", "Cash": "CSH"}[pm_val]

    present_fields = ["college", "receipt_no", "date", "fee_items", "total"]
    if not omit_student:
        present_fields.insert(1, "student_name")
    for flag, lbl in [
        (show_roll, "roll_number"),
        (show_ay, "academic_year"),
        (show_course, "course"),
        (show_pm, "payment_mode"),
        (show_adm, "adm_no"),
        (show_div, "division"),
        (show_cat, "category"),
        (show_ref and show_pm, "bank_ref"),
    ]:
        if flag:
            present_fields.append(lbl)

    data: dict[str, Any] = {
        "trust": trust,
        "college": college,
        "short": short,
        "address": address,
        "affiliation": "Approved Autonomous Institute  |  NAAC 'A' Grade",
        "receipt_no": f"REC/2026-27/{idx:04d}",
        "adm_no": f"ADM-2026-{1000 + idx}" if show_adm else None,
        "date": dt.strftime("%d/%m/%Y"),
        "academic_year": "2026-2027" if show_ay else None,
        "student_name": None if omit_student else name,
        "roll_number": f"CS2026-{idx:03d}" if show_roll else None,
        "division": rng.choice(["A", "B", "C"]) if show_div else None,
        "category": rng.choice(["OPEN", "OBC", "SC", "ST", "EWS"]) if show_cat else None,
        "course": rng.choice(COURSES) if show_course else None,
        "payment_mode": pm_val if show_pm else None,
        "bank_ref": f"{ref_prefix}/{rng.randint(1000000000, 9999999999)}" if (show_ref and show_pm) else None,
        "items": items,
        "fee_sum": fee_sum,
        "show_fee_sum": show_fee_sum,
        "total": total,
        "words": amount_to_indian_words(total),
    }
    return data, present_fields


def make_retail_data(
    rng: random.Random,
    idx: int,
    *,
    wrong_total: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    """Retail receipt image fields:
    store_name, address, phone, date, time, server, table,
    items, subtotal, discount, tax, gratuity, total.
    """
    store, addr, phone = rng.choice(STORES)
    n_items = rng.randint(2, 5)
    chosen = rng.sample(RETAIL_ITEMS, k=n_items)
    subtotal = round(sum(p for _, p in chosen), 2)

    # Vary optional fields (reference table fields + realistic POS bill_no/tax_id)
    st_combo = rng.choice(["both", "table_only", "server_only", "neither"])
    include_server = st_combo in ("both", "server_only")
    include_table = st_combo in ("both", "table_only")
    include_phone = rng.random() < 0.75
    include_time = rng.random() < 0.85
    include_tax_id = rng.random() < 0.70
    include_bill_no = rng.random() < 0.75
    include_discount = rng.random() < 0.30
    include_tax = rng.random() < 0.75
    include_gratuity = rng.random() < 0.25

    discount = round(min(subtotal * rng.choice([0.05, 0.10]), subtotal - 1.0), 2) if include_discount else None
    tax = round((subtotal - (discount or 0.0)) * rng.choice([0.05, 0.08, 0.10]), 2) if include_tax else None
    gratuity = round(rng.choice([2.00, 3.00, 4.00, 5.00]), 2) if include_gratuity else None

    computed_total = round(subtotal - (discount or 0.0) + (tax or 0.0) + (gratuity or 0.0), 2)
    total = round(computed_total + rng.choice([2.00, 3.50, 5.00, -2.50]), 2) if wrong_total else computed_total
    if total <= 0:
        total = round(computed_total + 4.00, 2)

    dt = _random_date_2026(rng)
    present_fields = ["store_name", "address", "date", "items", "subtotal", "total"]
    for flag, lbl in [
        (include_phone, "phone"),
        (include_time, "time"),
        (include_server, "server"),
        (include_table, "table"),
        (include_tax_id, "tax_id"),
        (include_bill_no, "bill_no"),
        (include_discount, "discount"),
        (include_tax, "tax"),
        (include_gratuity, "gratuity"),
    ]:
        if flag:
            present_fields.append(lbl)

    tax_id_map = {
        "SUNRISE CAFE & BAKERY": "29AABCS1429B1Z5",
        "FRESH MART GROCERY": "27AAFCF8821D1Z2",
        "HARBOR BISTRO & GRILL": "27AABCH5512K1Z8",
        "GREEN LEAF KITCHEN": "36AADCG1190M1Z4",
        "CORNERSTONE BAKERS": "08AAACC3341R1Z9",
        "METRO PHARMACY & STORES": "33AABCM7720P1Z1",
    }

    data: dict[str, Any] = {
        "store_name": store,
        "address": addr,
        "phone": phone if include_phone else None,
        "tax_id": tax_id_map.get(store, "27AABCS1234F1Z5") if include_tax_id else None,
        "bill_no": f"INV-{idx:05d}" if include_bill_no else None,
        "date": dt.strftime("%d/%m/%Y"),
        "time": f"{rng.randint(9, 22):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}" if include_time else None,
        "server": rng.choice(SERVERS) if include_server else None,
        "table": str(rng.randint(1, 30)) if include_table else None,
        "items": chosen,
        "subtotal": subtotal,
        "discount": discount,
        "tax": tax,
        "gratuity": gratuity,
        "total": total,
    }
    return data, present_fields


# ---------------------------------------------------------------------------
# 10 Official B&W Fee Receipt PDF Layouts (only prints non-None fields)
# ---------------------------------------------------------------------------
def _draw_seal(page: pymupdf.Page, cx: float, cy: float, r: float = 32, top: str = "ACCOUNTS", mid: str = "SEAL & SIGN") -> None:
    page.draw_circle(pymupdf.Point(cx, cy), r, color=D, width=1.3)
    page.draw_circle(pymupdf.Point(cx, cy), r - 4, color=D, width=0.55)
    page.insert_text((cx - 22, cy - 5), top[:10], fontsize=6.6, fontname="hebo", color=D)
    page.draw_line((cx - 24, cy - 1), (cx + 24, cy - 1), color=D, width=0.5)
    page.insert_text((cx - 20, cy + 9), mid[:11], fontsize=6.2, fontname="hebo", color=D)


def _fee_meta_rows(d: dict[str, Any]) -> list[tuple[str, str]]:
    """Return present fee-receipt metadata fields (reference + realistic official fields)."""
    rows: list[tuple[str, str]] = [
        ("Receipt No:", d["receipt_no"]),
        ("Date:", d["date"]),
    ]
    if d.get("student_name"):
        rows.append(("Student Name:", d["student_name"]))
    if d.get("roll_number"):
        rows.append(("Roll No:", d["roll_number"]))
    if d.get("course"):
        rows.append(("Course:", d["course"]))
    if d.get("academic_year"):
        rows.append(("Academic Year:", d["academic_year"]))
    if d.get("payment_mode"):
        rows.append(("Mode of Payment:", d["payment_mode"]))
    if d.get("adm_no"):
        rows.append(("Adm. Form No:", d["adm_no"]))
    if d.get("division"):
        rows.append(("Division:", d["division"]))
    if d.get("category"):
        rows.append(("Fee Category:", d["category"]))
    if d.get("bank_ref"):
        rows.append(("Transaction Ref:", d["bank_ref"]))
    return rows


def _fee_sum_row_text(d: dict[str, Any]) -> str:
    return f"Rs. {d['fee_sum']:,.2f}"


def _pdf_0_accounts(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(34, 34, 561, 804), color=B, width=1.2)
    page.insert_textbox(pymupdf.Rect(48, 46, 547, 64), d["trust"], fontsize=8.8, fontname="hebo", align=1, color=D)
    page.insert_textbox(pymupdf.Rect(48, 60, 547, 92), d["college"], fontsize=14.5, fontname="tibo", align=1, color=B)
    page.insert_textbox(pymupdf.Rect(48, 88, 547, 104), d["address"], fontsize=8.2, fontname="helv", align=1, color=D)
    page.insert_textbox(pymupdf.Rect(48, 102, 547, 116), d["affiliation"], fontsize=7.8, fontname="helv", align=1, color=M)
    page.draw_line((40, 120), (555, 120), color=B, width=1.3)
    page.insert_textbox(pymupdf.Rect(48, 128, 547, 148), "OFFICIAL FEE RECEIPT", fontsize=11.5, fontname="hebo", align=1, color=B)

    rows = _fee_meta_rows(d)
    box_h = 17 * len(rows) + 16
    page.draw_rect(pymupdf.Rect(48, 152, 547, 152 + box_h), color=L, width=0.8)
    y = 168
    for lbl, val in rows:
        page.insert_text((60, y), lbl, fontsize=9.2, fontname="hebo", color=D)
        page.insert_text((190, y), val, fontsize=9.2, fontname="helv", color=B)
        y += 17

    ty = 152 + box_h + 20
    page.draw_rect(pymupdf.Rect(48, ty, 547, ty + 23), color=B, fill=TINT, width=0.9)
    page.insert_text((58, ty + 15), "Head Code", fontsize=9, fontname="hebo", color=B)
    page.insert_text((130, ty + 15), "Fee Description", fontsize=9, fontname="hebo", color=B)
    page.insert_text((448, ty + 15), "Amount (Rs.)", fontsize=9, fontname="hebo", color=B)
    ty += 23
    for i, (head, amt) in enumerate(d["items"], 1):
        page.draw_rect(pymupdf.Rect(48, ty, 547, ty + 22), color=L, width=0.5)
        page.draw_line((118, ty), (118, ty + 22), color=L, width=0.5)
        page.draw_line((435, ty), (435, ty + 22), color=L, width=0.5)
        page.insert_text((58, ty + 15), f"FEE-{i:02d}", fontsize=8.5, fontname="cour", color=D)
        page.insert_text((130, ty + 15), head, fontsize=9.2, fontname="helv", color=B)
        page.insert_text((456, ty + 15), f"{amt:,.2f}", fontsize=9.2, fontname="cour", color=B)
        ty += 22
    if d.get("show_fee_sum"):
        page.draw_rect(pymupdf.Rect(48, ty, 547, ty + 22), color=L, width=0.6)
        page.insert_text((130, ty + 15), "Fee Sum", fontsize=9.2, fontname="hebo", color=D)
        page.insert_text((456, ty + 15), f"{d['fee_sum']:,.2f}", fontsize=9.2, fontname="cour", color=D)
        ty += 22

    page.draw_rect(pymupdf.Rect(48, ty, 547, ty + 27), color=B, fill=TINT, width=1.0)
    page.insert_text((130, ty + 18), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=10.8, fontname="hebo", color=B)
    page.insert_text((48, ty + 48), f"Amount in Words: {d['words']}", fontsize=9, fontname="tibo", color=B)
    _draw_seal(page, 128, 720, top=d["short"])
    page.draw_line((380, 732), (535, 732), color=D, width=0.7)
    page.insert_text((406, 746), "For Principal / Accounts", fontsize=8.5, fontname="hebo", color=D)
    page.insert_text((48, 786), "Note: Receipt valid subject to realization. Synthetic batch sample.", fontsize=7.5, fontname="helv", color=M)
    doc.save(str(path)); doc.close()


def _pdf_a_erp(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=640)
    page.draw_rect(pymupdf.Rect(24, 24, 571, 616), color=B, width=1.0)
    page.insert_textbox(pymupdf.Rect(34, 34, 561, 50), d["trust"], fontsize=8.2, fontname="hebo", align=1, color=D)
    page.insert_textbox(pymupdf.Rect(34, 48, 561, 74), d["college"].upper(), fontsize=12.5, fontname="tibo", align=1, color=B)
    page.insert_textbox(pymupdf.Rect(34, 70, 561, 84), d["address"], fontsize=7.8, fontname="helv", align=1, color=D)
    page.draw_line((24, 88), (571, 88), color=B, width=1.0)
    if d.get("academic_year"):
        page.insert_text((34, 102), f"Academic Year: {d['academic_year']}", fontsize=8.2, fontname="hebo", color=B)
    page.insert_textbox(pymupdf.Rect(190, 91, 430, 107), "Regular Admission Fee Receipt", fontsize=9.2, fontname="hebo", align=1, color=B)
    page.draw_line((24, 108), (571, 108), color=B, width=0.8)

    # 2-column grid showing only present fields from the spec
    meta_pairs = [
        (f"{lbl} {val}") for lbl, val in _fee_meta_rows(d)
    ]
    gy = 108
    for i in range(0, len(meta_pairs), 2):
        left = meta_pairs[i]
        right = meta_pairs[i + 1] if i + 1 < len(meta_pairs) else ""
        page.draw_rect(pymupdf.Rect(24, gy, 322, gy + 20), color=L, width=0.5)
        page.draw_rect(pymupdf.Rect(322, gy, 571, gy + 20), color=L, width=0.5)
        page.insert_text((32, gy + 13), left, fontsize=8.4, fontname="helv", color=B)
        if right:
            page.insert_text((330, gy + 13), right, fontsize=8.4, fontname="helv", color=B)
        gy += 20

    ty = gy + 4
    page.draw_rect(pymupdf.Rect(24, ty, 571, ty + 20), color=B, fill=TINT, width=0.7)
    page.insert_text((32, ty + 13), "Fee Head", fontsize=8.4, fontname="hebo", color=B)
    page.insert_text((456, ty + 13), "Amount (Rs.)", fontsize=8.4, fontname="hebo", color=B)
    ty += 20
    for head, amt in d["items"]:
        page.draw_rect(pymupdf.Rect(24, ty, 571, ty + 20), color=L, width=0.5)
        page.draw_line((442, ty), (442, ty + 20), color=L, width=0.5)
        page.insert_text((32, ty + 13), head, fontsize=8.5, fontname="helv", color=B)
        page.insert_text((458, ty + 13), f"{amt:,.2f}", fontsize=8.5, fontname="cour", color=B)
        ty += 20

    if d.get("show_fee_sum"):
        page.draw_rect(pymupdf.Rect(24, ty, 571, ty + 20), color=L, width=0.6)
        page.insert_text((32, ty + 13), f"Fee Sum: {_fee_sum_row_text(d)}", fontsize=8.5, fontname="hebo", color=D)
        ty += 20
    page.draw_rect(pymupdf.Rect(24, ty, 571, ty + 22), color=B, fill=TINT, width=0.8)
    page.insert_text((32, ty + 14), f"Fee In Words: {d['words']}", fontsize=8.2, fontname="tibo", color=B)
    ty += 22
    page.draw_rect(pymupdf.Rect(24, ty, 571, ty + 26), color=B, width=0.9)
    page.insert_text((32, ty + 17), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=10.5, fontname="hebo", color=B)
    _draw_seal(page, 95, 552, r=28, top=d["short"])
    page.insert_text((350, 552), "For Principal", fontsize=8.8, fontname="hebo", color=B)
    page.insert_text((350, 566), d["college"], fontsize=7.2, fontname="helv", color=D)
    page.insert_text((34, 604), "Computer Generated ERP Receipt | Synthetic sample.", fontsize=7, fontname="helv", color=M)
    doc.save(str(path)); doc.close()


def _pdf_b_institute_half(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=610, height=455)
    page.draw_rect(pymupdf.Rect(18, 18, 592, 437), color=B, width=0.9)
    for r in (25, 21, 17, 13, 9):
        page.draw_circle(pymupdf.Point(58, 58), r, color=D, width=0.65)
    page.insert_text((94, 48), d["college"], fontsize=10.8, fontname="hebo", color=B)
    page.insert_text((94, 62), f"Conducted by {d['trust'].title().rstrip('s')}", fontsize=8, fontname="helv", color=D)
    page.insert_text((94, 74), d["address"], fontsize=7.5, fontname="helv", color=M)

    sy = 45
    if d.get("student_name"):
        page.insert_text((388, sy), f"Student Name: {d['student_name']}", fontsize=8.1, fontname="hebo", color=B); sy += 13
    if d.get("academic_year"):
        page.insert_text((388, sy), f"Academic Year: {d['academic_year']}", fontsize=8, fontname="helv", color=D); sy += 13
    if d.get("roll_number"):
        page.insert_text((388, sy), f"Roll No: {d['roll_number']}", fontsize=8, fontname="helv", color=D); sy += 13
    if d.get("course"):
        page.insert_text((388, sy), f"Course: {d['course']}", fontsize=8, fontname="helv", color=D)

    page.insert_textbox(pymupdf.Rect(20, 96, 590, 120), "FEES RECEIPT", fontsize=14, fontname="hebo", align=1, color=B)
    page.insert_text((425, 118), f"Receipt No: {d['receipt_no']}", fontsize=8, fontname="hebo", color=B)
    page.insert_text((425, 131), f"Date: {d['date']}", fontsize=8, fontname="helv", color=D)

    tx0, tx1, tm = 148, 462, 362
    ty = 142
    page.draw_rect(pymupdf.Rect(tx0, ty, tx1, ty + 19), color=B, fill=TINT, width=0.9)
    page.insert_text((tx0 + 82, ty + 13), "Heads", fontsize=8.8, fontname="hebo", color=B)
    page.insert_text((tm + 26, ty + 13), "Amount", fontsize=8.8, fontname="hebo", color=B)
    ty += 19
    for head, amt in d["items"]:
        page.draw_rect(pymupdf.Rect(tx0, ty, tx1, ty + 18), color=D, width=0.55)
        page.draw_line((tm, ty), (tm, ty + 18), color=D, width=0.55)
        page.insert_text((tx0 + 8, ty + 12.5), head, fontsize=8.3, fontname="helv", color=B)
        page.insert_text((tm + 18, ty + 12.5), f"{amt:,.2f}", fontsize=8.3, fontname="cour", color=B)
        ty += 18
    if d.get("show_fee_sum"):
        page.draw_rect(pymupdf.Rect(tx0, ty, tx1, ty + 18), color=D, fill=TINT, width=0.6)
        page.insert_text((tx0 + 8, ty + 12.5), "Fee Sum", fontsize=8.3, fontname="hebo", color=D)
        page.insert_text((tm + 18, ty + 12.5), f"{d['fee_sum']:,.2f}", fontsize=8.3, fontname="cour", color=D)

    page.insert_text((36, 354), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=10, fontname="hebo", color=B)
    if d.get("payment_mode"):
        page.insert_text((36, 372), f"Mode of Payment: {d['payment_mode']}", fontsize=8.4, fontname="helv", color=B)
    page.insert_text((36, 390), f"Fee in Words: {d['words']}", fontsize=8.1, fontname="tibo", color=D)
    page.insert_text((36, 408), "Synthetic receipt for batch testing.", fontsize=7.5, fontname="helv", color=M)
    _draw_seal(page, 520, 372, r=34, top=d["short"])
    doc.save(str(path)); doc.close()


def _pdf_c_portal(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(34, 34, 561, 800), color=B, width=0.9)
    page.draw_rect(pymupdf.Rect(34, 34, 561, 98), color=B, fill=TINT, width=0.9)
    page.insert_text((48, 56), d["college"], fontsize=13, fontname="hebo", color=B)
    page.insert_text((48, 72), d["address"], fontsize=8.2, fontname="helv", color=D)
    page.insert_text((48, 86), "Online Fee Payment Acknowledgement / e-Receipt", fontsize=8.4, fontname="hebo", color=D)
    page.draw_rect(pymupdf.Rect(475, 108, 548, 130), color=B, width=1.1)
    page.insert_text((495, 123), "PAID", fontsize=10, fontname="hebo", color=B)

    tx_rows = [("Receipt No:", d["receipt_no"]), ("Date:", d["date"])]
    if d.get("payment_mode"):
        tx_rows.append(("Mode of Payment:", d["payment_mode"]))
    y = 148
    page.insert_text((48, y), "RECEIPT SUMMARY", fontsize=8.5, fontname="hebo", color=D); y += 6
    h1 = 17 * len(tx_rows) + 12
    page.draw_rect(pymupdf.Rect(48, y, 547, y + h1), color=L, width=0.7)
    for i, (lbl, val) in enumerate(tx_rows):
        page.insert_text((58, y + 17 + i * 17), lbl, fontsize=9, fontname="hebo", color=D)
        page.insert_text((195, y + 17 + i * 17), val, fontsize=9, fontname="cour", color=B)

    st_rows: list[tuple[str, str]] = []
    if d.get("student_name"):
        st_rows.append(("Student Name:", d["student_name"]))
    if d.get("roll_number"):
        st_rows.append(("Roll No:", d["roll_number"]))
    if d.get("course"):
        st_rows.append(("Course:", d["course"]))
    if d.get("academic_year"):
        st_rows.append(("Academic Year:", d["academic_year"]))
    y += h1 + 20
    if st_rows:
        page.insert_text((48, y), "CANDIDATE DETAILS", fontsize=8.5, fontname="hebo", color=D); y += 6
        h2 = 17 * len(st_rows) + 12
        page.draw_rect(pymupdf.Rect(48, y, 547, y + h2), color=L, width=0.7)
        for i, (lbl, val) in enumerate(st_rows):
            page.insert_text((58, y + 17 + i * 17), lbl, fontsize=9, fontname="hebo", color=D)
            page.insert_text((195, y + 17 + i * 17), val, fontsize=9, fontname="helv", color=B)
        y += h2 + 20

    page.insert_text((48, y), "FEE PARTICULARS", fontsize=8.5, fontname="hebo", color=D); y += 6
    page.draw_rect(pymupdf.Rect(48, y, 547, y + 22), color=B, fill=TINT, width=0.8)
    page.insert_text((58, y + 15), "Fee Head", fontsize=9, fontname="hebo", color=B)
    page.insert_text((442, y + 15), "Amount (Rs.)", fontsize=9, fontname="hebo", color=B)
    y += 22
    for head, amt in d["items"]:
        page.draw_rect(pymupdf.Rect(48, y, 547, y + 21), color=L, width=0.5)
        page.insert_text((58, y + 14), head, fontsize=9.2, fontname="helv", color=B)
        page.insert_text((452, y + 14), f"{amt:,.2f}", fontsize=9.2, fontname="cour", color=B)
        y += 21
    if d.get("show_fee_sum"):
        page.draw_rect(pymupdf.Rect(48, y, 547, y + 21), color=L, width=0.6)
        page.insert_text((58, y + 14), "Fee Sum", fontsize=9.2, fontname="hebo", color=D)
        page.insert_text((452, y + 14), f"{d['fee_sum']:,.2f}", fontsize=9.2, fontname="cour", color=D)
        y += 21
    page.draw_rect(pymupdf.Rect(48, y, 547, y + 26), color=B, fill=TINT, width=1.0)
    page.insert_text((58, y + 17), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=11, fontname="hebo", color=B)
    page.insert_text((48, y + 44), f"Amount in Words: {d['words']}", fontsize=9, fontname="tibo", color=B)
    page.draw_line((48, 742), (547, 742), color=L, width=0.7)
    page.insert_text((48, 760), "This is a system-generated e-receipt and does not require a signature.", fontsize=8, fontname="helv", color=M)
    doc.save(str(path)); doc.close()


def _pdf_d_challan(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(30, 30, 565, 800), color=B, width=1.4)
    page.draw_rect(pymupdf.Rect(34, 34, 561, 796), color=D, width=0.5)
    page.insert_textbox(pymupdf.Rect(44, 46, 551, 62), "STUDENT COPY  |  BANK FEE CHALLAN & RECEIPT", fontsize=8.5, fontname="hebo", align=1, color=D)
    page.draw_line((40, 64), (555, 64), color=B, width=0.8)
    page.insert_textbox(pymupdf.Rect(44, 68, 551, 102), d["college"], fontsize=14, fontname="tibo", align=1, color=B)
    page.insert_textbox(pymupdf.Rect(44, 96, 551, 112), d["address"], fontsize=8.2, fontname="tiro", align=1, color=D)
    page.insert_textbox(pymupdf.Rect(44, 108, 551, 122), d["affiliation"], fontsize=7.8, fontname="tiro", align=1, color=M)
    page.draw_line((40, 126), (555, 126), color=B, width=1.2)

    y = 148
    for lbl, val in _fee_meta_rows(d):
        page.insert_text((52, y), lbl, fontsize=9.4, fontname="tibo", color=B)
        page.insert_text((192, y), val, fontsize=9.4, fontname="tiro", color=B)
        page.draw_line((190, y + 3), (540, y + 3), color=L, width=0.4)
        y += 22

    y += 14
    page.draw_rect(pymupdf.Rect(48, y, 547, y + 24), color=B, fill=TINT, width=0.9)
    page.insert_text((58, y + 16), "Head Code", fontsize=8.8, fontname="tibo", color=B)
    page.insert_text((130, y + 16), "Particulars", fontsize=8.8, fontname="tibo", color=B)
    page.insert_text((448, y + 16), "Amount (Rs.)", fontsize=8.8, fontname="tibo", color=B)
    y += 24
    for i, (head, amt) in enumerate(d["items"], 1):
        page.draw_rect(pymupdf.Rect(48, y, 547, y + 23), color=D, width=0.55)
        page.draw_line((120, y), (120, y + 23), color=D, width=0.55)
        page.draw_line((436, y), (436, y + 23), color=D, width=0.55)
        page.insert_text((58, y + 15), f"FEE-{i:02d}", fontsize=8.5, fontname="cour", color=D)
        page.insert_text((130, y + 15), head, fontsize=9.4, fontname="tiro", color=B)
        page.insert_text((452, y + 15), f"{amt:,.2f}", fontsize=9.4, fontname="cour", color=B)
        y += 23
    if d.get("show_fee_sum"):
        page.draw_rect(pymupdf.Rect(48, y, 547, y + 23), color=D, width=0.6)
        page.insert_text((130, y + 15), "Fee Sum", fontsize=9.4, fontname="tibo", color=D)
        page.insert_text((452, y + 15), f"{d['fee_sum']:,.2f}", fontsize=9.4, fontname="cour", color=D)
        y += 23
    page.draw_rect(pymupdf.Rect(48, y, 547, y + 28), color=B, fill=TINT, width=1.1)
    page.insert_text((130, y + 18), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=11.2, fontname="tibo", color=B)
    page.insert_text((48, y + 48), f"In Words: {d['words']}", fontsize=9.2, fontname="tibo", color=B)
    _draw_seal(page, 128, 706, r=35, top="ACCOUNTS", mid="RECEIVED")
    page.draw_line((380, 720), (535, 720), color=B, width=0.8)
    page.insert_text((400, 735), "Authorised Signatory / Cashier", fontsize=8.5, fontname="tiro", color=D)
    page.insert_text((48, 778), "Fees once paid are not refundable. Synthetic sample.", fontsize=7.5, fontname="tiro", color=M)
    doc.save(str(path)); doc.close()


def _pdf_e_register(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=610, height=560)
    page.draw_rect(pymupdf.Rect(22, 22, 588, 538), color=B, width=1.1)
    for dy in range(28, 534, 12):
        page.draw_line((60, dy), (60, dy + 6), color=M, width=0.8)
    page.insert_text((76, 48), d["trust"], fontsize=8, fontname="cour", color=D)
    page.insert_text((76, 65), d["college"].upper(), fontsize=10.8, fontname="cobo", color=B)
    page.insert_text((76, 79), d["address"], fontsize=7.6, fontname="cour", color=D)
    page.draw_line((74, 86), (572, 86), color=B, width=1.0)
    page.draw_line((74, 89), (572, 89), color=B, width=0.4)

    y = 108
    for lbl, val in _fee_meta_rows(d):
        page.insert_text((76, y), f"{lbl:<18} {val}", fontsize=9, fontname="cour", color=B)
        y += 15
    y += 4
    page.insert_text((76, y), "-" * 74, fontsize=8.5, fontname="cour", color=M); y += 15
    for head, amt in d["items"]:
        page.insert_text((76, y), f"{head:<44} {amt:>10,.2f}", fontsize=9, fontname="cour", color=B)
        y += 16
    if d.get("show_fee_sum"):
        page.insert_text((76, y), f"{'Fee Sum':<44} {d['fee_sum']:>10,.2f}", fontsize=9, fontname="cobo", color=D)
        y += 16
    page.draw_line((76, y - 4), (566, y - 4), color=B, width=0.9)
    page.insert_text((76, y + 12), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=10.5, fontname="cobo", color=B)
    page.draw_line((76, y + 19), (566, y + 19), color=B, width=0.9)
    page.insert_text((76, y + 36), f"Fee in Words: {d['words']}", fontsize=8.2, fontname="cour", color=D)
    _draw_seal(page, 132, 492, r=28, top=d["short"], mid="STAMP")
    page.draw_line((410, 498), (560, 498), color=D, width=0.7)
    page.insert_text((428, 511), "Authorized Signatory", fontsize=8, fontname="cour", color=D)
    doc.save(str(path)); doc.close()


def _pdf_f_statement(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_line((44, 46), (551, 46), color=B, width=2.2)
    page.insert_textbox(pymupdf.Rect(44, 52, 551, 70), d["trust"], fontsize=8.5, fontname="hebo", align=1, color=D)
    page.insert_textbox(pymupdf.Rect(44, 66, 551, 98), d["college"], fontsize=14.8, fontname="tibo", align=1, color=B)
    page.insert_textbox(pymupdf.Rect(44, 96, 551, 112), d["address"], fontsize=8.2, fontname="helv", align=1, color=D)
    page.insert_textbox(pymupdf.Rect(44, 110, 551, 126), "OFFICIAL FEE STATEMENT & PAYMENT RECEIPT", fontsize=9, fontname="hebo", align=1, color=B)
    page.draw_line((44, 128), (551, 128), color=B, width=0.9)

    y = 152
    for lbl, val in _fee_meta_rows(d):
        page.insert_text((52, y), lbl, fontsize=9.2, fontname="hebo", color=D)
        page.insert_text((196, y), val, fontsize=9.2, fontname="helv", color=B)
        page.draw_line((44, y + 6), (551, y + 6), color=L, width=0.4)
        y += 22
    y += 18
    page.draw_rect(pymupdf.Rect(44, y, 551, y + 24), color=B, fill=TINT, width=0.9)
    page.insert_text((56, y + 16), "Head Code", fontsize=9, fontname="hebo", color=B)
    page.insert_text((135, y + 16), "Fee Description", fontsize=9, fontname="hebo", color=B)
    page.insert_text((448, y + 16), "Amount (Rs.)", fontsize=9, fontname="hebo", color=B)
    y += 24
    for i, (head, amt) in enumerate(d["items"], 1):
        page.draw_line((44, y + 23), (551, y + 23), color=L, width=0.5)
        page.insert_text((56, y + 15), f"FEE-{i:02d}", fontsize=8.6, fontname="cour", color=D)
        page.insert_text((135, y + 15), head, fontsize=9.5, fontname="helv", color=B)
        page.insert_text((452, y + 15), f"{amt:,.2f}", fontsize=9.5, fontname="cour", color=B)
        y += 23
    if d.get("show_fee_sum"):
        page.draw_line((44, y + 23), (551, y + 23), color=L, width=0.6)
        page.insert_text((135, y + 15), "Fee Sum", fontsize=9.5, fontname="hebo", color=D)
        page.insert_text((452, y + 15), f"{d['fee_sum']:,.2f}", fontsize=9.5, fontname="cour", color=D)
        y += 23
    page.draw_rect(pymupdf.Rect(44, y + 8, 551, y + 38), color=B, fill=TINT, width=1.3)
    page.insert_text((56, y + 27), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=11.8, fontname="tibo", color=B)
    page.insert_text((44, y + 58), f"Amount in Words: {d['words']}", fontsize=9, fontname="tibo", color=B)
    _draw_seal(page, 125, 706, r=34, top="REGISTRAR", mid="VERIFIED")
    page.draw_line((380, 720), (540, 720), color=B, width=0.8)
    page.insert_text((406, 735), "Accounts Officer / Registrar", fontsize=8.5, fontname="hebo", color=D)
    page.draw_line((44, 768), (551, 768), color=B, width=0.7)
    page.insert_text((44, 785), "Accounts Office Copy  |  Synthetic sample.", fontsize=7.5, fontname="helv", color=M)
    doc.save(str(path)); doc.close()


def _pdf_g_hostel(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(30, 30, 565, 804), color=B, width=1.1)
    page.draw_rect(pymupdf.Rect(42, 42, 553, 116), color=B, fill=TINT, width=0.9)
    page.insert_textbox(pymupdf.Rect(50, 48, 545, 64), d["trust"], fontsize=8.2, fontname="hebo", align=1, color=D)
    page.insert_textbox(pymupdf.Rect(50, 62, 545, 92), d["college"], fontsize=13.5, fontname="hebo", align=1, color=B)
    page.insert_textbox(pymupdf.Rect(50, 90, 545, 110), f"{d['address']}  |  {d['affiliation']}", fontsize=7.5, fontname="helv", align=1, color=D)
    page.draw_rect(pymupdf.Rect(42, 124, 553, 146), color=B, width=0.8)
    page.insert_textbox(pymupdf.Rect(50, 128, 545, 144), "SEMESTER FEE DEMAND-CUM-RECEIPT  (STUDENT COPY)", fontsize=9, fontname="hebo", align=1, color=B)

    y = 164
    for lbl, val in _fee_meta_rows(d):
        page.draw_rect(pymupdf.Rect(42, y - 12, 195, y + 8), color=L, fill=TINT, width=0.5)
        page.draw_rect(pymupdf.Rect(195, y - 12, 553, y + 8), color=L, width=0.5)
        page.insert_text((50, y + 2), lbl, fontsize=8.6, fontname="hebo", color=B)
        page.insert_text((205, y + 2), val, fontsize=8.8, fontname="helv", color=B)
        y += 20

    ty = y + 18
    page.draw_rect(pymupdf.Rect(42, ty, 553, ty + 23), color=B, fill=TINT, width=0.9)
    page.insert_text((54, ty + 15), "Head Code", fontsize=9, fontname="hebo", color=B)
    page.insert_text((132, ty + 15), "Fee Description", fontsize=9, fontname="hebo", color=B)
    page.insert_text((450, ty + 15), "Amount (Rs.)", fontsize=9, fontname="hebo", color=B)
    ty += 23
    for i, (head, amt) in enumerate(d["items"], 1):
        page.draw_rect(pymupdf.Rect(42, ty, 553, ty + 22), color=L, width=0.5)
        page.draw_line((122, ty), (122, ty + 22), color=L, width=0.5)
        page.draw_line((440, ty), (440, ty + 22), color=L, width=0.5)
        page.insert_text((54, ty + 15), f"FEE-{i:02d}", fontsize=8.5, fontname="cour", color=D)
        page.insert_text((132, ty + 15), head, fontsize=9, fontname="helv", color=B)
        page.insert_text((458, ty + 15), f"{amt:,.2f}", fontsize=9, fontname="cour", color=B)
        ty += 22
    if d.get("show_fee_sum"):
        page.draw_rect(pymupdf.Rect(42, ty, 553, ty + 22), color=L, width=0.6)
        page.insert_text((132, ty + 15), "Fee Sum", fontsize=9, fontname="hebo", color=D)
        page.insert_text((458, ty + 15), f"{d['fee_sum']:,.2f}", fontsize=9, fontname="cour", color=D)
        ty += 22
    page.draw_rect(pymupdf.Rect(42, ty, 553, ty + 28), color=B, fill=TINT, width=1.1)
    page.insert_text((132, ty + 18), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=11, fontname="hebo", color=B)
    page.insert_text((42, ty + 48), f"Fee in Words: {d['words']}", fontsize=8.8, fontname="tibo", color=B)
    _draw_seal(page, 120, 710, r=33, top="ACCOUNTS", mid="PAID SEAL")
    page.draw_line((388, 725), (538, 725), color=B, width=0.7)
    page.insert_text((422, 740), "Received By (Cashier)", fontsize=8.5, fontname="helv", color=D)
    page.insert_text((42, 784), "Computerized demand-cum-receipt | Synthetic sample.", fontsize=7.5, fontname="helv", color=M)
    doc.save(str(path)); doc.close()


def _pdf_h_exam(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(38, 38, 557, 796), color=B, width=1.5)
    page.draw_rect(pymupdf.Rect(42, 42, 553, 792), color=D, width=0.5)
    page.insert_textbox(pymupdf.Rect(52, 56, 543, 88), d["college"], fontsize=14.2, fontname="tibo", align=1, color=B)
    page.insert_textbox(pymupdf.Rect(52, 84, 543, 102), "OFFICE OF THE CONTROLLER OF EXAMINATIONS & ACCOUNTS", fontsize=8.6, fontname="tibo", align=1, color=D)
    page.insert_textbox(pymupdf.Rect(52, 100, 543, 116), d["address"], fontsize=8, fontname="tiro", align=1, color=M)
    page.draw_line((52, 122), (543, 122), color=B, width=1.2)
    page.insert_textbox(pymupdf.Rect(52, 130, 543, 150), "OFFICIAL EXAMINATION / TUITION FEE SLIP", fontsize=10, fontname="tibo", align=1, color=B)

    y = 170
    for lbl, val in _fee_meta_rows(d):
        page.insert_text((62, y), lbl, fontsize=9.5, fontname="tibo", color=B)
        page.insert_text((205, y), val, fontsize=9.5, fontname="cour", color=B)
        page.insert_text((62, y + 6), "." * 90, fontsize=6.5, fontname="cour", color=L)
        y += 22
    ty = y + 14
    page.insert_text((62, ty), "-" * 72, fontsize=8.8, fontname="cour", color=B); ty += 14
    page.insert_text((62, ty), f"{'Fee Code':<12}{'Fee Description':<40}{'Amount (Rs.)':>14}", fontsize=8.8, fontname="cobo", color=B); ty += 10
    page.insert_text((62, ty), "-" * 72, fontsize=8.8, fontname="cour", color=B); ty += 16
    for i, (head, amt) in enumerate(d["items"], 1):
        page.insert_text((62, ty), f"FEE-{i:02d}      {head:<40}{amt:>12,.2f}", fontsize=8.8, fontname="cour", color=B)
        ty += 19
    if d.get("show_fee_sum"):
        page.insert_text((62, ty), f"            {'Fee Sum':<40}{d['fee_sum']:>12,.2f}", fontsize=8.8, fontname="cobo", color=D)
        ty += 19
    page.insert_text((62, ty - 2), "-" * 72, fontsize=8.8, fontname="cour", color=B); ty += 16
    page.insert_text((62, ty), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=11.5, fontname="tibo", color=B)
    page.draw_line((62, ty + 8), (532, ty + 8), color=B, width=1.2)
    page.insert_text((62, ty + 30), f"Amount in Words: {d['words']}", fontsize=9, fontname="tibo", color=B)
    _draw_seal(page, 134, 690, r=35, top="EXAM CELL", mid="APPROVED")
    page.draw_line((376, 704), (532, 704), color=B, width=0.8)
    page.insert_text((394, 720), "Controller / Accounts Officer", fontsize=8.5, fontname="tiro", color=D)
    page.insert_text((62, 768), "Keep this slip safe for hall ticket / verification. Synthetic sample.", fontsize=7.6, fontname="tiro", color=M)
    doc.save(str(path)); doc.close()


def _pdf_i_autonomous(path: Path, d: dict[str, Any]) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.draw_rect(pymupdf.Rect(0, 0, 595, 14), color=B, fill=B)
    page.draw_rect(pymupdf.Rect(44, 34, 96, 78), color=B, width=1.2)
    page.insert_text((50, 62), d["short"][:3], fontsize=14, fontname="hebo", color=B)
    page.insert_text((106, 52), d["college"], fontsize=12.5, fontname="hebo", color=B)
    page.insert_text((106, 66), d["address"], fontsize=8, fontname="helv", color=D)
    page.insert_text((106, 78), d["affiliation"], fontsize=7.6, fontname="helv", color=M)
    page.draw_line((44, 92), (551, 92), color=B, width=1.0)
    page.insert_text((44, 118), "FEE ACKNOWLEDGEMENT RECEIPT", fontsize=11, fontname="hebo", color=B)
    page.draw_rect(pymupdf.Rect(450, 102, 551, 124), color=B, fill=TINT, width=0.8)
    page.insert_text((466, 117), "OFFICE COPY", fontsize=8.2, fontname="hebo", color=B)

    y = 148
    for lbl, val in _fee_meta_rows(d):
        page.insert_text((48, y), lbl, fontsize=9, fontname="hebo", color=D)
        page.insert_text((190, y), val, fontsize=9.2, fontname="helv", color=B)
        page.draw_line((44, y + 6), (551, y + 6), color=L, width=0.45)
        y += 22
    ty = y + 18
    page.draw_rect(pymupdf.Rect(44, ty, 551, ty + 24), color=B, fill=B)
    page.insert_text((56, ty + 16), "Head Code", fontsize=9, fontname="hebo", color=(1, 1, 1))
    page.insert_text((134, ty + 16), "Fee Description", fontsize=9, fontname="hebo", color=(1, 1, 1))
    page.insert_text((448, ty + 16), "Amount (Rs.)", fontsize=9, fontname="hebo", color=(1, 1, 1))
    ty += 24
    for i, (head, amt) in enumerate(d["items"], 1):
        bg = TINT if i % 2 == 0 else (1, 1, 1)
        page.draw_rect(pymupdf.Rect(44, ty, 551, ty + 23), color=L, fill=bg, width=0.45)
        page.insert_text((56, ty + 15), f"FEE-{i:02d}", fontsize=8.6, fontname="cour", color=D)
        page.insert_text((134, ty + 15), head, fontsize=9.2, fontname="helv", color=B)
        page.insert_text((456, ty + 15), f"{amt:,.2f}", fontsize=9.2, fontname="cour", color=B)
        ty += 23
    if d.get("show_fee_sum"):
        page.draw_rect(pymupdf.Rect(44, ty, 551, ty + 23), color=L, width=0.6)
        page.insert_text((134, ty + 15), "Fee Sum", fontsize=9.2, fontname="hebo", color=D)
        page.insert_text((456, ty + 15), f"{d['fee_sum']:,.2f}", fontsize=9.2, fontname="cour", color=D)
        ty += 23
    page.draw_rect(pymupdf.Rect(44, ty + 4, 551, ty + 34), color=B, width=1.4)
    page.insert_text((56, ty + 23), f"Grand Total: Rs. {d['total']:,.2f}", fontsize=11.5, fontname="hebo", color=B)
    page.insert_text((44, ty + 54), f"Amount in Words: {d['words']}", fontsize=8.8, fontname="tibo", color=B)
    _draw_seal(page, 122, 704, r=32, top="AUTONOMOUS", mid="VERIFIED")
    page.draw_line((388, 720), (542, 720), color=B, width=0.8)
    page.insert_text((412, 735), "Authorized Signatory", fontsize=8.5, fontname="hebo", color=D)
    page.draw_line((44, 772), (551, 772), color=L, width=0.6)
    page.insert_text((44, 790), "System-generated acknowledgement receipt | Synthetic sample.", fontsize=7.5, fontname="helv", color=M)
    doc.save(str(path)); doc.close()


PDF_LAYOUTS = [
    ("layout_0_accounts", _pdf_0_accounts),
    ("layout_a_erp", _pdf_a_erp),
    ("layout_b_institute", _pdf_b_institute_half),
    ("layout_c_portal", _pdf_c_portal),
    ("layout_d_challan", _pdf_d_challan),
    ("layout_e_register", _pdf_e_register),
    ("layout_f_statement", _pdf_f_statement),
    ("layout_g_hostel", _pdf_g_hostel),
    ("layout_h_exam", _pdf_h_exam),
    ("layout_i_autonomous", _pdf_i_autonomous),
]


# ---------------------------------------------------------------------------
# 10 Official B&W Retail Receipt PNG Layouts (reference + optional POS fields)
# ---------------------------------------------------------------------------
def _save_png(doc: pymupdf.Document, path: Path, dpi: int = 160) -> None:
    doc[0].get_pixmap(dpi=dpi).save(str(path))
    doc.close()


def _st_line(d: dict[str, Any]) -> str | None:
    parts = []
    if d.get("server"):
        parts.append(f"Server: {d['server']}")
    if d.get("table"):
        parts.append(f"Table: {d['table']}")
    return "   ".join(parts) if parts else None


def _render_retail_variant(path: Path, d: dict[str, Any], style_idx: int) -> None:
    """Render one of 10 official monochrome retail POS layouts with optional fields."""
    n_items = len(d["items"])
    st_text = _st_line(d)
    extra_summary = sum(18 for k in ("discount", "tax", "gratuity") if d.get(k) is not None)
    widths = [340, 340, 350, 420, 360, 340, 380, 400, 340, 365]
    w = widths[style_idx]
    h = (
        280
        + n_items * 24
        + extra_summary
        + (18 if st_text else 0)
        + (16 if d.get("phone") else 0)
        + (16 if d.get("tax_id") else 0)
        + (16 if d.get("bill_no") else 0)
    )

    doc = pymupdf.open()
    p = doc.new_page(width=w, height=h)
    p.draw_rect(pymupdf.Rect(0, 0, w, h), fill=(1, 1, 1), color=(1, 1, 1))

    y = 20
    if style_idx in (3, 7):  # Boxed cash memo
        p.draw_rect(pymupdf.Rect(14, 14, w - 14, h - 14), color=B, width=1.0)
        p.draw_rect(pymupdf.Rect(14, 14, w - 14, 82), fill=TINT, color=B, width=0.8)
        title = "RETAIL CASH MEMO / TAX INVOICE" if style_idx == 3 else "CASH MEMO / RETAIL RECEIPT"
        p.insert_textbox(pymupdf.Rect(20, 20, w - 20, 36), title, fontsize=8, fontname="hebo", align=1, color=D)
        p.insert_textbox(pymupdf.Rect(20, 34, w - 20, 62), d["store_name"], fontsize=12.5, fontname="hebo", align=1, color=B)
        p.insert_textbox(pymupdf.Rect(20, 60, w - 20, 76), d["address"], fontsize=7.6, fontname="helv", align=1, color=D)
        y = 94
    elif style_idx == 4:  # Double-bordered serif boutique check
        p.draw_rect(pymupdf.Rect(12, 12, w - 12, h - 12), color=B, width=1.1)
        p.draw_rect(pymupdf.Rect(16, 16, w - 16, h - 16), color=D, width=0.4)
        p.insert_textbox(pymupdf.Rect(24, 24, w - 24, 54), d["store_name"], fontsize=12.5, fontname="tibo", align=1, color=B)
        p.insert_textbox(pymupdf.Rect(24, 50, w - 24, 66), d["address"], fontsize=8, fontname="tiro", align=1, color=D)
        y = 74
    elif style_idx == 9:  # Inverted black top strip
        p.draw_rect(pymupdf.Rect(0, 0, w, 22), fill=B, color=B)
        p.insert_textbox(pymupdf.Rect(12, 4, w - 12, 20), "TAX INVOICE  |  ORIGINAL FOR RECIPIENT", fontsize=7.5, fontname="hebo", align=1, color=(1, 1, 1))
        p.insert_text((22, 48), d["store_name"], fontsize=13, fontname="hebo", color=B)
        p.insert_text((22, 64), d["address"], fontsize=8, fontname="helv", color=D)
        y = 78
    elif style_idx == 8:  # Star-border thermal monospace
        p.insert_textbox(pymupdf.Rect(14, 14, w - 14, 30), "* * * * * * * * * * * * * * *", fontsize=8.5, fontname="cour", align=1, color=B)
        p.insert_textbox(pymupdf.Rect(14, 26, w - 14, 54), d["store_name"], fontsize=12, fontname="cobo", align=1, color=B)
        p.insert_textbox(pymupdf.Rect(14, 52, w - 14, 68), d["address"], fontsize=7.8, fontname="cour", align=1, color=D)
        p.insert_textbox(pymupdf.Rect(14, 64, w - 14, 80), "* * * * * * * * * * * * * * *", fontsize=8.5, fontname="cour", align=1, color=B)
        y = 90
    elif style_idx == 2:  # Cafe invoice header
        p.insert_textbox(pymupdf.Rect(14, 14, w - 14, 32), "TAX INVOICE", fontsize=8.2, fontname="hebo", align=1, color=B)
        p.insert_textbox(pymupdf.Rect(14, 28, w - 14, 56), d["store_name"], fontsize=12.5, fontname="hebo", align=1, color=B)
        p.insert_textbox(pymupdf.Rect(14, 52, w - 14, 68), d["address"], fontsize=8, fontname="helv", align=1, color=D)
        y = 78
    else:  # Styles 0, 1, 5, 6
        fn_title = "cobo" if style_idx in (0, 5) else ("tibo" if style_idx == 1 else "hebo")
        fn_body = "cour" if style_idx in (0, 5) else ("tiro" if style_idx == 1 else "helv")
        p.insert_textbox(pymupdf.Rect(14, 16, w - 14, 46), d["store_name"], fontsize=12, fontname=fn_title, align=1, color=B)
        p.insert_textbox(pymupdf.Rect(14, 44, w - 14, 60), d["address"], fontsize=7.8, fontname=fn_body, align=1, color=D)
        y = 68

    if d.get("phone"):
        p.insert_textbox(pymupdf.Rect(18, y - 4, w - 18, y + 12), f"Tel: {d['phone']}", fontsize=7.8, fontname="helv", align=1, color=D)
        y += 14
    if d.get("tax_id"):
        tax_lbl = "GSTIN" if style_idx in (2, 3, 6, 7, 8, 9) else ("VAT No" if style_idx == 0 else "Sales Tax #")
        p.insert_textbox(pymupdf.Rect(18, y - 4, w - 18, y + 12), f"{tax_lbl}: {d['tax_id']}", fontsize=7.5, fontname="cour", align=1, color=D)
        y += 14

    p.draw_line((20, y), (w - 20, y), color=B, width=0.9)
    y += 14
    dt_line = f"Date: {d['date']}   Time: {d['time']}" if d.get("time") else f"Date: {d['date']}"
    p.insert_text((22, y), dt_line, fontsize=8, fontname="cour", color=B); y += 14
    if d.get("bill_no"):
        p.insert_text((22, y), f"Bill No: {d['bill_no']}", fontsize=8, fontname="cour", color=D); y += 14
    if st_text:
        p.insert_text((22, y), st_text, fontsize=8.2, fontname="helv", color=B); y += 14

    # Table header
    p.draw_line((20, y - 4), (w - 20, y - 4), color=B, width=0.7)
    if style_idx in (3, 6, 7):
        p.draw_rect(pymupdf.Rect(20, y - 3, w - 20, y + 15), fill=TINT, color=L, width=0.5)
    p.insert_text((24, y + 9), "Item", fontsize=8.2, fontname="hebo", color=B)
    p.insert_text((w - 110, y + 9), "Qty", fontsize=8.2, fontname="hebo", color=B)
    p.insert_text((w - 72, y + 9), "Amount", fontsize=8.2, fontname="hebo", color=B)
    y += 20
    p.draw_line((20, y - 4), (w - 20, y - 4), color=L, width=0.6)

    item_font = "cour" if style_idx in (0, 5, 8) else ("tiro" if style_idx == 4 else "helv")
    for name, price in d["items"]:
        p.insert_text((24, y + 8), f"1 {name}", fontsize=8.8, fontname=item_font, color=B)
        p.insert_text((w - 104, y + 8), "1", fontsize=8.5, fontname="cour", color=B)
        p.insert_text((w - 76, y + 8), f"{price:>6.2f}", fontsize=8.8, fontname="cour", color=B)
        if style_idx in (3, 6, 7, 9):
            p.draw_line((22, y + 13), (w - 22, y + 13), color=L, width=0.35)
        y += 22

    # Summary totals (only present fields from the spec)
    p.draw_line((20, y), (w - 20, y), color=B, width=0.8)
    y += 16
    p.insert_text((24, y), "Subtotal", fontsize=9.2, fontname="helv", color=D)
    p.insert_text((w - 86, y), f"{d['subtotal']:>7.2f}", fontsize=9.2, fontname="cour", color=B)
    y += 18
    if d.get("discount") is not None:
        p.insert_text((24, y), "Discount", fontsize=9.2, fontname="helv", color=D)
        p.insert_text((w - 92, y), f"-{d['discount']:>7.2f}", fontsize=9.2, fontname="cour", color=B)
        y += 18
    if d.get("tax") is not None:
        p.insert_text((24, y), "Tax", fontsize=9.2, fontname="helv", color=D)
        p.insert_text((w - 86, y), f"{d['tax']:>7.2f}", fontsize=9.2, fontname="cour", color=B)
        y += 18
    if d.get("gratuity") is not None:
        p.insert_text((24, y), "Gratuity", fontsize=9.2, fontname="helv", color=D)
        p.insert_text((w - 86, y), f"{d['gratuity']:>7.2f}", fontsize=9.2, fontname="cour", color=B)
        y += 18

    if style_idx in (2, 3, 6, 7, 8, 9):
        p.draw_rect(pymupdf.Rect(20, y - 11, w - 20, y + 17), fill=TINT, color=B, width=1.0)
        p.insert_text((28, y + 8), "TOTAL", fontsize=11.5, fontname="hebo", color=B)
        p.insert_text((w - 94, y + 8), f"{d['total']:>8.2f}", fontsize=11.5, fontname="cobo", color=B)
        y += 34
    else:
        p.draw_line((20, y - 10), (w - 20, y - 10), color=B, width=1.1)
        p.insert_text((24, y + 8), "TOTAL", fontsize=11.5, fontname="hebo", color=B)
        p.insert_text((w - 94, y + 8), f"{d['total']:>8.2f}", fontsize=11.5, fontname="cobo", color=B)
        p.draw_line((20, y + 14), (w - 20, y + 14), color=B, width=0.5)
        y += 32

    footer_msg = [
        "Thank You - Please Visit Again",
        "Printed from POS Terminal",
        "Thank you for visiting!",
        "E. & O.E. Goods once sold not returnable.",
        "Thank you!",
        "Thank you! Have a great day!",
        "Duplicate Copy - Thank you!",
        "E. & O.E. | Thank you!",
        "No Exchange / No Return",
        "Returns accepted within 7 days.",
    ][style_idx]
    p.insert_textbox(pymupdf.Rect(18, y, w - 18, y + 22), footer_msg, fontsize=7.6, fontname="helv", align=1, color=M)
    _save_png(doc, path)


RETAIL_LAYOUT_NAMES = [
    "retail_0_table_statement",
    "retail_1_diner_pos",
    "retail_2_cafe_gst",
    "retail_3_supermarket_memo",
    "retail_4_boutique_check",
    "retail_5_qsr_ticket",
    "retail_6_bistro_slip",
    "retail_7_pharmacy_memo",
    "retail_8_bakery_thermal",
    "retail_9_department_invoice",
]


def generate_batch(
    out_dir: Path = DEFAULT_OUT,
    *,
    pdf_count: int = 300,
    img_count: int = 200,
    seed: int = 2027,
    manifest_out: Path = DEFAULT_MANIFEST,
    clean: bool = True,
) -> dict[str, Any]:
    if clean and out_dir.exists():
        for child in out_dir.iterdir():
            if child.is_file():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    pdf_wrong = 10 if pdf_count == 300 else max(0, round(pdf_count * 10 / 300))
    pdf_missing_stu = 5 if pdf_count == 300 else max(0, round(pdf_count * 5 / 300))
    pdf_dups = 10 if pdf_count == 300 else max(0, round(pdf_count * 10 / 300))
    pdf_corrupt = 5 if pdf_count == 300 else max(0, round(pdf_count * 5 / 300))
    pdf_valid = pdf_count - (pdf_wrong + pdf_missing_stu + pdf_dups + pdf_corrupt)

    img_wrong = 12 if img_count == 200 else max(0, round(img_count * 12 / 200))
    img_dups = 7 if img_count == 200 else max(0, round(img_count * 7 / 200))
    img_corrupt = 3 if img_count == 200 else max(0, round(img_count * 3 / 200))
    img_valid = img_count - (img_wrong + img_dups + img_corrupt)

    records: list[dict[str, Any]] = []
    valid_pdf_paths: list[Path] = []
    valid_img_paths: list[Path] = []

    pdf_kinds = (
        ["valid"] * pdf_valid
        + ["wrong_total"] * pdf_wrong
        + ["missing_student_name"] * pdf_missing_stu
        + ["duplicate"] * pdf_dups
        + ["corrupted"] * pdf_corrupt
    )
    rng.shuffle(pdf_kinds)
    for i, kind in enumerate(pdf_kinds, start=1):
        fname = f"fee_{i:03d}.pdf"
        fpath = out_dir / fname
        layout_name, layout_fn = PDF_LAYOUTS[(i - 1) % len(PDF_LAYOUTS)]
        if kind == "duplicate" and not valid_pdf_paths:
            kind = "valid"
        if kind == "valid":
            d, fields = make_fee_data(rng, i)
            layout_fn(fpath, d)
            valid_pdf_paths.append(fpath)
            records.append({"file": fname, "type": "pdf", "layout": layout_name, "kind": kind, "fields": fields})
        elif kind == "wrong_total":
            d, fields = make_fee_data(rng, i, wrong_total=True)
            layout_fn(fpath, d)
            records.append({"file": fname, "type": "pdf", "layout": layout_name, "kind": kind, "fields": fields})
        elif kind == "missing_student_name":
            d, fields = make_fee_data(rng, i, omit_student=True)
            layout_fn(fpath, d)
            records.append({"file": fname, "type": "pdf", "layout": layout_name, "kind": kind, "fields": fields})
        elif kind == "duplicate":
            src = rng.choice(valid_pdf_paths)
            shutil.copyfile(src, fpath)
            records.append({"file": fname, "type": "pdf", "layout": "copy", "kind": "duplicate", "duplicate_of": src.name})
        else:
            if i % 2 == 0:
                fpath.write_bytes(b"")
                reason = "empty_file"
            else:
                fpath.write_bytes(b"CORRUPTED_PDF_HEADER_INVALID_BYTES_" + str(i).encode())
                reason = "invalid_pdf_signature"
            records.append({"file": fname, "type": "pdf", "layout": "corrupted", "kind": "corrupted", "reason": reason})

    img_kinds = (
        ["valid"] * img_valid
        + ["wrong_total"] * img_wrong
        + ["duplicate"] * img_dups
        + ["corrupted"] * img_corrupt
    )
    rng.shuffle(img_kinds)
    for i, kind in enumerate(img_kinds, start=1):
        fname = f"retail_{i:03d}.png"
        fpath = out_dir / fname
        sidx = (i - 1) % len(RETAIL_LAYOUT_NAMES)
        layout_name = RETAIL_LAYOUT_NAMES[sidx]
        if kind == "duplicate" and not valid_img_paths:
            kind = "valid"
        if kind == "valid":
            d, fields = make_retail_data(rng, i)
            _render_retail_variant(fpath, d, sidx)
            valid_img_paths.append(fpath)
            records.append({"file": fname, "type": "png", "layout": layout_name, "kind": kind, "fields": fields})
        elif kind == "wrong_total":
            d, fields = make_retail_data(rng, i, wrong_total=True)
            _render_retail_variant(fpath, d, sidx)
            records.append({"file": fname, "type": "png", "layout": layout_name, "kind": kind, "fields": fields})
        elif kind == "duplicate":
            src = rng.choice(valid_img_paths)
            shutil.copyfile(src, fpath)
            records.append({"file": fname, "type": "png", "layout": "copy", "kind": "duplicate", "duplicate_of": src.name})
        else:
            if i % 2 == 0:
                fpath.write_bytes(b"")
                reason = "empty_file"
            else:
                fpath.write_bytes(b"NOT_A_VALID_PNG_CORRUPTED_BYTES_" + str(i).encode())
                reason = "invalid_image_bytes"
            records.append({"file": fname, "type": "png", "layout": "corrupted", "kind": "corrupted", "reason": reason})

    summary = {
        "out_dir": str(out_dir),
        "seed": seed,
        "total_files": len(records),
        "pdf_count": sum(1 for r in records if r["type"] == "pdf"),
        "img_count": sum(1 for r in records if r["type"] == "png"),
        "by_kind": {
            "pdf": {k: sum(1 for r in records if r["type"] == "pdf" and r["kind"] == k)
                    for k in ("valid", "wrong_total", "missing_student_name", "duplicate", "corrupted")},
            "png": {k: sum(1 for r in records if r["type"] == "png" and r["kind"] == k)
                    for k in ("valid", "wrong_total", "duplicate", "corrupted")},
        },
        "files": records,
    }
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fictional B&W batch documents (default: 300 PDF + 200 PNG).")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output folder (default: dataset/batch_500)")
    parser.add_argument("--pdf-count", type=int, default=300, help="Number of fee receipt PDFs (default: 300)")
    parser.add_argument("--img-count", type=int, default=200, help="Number of retail receipt PNGs (default: 200)")
    parser.add_argument("--seed", type=int, default=2027, help="Random seed for reproducibility")
    parser.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST, help="Where to save manifest JSON")
    parser.add_argument("--no-clean", action="store_true", help="Do not wipe output folder before generating")
    args = parser.parse_args()

    summary = generate_batch(
        args.out,
        pdf_count=args.pdf_count,
        img_count=args.img_count,
        seed=args.seed,
        manifest_out=args.manifest_out,
        clean=not args.no_clean,
    )
    print(f"Generated {summary['total_files']} files ({summary['pdf_count']} PDFs + {summary['img_count']} PNGs) in {args.out}")
    print("PDF breakdown:", summary["by_kind"]["pdf"])
    print("PNG breakdown:", summary["by_kind"]["png"])
    print(f"Manifest saved to {args.manifest_out}")


if __name__ == "__main__":
    main()
