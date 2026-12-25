# Receipt OCR & Extraction Engine (Genesis 2.0, Week 1)

A reproducible pipeline that converts receipt photos into structured JSON:

```text
Raw Image -> Adaptive OpenCV Cleaning -> Fast Auto-Deskew -> RapidOCR -> Field & Item Extraction -> Math Check -> JSON
```

**Extracted fields:** `store_name`, `store_address`, `phone`, `date`, `time`, `server`, `table`, `subtotal`, `tax`, `total`, `items` (`quantity`, `name`, `price`), plus per-field `field_confidence`, `evidence` (source OCR line), and `math_check`.

## Setup & Run

```powershell
# 1. Create and activate a virtual environment (Python 3.12+ / verified on 3.14)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Launch and run the notebook
jupyter notebook main.ipynb
```

Keep `dataset/test/` and `labels/test_labels.json` next to `main.ipynb`.
- Raw images stay untouched in `dataset/test/` (`test_01`–`test_46`).
- `labels/test_labels.json` currently covers **45** labeled images (`test_01`–`test_45`). `test_46.jpeg` is intentionally unlabelled and can be used as an **unseen demo sample** during the weekly review.
- `outputs/test_predictions.json` is generated automatically when you run Section 5.
- Note: `server` and `table` are extracted and counted in `*_found`, and will be scored automatically once added to `labels/test_labels.json`.

## Buddy Checks

1. Clone the repo and follow **Setup & Run** in a fresh `.venv` without errors.
2. Run all cells in `main.ipynb` top-to-bottom and confirm `outputs/test_predictions.json` is generated.
3. Verify `Baseline (Raw)` vs `OpenCV Preprocessed` scores print using the same 45 labeled receipts.
4. Confirm Section 6 handles **missing**, **unsupported**, **empty (0-byte)**, and **corrupted** inputs without crashing.
5. Hand-check a few receipts in `labels/test_labels.json` (especially `test_09`, `test_17`, `test_23` which are rotated ~90° in the raw photo) and note any math edge cases (extra tax, service charge, tax-inclusive).
