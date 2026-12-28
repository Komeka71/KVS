# Nebula — Week 2 Intelligence & Verification Engine (Genesis 2.0)

Modular, concurrent, streaming extraction and verification engine supporting **receipt images** and **PDF documents** (digital embedded text + OCR fallback for scanned pages).

## Architecture

```text
src/nebula/
├── schemas.py                 # Shared TextLine, DocumentChunk, ExtractionPass models
├── preprocess.py              # Adaptive OpenCV preprocessing & quality metrics
├── ocr.py                     # Thread-safe RapidOCR wrapper, auto-rotation & row grouping
├── rules.py                   # Receipt & PDF notice extractors (explicit null_reasons)
├── confidence.py              # Measurable per-field confidence scoring
├── validation.py              # Independent schema, math & logical validation engine
├── conflicts.py               # Cross-attempt (raw vs adaptive) & validation conflict detector
├── extractors/
│   ├── base.py                # BaseExtractor interface (plug in audio/DOCX/CSV later)
│   ├── image_extractor.py     # Receipt image handler
│   ├── pdf_extractor.py       # Chunked PDF handler (embedded text + concurrent OCR fallback)
│   └── __init__.py            # Dynamic extension registry
├── pipeline.py                # Concurrent ThreadPoolExecutor + streaming JSONL generator
└── evaluate.py                # Baseline (raw) vs Adaptive evaluation + high-conf error report
run.py                         # Executable CLI entry point
tests/                         # Repeatable pytest suite
```

## Setup & Run

```powershell
pip install -r requirements.txt

# Stream-process all images + PDFs in dataset/test and compare Raw vs Adaptive
py -3.14 run.py --input dataset/test --labels labels/test_labels.json --compare-raw

# Process a single file (image or PDF)
py -3.14 run.py --input "dataset/test/test_17.jpeg"

# Run automated tests
py -3.14 -m pytest -v
```

Outputs are streamed live to `outputs/results_stream.jsonl` and saved as `outputs/enriched_results.json` + `outputs/evaluation_report.json`.

## Confidence Formula (`confidence.py`)

For every non-null extracted field:

```text
confidence = round(
    0.40 * source_ocr_score       # RapidOCR line confidence (1.0 for embedded PDF text)
  + 0.25 * format_match_score     # Regex / type check for dates, money, phones, emails, IDs, names
  + 0.20 * multi_pass_agreement   # Agreement between adaptive & raw extraction passes
  + 0.15 * input_quality_score,   # Contrast, lighting evenness, resolution & sharpness
    3
)
```

Every output record now includes both `confidence` (float map) and `confidence_breakdown` (Pydantic `ConfidenceBreakdown` per field showing `source_ocr`, `format_match`, `multi_pass_agreement`, `input_quality`, `final_score`, `is_uncertain`, and plain-English `reason`).

Fields below `0.72` are listed in `uncertain_fields`. Confidence is **never** proof of correctness — validation runs independently and can still return `FAILED` on a high-confidence output.

## Week 2 PDF Fee Receipt Support (`dataset/fee/`, 24 PDFs)

- **Backend flexibility:** `pdf_extractor.py` uses `pymupdf` when installed and automatically falls back to `pypdf` (coordinate-sorted text lines for digital PDFs + embedded image extraction + `RapidOCR` fallback for scanned PDFs).
- **Auto-routing:** Automatically separates `fee_receipt` PDFs from college `notice` PDFs (`24/24` fee receipts and `18/18` existing notices routed accurately).
- **Pydantic v2 schemas (`schemas.py`):** Added `FeeItem`, `FeeReceiptFields`, `PDFNoticeFields`, and `ConfidenceBreakdown`.
- **Independent fee validation (`validation.py`):** Checks required fields, non-negative/non-zero amounts, `total_matches_fee_sum`, `gross_matches_total_plus_charges`, future dates, and phone/email format.
- **Cross-document conflicts (`conflicts.py`):** Added `detect_cross_document_conflicts()` alongside `validation_rule` and `cross_attempt` conflict detection.
- **Verified results on 24 fee PDFs (`labels/fee_labels.json`, `outputs/fee_evaluation_report.json`):**
  - Overall accuracy (6 key fields): **95.8% (`138/144`)** — `receipt_no` **24/24**, `date` **24/24**, `student_name` **23/24**, `roll_number` **23/24**, `college_name` **22/24**, `total_amount` **22/24**.
  - Math check (`total == sum(fee_items)`): **19/24 `ok`**, **4/24 `mismatch`**, **1/24 `incomplete`**.
  - Validation status: **19 `PASSED`**, **1 `WARNING`**, **4 `FAILED`**.
  - High-confidence errors: **2** (both on `fee_4.pdf`, where a stamp partially obscured the total — read as `2185.0` vs fee sum `21,852.00` — and independent validation **caught it** with `status=FAILED`, `total_matches_fee_sum`).
  - Known limitation: `fee_14.pdf` has an interleaved two-column PDF text stream (`Student Name Tuition Fee Prachi Shah $16,156.09`), accounting for the 4 missing fields.
  - Note on Python environments: `pypdf` and `rapidocr-onnxruntime` are installed in the user Python (`C:\Users\SHREE\AppData\Local\Python\bin\python.exe`), while `pytest` is installed in `.venv\Scripts\python.exe`.

## Validation Rules (`validation.py`)

- **Schema & type:** Flags missing `store_name` / `total`; rejects non-numeric or negative money values.
- **Mathematical:** `subtotal + tax - discount == total` (±0.05 tolerance), detects `tax_inclusive` and `service_charge_present`, rejects `total < subtotal` (no discount), flags `tax > 40% of subtotal`, checks `item_sum vs subtotal`.
- **Logical:** Rejects future dates (> current year + 1), flags unusual phone digit counts.
- **Cross-attempt conflicts (`conflicts.py`):** Preserves both `adaptive` and `raw` values with source evidence when passes disagree.

## Adding a New Input Type (e.g., Audio in Week 3)

1. Subclass `BaseExtractor` in `src/nebula/extractors/audio_extractor.py`.
2. Call `register_extractor(AudioExtractor())` in `src/nebula/extractors/__init__.py`.
3. `pipeline.py` and `run.py` pick it up automatically — zero pipeline rewrites.