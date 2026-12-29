# KVS / Nebula — Intelligence & Verification Engine (Genesis 2.0)

Modular, concurrent, streaming extraction and verification engine supporting **receipt images** and **fee receipt PDFs** (embedded text fast path + adaptive OCR fallback with rotation detection for scanned pages).

## Architecture

```text
src/nebula/
├── schemas.py                 # Shared Pydantic v2 models (TextLine, FeeReceiptFields, ConfidenceBreakdown)
├── preprocess.py              # Adaptive OpenCV preprocessing & quality metrics (max_dim=2200 cap)
├── ocr.py                     # Thread-safe RapidOCR wrapper, layout-aware auto-rotation & row grouping
├── rules.py                   # Receipt & fee receipt extractors (explicit null_reasons, multi-table support)
├── confidence.py              # Measurable per-field confidence scoring
├── validation.py              # Independent schema, math & logical validation engine
├── conflicts.py               # Cross-attempt (raw vs adaptive) & exact-ID conflict detector
├── extractors/
│   ├── base.py                # BaseExtractor interface (plug in audio/DOCX/CSV later)
│   ├── image_extractor.py     # Receipt image handler
│   ├── pdf_extractor.py       # Chunked PDF handler (embedded text + multi-table + OCR fallback)
│   └── __init__.py            # Dynamic extension registry
├── pipeline.py                # Concurrent ThreadPoolExecutor + streaming JSONL generator
└── evaluate.py                # Baseline (raw) vs Adaptive evaluation + high-confidence error report
app.py                         # Flask web app (KVS UI, live preview, raw vs preprocessed boxes, /model)
run.py                         # Executable CLI entry point
tests/                         # Repeatable pytest suite (61 passed, 2 skipped)
```

Every PDF is routed directly to the `fee_receipt` extractor (notice classification/routing has been removed). Multi-table stacked PDFs are supported with `Grand Total` priority.

## Setup & Run

```powershell
# Install dependencies (Python 3.14)
py -3.14 -m pip install -r requirements.txt

# Stream-process all images + PDFs in dataset/test and compare Raw vs Adaptive
py -3.14 run.py --input dataset/test --labels labels/test_labels.json --compare-raw

# Process a single file (image or PDF)
py -3.14 run.py --input "dataset/test/img/test_17.jpeg"

# Run the automated test suite
py -3.14 -m pytest -v
```

Outputs are streamed live to `outputs/results_stream.jsonl` and saved as `outputs/enriched_results.json` and `outputs/evaluation_report.json`.

### Run the Web App

```powershell
cd nebula
py -3.14 app.py
# Open http://127.0.0.1:5000
# Metrics, pipeline & architecture view: http://127.0.0.1:5000/model (alias: /metrics)
```

Web app features:
- Instant preview on uploaded or sample images and PDFs.
- Side-by-side **raw vs preprocessed** images with OCR bounding boxes (zero extra OCR calls; base64 stripped from downloaded JSON).
- **Model** tab (`/model`, alias `/metrics`) showing the 6-stage pipeline, core modules, tech stack, confidence formula, per-field accuracy bars, validation status distribution, confidence calibration, raw-vs-adaptive lift, timing table, and high-confidence errors.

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

Fields below `0.72` are marked in `uncertain_fields`. Missing fields are returned as `null` with an explicit reason in `null_reasons` (never invented). Confidence is **not** proof of correctness — validation runs independently and can still return `FAILED` on a high-confidence output.

## Validation Rules (`validation.py`)

### Store receipts (`validate_receipt`)
- **Schema & type:** Flags missing `store_name` / `total`; rejects non-numeric or negative money values.
- **Mathematical:** `subtotal + tax + gratuity - discount == total` (±0.05 tolerance), detects `tax_inclusive` and `service_charge_present`, rejects `total < subtotal` (with no discount), flags `tax > 40%` of subtotal, checks `item_sum` vs `subtotal` (±0.50 tolerance).
- **Logical:** Rejects future dates (`> current year + 1`); flags unusual phone digit counts (outside 7–13 digits).

### Fee receipt PDFs (`validate_fee_receipt`)
- **Schema & type:** Flags missing `college_name`, `student_name`, `total_amount`, `receipt_no`; rejects non-numeric, boolean, negative, or zero `total_amount` / fee item amounts.
- **Mathematical:** `total_matches_fee_sum` checks `sum(fee_items) == total_amount` (±1.00 tolerance); reports `ok`, `mismatch`, or `incomplete`.
- **Logical:** Rejects future dates (`> current year + 1`).

### Cross-attempt conflict detection (`conflicts.py`)
- Compares `adaptive` vs `raw` extraction passes and preserves both values with source evidence.
- Uses **exact matching** for IDs, dates, times, phones, and `academic_year` so single-character differences (e.g., `2026-A14` vs `2026-A74`) are always flagged.

## Current Dataset & Verified Results (71 Labelled Samples)

Datasets:
- `dataset/test/img/` — **45** receipt images (`labels/test_labels.json`)
- `dataset/test/pdf/` — **26** single-page scanned fee receipt PDFs (`labels/fee_labels.json`)

| Dataset | Adaptive Accuracy | Raw Baseline | Validation | Avg Confidence | High-Conf Errors |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Receipt images (45) | **94.9% (`470/495`)**, items **86.7% (`195/225`)** | 83.6% (`414/495`), items 60.9% (`137/225`) | `36 PASSED / 9 WARNING / 0 FAILED` | `0.878` | `4` (was `23` raw) |
| Fee receipt PDFs (26) | **93.8% (`244/260`)** | — | `19 PASSED / 3 WARNING / 4 FAILED` | `0.852` | `4` (all 4 caught as `FAILED`) |
| **Combined (71)** | **94.6% (`714/755`)** | — | **`55 PASSED / 12 WARNING / 4 FAILED`** | **`0.868`** | **`8`** (`519/527` = **98.5%** high-conf precision) |

Fee receipt PDF math check: **20 `ok` / 4 `mismatch` / 2 `incomplete`**.
Per-field fee PDF scores: `date` `26/26`, `payment_mode` `26/26`, `student_name` `25/26`, `roll_number` `25/26`, `receipt_no` `25/26`, `total_amount` `25/26`, `academic_year` `24/26`, `course` `24/26`, `fee_sum` `23/26`, `college_name` `21/26`.

### High-Confidence Errors (from `outputs/evaluation_report.json`)
- **Images (4):** `test_26.jpeg` `store_name` (`LE00PIZZA` vs `LEDO PIZZA #206`, conf `0.909`, `PASSED`), `test_27.jpeg` `store_name` (`Cafe` vs `Japengo Café`, conf `0.849`, `PASSED`), `test_44.jpeg` `store_name` (`mcdvoicts` vs `McDonald's Restaurant`, conf `0.877`, `PASSED`), `test_45.jpeg` `store_address` (OCR noise, conf `0.908`, `WARNING`).
- **Fee PDFs (4 — all flagged `FAILED` by independent validation):** `fee_11.pdf` `fee_sum` (`2000.0` vs `15974.0`, conf `0.815`), `fee_11.pdf` `total_amount` (`1587.0` vs `15974.0`, conf `0.815`), `fee_24.pdf` `fee_sum` (`11289.0` vs `11519.0`, conf `0.806`), `fee_25.pdf` `fee_sum` (`58000.0` vs `29000.0`, conf `0.840`).

## Adding a New Input Type (e.g., Audio in Week 3)

1. Subclass `BaseExtractor` in `src/nebula/extractors/audio_extractor.py`.
2. Call `register_extractor(AudioExtractor())` in `src/nebula/extractors/__init__.py`.
3. `pipeline.py` and `run.py` pick it up automatically — zero pipeline rewrites.
