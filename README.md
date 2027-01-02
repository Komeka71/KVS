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
tests/                         # Repeatable pytest suite (79 passed, 2 skipped)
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
- **Schema & type:** Flags missing `store_name` / `total`, flags empty `items` (`no_items_extracted`) and sparse context (`sparse_receipt_extraction`), fails `insufficient_receipt_fields` when `store_name`, `total`, and `items` are all missing, and rejects non-numeric or negative money values.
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
| Receipt images (45) | **96.0% (`475/495`)**, items **87.6% (`197/225`)** | 84.8% (`420/495`), items 64.0% (`144/225`) | `37 PASSED / 7 WARNING / 1 FAILED` | `0.876` | `4` (was `21` raw) |
| Fee receipt PDFs (26) | **96.2% (`250/260`)** | — | `20 PASSED / 2 WARNING / 4 FAILED` | `0.870` | `1` (caught as `FAILED`) |
| **Combined (71)** | **96.0% (`725/755`)** | — | **`57 PASSED / 9 WARNING / 5 FAILED`** | **`0.874`** | **`5`** (`523/528` = **99.1%** high-conf precision) |

Fee receipt PDF math check: **20 `ok` / 4 `mismatch` / 2 `incomplete`**.
Per-field fee PDF scores: `roll_number` `26/26`, `receipt_no` `26/26`, `date` `26/26`, `payment_mode` `26/26`, `college_name` `25/26`, `student_name` `25/26`, `total_amount` `25/26`, `academic_year` `24/26`, `course` `24/26`, `fee_sum` `23/26`.

### High-Confidence Errors (from `outputs/evaluation_report.json`)
- **Images (4):** `test_26.jpeg` `store_name` (`LE00PIZZA` vs `LEDO PIZZA #206`, conf `0.909`, `PASSED`), `test_27.jpeg` `store_name` (`Cafe` vs `Japengo Café`, conf `0.849`, `PASSED`), `test_44.jpeg` `store_name` (`mcdvoicts` vs `McDonald's Restaurant`, conf `0.877`, `PASSED`), `test_45.jpeg` `store_address` (OCR noise, conf `0.908`, `WARNING`).
- **Fee PDFs (1 — flagged `FAILED` by independent validation):** `fee_24.pdf` `fee_sum` (`11289.0` vs `11519.0`, conf `0.856`).

## Adding a New Input Type (e.g., Audio in Week 3)

1. Subclass `BaseExtractor` in `src/nebula/extractors/audio_extractor.py`.
2. Call `register_extractor(AudioExtractor())` in `src/nebula/extractors/__init__.py`.
3. `pipeline.py` and `run.py` pick it up automatically — zero pipeline rewrites.


## Dynamic receipt schema (beginner-friendly)

Receipt layouts are not identical. One shop may print `subtotal`, another may print
`net amount`, and a college receipt may contain `roll_number` and `fee_items`.
The OCR/extraction code remains unchanged; the validation profile is configured in
`config/receipt_schema.json`.

- `default` is used for ordinary receipts.
- `fee_receipt` is used for institutional fee receipts.
- Add a field under `fields` with one of: `string`, `money`, `date`, `phone`, `list`.
- Add a field name to `required` only when it must exist for that document profile.
- Unknown extracted fields are kept in the output. They are not silently removed.

This is a practical first step toward dynamic schemas: the same pipeline can validate
different layouts by selecting a profile. It does not magically understand every new
receipt label. To support a new label, add its field/alias to the extraction rules and
then configure its type here. Do not make every field required, because many receipts
legitimately omit tax, discount, phone or subtotal.

## Input checks and conflicts

The pipeline now rejects empty files, files larger than 25 MB, and PDFs without a
`%PDF-` signature before extraction. Image decoding checks the actual file contents,
minimum dimensions and maximum pixel count, so renaming a PDF to `.jpg` is rejected.
Cross-attempt conflict detection compares two real values; a missing value is handled
as a validation/extraction gap rather than incorrectly described as a disagreement.

### Validation and conflict explanations

The verification output distinguishes a failed rule from an OCR disagreement. Date strings that cannot be parsed are reported, and a due date earlier than the issue date is flagged. Conflict records include a `reason_code`, `severity`, `explanation`, `why_it_happened`, both extracted values, and the source evidence when available. Missing-vs-present values are treated as extraction gaps, not automatically as conflicts.

The OCR pipeline currently uses RapidOCR with OpenCV preprocessing, orientation correction, deskewing, and fallback passes. These techniques improve robustness but cannot guarantee perfect OCR for every receipt design or image quality. Always review low-confidence fields and conflicts against the original document.


## Extraction and verification improvements

- Image extraction keeps the existing RapidOCR + OpenCV pipeline and adds a conservative label-alias fallback for common variants such as `Net Payable`, `Amount Paid`, `Grand Total`, `Taxable Value`, `GST`, `Mode of Payment` and `Invoice No`. It only fills a field when the main extractor left it empty and stores the exact source line as evidence.
- Validation checks money types (including rejecting booleans), non-negative amounts, date formats, future issue dates, and due-date ordering.
- Cross-pass conflicts retain both values and their evidence; a missing value is treated as a missing extraction, not as a disagreement.
- Receipt profiles remain configuration-driven in `config/receipt_schema.json`. Adding a field there enables validation of that field; adding a new printed label may also require an extraction alias/rule.

### Important limitation

No OCR engine can guarantee perfect reading for every document, font, language or image condition. NEBULA reports uncertainty and conflicts rather than silently guessing. Measure accuracy on manually labelled samples before claiming an OCR improvement.


### International receipt amounts and wrapped item descriptions

The image receipt parser supports both decimal amounts (`34.50`, `34,50`) and comma-grouped whole amounts (`34,546`, `152,000`). It also handles quantities printed after item names and short item descriptions wrapped onto the next OCR line. Explicit rounding adjustments are included in the subtotal + tax + rounding reconciliation. This is rule-based support for observed layouts, not a guarantee that every currency or receipt layout will be interpreted correctly; validate new layouts against labelled samples.


## Recent Improvements
See [OCR_IMPROVEMENTS.md](OCR_IMPROVEMENTS.md) for details on adaptive preprocessing overexposure protection, raw vs preprocessed pass scoring, generalized line-item extraction, and spacing normalization.

## Total check

Each result carries `validation.calculation` (lines, expected, printed, difference), shown in the web app as "Total check". Tolerance is 0.05. Negative printed discounts are subtracted, and a discount that was read but not deducted raises `discount_not_reflected_in_total`.

## Week 3 — Batch Processing (`batch.py`)

See [docs/architecture.md](docs/architecture.md) for the updated Week 3 architecture diagram (batch input, templates, Week 2 pipeline, routing, SQLite, and the human-review path).

### Commands

```powershell
# Generate 500 fictional B&W official-style documents (300 fee PDFs + 200 retail PNGs)
py -3.14 scripts/generate_500.py

# Run sequentially first (or cap with --limit to simulate an interruption)
py -3.14 batch.py dataset/batch_500 --workers 1 --limit 10

# Resume remaining QUEUED files concurrently (single SQLite writer on main thread)
py -3.14 batch.py dataset/batch_500 --workers 4 --summary-out outputs/batch_500_summary.json

# Retry only previously FAILED files
py -3.14 batch.py dataset/batch_500 --retry-failed

# Run batch unit tests
py -3.14 -m pytest tests/test_batch.py -v
```

### Verified 500-Document Batch Summary (300 PDFs + 200 PNGs)

Generated across 10 official monochrome fee-receipt PDF layouts and 10 official monochrome retail POS PNG layouts with varied optional fields (reference fields + realistic official additions: `server`/`table`/`phone`/`time`/`tax_id`/`bill_no`/`discount`/`tax`/`gratuity` on PNGs; `roll_number`/`academic_year`/`course`/`payment_mode`/`adm_no`/`division`/`category`/`bank_ref` and 3–8 fee heads on PDFs).

- **Resume check (`--workers 1 --limit 10` on prior run):** `7 accepted, 3 sent to review, 0 failed, 490 queued` in **`2.67s`**.
- **Fresh full run (`--workers 4`, all 500 files):**

```text
Batch summary: 500 files: 431 accepted, 44 sent to review, 5 failed, 20 duplicates skipped, 0 queued. Total time: 18m 21.8s.
Engine: pipeline.process_file (fallback routing adapter) | Workers: 4 | DB: outputs/nebula.db
Failures:
  - fee_049.pdf: ValueError: Invalid PDF file signature: fee_049.pdf
  - fee_115.pdf: ValueError: Invalid PDF file signature: fee_115.pdf
  - fee_199.pdf: ValueError: Invalid PDF file signature: fee_199.pdf
  - fee_240.pdf: ValueError: Empty input file: fee_240.pdf
  - retail_031.png: ValueError: Corrupted, unsupported or non-image file: retail_031.png
```

Breakdown from `outputs/nebula.db`:
- **PDFs (300):** `270 AUTO_ACCEPT` (270/270 valid), `15 HUMAN_REVIEW` (10/10 `total_matches_fee_sum` + 5/5 `student_name_missing`), `11 DUPLICATE`, `4 FAILED` (avg **`52.5 ms/doc`**)
- **PNGs (200):** `161 AUTO_ACCEPT`, `29 HUMAN_REVIEW` (12/12 `total_matches_subtotal_plus_tax` + 17 real OCR/cross-pass checks on varied `discount`/`gratuity`/`tax` layouts), `9 DUPLICATE`, `1 FAILED` (avg **`23.1 s/doc`**, RapidOCR)
- **Real findings worth noting (and fixed post-audit):**
  - All `17/17` real content duplicates were skipped without reprocessing.
  - In the run above, 3 zero-byte empty files (`fee_250.pdf`, `retail_022.png`, `retail_152.png`) shared the same empty SHA-256 hash (`e3b0c442...`) as `fee_240.pdf`, and `validation_rule` conflicts logged `conflict: None` because `conflicts.py` omits `reason_code`. Both are now **fixed in `batch.py`** (0-byte files always route to processing so each fails with `Empty input file`; conflict reasons fall back to `<type>: <field>` and deduplicate `validation_rule` entries).
  - Unit tests: `tests/test_batch.py` — **`27 passed in 2.91s`**.

*(Note: `batch.py` automatically switches from its fallback routing adapter to `pipeline.process_record()` once Person 1's routing module is merged.)*
