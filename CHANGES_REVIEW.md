# Review changes

## What was improved

1. **Upload/file checks**
   - Empty files are rejected.
   - Inputs above 25 MB are rejected before OCR.
   - PDFs must start with the real `%PDF-` signature.
   - Image files are decoded, not trusted by extension. Renaming a PDF or text file
     to `.jpg` now produces a clear error.
   - Images smaller than 40 x 40 pixels or larger than 40 million pixels are rejected.

2. **Dynamic receipt validation**
   - Added `config/receipt_schema.json` and `src/nebula/dynamic_schema.py`.
   - Ordinary receipts and college fee receipts use separate profiles.
   - Types checked: string, money, date, phone and list.
   - Required fields can be configured per profile.
   - Extra extracted fields are preserved, so new receipt fields do not break output.
   - Add or change a field in the JSON config without changing the pipeline.

3. **Conflict handling**
   - A missing value on one OCR pass is now treated as missing information, not
     automatically as a disagreement.
   - Two different actual values are still recorded as cross-attempt conflicts.
   - Existing conflict evidence and validation-rule conflict records are retained.

4. **Tests and documentation**
   - Added tests for missing required fields, invalid money/date values, fee profile
     requirements, extra fields and missing-value conflict behaviour.
   - Added README guidance for configuring receipt profiles.

## Important limitation

This is a configuration-driven dynamic schema, not automatic understanding of every
receipt layout. OCR still needs extraction patterns/aliases for unfamiliar printed
labels. For example, if a new receipt uses `Net Payable` instead of `Total`, add that
alias to the extraction rules and configure the resulting field. The existing modular
extractor architecture is unchanged.

## Verification performed in this environment

- Python compilation: passed (`compileall`).
- Dynamic schema checks were executed directly and returned the expected results.
- Full pytest collection could not run because `rapidocr_onnxruntime` is not installed
  and this environment could not reach the package index. Run the full suite locally
  after installing `requirements.txt`.

## Follow-up review: OCR reliability, validation and conflict explanations

- Kept the current RapidOCR + OpenCV pipeline. It already uses deskewing, orientation checks, adaptive preprocessing, a relaxed text-detection fallback, and a stronger-image fallback; these are the current OCR recovery paths, not a guarantee of perfect OCR.
- Changed RapidOCR to load lazily. Validation and conflict tests can now run even when the OCR runtime is not installed; actual OCR still requires `rapidocr-onnxruntime` from `requirements.txt`.
- Added invalid-date checks instead of silently ignoring unparseable dates.
- Added due-date parsing and an issue-date/due-date ordering rule.
- Added structured conflict metadata: `reason_code`, `severity`, and `why_it_happened`, while retaining both values and their source evidence.
- Fixed the dynamic phone validator's non-digit regular expression.
- Added focused tests for invalid dates, due-date ordering, and explainable OCR-pass conflicts.

### OCR limitation

No OCR system can promise perfect extraction from every receipt/photo/PDF. This project currently has one OCR engine (RapidOCR); preprocessing and repeat passes improve recovery but do not replace testing against unseen layouts. A valid unrelated image may still produce text; the receipt extractor should flag insufficient receipt fields rather than claim that the image is a receipt. A genuine accuracy claim requires running the full labelled dataset with RapidOCR installed and reporting field-level precision/recall or exact-match accuracy.


## Follow-up improvements (30 Dec 2026)

1. Added `src/nebula/alias_extraction.py`: conservative fallback extraction for common total, subtotal, tax, discount, payment-mode and receipt/invoice-number labels. It fills only missing fields and records source text plus OCR confidence.
2. Connected alias fallback to the image extractor without changing the overall pipeline or OCR engine.
3. Strengthened validation: boolean values no longer pass as numeric money; added additional date formats, explicit issue-date checks and a warning for implausibly old due dates. Existing due-date-before-issue-date validation remains.
4. Added focused tests for alias extraction, evidence retention, no-overwrite behaviour and date/money validation.
5. Updated README with the distinction between dynamic schema validation and extraction aliases.

### Verification performed

- 26 focused tests passed (alias extraction, dates, dynamic schema, conflicts, validation, rules and confidence).
- The full test suite was also attempted. OCR-dependent tests could not run because `rapidocr_onnxruntime` is not installed in the execution environment. One existing PDF fixture assertion also expects a fee sum that does not match the extracted text in the bundled `fee_18.pdf`; it needs review against the manually labelled expected output.
- No claim of perfect OCR or a measured accuracy increase is made. Run the full suite and evaluate against labelled samples after installing `requirements.txt`.

## DOLARIA / Indonesian-style receipt fix (30 Dec 2026)

The uploaded DOLARIA receipt showed a parser gap rather than a failure to recognise the printed words. Its prices use comma-grouped whole amounts (`34,546`, `152,000`) with no decimal places. The previous price regex only accepted values with exactly two decimal digits, so item rows were skipped.

Changes made:

1. Kept the existing decimal-price pattern intact and added a separate, narrow pattern for comma-grouped whole amounts. This avoids interpreting SKUs, quantities or years as prices.
2. Correctly distinguishes comma decimals (`34,50` → `34.50`) from comma thousands (`34,546` → `34546`).
3. Extracts trailing quantities printed between the item name and amount (`Nasi Goreng 1 30,001`).
4. Joins short wrapped item-description lines to the preceding priced item (`Teriyaki Saos`, `Blend`) while rejecting short all-caps OCR noise.
5. Stops item parsing at the `ITEMS: 5 138,186` summary row, instead of treating it as another product.
6. Recognises the OCR variant `Pbl` / `PB1` as the Indonesian PB1 tax label.
7. Extracts explicit rounding adjustments such as `Rounding -5` and includes them in receipt total reconciliation.
8. Added regression tests for grouped whole amounts, wrapped item descriptions, quantity extraction, subtotal/tax/rounding and the exact five-item example.

For the supplied receipt's visible text, the rule-level expected items are:
- Nasi + Ayam Katsu Teriyaki Saos — 1 × 34,546
- Nasi Goreng — 1 × 30,001
- Cookies n Cream Iced Blend — 1 × 23,637
- Lychee Tea — 1 × 13,637
- Bihun Goreng Ayam — 1 × 36,365

The five line-item amounts sum to 138,186, matching the printed `ITEMS: 5 138,186` row. PB1 is 13,819; rounding is -5; final total is 152,000.

### Verification for this fix

- `tests/test_item_filtering.py`: 11 passed.
- Broad non-OCR test selection: 81 passed, 1 skipped, 16 deselected.
- The remaining 16 deselected tests require RapidOCR or OCR-specific runtime paths unavailable in this environment. The complete test suite must be rerun in the project's Windows virtual environment with `requirements.txt` installed.


## Recent OCR & Extraction Improvements
- **Preprocessing (`src/nebula/preprocess.py`)**: Added `mean_brightness` and `is_overexposed` quality checks; skipped destructive contrast/shadow transforms on clean or overexposed images; blended `shadow_flatten` (`0.35 * orig + 0.65 * flat`) to preserve faint text.
- **Pass Selection (`src/nebula/pipeline.py`)**: Added `_score_extraction_pass()` to compare raw vs preprocessed OCR passes fairly using OCR confidence, field completeness, line-item count, math consistency, and validation penalties.
- **Line-Item & Spacing Rules (`src/nebula/rules.py`)**: Added dot-grouped thousands (`30.000`) support, separate-line `qty x price` attachment, and spaced-letter / glued-date normalization (`D O L A R I A` -> `DOLARIA`, `13November` -> `13 November`).
- **Documentation & Tests**: Added `OCR_IMPROVEMENTS.md` and `tests/test_ocr_improvements.py`.
