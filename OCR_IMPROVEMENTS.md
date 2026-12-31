# OCR & Extraction Improvements

## What Was Wrong
1. **Preprocessing overexposure**: `shadow_flatten` (`cv2.divide`) and `CLAHE` were triggered too aggressively on clean or already-bright receipts, washing out faint text and thin characters.
2. **Raw vs Preprocessed selection**: `pipeline.py` only considered the raw OCR pass when the preprocessed pass failed validation or missed `total`, causing it to keep a preprocessed result with 0 line items even when the raw pass extracted all items cleanly.
3. **Line-item extraction**: Dot-grouped thousands (e.g. `30.000`) and separate-line `qty x price` entries (e.g. `1 x 35.000` below an item name) were missed.
4. **Spacing normalization**: Spaced-out uppercase words (e.g. `D O L A R I A`) and day-month glued tokens (e.g. `13November`) were not normalized.

## What Was Changed
- `src/nebula/preprocess.py`: Added `mean_brightness` and `is_overexposed` checks; skipped destructive transforms on clean/overexposed images; blended `shadow_flatten` (`0.35 * orig + 0.65 * flat`) to preserve faint text.
- `src/nebula/pipeline.py`: Added `_score_extraction_pass()` combining OCR confidence, non-null field count, line-item count, math consistency, and validation penalties to compare raw and preprocessed passes fairly.
- `src/nebula/rules.py`: Added dot-grouped thousands support in `GROUPED_WHOLE_PRICE_RE` and `find_all_prices()`, separate-line `qty x price` attachment in `find_items()`, and spaced-letter / glued-date normalization in `normalize_spacing()`.

## Known Limitations
- Very low-resolution or heavily skewed receipts may still have character-level OCR errors from RapidOCR.
- Hardcoded currency symbols beyond `$`, `€`, `£`, `R` rely on grouped/decimal number patterns.
