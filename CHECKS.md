# NEBULA Verification & Checks Log

| checker | date | module | input | expected result | actual result | fix |
| --- | --- | --- | --- | --- | --- | --- |
| | | `validation.py` / `dynamic_schema.py` | `"13 November 2022"` | Valid date (`PASSED`) | `date_invalid_format` / `date_invalid_date` | Added `%B` full month name formats and comma normalization in `_parse_date` and `_valid_date` |
| | | `rules.py` | `"Rounding"` + `"Before Rounding 152,005"` | `rounding = -5.0`, `math_check = "ok"` | `rounding = None`, `math_check = "mismatch"` | Derived `rounding = total - before_rounding` when `subtotal + tax == before_rounding` |
| | | `confidence.py` | `store_name = ")OLARIA"` | Lower confidence & flagged uncertain | High confidence (~0.86) | Lowered `format_score` for stray symbols in `store_name` |
| | | `ocr.py` | `rapidocr-onnxruntime` 1.4.4 | Runs crop recognition without crash | `AttributeError: text_recognizer` | Added `_recognize_crops()` supporting both 1.2.x and 1.4.x+ APIs |
| | | `conflicts.py` | `date_invalid_format` | Conflict carries `date` value & evidence | Attached `subtotal`, `tax`, `total` | Attached date field(s) and evidence for date rules |
| | | `pipeline.py` | `validate_dynamic_fields` | Run once on final selected pass | Ran and merged 3 times | Removed duplicate calls; runs once after pass selection |
