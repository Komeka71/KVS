# Problem Statement — GENESIS 2.0 / NEBULA (Week 1)

## Goal
Build a simple, reliable **core receipt extraction engine** that converts a raw receipt image into structured JSON:

```text
Receipt image -> preprocessing -> OCR -> field extraction -> structured JSON
```

## Target Output Schema
Every receipt produces one shared JSON object:
- `store_name`
- `store_address`
- `phone`
- `date`
- `time`
- `items`: list of `{name, quantity, price}`
- `subtotal`
- `tax`
- `tips`
- `total`

Any field that cannot be found is set to `null`. Values are never guessed or invented.

## Data Split Rules (WildReceipt)
- **30 training images**: used to inspect labels, design rules, and tune preprocessing.
- **10 test images**: reserved strictly for final evaluation (no hard-coded store names, file names, or answers).

## Constraints
- Use one free OCR engine (`Tesseract` — PaddleOCR has no prebuilt wheels for Python 3.14).
- No model training — use simple regex and text-box layout rules.
- Never modify the original image.
- Measure honestly: compare accuracy **with and without** preprocessing, and run rules on ground-truth text boxes to separate OCR errors from extraction-rule errors.
- Keep input handling modular so PDF and audio inputs can be added in later weeks without rewriting OCR or extraction.

