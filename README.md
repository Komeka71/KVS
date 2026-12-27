# Receipt OCR & Extraction Engine (Genesis 2.0 — Modular Architecture)

A reproducible pipeline that converts receipt photos into structured JSON:

```text
Raw Image / PDF -> Adaptive OpenCV Cleaning -> Fast Auto-Deskew -> RapidOCR -> Field & Item Extraction -> Math Check -> JSON
```

**Extracted fields:** `store_name`, `store_address`, `phone`, `date`, `time`, `server`, `table`, `subtotal`, `discount`, `tax`, `total`, `items` (`quantity`, `name`, `price`), plus per-field `field_confidence`, `evidence` (source OCR line), and `math_check`.

All Week 1 logic (from commit `37c7366`) is kept **unchanged**, split into clean beginner-friendly Python modules under `src/`. `main.ipynb` stays as a thin demo and visualization notebook that imports from `src/`.

## Folder Structure

```text
KVS/
├── src/
│   ├── schemas.py             # Shared Pydantic data models
│   ├── ingestion/             # Image & PDF loaders + extension router
│   ├── preprocessing/         # Adaptive OpenCV preprocessing, fallback enhance, fast deskew, quality, chunking
│   ├── ocr/                   # Auto-orienting RapidOCR wrapper (loaded once & reused) + secondary stub
│   ├── extraction/            # Receipt regex/rules (exact Week 1 logic) + router
│   ├── verification/          # math_check validator + Week 2 stubs (confidence, conflicts)
│   ├── pipeline/              # runner.py (cache, batch, streaming) + cli.py
│   └── evaluation/            # metrics.py + benchmark.py (Raw vs Preprocessed)
├── tests/                     # Starter smoke tests
├── dataset/
│   ├── test/                  # Raw images (untouched)
│   ├── pdfs/                  # Put PDF samples here later
│   └── edge_cases/            # Put corrupt / blank / conflicting test files here
├── labels/                    # test_labels.json
├── outputs/                   # Saved JSON predictions
├── main.ipynb                 # Thin demo & visualization notebook
├── CHECKS.md                  # Week 2 buddy checks log
└── requirements.txt
```

## Setup & Run

Run commands from inside the `KVS/` folder:

```powershell
# 1. Create and activate a virtual environment (Python 3.12+ / verified on 3.14)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Optional (for PDFs and pytest later)
pip install pymupdf pytest
```

### 1. Check OCR on ANY image outside `dataset/test/`

Pass any file path — it does **not** need to be inside `dataset/test/`:

```powershell
# Extracted JSON (with adaptive preprocessing + auto-deskew + hard fallback)
python -m src.pipeline.cli "C:\path\to\any_receipt.jpeg"

# Also print the grouped OCR text lines
python -m src.pipeline.cli "C:\path\to\any_receipt.jpeg" --show-ocr

# Skip OpenCV preprocessing (raw image)
python -m src.pipeline.cli "C:\path\to\any_receipt.jpeg" --raw

# Save the result to outputs/my_receipt.json
python -m src.pipeline.cli "C:\path\to\any_receipt.jpeg" --save my_receipt.json
```

### 2. Run on a whole folder (streaming or parallel)

```powershell
# Stream each receipt result as soon as it finishes
python -m src.pipeline.cli dataset/test --stream

# Speed up batch runs with 2 worker threads and save output
python -m src.pipeline.cli dataset/test --workers 2 --save test_predictions.json

# Evaluate a folder against labels
python -m src.pipeline.cli dataset/test --eval labels/test_labels.json
```

### 3. Launch the notebook

```powershell
jupyter notebook main.ipynb
```

`main.ipynb` keeps every single Week 1 section: Adaptive OpenCV previews, OCR Text Box Preview (`draw_ocr_boxes`), sample JSON extraction, a **Try Your Own Image** cell, Raw vs Preprocessed evaluation with `math_check` summary, and all 4 error-handling checks (missing, unsupported, empty 0-byte, corrupted).

### 4. Run smoke tests

```powershell
python tests/test_smoke.py
# or, after installing pytest:
pytest
```

## Notes & Buddy Checks

- Raw images stay untouched in `dataset/test/`.
- `labels/test_labels.json` currently covers **45** labeled images (`test_01`–`test_45`). `test_46.jpeg` (if present) is intentionally unlabelled for unseen demo checks.
- RapidOCR is loaded **once** and cached in memory during a run so preview, box drawing, JSON sample, and evaluation do not re-run OCR on the same image.
- `server` and `table` are extracted and counted in `*_found`, and scored automatically whenever present in `labels/test_labels.json`.

Buddy check checklist:
1. Run **Setup & Run** in a fresh `.venv` without errors.
2. Run all cells in `main.ipynb` top-to-bottom and confirm `outputs/test_predictions.json` is generated.
3. Verify `Baseline (Raw)` vs `OpenCV Preprocessed` scores print using the same labeled receipts.
4. Confirm Section 6 handles **missing**, **unsupported**, **empty (0-byte)**, and **corrupted** inputs without crashing.
5. Hand-check receipts in `labels/test_labels.json` (especially `test_09`, `test_17`, `test_23` which are rotated ~90° in the raw photo) and record Week 2 checks in `CHECKS.md`.
