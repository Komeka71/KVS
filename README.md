# GENESIS 2.0 / NEBULA — Week 1: Core Receipt Extraction Engine

A simple, modular receipt extraction pipeline built with OpenCV, Tesseract OCR, and transparent regex/layout rules (no model training):

```text
Receipt image -> preprocessing -> OCR (with box positions) -> field extraction -> structured JSON
```

See [PROBLEM_STATEMENT.md](PROBLEM_STATEMENT.md) for the Week 1 scope and rules.

---

## 1. Setup

**Requirements:**
- Python `3.14.2` (virtual environment in `.venv`)
- **Tesseract OCR** installed on your machine (auto-detected on `PATH` or `C:\Program Files\Tesseract-OCR\tesseract.exe`)
  - *Note:* PaddlePaddle does not ship prebuilt wheels for Python 3.14, so this project uses **Tesseract** as its single free OCR engine.

**Install dependencies:**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 2. Architecture

```text
d:\Users\komudi\Nebula\
├── PROBLEM_STATEMENT.md
├── requirements.txt
├── .gitignore
├── README.md
├── src/
│   ├── dataset_converter.py      # Converts WildReceipt train/test txt labels to JSON + CSV
│   ├── input_handler.py          # Single-pass loader (image today; PDF/audio hooks ready)
│   ├── ocr_engine.py             # Single-call Tesseract OCR returning TextBox (x, y, w, h)
│   ├── information_extractor.py  # Shared 10-field receipt regex + row-layout rules
│   ├── evaluator.py              # With/without preprocessing, GT-box oracle, JSON + CSV reports
│   ├── pipeline.py               # End-to-end single-pass DocumentPipeline
│   └── preprocessing/
│       ├── quality_assessment.py # Validation, EXIF fix, blur/noise/contrast/lighting stats
│       ├── geometric_correction.py # Resize, grayscale, doc detection, perspective, orientation, deskew
│       ├── enhancement.py        # CLAHE, morphological background illumination, gamma
│       ├── denoising.py          # Gaussian, Median, Bilateral, morphological denoise
│       ├── thresholding.py       # Global, inverse, Otsu, adaptive mean, adaptive Gaussian
│       ├── morphology.py         # Configurable erode/dilate/open/close
│       └── preprocessing_pipeline.py # FAST / BALANCED (default) / ACCURACY conditional engine
└── tests/
    ├── test_preprocessing.py     # Unit & integration tests for all preprocessing modules
    └── test_receipt_pipeline.py  # Receipt input, OCR boxes, extractor, evaluator, error cases
```

Original images are **never modified**.

---

## 3. Run Commands

**Run all tests:**
```powershell
.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider
```

**Run the pipeline on one image (Python):**
```powershell
.venv\Scripts\python.exe -c "import json; from src.pipeline import DocumentPipeline; print(json.dumps(DocumentPipeline().run('path/to/receipt.jpg'), indent=2))"
```

**Convert WildReceipt labels (creates filtered txt, per-image JSONs, manifests, and train hand-verify CSV):**
```powershell
.venv\Scripts\python.exe -m src.dataset_converter
```

**Run evaluation (with AND without preprocessing + optional GT text-box oracle):**
```powershell
.venv\Scripts\python.exe -m src.evaluator --manifest dataset/train_manifest.json --output eval_outputs/train_30_tuned --mode balanced
.venv\Scripts\python.exe -m src.evaluator --manifest dataset/test_manifest.json --output eval_outputs/test_11_final --mode balanced
```
Each entry in `manifest.json` looks like:
```json
[
  {
    "image_path": "data/wildreceipt/train/img_001.png",
    "ground_truth_path": "data/wildreceipt/expected/img_001.json"
  }
]
```
Outputs written to `eval_outputs/`:
- `eval_report.json` — full per-image predictions, scores, errors, timings, and applied ops
- `eval_summary.csv` — per-field and `OVERALL` accuracy comparison table
- `eval_per_image.csv` — image-by-image results, tags, crash status, and timings

---

## 4. Shared Output Schema & Matching Rules

Every receipt outputs the same 10 fields (`null` when not found; never invented):
`store_name`, `store_address`, `phone`, `date`, `time`, `items` (`[{name, quantity, price}]`), `subtotal`, `tax`, `tips`, `total`.

**Normalization rules used in evaluation ([src/evaluator.py](src/evaluator.py)):**
| Field Type | Matching Rule |
|---|---|
| `store_name`, `store_address` | Lowercase, replace non-alphanumeric punctuation with spaces, collapse whitespace, exact match. |
| `phone` | Digits only; drops a leading `1` on 11-digit US numbers, exact digit match. |
| `date` | Parses common formats (`YYYY-MM-DD`, `MM/DD/YYYY`, `MM/DD/YY`, `DD/MM/YYYY`, `Mon DD, YYYY`) to `YYYY-MM-DD`; falls back to lowercased string. |
| `time` | Parses 12-hour/24-hour times (with optional seconds) to 24-hour `HH:MM`. |
| `subtotal`, `tax`, `tips`, `total` | Strips currency symbols/commas/spaces and compares as 2-decimal `Decimal` (e.g. `$12.5` == `12.50`). |
| `items` | Order-independent 1-to-1 greedy match where normalized `name`, `price`, and `quantity` all match. Also reports `precision`, `recall`, and `f1`. |

**Error accounting:**
- `correct`: Ground truth present and predicted value matches.
- `true_null`: Ground truth absent (`null`/`[]`) and predicted value is absent.
- `missing`: Ground truth present, predicted `null` (**error**).
- `wrong`: Ground truth present, predicted value differs (**error**).
- `invented`: Ground truth absent (`null`/`[]`), predicted value is non-null (**error**).
- `crashed`: Image failed to load or OCR failed — **all 10 fields count as errors**.
- Both `accuracy_all` and `accuracy_present_only` are reported.

---

## 5. Evaluation Results Table (Real Runs — Zero Fabricated Numbers)

### Dataset Split Summary (`dataset/`)
- **Train folder**: 32 images total -> **30 labeled** (26 from `train.txt`, 4 from `test.txt`), **2 unlabeled** (`2913.jpeg`, `d5938ee87b6f2cf8a84e703dfea48a4bb4f253a4.jpeg`). Tags: `9 clean`, `11 noisy`, `10 difficult`.
- **Test folder**: 11 images total -> **11 labeled** (7 from `test.txt`, 4 from `train.txt`), **0 unlabeled**. Tags: `3 clean`, `2 noisy`, `6 difficult`.
- Original `train.txt` and `test.txt` were never modified; filtered lists are in `dataset/train_filtered.txt` and `dataset/test_filtered.txt`.

### Train Set Tuning Progression (30 Labeled Images)
| Run | Without Prep (All / Present) | With Prep (All / Present) | GT-Box Oracle (All / Present) | Crashed |
|---|---:|---:|---:|---:|
| Baseline (`v1` rules, `adaptive_gaussian` on) | 43.00% / 16.49% | 44.33% / 21.65% | 62.33% / 47.42% | 0 |
| `v2` rules (`adaptive_gaussian` on) | 46.33% / 22.16% | 46.00% / 24.74% | 74.33% / 67.01% | 0 |
| **`v2` rules (`balanced`, binarization disabled)** | **46.33% / 22.16%** | **46.33% / 24.74%** | **74.33% / 67.01%** | **0** |

### Preprocessing Ablation (30 Train Images, `v2` Rules)
| Config | Without Prep (All) | With Prep (All) | Delta (All) | With Prep (Present) |
|---|---:|---:|---:|---:|
| `gray_resize_only` | 46.33% | 45.33% | -1.00% | 21.13% |
| `gray_resize_no_adapt_no_deskew` | 46.33% | 45.33% | -1.00% | 22.16% |
| `gray_resize_illum_only_no_bin` | 46.33% | **46.67%** | **+0.34%** | 23.71% |
| `balanced_no_binarization` *(default)* | 46.33% | 46.33% | +0.00% | **24.74%** |
| `balanced_default` *(adaptive_gaussian on)* | 46.33% | 46.00% | -0.33% | 24.74% |

Adaptive binarization was disabled by default in `BALANCED` mode because it dropped overall accuracy (`46.33% -> 46.00%`) without improving present-only accuracy.

### Final Test Set Results (11 Untouched Images, `mode=balanced`, 0 Crashes)
| Field | Without Prep (All) | With Prep (All) | Delta | Without Prep (Present) | With Prep (Present) | GT-Box Oracle (All) | Missing / Wrong / Invented |
|---|---:|---:|---:|---:|---:|---:|---|
| `store_name` | 0.0% | 9.1% | +9.1% | 0.0% | 0.0% | 63.6% | 0 / 9 / 1 |
| `store_address` | 18.2% | 18.2% | 0.0% | 10.0% | 10.0% | 36.4% | 3 / 6 / 0 |
| `phone` | 63.6% | 72.7% | +9.1% | 42.9% | 57.1% | 100.0% | 2 / 1 / 0 |
| `date` | 45.5% | 45.5% | 0.0% | 45.5% | 45.5% | 81.8% | 1 / 5 / 0 |
| `time` | 45.5% | 72.7% | +27.3% | 45.5% | 72.7% | 100.0% | 1 / 2 / 0 |
| `subtotal` | 72.7% | 63.6% | -9.1% | 62.5% | 50.0% | 72.7% | 4 / 0 / 0 |
| `tax` | 36.4% | 27.3% | -9.1% | 30.0% | 20.0% | 63.6% | 6 / 2 / 0 |
| `tips` | 90.9% | 90.9% | 0.0% | 0.0% | 0.0% | 90.9% | 1 / 0 / 0 |
| `total` | 54.5% | 45.5% | -9.1% | 50.0% | 40.0% | 90.9% | 6 / 0 / 0 |
| `items` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 36.4% | 4 / 7 / 0 |
| **OVERALL** | **42.73%** | **44.55%** | **+1.82%** | **30.68%** | **31.82%** | **73.64%** | **28 / 32 / 1** |

- **Image outcomes on test**: 4 improved (`+0.10` each), 2 regressed (`-0.10` each), 5 unchanged, 0 crashed.
- **Reports**: `eval_outputs/train_30_tuned/` and `eval_outputs/test_11_final/` (`eval_report.json`, `eval_summary.csv`, `eval_per_image.csv`).
- **Automated tests**: `18 passed in 2.96s` (`.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider`).

---

## 6. Limitations
- **Handwritten text & faint thermal receipts**: Stock Tesseract struggles with handwriting, severe creases, or faded thermal print.
- **Simple regex/layout rules**: Unusual multi-line item descriptions, non-US address formats, or ambiguous `DD/MM` vs `MM/DD` dates may miss or misparse fields until tuned on the 30 WildReceipt training images.
- **No model training**: Rule accuracy ceiling depends on consistent visual layout; the GT-box oracle cleanly separates OCR mistakes from rule mistakes.
- **PDF and audio inputs**: Stubbed cleanly in `src/input_handler.py` for future weeks; only image files run today.
- **Python 3.14**: PaddleOCR/PaddlePaddle lacks prebuilt `cp314` wheels; switching to PaddleOCR later requires Python 3.11–3.13.

---

## 7. Buddy-Check List (For a Teammate)
1. Clone the repo, create `.venv`, install `requirements.txt`, and confirm Tesseract is installed (`tesseract --version`).
2. Run `.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider` — confirm all tests pass.
3. Confirm `.gitignore` excludes `.venv/`, `__pycache__/`, and `.pytest_cache/`.
4. Inspect `data/wildreceipt/` label conversion JSONs — spot-check 5 receipts by hand against the original images (`store_name`, `date`, `items`, `subtotal`, `tax`, `total`).
5. Confirm **no test image names, store names, or answers** are hard-coded in `src/`.
6. Run `python -m src.evaluator` on the 30 train images and the 10 test images; confirm `eval_report.json`, `eval_summary.csv`, and `eval_per_image.csv` match the results table above.
7. Compare `with_preprocessing` vs `without_preprocessing` honestly — verify any step that lowers accuracy is disabled or explained.
8. Compare `gt_box_oracle` vs OCR results to verify whether remaining errors come from OCR or extraction rules.
9. Test error cases: missing file, empty file, corrupted image, and unsupported extension (`.xyz`) all return clear error messages without crashing.
10. Verify original receipt images remain unchanged after running the pipeline.

