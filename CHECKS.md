# CHECKS.md — Week 2

**Project:** KVS / NEBULA  
**Period:** 24–30 December 2026  
**Team:** Vishesh, Swasti and Komudi

This file gives a short record of what we tested during Week 2 and what happened.

| Date | What we tested | Result |
|---|---|---|
| 27 Dec | Receipt validation, negative amounts, confidence scoring and conflict detection | Tests passed. Incorrect totals and negative amounts were flagged, and conflicting values were recorded. |
| 27 Dec | Digital, scanned and multi-page PDFs | 18 PDFs processed successfully using embedded-text extraction or OCR as needed. |
| 27 Dec | Receipt image processing | 45 images processed. Adaptive preprocessing performed better than the raw baseline. |
| 29 Dec | College fee receipt PDFs | 24 PDFs classified as fee receipts. Total-versus-fee-sum checks identified mismatches and incomplete cases. |
| 29 Dec | Uploads and edge cases | Custom PDF and image uploads worked. Invalid uploads returned errors, and ID conflicts were detected. |
| 29 Dec | Web app pages and model view | Main pages and metrics routes returned successfully. Browser-based visual checking was still pending at that point. |
| 29 Dec | Full dataset and automated tests | Combined field accuracy reached 95.4%. The test suite reported 61 passed and 2 skipped. |
| 30 Dec | OCR improvements, item extraction and spacing fixes | Combined field accuracy reached 96.0%. The test suite reported 78 passed and 2 skipped. |

## Final Week 2 summary

- Tested receipt images, college fee PDFs, uploads and invalid inputs.
- Improved OCR, text extraction, spacing and validation.
- Added checks to catch incorrect totals and conflicting values.
- Final recorded combined field accuracy: **96.0% (725/755)**.
- Final recorded automated test result: **78 passed, 2 skipped**.

*Results above are taken from the team's recorded Week 2 checks. They describe the tests and benchmarks logged in this file.*
