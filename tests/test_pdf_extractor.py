from pathlib import Path

import pytest

from nebula.extractors import get_extractor

DATASET = Path(__file__).parents[1] / "dataset" / "test" / "pdf"
DIGITAL = DATASET / "fee_01.pdf"
SCANNED = DATASET / "fee_03.pdf"
MULTIPAGE = DATASET / "fee_01.pdf"


@pytest.mark.parametrize("name", [DIGITAL, SCANNED])
def test_pdf_pages_are_chunked(name: Path):
    if not name.exists():
        pytest.skip(f"{name.name} not present in dataset")
    extraction = get_extractor(name).extract(name, use_preprocessing=True)
    assert extraction.num_pages >= 1
    assert extraction.num_lines > 0
    assert extraction.fields["full_text_preview"]


def test_scanned_fee_pdf_fast_path():
    if not DIGITAL.exists():
        pytest.skip("sample missing")
    extraction = get_extractor(DIGITAL).extract(DIGITAL, use_preprocessing=True)
    assert extraction.document_type == "fee_receipt"
    assert extraction.fields["total_amount"] == 4585.0
    assert extraction.fields["fee_sum"] == 4585.0


def test_scanned_pdf_falls_back_to_ocr():
    if not SCANNED.exists():
        pytest.skip("scanned sample missing")
    extraction = get_extractor(SCANNED).extract(SCANNED, use_preprocessing=True)
    assert extraction.mode == "adaptive_pdf_ocr"
    assert extraction.avg_source_confidence > 0.5


def test_fee_receipt_fields_extracted():
    if not MULTIPAGE.exists():
        pytest.skip("sample missing")
    extraction = get_extractor(MULTIPAGE).extract(MULTIPAGE, use_preprocessing=True)
    assert extraction.num_pages == 1
    assert extraction.fields["total_amount"] == 4585.0
    assert extraction.fields["receipt_no"] == "266"
