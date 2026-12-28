from pathlib import Path

import pytest

from nebula.extractors import get_extractor

DATASET = Path(__file__).parents[1] / "dataset" / "test" / "pdf"
DIGITAL = DATASET / "pdf_04.pdf"
SCANNED = DATASET / "pdf_01.pdf"
MULTIPAGE = DATASET / "pdf_17.pdf"


@pytest.mark.parametrize("name", [DIGITAL, SCANNED])
def test_pdf_pages_are_chunked(name: Path):
    if not name.exists():
        pytest.skip(f"{name.name} not present in dataset")
    extraction = get_extractor(name).extract(name, use_preprocessing=True)
    assert extraction.input_type if hasattr(extraction, "input_type") else True
    assert extraction.num_pages >= 1
    assert extraction.num_lines > 0
    assert extraction.fields["full_text_preview"]


def test_digital_pdf_uses_embedded_fast_path():
    if not DIGITAL.exists():
        pytest.skip("digital sample missing")
    extraction = get_extractor(DIGITAL).extract(DIGITAL, use_preprocessing=True)
    assert extraction.mode == "embedded_pdf"
    assert extraction.preprocessing_applied == ["none"]
    assert extraction.quality["embedded_text"] is True


def test_scanned_pdf_falls_back_to_ocr():
    if not SCANNED.exists():
        pytest.skip("scanned sample missing")
    extraction = get_extractor(SCANNED).extract(SCANNED, use_preprocessing=True)
    assert extraction.mode == "adaptive_pdf_ocr"
    assert extraction.avg_source_confidence > 0.5


def test_multi_page_pdf_is_processed():
    if not MULTIPAGE.exists():
        pytest.skip("multi-page sample missing")
    extraction = get_extractor(MULTIPAGE).extract(MULTIPAGE, use_preprocessing=True)
    assert extraction.num_pages == 2
    assert len(extraction.fields["page_sources"]) == 2
