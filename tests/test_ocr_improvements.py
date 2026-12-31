"""Tests for preprocessing overexposure, spacing normalization, line-item extraction, and pass selection."""

from __future__ import annotations

import numpy as np

from nebula.pipeline import _score_extraction_pass
from nebula.preprocess import measure_quality, preprocess_adaptive
from nebula.rules import find_items, normalize_spacing
from nebula.schemas import ExtractionPass


def test_overexposed_faint_image_skips_destructive_preprocessing():
    # Bright image with faint gray text (mean > 230, low contrast)
    img = np.full((1400, 1000, 3), 245, dtype=np.uint8)
    img[200:240, 100:600] = 215  # faint text
    q = measure_quality(img)
    assert q["is_overexposed"] is True
    out, _, applied = preprocess_adaptive(img)
    assert "shadow_flatten" not in applied
    assert "clahe_contrast" not in applied
    # Faint text is preserved (not clipped to 255)
    assert int(np.min(out)) <= 220


def test_spacing_normalization_spaced_letters_and_glued_dates():
    assert normalize_spacing("D O L A R I A") == "DOLARIA"
    assert normalize_spacing("13November 2024") == "13 November 2024"
    assert normalize_spacing("DOLARIA   RESTO") == "DOLARIA RESTO"


def test_find_items_dot_grouped_and_separate_qty_price_lines():
    lines = [
        "DOLARIA",
        "Nasi + Ayam Katsu Teriyaki Saos",
        "1 x 35.000",
        "Nasi Goreng 1 30.000",
        "Cookies n Cream Iced Blend",
        "2 x 25.000",
        "Lychee Tea 18.000",
        "Bihun Goreng Ayam 1 30.000",
        "Total 163.000",
    ]
    items = find_items(lines)
    names = [it["name"] for it in items]
    assert len(items) == 5
    assert "Nasi + Ayam Katsu Teriyaki Saos" in names
    assert "Nasi Goreng" in names
    assert "Cookies n Cream Iced Blend" in names
    assert "Lychee Tea" in names
    assert "Bihun Goreng Ayam" in names
    assert items[0]["quantity"] == 1
    assert items[0]["price"] == 35000.0
    assert items[2]["quantity"] == 2
    assert items[2]["price"] == 25000.0


def test_score_extraction_pass_prefers_raw_with_more_items():
    raw_pass = ExtractionPass(
        mode="baseline_raw",
        fields={"store_name": "DOLARIA", "total": 152000.0, "items": [{"name": f"Item {i}", "price": 30000.0} for i in range(5)]},
        null_reasons={},
        evidence={},
        ocr_scores={},
        avg_source_confidence=0.88,
        quality={},
        preprocessing_applied=["none"],
    )
    prep_pass = ExtractionPass(
        mode="adaptive_preprocessed",
        fields={"store_name": "DOLARIA", "total": 152000.0, "items": []},
        null_reasons={},
        evidence={},
        ocr_scores={},
        avg_source_confidence=0.82,
        quality={},
        preprocessing_applied=["clahe_contrast"],
    )
    val_ok = {"status": "PASSED", "math_check": "ok", "failed_rules": [], "warnings": []}
    val_inc = {"status": "PASSED", "math_check": "incomplete", "failed_rules": [], "warnings": []}
    assert _score_extraction_pass(raw_pass, val_ok) > _score_extraction_pass(prep_pass, val_inc)
