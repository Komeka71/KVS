"""Comprehensive unit and integration tests for Genesis 2.0 preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from src.evaluator import format_markdown_report, score_extraction
from src.information_extractor import extract_fields
from src.preprocessing import (
    PreprocessingConfig,
    PreprocessingPipeline,
    ProcessingMode,
    adaptive_gaussian_threshold,
    adaptive_mean_threshold,
    adjust_brightness_gamma,
    adjust_brightness_linear,
    analyze_image_type,
    apply_bilateral_filter,
    apply_clahe,
    apply_gaussian_blur,
    apply_histogram_equalization,
    apply_median_blur,
    apply_morphological_denoise,
    apply_perspective_transform,
    assess_quality,
    auto_brightness_adjustment,
    closing,
    compare_quality,
    correct_illumination_division,
    correct_illumination_subtraction,
    correct_orientation,
    crop_document,
    deskew_image,
    detect_document_corners,
    detect_orientation_projection,
    dilate,
    erode,
    estimate_background_morphological,
    estimate_salt_and_pepper_ratio,
    estimate_skew_hough,
    estimate_skew_min_area_rect,
    estimate_skew_projection,
    generate_evaluation_candidates,
    get_structuring_element,
    global_binary_threshold,
    inspect_color_channels,
    inverse_binary_threshold,
    is_binarization_sane,
    needs_perspective_correction,
    opening,
    order_points,
    otsu_threshold,
    resize_image,
    select_threshold_method,
    to_grayscale,
    validate_and_load_image,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_clean_document(width: int = 1000, height: int = 1200) -> np.ndarray:
    """Create a synthetic crisp white-background document with horizontal text lines."""
    img = np.full((height, width, 3), 248, dtype=np.uint8)
    lines = [
        "MEDICAL CERTIFICATE",
        "Name of the candidate: Jane Doe   Gender: F",
        "Height in cm: 165   Weight in kg: 60   Blood Group: O+",
        "Hearing: Normal",
        "Reg. No: 123456789",
        "Date: 01/06/2025",
    ]
    y = 140
    for idx, line in enumerate(lines):
        scale = 1.1 if idx == 0 else 0.72
        thickness = 2
        cv2.putText(
            img,
            line,
            (70, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (20, 20, 20),
            thickness,
            cv2.LINE_AA,
        )
        y += 90
    # Add realistic body lines to give clear horizontal projection signal
    for extra in range(10):
        cv2.putText(
            img,
            f"Section {extra + 1}: Standard printed document verification line text.",
            (70, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (25, 25, 25),
            2,
            cv2.LINE_AA,
        )
        y += 48
    return img


def _add_uneven_shadow(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Strong diagonal illumination drop across the page.
    gradient = 1.0 - 0.55 * (0.5 * xx / w + 0.5 * yy / h)
    if img.ndim == 3:
        gradient = gradient[:, :, None]
    return np.clip(img.astype(np.float32) * gradient, 0, 255).astype(np.uint8)


def _add_salt_and_pepper(gray: np.ndarray, amount: float = 0.03) -> np.ndarray:
    rng = np.random.default_rng(42)
    noisy = gray.copy()
    mask = rng.random(gray.shape)
    noisy[mask < amount / 2] = 0
    noisy[mask > 1.0 - amount / 2] = 255
    return noisy


def _make_perspective_photo(doc: np.ndarray) -> np.ndarray:
    """Embed a clean document onto a dark desk background with perspective tilt."""
    canvas_h, canvas_w = 1300, 1100
    canvas = np.full((canvas_h, canvas_w, 3), 42, dtype=np.uint8)
    dh, dw = doc.shape[:2]
    src_pts = np.array([[0, 0], [dw - 1, 0], [dw - 1, dh - 1], [0, dh - 1]], dtype=np.float32)
    dst_pts = np.array(
        [[180, 140], [920, 110], [970, 1140], [110, 1160]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(doc, matrix, (canvas_w, canvas_h))
    mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_pts.astype(np.int32), 255)
    canvas[mask > 0] = warped[mask > 0]
    return canvas


# --- Phase 1: Validation, grayscale, resize, basic blur, thresholding ---


def test_validate_and_load_edge_cases(tmp_path: Path) -> None:
    missing = validate_and_load_image(tmp_path / "does_not_exist.jpg")
    assert not missing.is_valid
    assert missing.errors

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    res_ext = validate_and_load_image(bad_ext)
    assert not res_ext.is_valid

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    assert not validate_and_load_image(empty_file).is_valid

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not a real jpeg")
    assert not validate_and_load_image(corrupt).is_valid

    assert not validate_and_load_image(np.array([], dtype=np.uint8)).is_valid

    small = np.full((80, 100, 3), 240, dtype=np.uint8)
    res_small = validate_and_load_image(small)
    assert res_small.is_valid
    assert res_small.is_extremely_small
    assert res_small.warnings

    rgba = np.full((300, 300, 4), 255, dtype=np.uint8)
    rgba[:, :, 3] = 128
    res_rgba = validate_and_load_image(rgba)
    assert res_rgba.is_valid
    assert res_rgba.channels == 3

    float_img = np.full((300, 300), 0.5, dtype=np.float32)
    res_float = validate_and_load_image(float_img)
    assert res_float.is_valid
    assert res_float.dtype == "uint8"


def test_resize_preserves_aspect_and_avoids_unnecessary_upscale() -> None:
    large = np.zeros((4000, 3000), dtype=np.uint8)
    out, changed, scale, _ = resize_image(large, min_dim=800, max_dim=2000)
    assert changed
    assert max(out.shape) == 2000
    assert abs((out.shape[1] / out.shape[0]) - (3000 / 4000)) < 0.01
    assert scale < 1.0

    good = np.zeros((1200, 900), dtype=np.uint8)
    out2, changed2, scale2, _ = resize_image(good, min_dim=800, max_dim=2000)
    assert not changed2
    assert scale2 == 1.0
    assert out2.shape == good.shape

    tiny = np.zeros((300, 400), dtype=np.uint8)
    out3, changed3, scale3, _ = resize_image(tiny, min_dim=800, max_dim=2000, allow_upscale=True)
    assert changed3
    assert scale3 == pytest.approx(2.0)  # capped by max_upscale_factor
    assert out3.shape == (600, 800)


def test_grayscale_and_thresholding_strategies() -> None:
    doc = _make_clean_document()
    gray = to_grayscale(doc)
    assert gray.ndim == 2
    assert to_grayscale(gray) is gray  # avoids redundant conversion

    g_bin, g_t = global_binary_threshold(gray, threshold=127)
    inv_bin, _ = inverse_binary_threshold(gray, threshold=127)
    o_bin, o_t = otsu_threshold(gray)
    am_bin = adaptive_mean_threshold(gray, block_size=21, c=10)
    ag_bin = adaptive_gaussian_threshold(gray, block_size=25, c=12)

    assert g_t == 127.0
    assert 0 < o_t < 255
    for b in (g_bin, o_bin, am_bin, ag_bin):
        assert b.shape == gray.shape
        assert set(np.unique(b)).issubset({0, 255})
        assert is_binarization_sane(b)
    # Dark text on white paper inverts to mostly black background (0) with white text (255).
    assert np.mean(inv_bin == 0) > 0.85

    assert select_threshold_method(is_dark_background=True, is_uneven_lighting=False, is_low_contrast=False) == "inverse_otsu"
    assert select_threshold_method(is_dark_background=False, is_uneven_lighting=True, is_low_contrast=False) == "adaptive_gaussian"
    assert select_threshold_method(is_dark_background=False, is_uneven_lighting=False, is_low_contrast=False) == "otsu"


# --- Phase 2: Quality assessment, deskew, enhancement, denoising ---


def test_quality_assessment_detects_blur_shadow_dark_and_noise() -> None:
    clean = to_grayscale(_make_clean_document())
    q_clean = assess_quality(clean)
    assert not q_clean.is_blurry
    assert not q_clean.is_uneven_lighting
    assert not q_clean.is_dark
    assert analyze_image_type(clean, q_clean).image_type == "clean_scan"

    blurry = cv2.GaussianBlur(clean, (15, 15), 5.0)
    q_blur = assess_quality(blurry)
    assert q_blur.is_blurry
    assert q_blur.laplacian_variance < q_clean.laplacian_variance

    shadowed = to_grayscale(_add_uneven_shadow(_make_clean_document()))
    q_shadow = assess_quality(shadowed)
    assert q_shadow.is_uneven_lighting
    assert analyze_image_type(shadowed, q_shadow).is_likely_photo

    dark = np.clip(clean.astype(np.float32) * 0.25, 0, 255).astype(np.uint8)
    assert assess_quality(dark).is_dark

    noisy = _add_salt_and_pepper(clean, amount=0.04)
    q_noisy = assess_quality(noisy)
    assert q_noisy.is_noisy
    assert estimate_salt_and_pepper_ratio(noisy) > 0.01

    diff = compare_quality(q_shadow, q_clean)
    assert "issues_resolved" in diff


def test_enhancement_and_denoising_functions() -> None:
    doc = _make_clean_document()
    ch_stats = inspect_color_channels(doc)
    assert {"blue", "green", "red"} == set(ch_stats.keys())

    shadowed = to_grayscale(_add_uneven_shadow(doc))
    bg = estimate_background_morphological(shadowed, kernel_size=41)
    assert bg.shape == shadowed.shape

    div = correct_illumination_division(shadowed, kernel_size=41)
    sub = correct_illumination_subtraction(shadowed, kernel_size=41)
    assert assess_quality(div).illumination_std < assess_quality(shadowed).illumination_std
    assert assess_quality(sub).illumination_std < assess_quality(shadowed).illumination_std

    assert apply_histogram_equalization(shadowed).shape == shadowed.shape
    assert apply_clahe(shadowed).shape == shadowed.shape
    assert adjust_brightness_gamma(shadowed, gamma=0.7).mean() > shadowed.mean()
    assert adjust_brightness_linear(shadowed, alpha=1.1, beta=10).shape == shadowed.shape
    adj, did_adj, _ = auto_brightness_adjustment(shadowed // 3, p50_intensity=50.0)
    assert did_adj and adj.mean() > (shadowed // 3).mean()

    noisy = _add_salt_and_pepper(to_grayscale(doc), amount=0.02)
    assert apply_gaussian_blur(noisy, kernel_size=3).shape == noisy.shape
    assert apply_median_blur(noisy, kernel_size=3).shape == noisy.shape
    assert apply_bilateral_filter(noisy, diameter=5).shape == noisy.shape
    assert apply_morphological_denoise(noisy, kernel_size=2).shape == noisy.shape


# --- Phase 3: Document detection, perspective, orientation, skew, morphology ---


def test_document_detection_and_perspective_correction() -> None:
    doc = _make_clean_document(700, 900)
    photo = _make_perspective_photo(doc)

    det = detect_document_corners(photo, min_confidence=0.50)
    assert det.found and det.corners is not None
    assert needs_perspective_correction(det.corners, photo.shape[1], photo.shape[0])

    ordered = order_points(det.corners)
    assert ordered[0][0] < ordered[1][0] and ordered[0][1] < ordered[3][1]

    cropped = crop_document(photo, ordered, padding_px=5)
    assert cropped.shape[0] < photo.shape[0] and cropped.shape[1] < photo.shape[1]

    warped, ok, _ = apply_perspective_transform(photo, ordered)
    assert ok
    assert warped.shape[0] > 600 and warped.shape[1] > 500

    # Degenerate sliver must safely fall back
    bad_quad = np.array([[10, 10], [20, 10], [20, 500], [10, 500]], dtype=np.float32)
    fb_img, fb_ok, _ = apply_perspective_transform(photo, bad_quad)
    assert not fb_ok
    assert fb_img is photo


def test_orientation_and_deskew() -> None:
    clean = to_grayscale(_make_clean_document())
    o_upright = detect_orientation_projection(clean)
    assert o_upright.angle == 0

    sideways = cv2.rotate(clean, cv2.ROTATE_90_COUNTERCLOCKWISE)
    o_side = detect_orientation_projection(sideways)
    assert o_side.angle == 90
    fixed, did_rot = correct_orientation(sideways, o_side.angle)
    assert did_rot
    assert fixed.shape == clean.shape

    # Apply a known 5-degree skew and verify deskew recovers it within ~1.5 degrees.
    h, w = clean.shape[:2]
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 5.0, 1.0)
    skewed = cv2.warpAffine(clean, mat, (w, h), borderValue=248)
    skew_res = estimate_skew_projection(skewed)
    assert skew_res.angle == pytest.approx(-5.0, abs=1.5)
    deskewed, did_deskew = deskew_image(skewed, skew_res.angle)
    assert did_deskew
    assert deskewed.size > 0

    # Ensure Hough and minAreaRect estimators execute cleanly.
    assert abs(estimate_skew_hough(skewed).angle) <= 15.0
    assert abs(estimate_skew_min_area_rect(skewed).angle) <= 15.0


def test_morphology_operations() -> None:
    gray = to_grayscale(_make_clean_document())
    binary, _ = otsu_threshold(gray)
    k = get_structuring_element((2, 2), "ellipse")
    assert k.shape == (2, 2)
    assert erode(binary, kernel_size=(2, 2)).shape == binary.shape
    assert dilate(binary, kernel_size=(2, 2)).shape == binary.shape
    assert opening(binary, kernel_size=(2, 2)).shape == binary.shape
    assert closing(binary, kernel_size=(2, 2)).shape == binary.shape


# --- Phase 4: Modes, adaptive routing, fallback, metadata schema ---


def test_pipeline_modes_and_conditional_skipping() -> None:
    clean = _make_clean_document()
    pipeline = PreprocessingPipeline()

    res_fast = pipeline.process(clean, file_label="clean.png", mode=ProcessingMode.FAST)
    assert res_fast.status == "success"
    assert "grayscale" in res_fast.operations_applied
    assert "document_detection" in res_fast.operations_skipped
    assert "deskew" in res_fast.operations_skipped

    res_bal = pipeline.process(clean, file_label="clean.png", mode=ProcessingMode.BALANCED)
    assert res_bal.status == "success"
    assert "perspective_correction" in res_bal.operations_skipped
    assert "illumination_correction" in res_bal.operations_skipped
    assert "denoising" in res_bal.operations_skipped
    assert "morphology" in res_bal.operations_skipped

    # Verify JSON-serializable metadata schema matches section 18.
    meta = res_bal.to_metadata_dict()
    encoded = json.dumps(meta)
    assert encoded
    assert meta["input_file"] == "clean.png"
    for key in (
        "mode",
        "operations_applied",
        "operations_skipped",
        "processing_time_ms",
        "status",
    ):
        assert key in meta["preprocessing"]

    # Uneven lighting triggers enhancement path.
    shadowed = _add_uneven_shadow(clean)
    res_shadow = pipeline.process(shadowed, file_label="shadow.jpg", mode=ProcessingMode.BALANCED)
    assert res_shadow.status == "success"
    assert (
        "illumination_correction" in res_shadow.operations_applied
        or "clahe" in res_shadow.operations_applied
    )

    # Perspective photo triggers perspective correction in balanced/accuracy mode.
    photo = _make_perspective_photo(_make_clean_document(700, 900))
    res_photo = pipeline.process(photo, file_label="photo.jpg", mode=ProcessingMode.ACCURACY)
    assert res_photo.status in ("success", "partial_success")
    assert "perspective_correction" in res_photo.operations_applied


def test_pipeline_fallback_on_stage_error() -> None:
    shadowed = _add_uneven_shadow(_make_clean_document())
    pipeline = PreprocessingPipeline(PreprocessingConfig(mode=ProcessingMode.BALANCED))
    with patch(
        "src.preprocessing.preprocessing_pipeline.correct_illumination_division",
        side_effect=RuntimeError("boom"),
    ), patch(
        "src.preprocessing.preprocessing_pipeline.apply_clahe",
        side_effect=RuntimeError("clahe boom"),
    ):
        res = pipeline.process(shadowed, file_label="shadow.jpg")
    assert res.status == "partial_success"
    assert res.fallbacks
    assert res.image is not None and res.image.size > 0


def test_evaluation_helpers_and_candidates() -> None:
    doc = _make_clean_document()
    cands = generate_evaluation_candidates(doc)
    assert {"original_gray", "clahe", "otsu", "adaptive_gaussian"}.issubset(cands.keys())

    text = "MEDICAL CERTIFICATE\nName of the candidate: Jane Doe Gender: F\nReg. No: 123456789\nDate: 01/06/2025"
    fields = extract_fields(text)
    assert fields["document_title"] == "MEDICAL CERTIFICATE"
    assert fields["gender"] == "F"
    assert fields["registration_no"] == "123456789"

    gt = {
        "document_title": "MEDICAL CERTIFICATE",
        "gender": "F",
        "registration_no": "123456789",
        "blood_group": "O+",
    }
    score = score_extraction(fields, gt)
    assert score["correct"] == 3
    assert score["missing"] == 1
    assert score["accuracy"] == 0.75

    md = format_markdown_report(
        {
            "summary": {
                "mode": "balanced",
                "total_samples": 1,
                "avg_baseline_accuracy": 0.5,
                "avg_preprocessed_accuracy": 0.75,
                "avg_accuracy_delta": 0.25,
                "improved_samples": ["a.jpg"],
                "unchanged_samples": [],
                "regressed_samples": [],
                "avg_preprocessing_time_ms": 20.0,
                "avg_baseline_ocr_time_ms": 500.0,
                "avg_preprocessed_ocr_time_ms": 480.0,
            },
            "samples": [],
        }
    )
    assert "Preprocessing Evaluation Report" in md


def test_real_sample_document_preprocessing() -> None:
    sample_path = REPO_ROOT / "document.jpg"
    if not sample_path.exists():
        pytest.skip("document.jpg not present")
    pipeline = PreprocessingPipeline()
    res = pipeline.process(sample_path, mode=ProcessingMode.BALANCED)
    assert res.status in ("success", "partial_success")
    assert res.image is not None
    assert res.processing_time_ms > 0
    assert res.initial_quality is not None
    assert res.final_quality is not None

