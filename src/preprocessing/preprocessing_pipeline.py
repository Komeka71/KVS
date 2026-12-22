"""Intelligent, conditional OpenCV preprocessing pipeline for Genesis 2.0.

Key design principles:
- Conditional workflow: skip unnecessary stages on clean images.
- Single image load & single grayscale conversion, preserving the original BGR image.
- Three processing modes: FAST, BALANCED (default), ACCURACY.
- Safe fallback: every optional stage falls back to the previous valid image on error
  or failed sanity validation.
- Single-path production execution; alternative candidates are generated only on
  explicit request in evaluation experiments.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .denoising import (
    apply_bilateral_filter,
    apply_gaussian_blur,
    apply_median_blur,
    estimate_salt_and_pepper_ratio,
)
from .enhancement import (
    apply_clahe,
    auto_brightness_adjustment,
    correct_illumination_division,
    correct_illumination_subtraction,
)
from .geometric_correction import (
    apply_perspective_transform,
    correct_orientation,
    deskew_image,
    detect_document_corners,
    detect_orientation_osd,
    detect_orientation_projection,
    estimate_skew_hough,
    estimate_skew_projection,
    needs_perspective_correction,
    resize_image,
    to_grayscale,
)
from .morphology import closing, dilate, opening
from .quality_assessment import (
    ImageTypeInfo,
    ImageValidationResult,
    QualityMetrics,
    analyze_image_type,
    assess_quality,
    compare_quality,
    validate_and_load_image,
)
from .thresholding import (
    adaptive_gaussian_threshold,
    adaptive_mean_threshold,
    is_binarization_sane,
    otsu_threshold,
    select_threshold_method,
)

logger = logging.getLogger(__name__)


class ProcessingMode(str, Enum):
    """Execution profile controlling analysis depth vs latency."""

    FAST = "fast"
    BALANCED = "balanced"
    ACCURACY = "accuracy"


@dataclass
class PreprocessingConfig:
    """Configurable thresholds and feature toggles for the preprocessing pipeline."""

    mode: ProcessingMode = ProcessingMode.BALANCED

    # Resolution optimization
    min_dim: int = 800
    max_dim: int = 2200
    allow_upscale: bool = True
    max_upscale_factor: float = 2.0
    upscale_interpolation: int = cv2.INTER_CUBIC

    # Validation thresholds
    extremely_small_dim: int = 200
    extremely_large_dim: int = 5000

    # Quality thresholds
    blur_threshold: float = 85.0
    low_contrast_threshold: float = 38.0
    dark_threshold: float = 85.0
    bright_threshold: float = 235.0
    noise_threshold: float = 2.8
    uneven_illumination_threshold: float = 18.0
    severe_shadow_threshold: float = 26.0
    salt_pepper_threshold: float = 0.004

    # Feature toggles (None => decided by ProcessingMode)
    enable_document_detection: Optional[bool] = None
    enable_perspective_correction: Optional[bool] = None
    enable_orientation_correction: Optional[bool] = None
    enable_osd_orientation: Optional[bool] = None
    enable_deskew: Optional[bool] = None
    enable_illumination_correction: Optional[bool] = None
    enable_denoising: Optional[bool] = None
    enable_bilateral_filter: Optional[bool] = None
    enable_binarization: Optional[bool] = None
    enable_morphology: Optional[bool] = None

    # Geometric confidence gates
    doc_min_confidence: float = 0.58
    orientation_min_confidence: float = 0.55
    skew_min_confidence: float = 0.45
    skew_min_angle: float = 0.6
    skew_max_angle: float = 12.0

    # Filter parameters (small, conservative defaults)
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    illumination_kernel_size: int = 51
    illumination_method: str = "division"  # "division" | "subtraction"
    denoise_kernel_size: int = 3
    adaptive_block_size: int = 25
    adaptive_c: int = 12
    morphology_kernel_size: Tuple[int, int] = (2, 2)

    def resolved(self) -> Dict[str, bool]:
        """Resolve mode-dependent toggles into concrete booleans."""
        mode = self.mode
        defaults = {
            ProcessingMode.FAST: {
                "document_detection": False,
                "perspective_correction": False,
                "orientation_correction": False,
                "osd_orientation": False,
                "deskew": False,
                "illumination_correction": False,
                "denoising": False,
                "bilateral_filter": False,
                "binarization": False,
                "morphology": False,
            },
            ProcessingMode.BALANCED: {
                "document_detection": True,
                "perspective_correction": True,
                "orientation_correction": True,
                "osd_orientation": False,
                "deskew": True,
                "illumination_correction": True,
                "denoising": True,
                "bilateral_filter": False,
                # Disabled by default in BALANCED after WildReceipt 30-train ablation:
                # adaptive_gaussian lowered overall accuracy (46.33% -> 46.00%) with no
                # present-only gain. Still available in ACCURACY mode or via config override.
                "binarization": False,
                "morphology": False,
            },
            ProcessingMode.ACCURACY: {
                "document_detection": True,
                "perspective_correction": True,
                "orientation_correction": True,
                "osd_orientation": True,
                "deskew": True,
                "illumination_correction": True,
                "denoising": True,
                "bilateral_filter": True,
                "binarization": True,
                "morphology": True,
            },
        }[mode]

        def pick(override: Optional[bool], key: str) -> bool:
            return defaults[key] if override is None else bool(override)

        return {
            "document_detection": pick(self.enable_document_detection, "document_detection"),
            "perspective_correction": pick(
                self.enable_perspective_correction, "perspective_correction"
            ),
            "orientation_correction": pick(
                self.enable_orientation_correction, "orientation_correction"
            ),
            "osd_orientation": pick(self.enable_osd_orientation, "osd_orientation"),
            "deskew": pick(self.enable_deskew, "deskew"),
            "illumination_correction": pick(
                self.enable_illumination_correction, "illumination_correction"
            ),
            "denoising": pick(self.enable_denoising, "denoising"),
            "bilateral_filter": pick(self.enable_bilateral_filter, "bilateral_filter"),
            "binarization": pick(self.enable_binarization, "binarization"),
            "morphology": pick(self.enable_morphology, "morphology"),
        }


@dataclass
class PreprocessingResult:
    """Output of a single preprocessing run, keeping metadata separate from OCR fields."""

    input_file: str
    status: str  # "success" | "partial_success" | "error"
    mode: str
    image: Optional[np.ndarray]
    original_image: Optional[np.ndarray]
    grayscale_image: Optional[np.ndarray]
    operations_applied: List[str] = field(default_factory=list)
    operations_skipped: List[str] = field(default_factory=list)
    stage_timings_ms: Dict[str, float] = field(default_factory=dict)
    processing_time_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    fallbacks: List[str] = field(default_factory=list)
    notes: Dict[str, Any] = field(default_factory=dict)
    validation: Optional[ImageValidationResult] = None
    image_type: Optional[ImageTypeInfo] = None
    initial_quality: Optional[QualityMetrics] = None
    final_quality: Optional[QualityMetrics] = None
    quality_comparison: Optional[Dict[str, Any]] = None

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable preprocessing metadata matching the expected schema."""
        payload: Dict[str, Any] = {
            "input_file": self.input_file,
            "preprocessing": {
                "mode": self.mode,
                "operations_applied": list(self.operations_applied),
                "operations_skipped": list(self.operations_skipped),
                "stage_timings_ms": {
                    k: round(v, 3) for k, v in self.stage_timings_ms.items()
                },
                "processing_time_ms": round(self.processing_time_ms, 3),
                "status": self.status,
                "warnings": list(self.warnings),
                "errors": list(self.errors),
                "fallbacks": list(self.fallbacks),
            },
        }
        if self.image_type is not None:
            payload["preprocessing"]["image_type"] = self.image_type.to_dict()
        if self.initial_quality is not None:
            payload["preprocessing"]["initial_quality"] = self.initial_quality.to_dict()
        if self.final_quality is not None:
            payload["preprocessing"]["final_quality"] = self.final_quality.to_dict()
        if self.quality_comparison is not None:
            payload["preprocessing"]["quality_comparison"] = self.quality_comparison
        if self.notes:
            payload["preprocessing"]["details"] = self.notes
        return payload


def _run_stage(
    name: str,
    current_image: np.ndarray,
    fn: Callable[[], np.ndarray],
    result: PreprocessingResult,
) -> Tuple[np.ndarray, bool]:
    """Execute a preprocessing stage safely with timing and fallback on error."""
    t0 = time.perf_counter()
    try:
        output = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result.stage_timings_ms[name] = result.stage_timings_ms.get(name, 0.0) + elapsed_ms
        if output is None or output.size == 0:
            raise ValueError(f"Stage '{name}' returned an empty image.")
        return output, True
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result.stage_timings_ms[name] = result.stage_timings_ms.get(name, 0.0) + elapsed_ms
        msg = f"{name}: {exc}"
        logger.warning("Preprocessing fallback triggered (%s)", msg)
        result.fallbacks.append(msg)
        result.warnings.append(f"Stage '{name}' failed; retained previous valid image.")
        return current_image, False


def _record_skip(result: PreprocessingResult, op_name: str, reason: Optional[str] = None) -> None:
    if op_name not in result.operations_skipped:
        result.operations_skipped.append(op_name)
    if reason:
        result.notes.setdefault("skip_reasons", {})[op_name] = reason


def _record_applied(result: PreprocessingResult, op_name: str, detail: Optional[Any] = None) -> None:
    result.operations_applied.append(op_name)
    if detail is not None:
        result.notes[op_name] = detail


class PreprocessingPipeline:
    """Configurable, conditional image preprocessing engine."""

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.config = config or PreprocessingConfig()

    def process(
        self,
        source: str | Path | np.ndarray,
        *,
        file_label: Optional[str] = None,
        mode: Optional[ProcessingMode] = None,
    ) -> PreprocessingResult:
        """Run the conditional preprocessing workflow once on ``source``."""
        total_t0 = time.perf_counter()
        active_mode = mode if mode is not None else self.config.mode
        cfg = self.config
        if mode is not None and mode != cfg.mode:
            cfg = PreprocessingConfig(
                **{
                    **cfg.__dict__,
                    "mode": mode,
                }
            )
        toggles = cfg.resolved()

        label = file_label or (str(source) if not isinstance(source, np.ndarray) else "<ndarray>")
        result = PreprocessingResult(
            input_file=label,
            status="error",
            mode=active_mode.value,
            image=None,
            original_image=None,
            grayscale_image=None,
        )

        # --- Stage 1: Image Validation (single load) ---
        t0 = time.perf_counter()
        validation = validate_and_load_image(
            source,
            file_label=label,
            extremely_small_dim=cfg.extremely_small_dim,
            extremely_large_dim=cfg.extremely_large_dim,
        )
        result.stage_timings_ms["validation"] = (time.perf_counter() - t0) * 1000.0
        result.validation = validation
        result.warnings.extend(validation.warnings)
        result.errors.extend(validation.errors)

        if not validation.is_valid or validation.image is None:
            result.processing_time_ms = (time.perf_counter() - total_t0) * 1000.0
            return result

        # Preserve original color/gray image without copying unnecessarily unless mutated.
        original_color = validation.image
        result.original_image = original_color
        if validation.file_path:
            result.input_file = Path(validation.file_path).name

        # --- Stage 2: Grayscale conversion (once) ---
        t0 = time.perf_counter()
        gray_initial = to_grayscale(original_color)
        result.stage_timings_ms["grayscale"] = (time.perf_counter() - t0) * 1000.0
        if original_color.ndim == 3:
            _record_applied(result, "grayscale")
        else:
            _record_skip(result, "grayscale", "already_single_channel")
        result.grayscale_image = gray_initial

        # --- Stage 3: Initial Quality Assessment ---
        t0 = time.perf_counter()
        initial_quality = assess_quality(
            gray_initial,
            color_image=original_color if original_color.ndim == 3 else None,
            file_size_bytes=validation.file_size_bytes,
            blur_threshold=cfg.blur_threshold,
            low_contrast_threshold=cfg.low_contrast_threshold,
            dark_threshold=cfg.dark_threshold,
            bright_threshold=cfg.bright_threshold,
            noise_threshold=cfg.noise_threshold,
            uneven_illumination_threshold=cfg.uneven_illumination_threshold,
        )
        result.stage_timings_ms["quality_assessment"] = (time.perf_counter() - t0) * 1000.0
        result.initial_quality = initial_quality

        # --- Stage 4: Image Type Analysis ---
        if active_mode == ProcessingMode.FAST:
            image_type = ImageTypeInfo(
                image_type="fast_skipped",
                is_likely_scan=not initial_quality.is_uneven_lighting,
                is_likely_photo=initial_quality.is_uneven_lighting,
                is_dark_background=initial_quality.p50_intensity < 100.0,
                has_color_cast=False,
                confidence=0.5,
                reasons=["lightweight check in FAST mode"],
            )
            _record_skip(result, "image_type_analysis", "fast_mode")
        else:
            t0 = time.perf_counter()
            image_type = analyze_image_type(gray_initial, initial_quality)
            result.stage_timings_ms["image_type_analysis"] = (
                time.perf_counter() - t0
            ) * 1000.0
        result.image_type = image_type

        # Working image starts as grayscale; keep color image only for doc boundary detection.
        working_gray = gray_initial
        working_color = original_color

        # --- Stage 5: Optional Document Detection & Perspective Correction ---
        perspective_applied = False
        if toggles["document_detection"] and image_type.is_likely_photo:
            t0 = time.perf_counter()
            try:
                detection = detect_document_corners(
                    working_color,
                    min_confidence=cfg.doc_min_confidence,
                )
            except Exception as exc:
                detection = None
                result.fallbacks.append(f"document_detection: {exc}")
                result.warnings.append("Document detection failed; retained full image.")
            result.stage_timings_ms["document_detection"] = (
                time.perf_counter() - t0
            ) * 1000.0

            if detection is not None and detection.found and detection.corners is not None:
                h, w = working_gray.shape[:2]
                if toggles["perspective_correction"] and needs_perspective_correction(
                    detection.corners, w, h
                ):
                    t0 = time.perf_counter()
                    warped_gray, ok, reason = apply_perspective_transform(
                        working_gray, detection.corners
                    )
                    result.stage_timings_ms["perspective_correction"] = (
                        time.perf_counter() - t0
                    ) * 1000.0
                    if ok:
                        working_gray = warped_gray
                        perspective_applied = True
                        _record_applied(
                            result,
                            "perspective_correction",
                            {
                                "confidence": round(detection.confidence, 3),
                                "area_ratio": round(detection.area_ratio, 3),
                                "reason": reason,
                            },
                        )
                    else:
                        result.fallbacks.append(f"perspective_correction: {reason}")
                        _record_skip(result, "perspective_correction", reason)
                else:
                    _record_skip(
                        result,
                        "perspective_correction",
                        "detected_document_already_flat",
                    )
            else:
                reason = detection.reason if detection is not None else "error"
                _record_skip(result, "document_detection", reason)
                _record_skip(result, "perspective_correction", "no_confident_quad")
        else:
            skip_reason = (
                "disabled_by_mode"
                if not toggles["document_detection"]
                else "likely_flat_scan"
            )
            _record_skip(result, "document_detection", skip_reason)
            _record_skip(result, "perspective_correction", skip_reason)

        # --- Stage 6: Intelligent Resizing ---
        def _do_resize() -> np.ndarray:
            resized, was_resized, scale, reason = resize_image(
                working_gray,
                min_dim=cfg.min_dim,
                max_dim=cfg.max_dim,
                allow_upscale=cfg.allow_upscale,
                max_upscale_factor=cfg.max_upscale_factor,
                upscale_interpolation=cfg.upscale_interpolation,
            )
            if was_resized:
                _record_applied(
                    result,
                    "resize",
                    {"scale": round(scale, 3), "reason": reason},
                )
            else:
                _record_skip(result, "resize", reason)
            return resized

        working_gray, _ = _run_stage("resize", working_gray, _do_resize, result)

        # --- Stage 7A: Orientation Correction (90/180/270) ---
        if toggles["orientation_correction"]:
            t0 = time.perf_counter()
            orient = detect_orientation_projection(working_gray)
            if toggles["osd_orientation"] and orient.confidence < 0.70:
                osd_orient = detect_orientation_osd(working_gray)
                if osd_orient.confidence > orient.confidence:
                    orient = osd_orient
            result.stage_timings_ms["orientation_detection"] = (
                time.perf_counter() - t0
            ) * 1000.0

            if orient.angle != 0 and orient.confidence >= cfg.orientation_min_confidence:
                rotated, did_rotate = correct_orientation(working_gray, orient.angle)
                if did_rotate:
                    working_gray = rotated
                    _record_applied(
                        result,
                        "orientation_correction",
                        {
                            "angle": orient.angle,
                            "confidence": round(orient.confidence, 3),
                            "method": orient.method,
                        },
                    )
                else:
                    _record_skip(result, "orientation_correction", "no_rotation_needed")
            else:
                _record_skip(
                    result,
                    "orientation_correction",
                    f"upright_or_low_conf (angle={orient.angle}, conf={orient.confidence:.2f})",
                )
        else:
            _record_skip(result, "orientation_correction", "disabled_by_mode")

        # --- Stage 7B: Deskewing (small angles) ---
        if toggles["deskew"]:
            t0 = time.perf_counter()
            skew = estimate_skew_projection(
                working_gray, max_angle=cfg.skew_max_angle
            )
            if (
                active_mode == ProcessingMode.ACCURACY
                and skew.confidence < cfg.skew_min_confidence
            ):
                hough_skew = estimate_skew_hough(
                    working_gray, max_angle=cfg.skew_max_angle
                )
                if hough_skew.confidence > skew.confidence:
                    skew = hough_skew
            result.stage_timings_ms["skew_estimation"] = (
                time.perf_counter() - t0
            ) * 1000.0

            if (
                abs(skew.angle) >= cfg.skew_min_angle
                and skew.confidence >= cfg.skew_min_confidence
            ):
                deskewed, did_deskew = deskew_image(
                    working_gray,
                    skew.angle,
                    min_angle=cfg.skew_min_angle,
                    max_angle=cfg.skew_max_angle,
                )
                if did_deskew:
                    working_gray = deskewed
                    _record_applied(
                        result,
                        "deskew",
                        {
                            "angle_deg": round(skew.angle, 3),
                            "confidence": round(skew.confidence, 3),
                            "method": skew.method,
                        },
                    )
                else:
                    _record_skip(result, "deskew", "angle_out_of_bounds")
            else:
                _record_skip(
                    result,
                    "deskew",
                    f"aligned_or_low_conf (angle={skew.angle:.2f}, conf={skew.confidence:.2f})",
                )
        else:
            _record_skip(result, "deskew", "disabled_by_mode")

        # --- Stage 8: Illumination, Brightness, and Contrast Enhancement ---
        enhanced_by_illum = False
        if (
            toggles["illumination_correction"]
            and (
                initial_quality.is_uneven_lighting
                and initial_quality.illumination_std >= cfg.severe_shadow_threshold
            )
            and not image_type.is_dark_background
        ):
            def _do_illum() -> np.ndarray:
                if cfg.illumination_method == "subtraction":
                    return correct_illumination_subtraction(
                        working_gray, kernel_size=cfg.illumination_kernel_size
                    )
                return correct_illumination_division(
                    working_gray, kernel_size=cfg.illumination_kernel_size
                )

            working_gray, ok = _run_stage(
                "illumination_correction", working_gray, _do_illum, result
            )
            if ok:
                enhanced_by_illum = True
                _record_applied(
                    result,
                    "illumination_correction",
                    {"method": cfg.illumination_method},
                )
        else:
            _record_skip(
                result,
                "illumination_correction",
                "disabled_by_mode"
                if not toggles["illumination_correction"]
                else "uniform_lighting_or_dark_bg",
            )

        # Controlled brightness fix only if still overly dark or washed out.
        if (initial_quality.is_dark or initial_quality.is_bright) and not enhanced_by_illum:
            def _do_brightness() -> np.ndarray:
                adj, did_adj, gamma = auto_brightness_adjustment(
                    working_gray,
                    p50_intensity=initial_quality.p50_intensity,
                    dark_threshold=cfg.dark_threshold,
                    bright_threshold=cfg.bright_threshold,
                )
                if did_adj:
                    _record_applied(
                        result, "brightness_adjustment", {"gamma": round(gamma, 3)}
                    )
                else:
                    _record_skip(result, "brightness_adjustment", "within_range")
                return adj

            working_gray, _ = _run_stage(
                "brightness_adjustment", working_gray, _do_brightness, result
            )
        else:
            _record_skip(result, "brightness_adjustment", "acceptable_brightness")

        # Prefer CLAHE over global histogram equalization; skip if illumination division already balanced it.
        needs_clahe = (
            initial_quality.is_low_contrast
            or (initial_quality.is_uneven_lighting and not enhanced_by_illum)
            or (active_mode == ProcessingMode.ACCURACY and initial_quality.is_blurry)
        )
        if needs_clahe and not enhanced_by_illum:
            working_gray, ok = _run_stage(
                "clahe",
                working_gray,
                lambda: apply_clahe(
                    working_gray,
                    clip_limit=cfg.clahe_clip_limit,
                    tile_grid_size=cfg.clahe_tile_grid_size,
                ),
                result,
            )
            if ok:
                _record_applied(
                    result,
                    "clahe",
                    {
                        "clip_limit": cfg.clahe_clip_limit,
                        "tile_grid_size": list(cfg.clahe_tile_grid_size),
                    },
                )
        else:
            _record_skip(
                result,
                "clahe",
                "illumination_corrected"
                if enhanced_by_illum
                else "contrast_already_sufficient",
            )

        # --- Stage 9: Conditional Noise Reduction ---
        # Do not blur already-clean or blurry text.
        if (
            toggles["denoising"]
            and initial_quality.is_noisy
            and not initial_quality.is_blurry
        ):
            impulse_ratio = estimate_salt_and_pepper_ratio(working_gray)
            if impulse_ratio >= cfg.salt_pepper_threshold:
                working_gray, ok = _run_stage(
                    "median_blur",
                    working_gray,
                    lambda: apply_median_blur(
                        working_gray, kernel_size=cfg.denoise_kernel_size
                    ),
                    result,
                )
                if ok:
                    _record_applied(
                        result,
                        "median_blur",
                        {"impulse_ratio": round(impulse_ratio, 5)},
                    )
            elif toggles["bilateral_filter"] and image_type.is_likely_photo:
                working_gray, ok = _run_stage(
                    "bilateral_filter",
                    working_gray,
                    lambda: apply_bilateral_filter(working_gray),
                    result,
                )
                if ok:
                    _record_applied(result, "bilateral_filter")
            else:
                working_gray, ok = _run_stage(
                    "gaussian_blur",
                    working_gray,
                    lambda: apply_gaussian_blur(
                        working_gray, kernel_size=cfg.denoise_kernel_size
                    ),
                    result,
                )
                if ok:
                    _record_applied(result, "gaussian_blur")
        else:
            skip_reason = (
                "disabled_by_mode"
                if not toggles["denoising"]
                else ("image_is_blurry" if initial_quality.is_blurry else "low_noise")
            )
            _record_skip(result, "denoising", skip_reason)

        # --- Stage 10: Conditional Binarization ---
        is_binary = False
        should_binarize = toggles["binarization"] and (
            image_type.is_dark_background
            or (
                initial_quality.is_uneven_lighting
                and not enhanced_by_illum
                and not initial_quality.is_blurry
            )
        )
        if should_binarize:
            method = select_threshold_method(
                is_dark_background=image_type.is_dark_background,
                is_uneven_lighting=initial_quality.is_uneven_lighting and not enhanced_by_illum,
                is_low_contrast=initial_quality.is_low_contrast,
            )

            def _do_binarize() -> np.ndarray:
                if method == "inverse_otsu":
                    binary, _ = otsu_threshold(working_gray, inverse=True)
                elif method == "adaptive_gaussian":
                    binary = adaptive_gaussian_threshold(
                        working_gray,
                        block_size=cfg.adaptive_block_size,
                        c=cfg.adaptive_c,
                    )
                else:
                    binary, _ = otsu_threshold(working_gray)
                return binary

            candidate, ok = _run_stage(
                f"threshold_{method}", working_gray, _do_binarize, result
            )
            if ok and is_binarization_sane(candidate):
                working_gray = candidate
                is_binary = True
                _record_applied(result, method)
            elif ok:
                result.fallbacks.append(
                    f"binarization({method}): rejected by sanity check; retained grayscale"
                )
                _record_skip(result, "binarization", "failed_sanity_check_kept_grayscale")
        else:
            if not toggles["binarization"]:
                skip_reason = "disabled_by_mode"
            elif initial_quality.is_blurry:
                skip_reason = "kept_grayscale_for_blurry_text"
            elif enhanced_by_illum:
                skip_reason = "kept_grayscale_after_illumination_fix"
            else:
                skip_reason = "kept_grayscale_clean_or_uniform"
            _record_skip(result, "binarization", skip_reason)

        # --- Stage 11: Optional Morphological Cleanup (binary noisy docs only) ---
        if toggles["morphology"] and is_binary and initial_quality.is_noisy:
            working_gray, ok = _run_stage(
                "morphology_opening",
                working_gray,
                lambda: opening(
                    working_gray, kernel_size=cfg.morphology_kernel_size, shape="rect"
                ),
                result,
            )
            if ok:
                _record_applied(result, "morphology")
        else:
            _record_skip(
                result,
                "morphology",
                "disabled_by_mode"
                if not toggles["morphology"]
                else "not_needed_for_current_image",
            )

        # --- Stage 12: Final Quality Assessment ---
        t0 = time.perf_counter()
        final_quality = assess_quality(
            working_gray,
            color_image=None,
            file_size_bytes=validation.file_size_bytes,
            blur_threshold=cfg.blur_threshold,
            low_contrast_threshold=cfg.low_contrast_threshold,
            dark_threshold=cfg.dark_threshold,
            bright_threshold=cfg.bright_threshold,
            noise_threshold=cfg.noise_threshold,
            uneven_illumination_threshold=cfg.uneven_illumination_threshold,
        )
        result.stage_timings_ms["final_quality_check"] = (
            time.perf_counter() - t0
        ) * 1000.0
        result.final_quality = final_quality
        result.quality_comparison = compare_quality(initial_quality, final_quality)

        if perspective_applied:
            result.notes["perspective_applied"] = True

        result.image = working_gray
        result.status = "partial_success" if result.fallbacks else "success"
        result.processing_time_ms = (time.perf_counter() - total_t0) * 1000.0
        return result


def generate_evaluation_candidates(
    source: str | Path | np.ndarray,
    config: Optional[PreprocessingConfig] = None,
) -> Dict[str, np.ndarray]:
    """Generate multiple preprocessing candidates strictly for controlled evaluation.

    Do NOT call this inside the normal production pipeline (which runs a single path).
    """
    cfg = config or PreprocessingConfig()
    validation = validate_and_load_image(source)
    if not validation.is_valid or validation.image is None:
        raise ValueError(f"Cannot generate candidates: {validation.errors}")

    gray = to_grayscale(validation.image)
    gray, _, _, _ = resize_image(
        gray,
        min_dim=cfg.min_dim,
        max_dim=cfg.max_dim,
        allow_upscale=cfg.allow_upscale,
    )

    candidates: Dict[str, np.ndarray] = {
        "original_gray": gray,
        "clahe": apply_clahe(
            gray,
            clip_limit=cfg.clahe_clip_limit,
            tile_grid_size=cfg.clahe_tile_grid_size,
        ),
        "illumination_division": correct_illumination_division(
            gray, kernel_size=cfg.illumination_kernel_size
        ),
        "otsu": otsu_threshold(gray)[0],
        "adaptive_mean": adaptive_mean_threshold(
            gray, block_size=cfg.adaptive_block_size, c=cfg.adaptive_c
        ),
        "adaptive_gaussian": adaptive_gaussian_threshold(
            gray, block_size=cfg.adaptive_block_size, c=cfg.adaptive_c
        ),
    }

    illum_div = candidates["illumination_division"]
    candidates["illum_div_otsu"] = otsu_threshold(illum_div)[0]
    candidates["illum_div_closing_adaptive"] = closing(
        adaptive_gaussian_threshold(illum_div, block_size=25, c=10),
        kernel_size=(2, 2),
    )
    candidates["denoise_median_adaptive"] = adaptive_gaussian_threshold(
        apply_median_blur(gray, kernel_size=3),
        block_size=cfg.adaptive_block_size,
        c=cfg.adaptive_c,
    )
    candidates["denoise_gaussian_otsu"] = otsu_threshold(
        apply_gaussian_blur(gray, kernel_size=3)
    )[0]
    candidates["dilate_preview_skipped_note"] = dilate(candidates["otsu"], kernel_size=(1, 1))
    # Keep candidate list clean without no-op entries
    candidates.pop("dilate_preview_skipped_note", None)
    return candidates

