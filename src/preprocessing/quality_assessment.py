"""Image validation, quality assessment, and document type analysis.

This module inspects an input image once and produces structured measurements
that guide conditional preprocessing decisions downstream without reloading or
repeatedly converting the image.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)

DEFAULT_EXTREMELY_SMALL_DIM = 200
DEFAULT_EXTREMELY_LARGE_DIM = 5000
DEFAULT_MAX_PIXELS = 25_000_000


@dataclass
class ImageValidationResult:
    """Result of loading and validating an input image."""

    is_valid: bool
    image: Optional[np.ndarray]
    file_path: Optional[str] = None
    file_size_bytes: int = 0
    extension: str = ""
    width: int = 0
    height: int = 0
    channels: int = 0
    dtype: str = ""
    is_extremely_small: bool = False
    is_extremely_large: bool = False
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary without the raw image array."""
        return {
            "is_valid": self.is_valid,
            "file_path": self.file_path,
            "file_size_bytes": self.file_size_bytes,
            "extension": self.extension,
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "dtype": self.dtype,
            "is_extremely_small": self.is_extremely_small,
            "is_extremely_large": self.is_extremely_large,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


@dataclass
class QualityMetrics:
    """Lightweight image quality measurements computed on a single image pass."""

    width: int
    height: int
    aspect_ratio: float
    channels: int
    file_size_bytes: int
    brightness_mean: float
    contrast_std: float
    dynamic_range: float
    p5_intensity: float
    p50_intensity: float
    p95_intensity: float
    dark_clip_ratio: float
    bright_clip_ratio: float
    laplacian_variance: float
    noise_estimate: float
    illumination_std: float
    corner_darkening: float
    color_saturation_mean: float
    color_cast_strength: float
    is_dark: bool
    is_bright: bool
    is_low_contrast: bool
    is_blurry: bool
    is_noisy: bool
    is_uneven_lighting: bool
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Return a rounded JSON-serializable dictionary."""
        raw = asdict(self)
        rounded: Dict[str, Any] = {}
        for key, value in raw.items():
            if isinstance(value, float):
                rounded[key] = round(value, 3)
            else:
                rounded[key] = value
        return rounded


@dataclass
class ImageTypeInfo:
    """Heuristic classification of document image characteristics."""

    image_type: str  # clean_scan | document_photo | low_contrast | noisy_document | dark_background | unknown
    is_likely_scan: bool
    is_likely_photo: bool
    is_dark_background: bool
    has_color_cast: bool
    confidence: float
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_type": self.image_type,
            "is_likely_scan": self.is_likely_scan,
            "is_likely_photo": self.is_likely_photo,
            "is_dark_background": self.is_dark_background,
            "has_color_cast": self.has_color_cast,
            "confidence": round(self.confidence, 3),
            "reasons": list(self.reasons),
        }


def _apply_exif_orientation(path: Path, image: np.ndarray) -> Tuple[np.ndarray, Optional[str]]:
    """Apply EXIF Orientation tag (274) using header-only metadata lookup."""
    try:
        from PIL import Image

        with Image.open(path) as pil_img:
            orientation = pil_img.getexif().get(274, 1)
    except Exception:
        return image, None

    if orientation == 3:
        return cv2.rotate(image, cv2.ROTATE_180), "Applied EXIF orientation (180 deg)."
    if orientation == 6:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), "Applied EXIF orientation (90 deg CW)."
    if orientation == 8:
        return (
            cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
            "Applied EXIF orientation (90 deg CCW).",
        )
    if orientation == 2:
        return cv2.flip(image, 1), "Applied EXIF orientation (horizontal flip)."
    if orientation == 4:
        return cv2.flip(image, 0), "Applied EXIF orientation (vertical flip)."
    if orientation == 5:
        return (
            cv2.rotate(cv2.flip(image, 1), cv2.ROTATE_90_COUNTERCLOCKWISE),
            "Applied EXIF orientation (transpose).",
        )
    if orientation == 7:
        return (
            cv2.rotate(cv2.flip(image, 1), cv2.ROTATE_90_CLOCKWISE),
            "Applied EXIF orientation (transverse).",
        )
    return image, None


def _to_analysis_scale(
    gray: np.ndarray, max_side: int = 800
) -> np.ndarray:
    """Return a downscaled view/copy strictly for fast quality estimation."""
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return gray
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)


def validate_and_load_image(
    source: str | Path | np.ndarray,
    *,
    file_label: Optional[str] = None,
    extremely_small_dim: int = DEFAULT_EXTREMELY_SMALL_DIM,
    extremely_large_dim: int = DEFAULT_EXTREMELY_LARGE_DIM,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> ImageValidationResult:
    """Load (if given a path) and validate an image without rejecting poor quality.

    Supports both file paths and pre-loaded NumPy arrays so callers never have to
    decode the same image twice.
    """
    warnings: List[str] = []
    errors: List[str] = []
    file_path_str: Optional[str] = file_label
    file_size = 0
    extension = ""
    image: Optional[np.ndarray] = None

    if isinstance(source, np.ndarray):
        image = source
        if image.size == 0:
            errors.append("Input image array is empty.")
            return ImageValidationResult(
                is_valid=False,
                image=None,
                file_path=file_path_str,
                errors=errors,
            )
    else:
        path = Path(source)
        file_path_str = str(path)
        extension = path.suffix.lower()

        if not path.exists():
            errors.append(f"Image file does not exist: {path}")
            return ImageValidationResult(
                is_valid=False,
                image=None,
                file_path=file_path_str,
                extension=extension,
                errors=errors,
            )

        if not path.is_file():
            errors.append(f"Path is not a file: {path}")
            return ImageValidationResult(
                is_valid=False,
                image=None,
                file_path=file_path_str,
                extension=extension,
                errors=errors,
            )

        file_size = path.stat().st_size
        if file_size == 0:
            errors.append("Image file is empty (0 bytes).")
            return ImageValidationResult(
                is_valid=False,
                image=None,
                file_path=file_path_str,
                file_size_bytes=0,
                extension=extension,
                errors=errors,
            )

        if extension not in SUPPORTED_EXTENSIONS:
            errors.append(
                f"Unsupported image format '{extension}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )
            return ImageValidationResult(
                is_valid=False,
                image=None,
                file_path=file_path_str,
                file_size_bytes=file_size,
                extension=extension,
                errors=errors,
            )

        # cv2.imdecode via np.fromfile handles Unicode Windows paths cleanly.
        try:
            raw_bytes = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
        except OSError as exc:
            errors.append(f"Failed to read image file: {exc}")
            return ImageValidationResult(
                is_valid=False,
                image=None,
                file_path=file_path_str,
                file_size_bytes=file_size,
                extension=extension,
                errors=errors,
            )

        if image is None or image.size == 0:
            errors.append("Image could not be decoded (possibly corrupted).")
            return ImageValidationResult(
                is_valid=False,
                image=None,
                file_path=file_path_str,
                file_size_bytes=file_size,
                extension=extension,
                errors=errors,
            )

        # Apply EXIF orientation if present (cv2.imdecode with IMREAD_UNCHANGED ignores it).
        if extension in (".jpg", ".jpeg", ".tif", ".tiff", ".webp"):
            image, exif_note = _apply_exif_orientation(path, image)
            if exif_note:
                warnings.append(exif_note)

    if image.ndim not in (2, 3):
        errors.append(f"Unsupported image array shape: {image.shape}")
        return ImageValidationResult(
            is_valid=False,
            image=None,
            file_path=file_path_str,
            file_size_bytes=file_size,
            extension=extension,
            errors=errors,
        )

    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else int(image.shape[2])

    if channels not in (1, 3, 4):
        errors.append(f"Unsupported channel count: {channels}")
        return ImageValidationResult(
            is_valid=False,
            image=None,
            file_path=file_path_str,
            file_size_bytes=file_size,
            extension=extension,
            width=width,
            height=height,
            channels=channels,
            dtype=str(image.dtype),
            errors=errors,
        )

    # Normalize non-uint8 images to uint8 once so downstream OpenCV ops behave consistently.
    if image.dtype != np.uint8:
        warnings.append(f"Converted image dtype from {image.dtype} to uint8.")
        if np.issubdtype(image.dtype, np.integer):
            max_val = float(np.iinfo(image.dtype).max)
            image = np.clip((image.astype(np.float32) / max_val) * 255.0, 0, 255).astype(
                np.uint8
            )
        else:
            img_min, img_max = float(np.min(image)), float(np.max(image))
            scale = 255.0 if img_max <= 1.0 and img_min >= 0.0 else 1.0
            image = np.clip(image.astype(np.float32) * scale, 0, 255).astype(np.uint8)

    # Composite alpha channel over white background for document OCR readability.
    if channels == 4:
        warnings.append("Image has alpha channel; composited onto white background.")
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        image = np.clip(bgr * alpha + white * (1.0 - alpha), 0, 255).astype(np.uint8)
        channels = 3

    is_extremely_small = min(width, height) < extremely_small_dim
    is_extremely_large = max(width, height) > extremely_large_dim or (
        width * height > max_pixels
    )

    if is_extremely_small:
        warnings.append(
            f"Extremely small image ({width}x{height}); OCR accuracy may be limited."
        )
    if is_extremely_large:
        warnings.append(
            f"Extremely large image ({width}x{height}); resizing recommended to limit memory."
        )

    return ImageValidationResult(
        is_valid=True,
        image=image,
        file_path=file_path_str,
        file_size_bytes=file_size,
        extension=extension,
        width=width,
        height=height,
        channels=channels,
        dtype=str(image.dtype),
        is_extremely_small=is_extremely_small,
        is_extremely_large=is_extremely_large,
        warnings=warnings,
        errors=errors,
    )


def _native_center_crop(gray: np.ndarray, max_side: int = 600) -> np.ndarray:
    """Return a native-resolution center crop so INTER_AREA does not average out pixel noise."""
    h, w = gray.shape[:2]
    if h <= max_side and w <= max_side:
        return gray
    crop_h = min(h, max_side)
    crop_w = min(w, max_side)
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    return gray[y0 : y0 + crop_h, x0 : x0 + crop_w]


def _estimate_noise_mad(gray: np.ndarray) -> float:
    """Fast noise sigma estimator using Immerkaer's 3x3 high-pass kernel.

    Reference: J. Immerkaer, "Fast Noise Variance Estimation", CVIU 1996.
    Computes in O(N) using a single small convolution, ignoring large edges via MAD.
    Also blends in a high-frequency impulse check so sparse salt-and-pepper noise
    is not hidden by the median.
    """
    crop = _native_center_crop(gray, max_side=600)
    kernel = np.array(
        [[1, -2, 1], [-2, 4, -2], [1, -2, 1]],
        dtype=np.float32,
    )
    response = cv2.filter2D(crop.astype(np.float32), cv2.CV_32F, kernel)
    abs_resp = np.abs(response)
    # Use median absolute deviation to stay robust against crisp text strokes.
    mad = float(np.median(abs_resp))
    sigma_mad = mad / (0.6745 * 6.0)

    # Detect sparse impulse (salt-and-pepper) noise that may leave the median near zero.
    med = cv2.medianBlur(crop, 3)
    diff = np.abs(crop.astype(np.int16) - med.astype(np.int16))
    extremes = (crop <= 5) | (crop >= 250)
    impulse_ratio = float(np.mean(extremes & (diff > 60)))
    sigma_impulse = impulse_ratio * 250.0
    return max(0.0, sigma_mad, sigma_impulse)


def _estimate_illumination(gray: np.ndarray, grid: int = 4) -> Tuple[float, float]:
    """Estimate uneven illumination via coarse grid background percentiles.

    Uses the 80th percentile per cell to reflect background paper brightness
    rather than text density, returning (std across grid, corner darkening).
    """
    h, w = gray.shape[:2]
    if h < grid * 4 or w < grid * 4:
        return 0.0, 0.0

    cell_h = h // grid
    cell_w = w // grid
    bg_levels = np.zeros((grid, grid), dtype=np.float32)

    for r in range(grid):
        for c in range(grid):
            y0 = r * cell_h
            x0 = c * cell_w
            y1 = h if r == grid - 1 else (r + 1) * cell_h
            x1 = w if c == grid - 1 else (c + 1) * cell_w
            cell = gray[y0:y1, x0:x1]
            bg_levels[r, c] = float(np.percentile(cell, 80))

    illum_std = float(np.std(bg_levels))
    corners = np.array(
        [
            bg_levels[0, 0],
            bg_levels[0, -1],
            bg_levels[-1, 0],
            bg_levels[-1, -1],
        ],
        dtype=np.float32,
    )
    center = bg_levels[1 : grid - 1, 1 : grid - 1]
    corner_darkening = max(0.0, float(np.mean(center) - np.mean(corners)))
    return illum_std, corner_darkening


def compute_intensity_distribution(gray: np.ndarray, bins: int = 16) -> Dict[str, Any]:
    """Compute a compact grayscale intensity histogram summary."""
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 256]).ravel()
    total = float(hist.sum()) or 1.0
    probs = hist / total
    return {
        "bins": bins,
        "ratios": [round(float(p), 4) for p in probs],
    }


def assess_quality(
    gray: np.ndarray,
    *,
    color_image: Optional[np.ndarray] = None,
    file_size_bytes: int = 0,
    blur_threshold: float = 85.0,
    low_contrast_threshold: float = 35.0,
    dark_threshold: float = 85.0,
    bright_threshold: float = 235.0,
    noise_threshold: float = 2.5,
    uneven_illumination_threshold: float = 18.0,
) -> QualityMetrics:
    """Assess image quality indicators from a single grayscale array (plus optional BGR).

    Uses a downscaled copy internally for expensive spatial statistics so latency
    stays very low even on multi-megapixel inputs.
    """
    if gray.ndim == 3:
        raise ValueError("assess_quality expects a single-channel grayscale image.")

    height, width = gray.shape[:2]
    aspect_ratio = float(width) / float(height) if height > 0 else 0.0
    channels = (
        1
        if color_image is None or color_image.ndim == 2
        else int(color_image.shape[2])
    )

    sample = _to_analysis_scale(gray, max_side=800)

    mean_val = float(np.mean(sample))
    std_val = float(np.std(sample))
    p1, p5, p50, p95, p99 = [float(v) for v in np.percentile(sample, [1, 5, 50, 95, 99])]
    dynamic_range = p99 - p1

    dark_clip_ratio = float(np.mean(sample <= 10))
    bright_clip_ratio = float(np.mean(sample >= 245))

    laplacian_var = float(cv2.Laplacian(sample, cv2.CV_64F).var())
    # Estimate noise at native resolution so downscaling does not blur out pixel noise.
    noise_est = _estimate_noise_mad(gray)
    illum_std, corner_darkening = _estimate_illumination(sample)

    color_sat_mean = 0.0
    color_cast_strength = 0.0
    if color_image is not None and color_image.ndim == 3 and color_image.shape[2] == 3:
        small_bgr = _to_analysis_scale(color_image, max_side=400)
        b_mean, g_mean, r_mean = [float(v) for v in cv2.mean(small_bgr)[:3]]
        color_cast_strength = max(
            abs(r_mean - g_mean), abs(g_mean - b_mean), abs(r_mean - b_mean)
        )
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        color_sat_mean = float(np.mean(hsv[:, :, 1]))

    is_dark = p50 < dark_threshold
    is_bright = p50 > bright_threshold and (p95 - p5) < 45.0 and dynamic_range < 60.0
    # Use tail-aware dynamic range (p99 - p1) so crisp sparse dark text on white
    # paper is never misclassified as low contrast.
    is_low_contrast = dynamic_range < 70.0 or (
        std_val < low_contrast_threshold and dynamic_range < 140.0
    )
    is_blurry = laplacian_var < blur_threshold
    is_noisy = noise_est > noise_threshold
    is_uneven_lighting = (
        illum_std > uneven_illumination_threshold or corner_darkening > 22.0
    )

    issues: List[str] = []
    if is_dark:
        issues.append("dark_image")
    if is_bright:
        issues.append("overexposed_or_washed_out")
    if is_low_contrast:
        issues.append("low_contrast")
    if is_blurry:
        issues.append("blurry")
    if is_noisy:
        issues.append("noisy")
    if is_uneven_lighting:
        issues.append("uneven_lighting")

    return QualityMetrics(
        width=width,
        height=height,
        aspect_ratio=aspect_ratio,
        channels=channels,
        file_size_bytes=file_size_bytes,
        brightness_mean=mean_val,
        contrast_std=std_val,
        dynamic_range=dynamic_range,
        p5_intensity=p5,
        p50_intensity=p50,
        p95_intensity=p95,
        dark_clip_ratio=dark_clip_ratio,
        bright_clip_ratio=bright_clip_ratio,
        laplacian_variance=laplacian_var,
        noise_estimate=noise_est,
        illumination_std=illum_std,
        corner_darkening=corner_darkening,
        color_saturation_mean=color_sat_mean,
        color_cast_strength=color_cast_strength,
        is_dark=is_dark,
        is_bright=is_bright,
        is_low_contrast=is_low_contrast,
        is_blurry=is_blurry,
        is_noisy=is_noisy,
        is_uneven_lighting=is_uneven_lighting,
        issues=issues,
    )


def analyze_image_type(
    gray: np.ndarray,
    metrics: QualityMetrics,
) -> ImageTypeInfo:
    """Classify the image into a practical document category to guide pipeline routing."""
    reasons: List[str] = []
    is_dark_bg = metrics.p50_intensity < 100.0
    has_color_cast = metrics.color_cast_strength > 10.0 or metrics.color_saturation_mean > 22.0

    # Check border intensity uniformity to differentiate clean flat scans from photos.
    sample = _to_analysis_scale(gray, max_side=600)
    h, w = sample.shape[:2]
    margin_y = max(2, int(h * 0.04))
    margin_x = max(2, int(w * 0.04))
    borders = np.concatenate(
        [
            sample[:margin_y, :].ravel(),
            sample[-margin_y:, :].ravel(),
            sample[:, :margin_x].ravel(),
            sample[:, -margin_x:].ravel(),
        ]
    )
    border_std = float(np.std(borders))
    border_median = float(np.median(borders))

    # Photo score rises with uneven lighting, darker/textured borders, color cast, or noise.
    photo_score = 0.0
    if metrics.is_uneven_lighting:
        photo_score += 0.35
        reasons.append(f"uneven illumination (std={metrics.illumination_std:.1f})")
    if metrics.corner_darkening > 15.0:
        photo_score += 0.20
        reasons.append(f"corner darkening ({metrics.corner_darkening:.1f})")
    if has_color_cast:
        photo_score += 0.20
        reasons.append(
            f"color cast/saturation (cast={metrics.color_cast_strength:.1f}, sat={metrics.color_saturation_mean:.1f})"
        )
    if border_std > 28.0:
        photo_score += 0.20
        reasons.append(f"non-uniform borders (std={border_std:.1f})")
    if metrics.p95_intensity < 225.0 and border_median < 210.0 and not is_dark_bg:
        photo_score += 0.20
        reasons.append(f"gray/muted paper background (p95={metrics.p95_intensity:.1f})")
    if (metrics.p95_intensity - border_median) > 45.0 and not is_dark_bg:
        photo_score += 0.50
        reasons.append(
            f"contrasting outer border (p95={metrics.p95_intensity:.1f}, border_med={border_median:.1f})"
        )

    is_likely_photo = photo_score >= 0.45
    is_likely_scan = not is_likely_photo and border_std < 28.0

    if is_dark_bg:
        image_type = "dark_background"
        confidence = min(0.95, 0.55 + (100.0 - metrics.p50_intensity) / 200.0)
        reasons.append(f"dark median intensity ({metrics.p50_intensity:.1f})")
    elif is_likely_photo:
        image_type = "document_photo"
        confidence = min(0.95, photo_score)
    elif metrics.is_noisy:
        image_type = "noisy_document"
        confidence = min(0.9, 0.5 + metrics.noise_estimate / 15.0)
        reasons.append(f"elevated noise estimate ({metrics.noise_estimate:.2f})")
    elif metrics.is_low_contrast:
        image_type = "low_contrast"
        confidence = min(0.9, 0.55 + (40.0 - min(40.0, metrics.contrast_std)) / 80.0)
        reasons.append(f"low contrast (std={metrics.contrast_std:.1f})")
    else:
        image_type = "clean_scan"
        confidence = 0.8 if is_likely_scan else 0.55
        reasons.append("uniform background and low noise")

    return ImageTypeInfo(
        image_type=image_type,
        is_likely_scan=is_likely_scan,
        is_likely_photo=is_likely_photo,
        is_dark_background=is_dark_bg,
        has_color_cast=has_color_cast,
        confidence=confidence,
        reasons=reasons,
    )


def compare_quality(before: QualityMetrics, after: QualityMetrics) -> Dict[str, Any]:
    """Compare pre- and post-processing metrics strictly as diagnostic signals.

    NOTE: Visual quality improvements do NOT guarantee higher OCR accuracy. Actual
    OCR evaluation (see src/evaluator.py) is required to validate extraction gains.
    """
    return {
        "contrast_std_delta": round(after.contrast_std - before.contrast_std, 3),
        "dynamic_range_delta": round(after.dynamic_range - before.dynamic_range, 3),
        "laplacian_variance_delta": round(
            after.laplacian_variance - before.laplacian_variance, 3
        ),
        "illumination_std_delta": round(
            after.illumination_std - before.illumination_std, 3
        ),
        "noise_estimate_delta": round(after.noise_estimate - before.noise_estimate, 3),
        "issues_resolved": [i for i in before.issues if i not in after.issues],
        "issues_remaining": list(after.issues),
        "issues_introduced": [i for i in after.issues if i not in before.issues],
    }

