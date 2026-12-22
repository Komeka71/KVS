"""Color conversion, intelligent resizing, document detection, and geometry fixes.

Design goals:
- Keep original color image untouched when geometric cues benefit from color/edges.
- Perform expensive contour/angle analysis on downscaled working copies.
- Never apply unreliable rotations, skew corrections, or perspective warps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class DocumentDetectionResult:
    """Result of optional quadrilateral document boundary detection."""

    found: bool
    corners: Optional[np.ndarray]  # shape (4, 2), float32, ordered TL, TR, BR, BL
    confidence: float
    area_ratio: float
    reason: str


@dataclass
class OrientationResult:
    """Result of coarse 90-degree orientation detection."""

    angle: int  # 0, 90, 180, or 270 degrees clockwise to correct
    confidence: float
    method: str
    reason: str


@dataclass
class SkewResult:
    """Result of fine deskew angle estimation."""

    angle: float  # degrees to rotate counter-clockwise to align horizontally
    confidence: float
    method: str


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (or BGRA) image to grayscale once; return 2D images as-is."""
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def resize_image(
    image: np.ndarray,
    *,
    min_dim: int = 800,
    max_dim: int = 2200,
    allow_upscale: bool = True,
    max_upscale_factor: float = 2.0,
    upscale_interpolation: int = cv2.INTER_CUBIC,
) -> Tuple[np.ndarray, bool, float, str]:
    """Intelligently resize an image while preserving aspect ratio.

    Rules:
    - Downscale with cv2.INTER_AREA if the longest side exceeds ``max_dim``.
    - Only upscale if ``allow_upscale`` is True AND the shortest side is below
      ``min_dim`` (avoiding pointless enlargement of already-readable images).
    - Cap enlargement by ``max_upscale_factor`` to avoid inventing blur/artifacts.

    Returns:
        (resized_image, was_resized, scale_factor, reason)
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    shortest = min(h, w)

    if longest == 0 or shortest == 0:
        return image, False, 1.0, "empty_dimensions"

    if longest > max_dim:
        scale = max_dim / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, True, scale, f"downscaled_from_{w}x{h}_to_{new_w}x{new_h}"

    if allow_upscale and shortest < min_dim:
        raw_scale = min_dim / float(shortest)
        # Ensure upscaling never blows past max_dim.
        max_by_limit = max_dim / float(longest)
        scale = min(raw_scale, max_upscale_factor, max_by_limit)
        if scale > 1.05:
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            interp = (
                upscale_interpolation
                if upscale_interpolation in (cv2.INTER_CUBIC, cv2.INTER_LINEAR)
                else cv2.INTER_LINEAR
            )
            resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
            return resized, True, scale, f"upscaled_from_{w}x{h}_to_{new_w}x{new_h}"

    return image, False, 1.0, "within_target_dimensions"


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 quadrilateral points consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # top-left has smallest x + y
    ordered[2] = pts[np.argmax(s)]  # bottom-right has largest x + y

    diff = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(diff)]  # top-right has smallest y - x
    ordered[3] = pts[np.argmax(diff)]  # bottom-left has largest y - x
    return ordered


def _corner_angles_degrees(ordered: np.ndarray) -> np.ndarray:
    """Compute the 4 interior angles (degrees) of an ordered quadrilateral."""
    angles = []
    for i in range(4):
        p_prev = ordered[(i - 1) % 4]
        p_curr = ordered[i]
        p_next = ordered[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
        if denom < 1e-6:
            return np.zeros(4, dtype=np.float32)
        cos_theta = float(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
        angles.append(float(np.degrees(np.arccos(cos_theta))))
    return np.array(angles, dtype=np.float32)


def _score_document_quad(
    quad: np.ndarray,
    img_w: int,
    img_h: int,
    edges: np.ndarray,
    min_area_ratio: float,
    max_area_ratio: float,
) -> Tuple[float, float]:
    """Score a candidate quadrilateral on geometry and edge support.

    Returns (confidence in [0, 1], area_ratio).
    """
    img_area = float(img_w * img_h)
    area = float(cv2.contourArea(quad))
    area_ratio = area / img_area if img_area > 0 else 0.0

    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return 0.0, area_ratio

    if not cv2.isContourConvex(quad):
        return 0.0, area_ratio

    ordered = order_points(quad)
    angles = _corner_angles_degrees(ordered)
    if np.any(angles < 45.0) or np.any(angles > 135.0):
        return 0.0, area_ratio

    # Edge length sanity: reject degenerate thin slivers.
    top_w = float(np.linalg.norm(ordered[1] - ordered[0]))
    bot_w = float(np.linalg.norm(ordered[2] - ordered[3]))
    left_h = float(np.linalg.norm(ordered[3] - ordered[0]))
    right_h = float(np.linalg.norm(ordered[2] - ordered[1]))
    min_edge = min(top_w, bot_w, left_h, right_h)
    if min_edge < min(img_w, img_h) * 0.2:
        return 0.0, area_ratio

    avg_w = 0.5 * (top_w + bot_w)
    avg_h = 0.5 * (left_h + right_h)
    aspect = max(avg_w, avg_h) / max(1.0, min(avg_w, avg_h))
    if aspect > 2.6:
        return 0.0, area_ratio

    # Rectangularity: mean closeness of interior angles to 90 degrees.
    angle_dev = float(np.mean(np.abs(angles - 90.0)))
    angle_score = max(0.0, 1.0 - angle_dev / 45.0)

    # Opposite-side symmetry (moderate perspective still keeps ratios reasonable).
    w_sym = min(top_w, bot_w) / max(top_w, bot_w)
    h_sym = min(left_h, right_h) / max(left_h, right_h)
    sym_score = 0.5 * (w_sym + h_sym)

    # Area preference: ideal captured document covers ~45%-90% of frame.
    if 0.35 <= area_ratio <= 0.92:
        area_score = 1.0
    elif area_ratio < 0.35:
        area_score = (area_ratio - min_area_ratio) / max(1e-6, 0.35 - min_area_ratio)
    else:
        area_score = (max_area_ratio - area_ratio) / max(1e-6, max_area_ratio - 0.92)
    area_score = float(np.clip(area_score, 0.0, 1.0))

    # Measure edge support directly along the polygon perimeter.
    mask = np.zeros(edges.shape, dtype=np.uint8)
    cv2.polylines(mask, [np.round(ordered).astype(np.int32)], True, 255, thickness=3)
    edge_support = float(np.mean((edges > 0)[mask > 0])) if np.any(mask > 0) else 0.0
    edge_score = float(np.clip(edge_support / 0.35, 0.0, 1.0))

    confidence = (
        0.30 * area_score
        + 0.30 * angle_score
        + 0.20 * sym_score
        + 0.20 * edge_score
    )
    return float(np.clip(confidence, 0.0, 1.0)), area_ratio


def detect_document_corners(
    image: np.ndarray,
    *,
    working_max_dim: int = 700,
    min_area_ratio: float = 0.20,
    max_area_ratio: float = 0.97,
    min_confidence: float = 0.55,
) -> DocumentDetectionResult:
    """Detect a plausible document quadrilateral using Canny + contour approximation.

    Does NOT blindly pick the largest contour; candidates are scored on convexity,
    area ratio, corner angles, opposite-side symmetry, and Canny edge support.
    Runs once on a downscaled copy for speed.
    """
    h, w = image.shape[:2]
    if h < 100 or w < 100:
        return DocumentDetectionResult(
            False, None, 0.0, 0.0, "image_too_small_for_detection"
        )

    gray = to_grayscale(image)
    longest = max(h, w)
    scale = min(1.0, working_max_dim / float(longest))
    if scale < 1.0:
        small = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray

    sh, sw = small.shape[:2]
    blurred = cv2.GaussianBlur(small, (5, 5), 0)

    # Adaptive Canny thresholds based on image median intensity.
    med = float(np.median(blurred))
    low = int(max(15, 0.66 * med))
    high = int(min(240, max(low + 40, 1.33 * med)))
    edges = cv2.Canny(blurred, low, high)

    # Close tiny gaps along paper borders without merging distant clutter.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return DocumentDetectionResult(False, None, 0.0, 0.0, "no_contours_found")

    # Inspect only the top 8 contours by area to keep runtime bounded.
    candidates = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    best_conf = 0.0
    best_area_ratio = 0.0
    best_quad: Optional[np.ndarray] = None

    for contour in candidates:
        peri = cv2.arcLength(contour, True)
        if peri < 50:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) != 4:
            # Try convex hull once if small notches broke the 4-corner approximation.
            hull = cv2.convexHull(contour)
            hull_peri = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, 0.03 * hull_peri, True)
            if len(approx) != 4:
                continue

        conf, area_ratio = _score_document_quad(
            approx, sw, sh, edges, min_area_ratio, max_area_ratio
        )
        if conf > best_conf:
            best_conf = conf
            best_area_ratio = area_ratio
            best_quad = approx

    if best_quad is None or best_conf < min_confidence:
        return DocumentDetectionResult(
            found=False,
            corners=None,
            confidence=best_conf,
            area_ratio=best_area_ratio,
            reason=f"low_confidence ({best_conf:.2f} < {min_confidence:.2f})",
        )

    ordered_small = order_points(best_quad)
    inv_scale = 1.0 / scale
    ordered_full = ordered_small * inv_scale
    ordered_full[:, 0] = np.clip(ordered_full[:, 0], 0, w - 1)
    ordered_full[:, 1] = np.clip(ordered_full[:, 1], 0, h - 1)

    return DocumentDetectionResult(
        found=True,
        corners=ordered_full.astype(np.float32),
        confidence=best_conf,
        area_ratio=best_area_ratio,
        reason="valid_quadrilateral_detected",
    )


def needs_perspective_correction(
    corners: np.ndarray,
    img_w: int,
    img_h: int,
    *,
    margin_ratio: float = 0.03,
    angle_tolerance_deg: float = 3.0,
) -> bool:
    """Return True if detected corners differ meaningfully from an upright flat scan."""
    ordered = order_points(corners)
    angles = _corner_angles_degrees(ordered)
    if float(np.max(np.abs(angles - 90.0))) > angle_tolerance_deg:
        return True

    # If borders are noticeably inside the image frame, cropping/warping helps.
    tl, tr, br, bl = ordered
    dx_margin = min(tl[0], bl[0], img_w - 1 - tr[0], img_w - 1 - br[0]) / max(1.0, img_w)
    dy_margin = min(tl[1], tr[1], img_h - 1 - bl[1], img_h - 1 - br[1]) / max(1.0, img_h)
    return max(dx_margin, dy_margin) > margin_ratio


def crop_document(
    image: np.ndarray,
    corners: np.ndarray,
    *,
    padding_px: int = 0,
) -> np.ndarray:
    """Crop the axis-aligned bounding box around detected document corners."""
    h, w = image.shape[:2]
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    x_min = max(0, int(np.floor(np.min(pts[:, 0]))) - padding_px)
    y_min = max(0, int(np.floor(np.min(pts[:, 1]))) - padding_px)
    x_max = min(w, int(np.ceil(np.max(pts[:, 0]))) + padding_px)
    y_max = min(h, int(np.ceil(np.max(pts[:, 1]))) + padding_px)
    if x_max - x_min < 20 or y_max - y_min < 20:
        return image
    return image[y_min:y_max, x_min:x_max].copy()


def apply_perspective_transform(
    image: np.ndarray,
    corners: np.ndarray,
    *,
    min_output_dim: int = 100,
    max_aspect_distortion: float = 1.8,
) -> Tuple[np.ndarray, bool, str]:
    """Warp a quadrilateral document region to a top-down rectangular view.

    Validates output dimensions and aspect ratio; falls back to the input image
    if the transform would distort or collapse the document.
    """
    src_h, src_w = image.shape[:2]
    ordered = order_points(corners)
    tl, tr, br, bl = ordered

    width_bottom = float(np.linalg.norm(br - bl))
    width_top = float(np.linalg.norm(tr - tl))
    max_width = max(1, int(round(max(width_bottom, width_top))))

    height_right = float(np.linalg.norm(tr - br))
    height_left = float(np.linalg.norm(tl - bl))
    max_height = max(1, int(round(max(height_right, height_left))))

    if max_width < min_output_dim or max_height < min_output_dim:
        return image, False, "output_dimensions_too_small"

    # Reject transforms that heavily collapse one axis relative to the source quad.
    min_w = min(width_bottom, width_top)
    min_h = min(height_right, height_left)
    if min_w < 1 or min_h < 1:
        return image, False, "degenerate_quadrilateral"
    if max(max_width / min_w, max_height / min_h) > max_aspect_distortion:
        return image, False, "excessive_perspective_distortion"

    # Clamp output size so a noisy corner cannot blow up memory.
    max_allowed_w = int(src_w * 1.25)
    max_allowed_h = int(src_h * 1.25)
    if max_width > max_allowed_w or max_height > max_allowed_h:
        return image, False, "output_exceeds_safe_bounds"

    dst = np.array(
        [
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (max_width, max_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if warped is None or warped.size == 0:
        return image, False, "warp_returned_empty_image"

    return warped, True, f"warped_to_{max_width}x{max_height}"


def _prepare_binary_for_geometry(gray: np.ndarray, max_dim: int = 800) -> np.ndarray:
    """Create a lightweight downscaled inverted binary image (text=255, bg=0)."""
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest > max_dim:
        scale = max_dim / float(longest)
        small = cv2.resize(
            gray,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = gray

    # Adaptive Gaussian handles shadowed photos better than global Otsu for line detection.
    binary = cv2.adaptiveThreshold(
        small,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        15,
    )
    return binary


def detect_orientation_projection(gray: np.ndarray) -> OrientationResult:
    """Lightweight 90-degree orientation check via horizontal vs vertical projection variance.

    Horizontal text lines produce sharp alternating peaks and valleys along the Y axis
    (high row-sum variance) compared to column sums. If the document is rotated 90°/270°,
    the column-sum variance dominates strongly. Note: projection profiles cannot
    distinguish 0° from 180° (upside down) — use OSD when 180° detection is required.
    """
    binary = _prepare_binary_for_geometry(gray, max_dim=700)
    # Trim 5% borders to reduce frame lines / shadow edges.
    h, w = binary.shape[:2]
    my, mx = int(h * 0.05), int(w * 0.05)
    roi = binary[my : max(my + 1, h - my), mx : max(mx + 1, w - mx)]
    if roi.size == 0:
        return OrientationResult(0, 0.0, "projection_profile", "empty_roi")

    fg_frac = float(np.mean(roi > 0))
    if fg_frac < 0.005 or fg_frac > 0.70:
        return OrientationResult(0, 0.0, "projection_profile", "insufficient_text_signal")

    row_sums = np.mean(roi, axis=1).astype(np.float32)
    col_sums = np.mean(roi, axis=0).astype(np.float32)

    row_var = float(np.var(row_sums))
    col_var = float(np.var(col_sums))

    total = row_var + col_var
    if total < 1e-6:
        return OrientationResult(0, 0.0, "projection_profile", "flat_projection")

    ratio = col_var / max(row_var, 1e-6)
    if ratio > 1.85:
        confidence = float(np.clip((ratio - 1.5) / 2.5, 0.0, 0.95))
        return OrientationResult(
            angle=90,
            confidence=confidence,
            method="projection_profile",
            reason=f"vertical_line_dominance (col/row_var={ratio:.2f})",
        )

    confidence = float(np.clip((1.0 / max(ratio, 0.05) - 1.0) / 2.5, 0.0, 0.95))
    return OrientationResult(
        angle=0,
        confidence=confidence,
        method="projection_profile",
        reason=f"horizontal_lines_dominant (col/row_var={ratio:.2f})",
    )


def detect_orientation_osd(gray: np.ndarray) -> OrientationResult:
    """Optional Tesseract OSD-based orientation check (detects 0/90/180/270).

    Used only when explicitly enabled (e.g. Accuracy mode) because OSD is slower
    than projection profiles. Falls back gracefully if Tesseract is unavailable.
    """
    try:
        import pytesseract
    except ImportError:
        return OrientationResult(0, 0.0, "tesseract_osd", "pytesseract_not_installed")

    try:
        osd = pytesseract.image_to_osd(gray, output_type=pytesseract.Output.DICT)
    except Exception as exc:
        return OrientationResult(0, 0.0, "tesseract_osd", f"osd_failed: {exc}")

    rotate = int(osd.get("rotate", 0)) % 360
    conf = float(osd.get("orientation_conf", 0.0))
    # Normalize Tesseract OSD confidence (typically 0..15+) into [0, 1].
    norm_conf = float(np.clip(conf / 10.0, 0.0, 1.0))
    if rotate not in (0, 90, 180, 270):
        rotate = 0
    return OrientationResult(
        angle=rotate,
        confidence=norm_conf,
        method="tesseract_osd",
        reason=f"osd_rotate={rotate}_raw_conf={conf:.2f}",
    )


def correct_orientation(
    image: np.ndarray,
    angle: int,
) -> Tuple[np.ndarray, bool]:
    """Rotate an image by an exact right-angle multiple (90, 180, or 270 clockwise)."""
    angle = int(angle) % 360
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), True
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180), True
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE), True
    return image, False


def _projection_score(binary: np.ndarray, angle: float) -> float:
    """Measure horizontal line sharpness after rotating by ``angle`` degrees."""
    h, w = binary.shape[:2]
    center = (w * 0.5, h * 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        binary,
        matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    row_sums = np.sum(rotated > 0, axis=1).astype(np.float32)
    # Maximize variance of consecutive row differences (sharp text line transitions).
    diffs = np.diff(row_sums)
    return float(np.mean(diffs * diffs))


def estimate_skew_projection(
    gray: np.ndarray,
    *,
    max_angle: float = 12.0,
    coarse_step: float = 2.0,
    fine_step: float = 0.5,
) -> SkewResult:
    """Estimate small skew angles using a fast two-stage projection profile search."""
    binary = _prepare_binary_for_geometry(gray, max_dim=600)
    # Trim 6% margins to ignore skewed photo borders/shadows.
    h, w = binary.shape[:2]
    my, mx = int(h * 0.06), int(w * 0.06)
    roi = binary[my : max(my + 1, h - my), mx : max(mx + 1, w - mx)]
    if roi.size == 0 or float(np.mean(roi > 0)) < 0.005:
        return SkewResult(0.0, 0.0, "projection_profile")

    coarse_angles = np.arange(-max_angle, max_angle + coarse_step * 0.5, coarse_step)
    coarse_scores = [_projection_score(roi, float(a)) for a in coarse_angles]
    best_coarse_idx = int(np.argmax(coarse_scores))
    best_coarse_angle = float(coarse_angles[best_coarse_idx])
    zero_score = _projection_score(roi, 0.0)

    fine_angles = np.arange(
        max(-max_angle, best_coarse_angle - coarse_step),
        min(max_angle, best_coarse_angle + coarse_step) + fine_step * 0.5,
        fine_step,
    )
    fine_scores = [_projection_score(roi, float(a)) for a in fine_angles]
    best_fine_idx = int(np.argmax(fine_scores))
    best_angle = float(fine_angles[best_fine_idx])
    best_score = fine_scores[best_fine_idx]

    # Confidence measures how clearly the peak stands out above zero/median score.
    median_score = float(np.median(coarse_scores))
    if best_score <= 1e-6:
        return SkewResult(0.0, 0.0, "projection_profile")

    prominence = (best_score - median_score) / best_score
    gain_over_zero = (best_score - zero_score) / max(zero_score, 1e-6)
    if abs(best_angle) < 0.5:
        return SkewResult(0.0, float(np.clip(prominence, 0.0, 1.0)), "projection_profile")

    confidence = float(
        np.clip(0.5 * prominence + 0.5 * min(1.0, gain_over_zero * 3.0), 0.0, 1.0)
    )
    return SkewResult(angle=best_angle, confidence=confidence, method="projection_profile")


def estimate_skew_hough(
    gray: np.ndarray,
    *,
    max_angle: float = 15.0,
) -> SkewResult:
    """Estimate skew using median angle of near-horizontal Hough line segments."""
    binary = _prepare_binary_for_geometry(gray, max_dim=800)
    h, w = binary.shape[:2]
    edges = cv2.Canny(binary, 50, 150)
    min_len = max(40, int(w * 0.15))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=min_len,
        maxLineGap=20,
    )
    if lines is None or len(lines) == 0:
        return SkewResult(0.0, 0.0, "hough_lines")

    angles = []
    # OpenCV 4 returns shape (N, 1, 4); OpenCV 5 may return (N, 4).
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in line]
        dx = x2 - x1
        dy = y2 - y1
        if abs(dx) < 1e-3:
            continue
        deg = float(np.degrees(np.arctan2(dy, dx)))
        if abs(deg) <= max_angle:
            angles.append(deg)

    if len(angles) < 3:
        return SkewResult(0.0, 0.0, "hough_lines")

    median_angle = float(np.median(angles))
    std_angle = float(np.std(angles))
    consistency = float(np.clip(1.0 - std_angle / 8.0, 0.0, 1.0))
    count_factor = float(np.clip(len(angles) / 15.0, 0.2, 1.0))
    # Rotate by -median_angle in image coords to level lines.
    return SkewResult(
        angle=median_angle,
        confidence=consistency * count_factor,
        method="hough_lines",
    )


def estimate_skew_min_area_rect(
    gray: np.ndarray,
    *,
    max_angle: float = 15.0,
) -> SkewResult:
    """Estimate skew from the minimum-area bounding rectangle of foreground pixels."""
    binary = _prepare_binary_for_geometry(gray, max_dim=700)
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 200:
        return SkewResult(0.0, 0.0, "min_area_rect")

    # Convert (row, col) -> (x, y)
    pts = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(pts)
    angle = float(rect[-1])
    w, h = rect[1]

    # OpenCV minAreaRect angle normalization to [-45, 45]
    if w < h:
        angle = angle - 90.0
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0

    if abs(angle) > max_angle:
        return SkewResult(0.0, 0.0, "min_area_rect")

    # Higher aspect ratio of the text block yields better reliability.
    aspect = max(w, h) / max(1.0, min(w, h))
    confidence = float(np.clip((aspect - 1.0) / 1.5, 0.25, 0.80))
    return SkewResult(angle=-angle, confidence=confidence, method="min_area_rect")


def deskew_image(
    image: np.ndarray,
    angle: float,
    *,
    min_angle: float = 0.5,
    max_angle: float = 15.0,
) -> Tuple[np.ndarray, bool]:
    """Rotate image by ``angle`` degrees using warpAffine if angle is meaningful.

    Uses the border median intensity as background fill to avoid sharp black corners
    that confuse OCR layout segmentation.
    """
    if abs(angle) < min_angle or abs(angle) > max_angle:
        return image, False

    h, w = image.shape[:2]
    center = (w * 0.5, h * 0.5)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # Expand canvas slightly so rotated text corners are never clipped.
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(round(h * sin + w * cos))
    new_h = int(round(h * cos + w * sin))
    matrix[0, 2] += (new_w * 0.5) - center[0]
    matrix[1, 2] += (new_h * 0.5) - center[1]

    if image.ndim == 2:
        border_val = float(np.median(np.concatenate([image[0, :], image[-1, :]])))
    else:
        edge_pixels = np.vstack([image[0, :, :], image[-1, :, :]])
        border_val = tuple(float(v) for v in np.median(edge_pixels, axis=0))

    rotated = cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    return rotated, True

