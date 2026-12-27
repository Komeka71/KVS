"""Adaptive OpenCV preprocessing & fast deskew — exact same logic as latest Week 1."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(img: np.ndarray) -> np.ndarray:
    # 1. Upscale only small receipts so text is crisp
    h, w = img.shape[:2]
    if max(h, w) < 1200:
        scale = 1200 / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    # 2. Check lighting & contrast before filtering so clean photos aren't degraded
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=35)
    bg_std = float(np.std(background))
    contrast = float(np.std(gray))
    noise_est = float(np.std(cv2.Laplacian(gray, cv2.CV_64F)))

    work = gray
    if noise_est > 18:
        work = cv2.bilateralFilter(work, 5, 35, 35)
    if bg_std > 25:
        work = cv2.divide(work, background, scale=255)
    if contrast < 55:
        work = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8)).apply(work)
    return work


def enhance_for_worst_image(img: np.ndarray) -> np.ndarray:
    """Stronger cleaning + sharpening fallback for blurry, faded, noisy, or heavily shadowed receipts."""
    h, w = img.shape[:2]
    if max(h, w) < 1600:
        scale = 1600 / max(h, w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)
    background = cv2.GaussianBlur(denoised, (0, 0), sigmaX=45)
    flat = cv2.divide(denoised, background, scale=255)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(flat)

    # Unsharp mask to crisp up blurry/faint text strokes
    blur = cv2.GaussianBlur(clahe, (0, 0), sigmaX=1.2)
    return cv2.addWeighted(clahe, 1.5, blur, -0.5, 0)


def deskew_image(img: np.ndarray) -> tuple[np.ndarray, float]:
    # Fast OpenCV deskew on merged horizontal text lines (never flips portrait receipts 90 deg)
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles = []
    for cnt in contours:
        (_, _), (rw, rh), ang = cv2.minAreaRect(cnt)
        # Normalize so rw is always the longer side (text line width)
        if rw < rh:
            rw, rh = rh, rw
            ang += 90
        if ang > 45:
            ang -= 90
        elif ang < -45:
            ang += 90
        if rw > 60 and rw > rh * 3 and abs(ang) < 15:
            angles.append(ang)

    tilt = float(np.median(angles)) if len(angles) >= 3 else 0.0
    if abs(tilt) < 0.5:
        return img, 0.0

    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1.0)
    rotated = cv2.warpAffine(
        img, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated, tilt
