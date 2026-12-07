"""
Preprocessing for raster (scanned/photographed) drawings. Quality here directly caps OCR
recall, so this is where to invest for image-only inputs.

Pipeline: grayscale -> deskew -> upscale (if low DPI) -> denoise -> adaptive binarize.
Each step is toggleable via Config so you can A/B its effect on your own drawings.
"""
from __future__ import annotations
import cv2
import numpy as np


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def estimate_skew(gray: np.ndarray, max_deg: float = 15.0) -> float:
    """Estimate small in-plane rotation via the dominant angle of detected line segments."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=200,
                            minLineLength=max(gray.shape) // 4, maxLineGap=20)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines[:, 0]:
        ang = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # normalize to nearest horizontal/vertical
        ang = ((ang + 45) % 90) - 45
        if abs(ang) <= max_deg:
            angles.append(ang)
    if not angles:
        # Fallback for sparse pages: angle of the min-area rect around dark (ink) pixels.
        inv = cv2.bitwise_not(gray)
        coords = np.column_stack(np.where(inv > 50))
        if coords.shape[0] < 50:
            return 0.0
        rect_ang = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))[-1]
        rect_ang = ((rect_ang + 45) % 90) - 45
        return float(rect_ang) if abs(rect_ang) <= max_deg else 0.0
    return float(np.median(angles))


def rotate(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.1:
        return rgb
    h, w = rgb.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def upscale_if_small(rgb: np.ndarray, current_dpi: int, min_dpi: int) -> np.ndarray:
    if current_dpi and current_dpi < min_dpi:
        f = min_dpi / current_dpi
        return cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return rgb


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, h=7)


def binarize(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, blockSize=25, C=10)


def run(rgb: np.ndarray, dpi: int, cfg) -> dict:
    """Return dict with the RGB image used for balloon overlay and the cleaned image fed to OCR."""
    gray = to_gray(rgb)

    angle = 0.0
    if cfg.deskew_enabled:
        angle = estimate_skew(gray, cfg.max_deskew_deg)
        rgb = rotate(rgb, angle)
        gray = to_gray(rgb)

    rgb = upscale_if_small(rgb, dpi, cfg.min_ocr_dpi)
    gray = to_gray(rgb)

    ocr_img = gray
    if cfg.denoise_enabled:
        ocr_img = denoise(ocr_img)
    if cfg.binarize_enabled:
        ocr_img = binarize(ocr_img)

    return {"overlay_rgb": rgb, "ocr_image": ocr_img, "skew_corrected_deg": angle}
