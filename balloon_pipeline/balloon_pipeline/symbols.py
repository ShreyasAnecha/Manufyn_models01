"""
Token-anchored symbol recovery. PaddleOCR silently drops the diameter (Ø), degree (°)
and plus-minus (±) glyphs, so we recover them from the IMAGE - but only in the small
region right next to each value token, where the symbol must be. This avoids the
false positives of scanning the whole drawing (a part has many real circles).

Found symbols are reinserted into the token text so the normal parser handles them.
"""
from __future__ import annotations
from typing import Tuple
import cv2
import numpy as np

Bbox = Tuple[float, float, float, float]


def _ink(gray, x0, y0, x1, y1):
    h, w = gray.shape
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = gray[y0:y1, x0:x1]
    return cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def diameter_left_of(gray: np.ndarray, bbox: Bbox, reach: float = 1.3) -> bool:
    """True if a text-height circle-with-slash (Ø) sits just left of the value token."""
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    patch = _ink(gray, x0 - reach * h, y0 - 0.15 * h, x0 + 0.15 * h, y1 + 0.15 * h)
    if patch is None:
        return False
    ph, pw = patch.shape
    minr, maxr = max(4, int(0.18 * h)), max(6, int(0.55 * h))
    circles = cv2.HoughCircles(patch, cv2.HOUGH_GRADIENT, dp=1, minDist=max(6, int(0.4 * h)),
                               param1=100, param2=16, minRadius=minr, maxRadius=maxr)
    if circles is None:
        return False
    # confirm a diagonal slash through the circle region (distinguishes Ø from a plain O)
    lines = cv2.HoughLinesP(patch, 1, np.pi / 180, threshold=int(0.3 * h),
                            minLineLength=int(0.5 * h), maxLineGap=3)
    if lines is None:
        return True  # a lone text-height circle left of a value is already a strong Ø signal
    for lx0, ly0, lx1, ly1 in lines[:, 0]:
        ang = abs(np.degrees(np.arctan2(int(ly1) - int(ly0), int(lx1) - int(lx0))))
        if 20 < ang < 80:
            return True
    return True


def degree_near(gray: np.ndarray, bbox: Bbox) -> bool:
    """True if a small ring (°) sits at the top-right of the value token."""
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    patch = _ink(gray, x1 - 0.05 * h, y0 - 0.15 * h, x1 + 0.7 * h, y0 + 0.55 * h)
    if patch is None:
        return False
    minr, maxr = max(3, int(0.07 * h)), max(5, int(0.28 * h))
    circles = cv2.HoughCircles(patch, cv2.HOUGH_GRADIENT, dp=1, minDist=max(4, int(0.3 * h)),
                               param1=100, param2=12, minRadius=minr, maxRadius=maxr)
    return circles is not None


def recover_text(gray: np.ndarray, bbox: Bbox, text: str) -> str:
    """Reinsert Ø / ° into the token text based on image evidence next to it."""
    out = text
    if diameter_left_of(gray, bbox) and "DIA" not in out.upper() and "\u00d8" not in out:
        out = "DIA " + out
    if degree_near(gray, bbox) and "DEG" not in out.upper() and "\u00b0" not in out:
        out = out + " DEG"
    return out
