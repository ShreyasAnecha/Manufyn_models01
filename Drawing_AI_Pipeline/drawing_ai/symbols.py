"""Stage 3 — symbol recovery backstop.

Even on clean crops OCR occasionally substitutes symbols with lookalike
ASCII (Ø→0/O/Q/φ, ±→+/-, °→o, Ra→RA). This module normalizes text and,
when text evidence is ambiguous, checks the crop image itself (template-free
geometric tests) to confirm a diameter circle-slash or a GD&T frame border.
"""
from __future__ import annotations
import re

import cv2
import numpy as np

# textual normalization: OCR confusion -> canonical
_TEXT_FIXES = [
    (re.compile(r"(?<![\w.])[OQoøφΦ⌀](?=\s?\.?\d)"), "Ø"),       # O.500 -> Ø.500
    (re.compile(r"(?<=\d)\s*\+\s*/\s*-\s*(?=[\d.])"), "±"),       # +/- -> ±
    (re.compile(r"(?<=\d)\s*\+\-\s*(?=[\d.])"), "±"),
    (re.compile(r"(?<=\d)\s*(?:deg|DEG|º|˚|o)\b"), "°"),
    (re.compile(r"\bR\s*A\b", re.I), "Ra"),
    (re.compile(r"\bM\s+(?=\d)"), "M"),                            # M 8 -> M8
    (re.compile(r"[|]"), "1"),
    (re.compile(r"\s{2,}"), " "),
]

GDT_CHARS = "⌖⌭⌯⌰⊥∥∠◎○⌒—"          # position, cylindricity, etc.
GDT_NAMES = {
    "⌖": "Position", "◎": "Concentricity", "○": "Circularity", "⌭": "Cylindricity",
    "⊥": "Perpendicularity", "∥": "Parallelism", "∠": "Angularity",
    "⌒": "Profile of line", "⌓": "Profile of surface", "—": "Straightness",
    "⌰": "Total runout", "↗": "Circular runout", "⌱": "Flatness",
}


def normalize_text(text: str) -> str:
    t = text.strip()
    for pat, rep in _TEXT_FIXES:
        t = pat.sub(rep, t)
    return t.strip()


# ---------------------------------------------------------------------- #
# image-level backstops (run only when text evidence is weak)
# ---------------------------------------------------------------------- #
def looks_like_diameter(crop: np.ndarray) -> bool:
    """Detect a circle-with-slash glyph via Hough circle in the left third."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape
    if h < 12:
        return False
    left = gray[:, : max(12, w // 3)]
    circles = cv2.HoughCircles(left, cv2.HOUGH_GRADIENT, dp=1.2,
                               minDist=h, param1=120, param2=26,
                               minRadius=max(4, h // 4), maxRadius=h)
    if circles is None:
        return False
    # confirm the slash: Ø has a ~45-135° stroke crossing the circle; digits don't
    x, y, r = circles[0][0]
    x0, y0 = int(max(0, x - r)), int(max(0, y - r))
    roi = left[y0:int(y + r), x0:int(x + r)]
    if roi.size == 0:
        return False
    edges = cv2.Canny(roi, 60, 150)
    seg_len = max(6, int(1.2 * r))
    lines = cv2.HoughLinesP(edges, 1, 3.1416 / 180, threshold=10,
                            minLineLength=seg_len, maxLineGap=2)
    if lines is None:
        return False
    import math
    for l in lines[:, 0]:
        ang = abs(math.degrees(math.atan2(l[3] - l[1], l[2] - l[0]))) % 180
        if 25 <= ang <= 155 and not (80 <= ang <= 100):   # diagonal, not vertical
            return True
    return False


def looks_like_gdt_frame(crop: np.ndarray) -> bool:
    """GD&T feature-control frames are rectangles split by vertical dividers."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 25, 15)
    h, w = bw.shape
    v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(6, int(h * 0.7))))
    verticals = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_k)
    cols = (verticals.sum(axis=0) > 0.6 * 255 * h).astype(np.uint8)
    # count distinct vertical divider groups
    dividers = int(np.count_nonzero(np.diff(np.concatenate(([0], cols))) == 1))
    return dividers >= 3        # frame border + at least one internal divider


def recover(text: str, crop: np.ndarray) -> str:
    """Full backstop: normalize text, then repair missing Ø using the image."""
    t = normalize_text(text)
    if "Ø" not in t and re.match(r"^\s*\.?\d", t) and looks_like_diameter(crop):
        t = "Ø" + t.lstrip()
    return t
