"""
Region masking. Drawings have two kinds of text that are NOT part characteristics:
the title block (bottom / bottom-right grid of cells) and the border margin (zone
numbers 1-4 and letters A-F in the ring between the outer and inner frame).

We find these purely from geometry (largest nested rectangles + densest line-grid)
plus a vocabulary of standard title-block field words. Nothing here is tuned to a
specific drawing - every ISO/ASME sheet shares this structure.
"""
from __future__ import annotations
from typing import List, Tuple
import cv2
import numpy as np

# Standard title-block / notes field words. General across drawings.
TITLE_BLOCK_WORDS = {
    "SCALE", "SHEET", "WEIGHT", "MATERIAL", "REVISION", "REV", "DWG", "NO",
    "DRAWN", "CHK", "CHKD", "APPV", "APPVD", "MFG", "TITLE", "FINISH", "DEBURR",
    "DIMENSIONS", "TOLERANCE", "TOLERANCES", "UNLESS", "OTHERWISE", "SPECIFIED",
    "MILLIMETERS", "NAME", "SIGNATURE", "DATE", "LINEAR", "ANGULAR", "SURFACE",
    "EDGES", "BREAK", "SHARP", "DO", "NOT", "QA", "Q.A",
    "A0", "A1", "A2", "A3", "A4",  # sheet sizes
}

Rect = Tuple[int, int, int, int]  # x0,y0,x1,y1


def _long_lines(gray: np.ndarray, axis: str, min_frac: float = 0.20) -> np.ndarray:
    """Binary mask of long horizontal or vertical lines via morphology."""
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = gray.shape
    if axis == "h":
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(w * min_frac)), 1))
    else:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(h * min_frac))))
    return cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua else 0.0


def find_borders(gray: np.ndarray) -> List[Rect]:
    """Return the two largest DISTINCT nested rectangles (outer + inner sheet frame)."""
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    cnts, _ = cv2.findContours(bw, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    area_img = gray.shape[0] * gray.shape[1]
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if 0.25 * area_img < w * h < 0.999 * area_img:
            rects.append((x, y, x + w, y + h))
    rects.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
    uniq: List[Rect] = []
    for r in rects:
        if all(_iou(r, u) < 0.95 for u in uniq):  # drop doubled contours of the same line
            uniq.append(r)
    return uniq[:2]


def find_title_block(gray: np.ndarray, band: float = 0.30, edge: float = 0.03) -> Rect | None:
    """
    Title block = the dense cluster of line crossings in the bottom/right bands. A sheet
    frame only contributes 4 isolated corner crossings, so requiring DENSITY (multiple
    crossings per cell) separates the title-block grid from the frame. Heuristic by nature;
    the field-word vocabulary in build_exclusions is the reliable backstop.
    """
    from collections import Counter
    h_lines = _long_lines(gray, "h", 0.03)
    v_lines = _long_lines(gray, "v", 0.02)
    inter = cv2.bitwise_and(cv2.dilate(h_lines, None, iterations=3),
                            cv2.dilate(v_lines, None, iterations=3))
    n, _, _, cent = cv2.connectedComponentsWithStats(inter, 8)
    if n <= 1:
        return None
    H, W = gray.shape
    pts = cent[1:]  # centroid (x, y) of each crossing blob
    xs, ys = pts[:, 0], pts[:, 1]
    keep = ((xs > edge * W) & (xs < (1 - edge) * W) & (ys > edge * H) & (ys < (1 - edge) * H)
            & ((ys > (1 - band) * H) | (xs > (1 - band) * W)))
    pts = pts[keep]
    if len(pts) < 4:
        return None
    cell = max(20, int(0.05 * max(H, W)))
    counts = Counter((int(p[0] // cell), int(p[1] // cell)) for p in pts)
    dense = [c for c, k in counts.items() if k >= 2]
    if not dense:
        return None
    cxs = [c[0] for c in dense]
    cys = [c[1] for c in dense]
    return (min(cxs) * cell, min(cys) * cell, (max(cxs) + 1) * cell, (max(cys) + 1) * cell)


def build_exclusions(gray: np.ndarray) -> List[Rect]:
    """Regions whose text should be ignored: border margin ring + title block."""
    excl: List[Rect] = []
    borders = find_borders(gray)
    h, w = gray.shape
    if len(borders) >= 2:
        (ox0, oy0, ox1, oy1), (ix0, iy0, ix1, iy1) = borders[0], borders[1]
        # margin ring = outer minus inner -> represent as four thin rects
        excl += [(ox0, oy0, ox1, iy0), (ox0, iy1, ox1, oy1),
                 (ox0, oy0, ix0, oy1), (ix1, oy0, ox1, oy1)]
    tb = find_title_block(gray)
    if tb:
        excl.append(tb)
    return excl


def in_any(bbox, rects, frac: float = 0.5) -> bool:
    """True if >= frac of bbox area lies inside any exclusion rect."""
    x0, y0, x1, y1 = bbox
    area = max(1, (x1 - x0) * (y1 - y0))
    for rx0, ry0, rx1, ry1 in rects:
        ix = max(0, min(x1, rx1) - max(x0, rx0))
        iy = max(0, min(y1, ry1) - max(y0, ry0))
        if ix * iy >= frac * area:
            return True
    return False


def is_field_word(text: str) -> bool:
    t = "".join(ch for ch in text.upper() if ch.isalnum() or ch in ".")
    return t in TITLE_BLOCK_WORDS
