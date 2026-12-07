"""
GD&T feature-control-frame (FCF) detection.

An FCF is a rectangle split into compartments by internal vertical lines
(geometric-symbol | tolerance | datum(s)). That shape is fixed by ASME Y14.5 / ISO 1101,
so it looks the same on every drawing - we can find it geometrically and treat each frame
as exactly ONE characteristic. This stops FCFs being split across several balloons and
being missed, and routes them to CMM.

Naming the exact geometric symbol (perpendicularity vs angularity vs position ...) from
pixels alone is unreliable with generic OCR. `classify_symbol` is the seam where a small
symbol classifier - or the fine-tuned VLM - plugs in later. Until then frames are labelled
'GD&T (verify symbol)' and flagged for review, which is the safe default.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Optional
import cv2
import numpy as np
from . import gdt_symbols

Rect = Tuple[int, int, int, int]


@dataclass
class FCF:
    bbox: Rect
    compartments: int
    symbol: str = "GD&T (verify symbol)"
    confidence: float = 0.5


def _divider_xs(crop: np.ndarray) -> List[int]:
    """
    X positions of TRUE internal dividers. A divider spans the full frame height and
    touches both the top and bottom borders; a symbol's own vertical stroke (e.g. the
    stem of perpendicularity) does not reach the top, so the top/bottom-contact test
    rejects it.
    """
    g = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = bw.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(5, int(h * 0.6))))
    vmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    tb = max(1, int(0.12 * h))
    top = vmask[:tb, :].max(axis=0) > 0
    bot = vmask[h - tb:, :].max(axis=0) > 0
    full = vmask.sum(axis=0) > 0.6 * 255 * h
    col = (full & top & bot).astype(np.uint8)
    xs, i = [], 1
    while i < len(col):
        if col[i] == 1 and col[i - 1] == 0:
            run = [i]
            while i < len(col) and col[i] == 1:
                run.append(i); i += 1
            cx = int(np.mean(run))
            if 0.06 * w < cx < 0.94 * w:  # internal only, not the frame's own borders
                xs.append(cx)
        i += 1
    return xs


def _vertical_lines(crop: np.ndarray) -> int:
    return len(_divider_xs(crop))


def classify_symbol(crop: np.ndarray) -> Tuple[str, float]:
    """Isolate the first (symbol) compartment - borders stripped - and classify it."""
    h, w = crop.shape[:2]
    iv = max(1, int(0.16 * h))          # strip top/bottom frame borders
    ih = max(1, int(0.03 * w))          # strip left frame border
    xs = _divider_xs(crop)
    x_end = xs[0] if xs else min(w, ih + h)   # up to first divider, else ~one square
    sym = crop[iv:max(iv + 4, h - iv), ih:max(ih + 4, x_end)]
    return gdt_symbols.classify(sym)


def detect(gray: np.ndarray,
           min_w=40, max_h_frac=0.06, min_aspect=1.8) -> List[FCF]:
    """Find FCF rectangles: wide, short boxes containing >=1 internal vertical divider."""
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    cnts, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    H = gray.shape[0]
    max_h = max(int(max_h_frac * H), 200)  # absolute floor keeps small pages working
    out: List[FCF] = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w < min_w or h < 6 or h > max_h:
            continue
        if w / max(1, h) < min_aspect:
            continue
        crop = gray[y:y + h, x:x + w]
        dividers = _vertical_lines(crop)
        if dividers >= 1:  # at least symbol|value split -> looks like an FCF
            sym, score = classify_symbol(crop)
            out.append(FCF(bbox=(x, y, x + w, y + h),
                           compartments=dividers + 1,
                           symbol=sym, confidence=round(0.4 + 0.6 * score, 2)))
    return _dedupe(out)


def _dedupe(fcfs: List[FCF], iou_thresh=0.6) -> List[FCF]:
    kept: List[FCF] = []
    for f in sorted(fcfs, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    reverse=True):
        if not any(_iou(f.bbox, k.bbox) > iou_thresh for k in kept):
            kept.append(f)
    return kept


def _iou(a: Rect, b: Rect) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def detect_diameter_symbols(gray: np.ndarray, min_r=6, max_r=40) -> List[Rect]:
    """
    Find diameter (Ø) glyphs by shape: a small circle crossed by a diagonal slash.
    Returns their bboxes so a dimension whose value sits just right of one can be
    marked as a diameter even when OCR dropped the symbol entirely.
    """
    out: List[Rect] = []
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=18,
                               param1=120, param2=22, minRadius=min_r, maxRadius=max_r)
    if circles is None:
        return out
    bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    for x, y, r in np.uint16(np.around(circles))[0]:
        x0, y0 = max(0, int(x - r)), max(0, int(y - r))
        x1, y1 = int(x + r), int(y + r)
        patch = bw[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        # a Ø has a diagonal stroke through it -> detectable diagonal line inside the bbox
        lines = cv2.HoughLinesP(patch, 1, np.pi / 180, threshold=int(r),
                                minLineLength=int(1.2 * r), maxLineGap=3)
        if lines is not None:
            for lx0, ly0, lx1, ly1 in lines[:, 0]:
                ang = abs(np.degrees(np.arctan2(int(ly1) - int(ly0), int(lx1) - int(lx0))))
                if 20 < ang < 80:      # diagonal slash, not a tangent
                    out.append((x0, y0, x1, y1))
                    break
    return out
