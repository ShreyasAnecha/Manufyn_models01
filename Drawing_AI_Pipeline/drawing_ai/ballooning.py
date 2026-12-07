"""Ballooning — draw numbered circles next to every characteristic.

Numbers follow reading order (top-left → bottom-right), matching the serial
numbers written to the Excel report. Balloon placement searches 8 candidate
offsets around the bbox and picks the emptiest spot (least ink underneath)
to avoid covering geometry.
"""
from __future__ import annotations
import cv2
import numpy as np

from .parser import Characteristic


def assign_numbers(chars: list[Characteristic], row_tol_px: int = 40) -> list[Characteristic]:
    def key(c):
        x1, y1, _, _ = c.bbox
        return (round(y1 / row_tol_px), x1)
    chars.sort(key=key)
    for i, c in enumerate(chars, start=1):
        c.balloon_no = i
    return chars


def draw(page: np.ndarray, chars: list[Characteristic], cfg: dict) -> np.ndarray:
    b = cfg["ballooning"]
    r = b["radius_px"]
    img = page.copy()
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 25, 15)
    H, W = gray.shape
    occupied: list[tuple[int, int]] = []

    for c in chars:
        x1, y1, x2, y2 = c.bbox
        cx, cy = _best_spot(ink, (x1, y1, x2, y2), r, W, H, occupied)
        occupied.append((cx, cy))
        color = tuple(int(v) for v in _cls_color(c, b))
        cv2.circle(img, (cx, cy), r, color, 2, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (min(max(cx, x1), x2), min(max(cy, y1), y2)),
                 color, 1, cv2.LINE_AA)
        label = str(c.balloon_no)
        fs = b["font_scale"] * (0.8 if len(label) > 2 else 1.0)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.putText(img, label, (cx - tw // 2, cy + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, color, 2, cv2.LINE_AA)
    return img


def _cls_color(c: Characteristic, b: dict):
    cls = {"gdt": "gdt_frame", "surface_finish": "surface_finish",
           "thread": "thread_callout", "note": "note"}.get(c.feature, "dimension_set")
    return b["color_by_class"].get(cls, [0, 0, 255])


def _best_spot(ink, bbox, r, W, H, occupied):
    x1, y1, x2, y2 = bbox
    cxm, cym = (x1 + x2) // 2, (y1 + y2) // 2
    off = int(r * 1.6)
    candidates = [
        (x2 + off, cym), (x1 - off, cym), (cxm, y1 - off), (cxm, y2 + off),
        (x2 + off, y1 - off), (x1 - off, y1 - off),
        (x2 + off, y2 + off), (x1 - off, y2 + off),
    ]
    best, best_cost = (min(max(x2 + off, r), W - r), min(max(cym, r), H - r)), 1e18
    for (cx, cy) in candidates:
        cx, cy = min(max(cx, r), W - r), min(max(cy, r), H - r)
        patch = ink[cy - r:cy + r, cx - r:cx + r]
        cost = float(patch.sum())
        cost += sum(4e5 for (ox, oy) in occupied if abs(ox - cx) < 2 * r and abs(oy - cy) < 2 * r)
        if cost < best_cost:
            best, best_cost = (cx, cy), cost
    return best
