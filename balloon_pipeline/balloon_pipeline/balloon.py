"""
Ballooning. Assigns serial numbers in a consistent reading order and draws numbered
circles with leader lines onto the page image, avoiding overlap with the text they mark.

Serial order here is top-to-bottom, left-to-right (banded rows). Swap `order_key` for
per-view or clockwise schemes as your standard requires - it is isolated on purpose.
"""
from __future__ import annotations
from typing import List
import cv2
import numpy as np


def order_key(c, row_band: int = 60):
    x0, y0, x1, y1 = c.bbox
    # quantize y into bands so a near-horizontal row reads left-to-right
    return (round(y0 / row_band), x0)


def assign_serials(chars: List, row_band: int = 60) -> None:
    for i, c in enumerate(sorted(chars, key=lambda c: order_key(c, row_band)), start=1):
        c.serial = i


def _free_anchor(img_shape, bbox, radius, occupied, step=8):
    """Find a nearby spot for the balloon that doesn't collide with existing balloons."""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, y0 - radius - 6  # default: just above the text
    candidates = [(cx, cy), (x1 + radius + 6, (y0 + y1) / 2),
                  (x0 - radius - 6, (y0 + y1) / 2), (cx, y1 + radius + 6)]
    h, w = img_shape[:2]
    for px, py in candidates:
        px = min(max(px, radius), w - radius)
        py = min(max(py, radius), h - radius)
        if all((px - ox) ** 2 + (py - oy) ** 2 > (2 * radius) ** 2 for ox, oy in occupied):
            return int(px), int(py)
    return int(candidates[0][0]), int(candidates[0][1])


def draw(rgb: np.ndarray, chars: List, radius: int = 18) -> np.ndarray:
    img = rgb.copy()
    occupied = []
    for c in sorted(chars, key=lambda c: (c.serial or 0)):
        x0, y0, x1, y1 = [int(v) for v in c.bbox]
        ax, ay = _free_anchor(img.shape, c.bbox, radius, occupied)
        occupied.append((ax, ay))
        # leader line to the characteristic
        cv2.line(img, (ax, ay), (int((x0 + x1) / 2), int((y0 + y1) / 2)), (200, 0, 0), 1, cv2.LINE_AA)
        # balloon
        color = (200, 0, 0) if c.classification != "Critical" else (0, 0, 220)
        cv2.circle(img, (ax, ay), radius, (255, 255, 255), -1)
        cv2.circle(img, (ax, ay), radius, color, 2, cv2.LINE_AA)
        label = str(c.serial)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.putText(img, label, (ax - tw // 2, ay + th // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
    return img
