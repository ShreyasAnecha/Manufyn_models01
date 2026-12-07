"""Step 4 - balloon the drawing.

Draws a numbered circle for each characteristic at its anchor point, with a
short leader line, and returns the annotated image.
"""
from __future__ import annotations
# pyrefly: ignore [missing-import]
import cv2  
import numpy as np
from .config import Characteristic, Settings

def balloon(img, chars: list[Characteristic], settings: Settings):
    out = img.copy()
    h, w = out.shape[:2]
    r = settings.balloon_radius
    col = settings.balloon_color
    th = settings.balloon_thickness

    for c in chars:
        if not c.anchor:
            continue
        ax, ay = c.anchor
        # place the balloon a little up-left of the anchor so it doesn't sit on text
        bx = int(np.clip(ax - 2 * r, r + 2, w - r - 2))
        by = int(np.clip(ay - 2 * r, r + 2, h - r - 2))

        cv2.line(out, (bx, by), (ax, ay), col, max(1, th - 1), cv2.LINE_AA)
        cv2.circle(out, (bx, by), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (bx, by), r, col, th, cv2.LINE_AA)
        cv2.circle(out, (ax, ay), 4, col, -1, cv2.LINE_AA)

        label = str(c.balloon)
        fs = 0.9 if len(label) == 1 else 0.7
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        cv2.putText(out, label, (bx - tw // 2, by + tht // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, col, 2, cv2.LINE_AA)
    return out
