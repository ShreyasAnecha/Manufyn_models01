"""Stage 1 — find every callout box on the full drawing.

Primary: YOLOv8-nano trained on Manufyn's annotated drawings
         (classes: dimension_set, gdt_frame, datum, surface_finish, note, thread_callout).
Fallback: classical morphological text-region proposer (runs day one,
          lower precision on class labels — everything is proposed as
          'dimension_set' and Stage 4's parser reclassifies from content).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]          # x1, y1, x2, y2 on full page
    cls: str
    conf: float
    crop: np.ndarray | None = field(default=None, repr=False)


class CalloutDetector:
    def __init__(self, cfg: dict):
        d = cfg["detector"]
        self.classes: list[str] = d["classes"]
        self.conf_t = d["conf_threshold"]
        self.iou_t = d["iou_threshold"]
        self.pad = d["crop_pad_px"]
        self.fallback = d.get("fallback", "classical")
        self.model = None
        wpath = Path(d["weights"])
        if wpath.exists():
            from ultralytics import YOLO
            self.model = YOLO(str(wpath))

    # ------------------------------------------------------------------ #
    def detect(self, page: np.ndarray) -> list[Detection]:
        dets = self._detect_yolo(page) if self.model else []
        if not dets and self.fallback == "classical":
            dets = self._detect_classical(page)
        for det in dets:
            det.crop = self._crop(page, det.bbox)
        return dets

    # ------------------------------------------------------------------ #
    def _detect_yolo(self, page: np.ndarray) -> list[Detection]:
        res = self.model.predict(page, conf=self.conf_t, iou=self.iou_t, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            out.append(Detection((x1, y1, x2, y2),
                                 self.classes[int(b.cls)], float(b.conf)))
        return out

    def _detect_classical(self, page: np.ndarray) -> list[Detection]:
        """Morphology-based text-region proposals. Class-agnostic backstop:
        finds compact ink clusters whose shape statistics look like text,
        while suppressing long dimension/edge lines."""
        gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV, 25, 15)
        # remove long horizontal / vertical lines (part outline, dim lines)
        h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, page.shape[1] // 60), 1))
        v_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, page.shape[0] // 60)))
        lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_k) | cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_k)
        text = cv2.subtract(bw, lines)
        # merge characters into words/callouts
        text = cv2.morphologyEx(text, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5)))
        cnts, _ = cv2.findContours(text, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        H, W = gray.shape
        out = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if h < 8 or w < 12:                       # noise
                continue
            if w > 0.55 * W or h > 0.25 * H:          # title block / border
                continue
            ar = w / h
            if not (0.15 <= ar <= 25):
                continue
            fill = cv2.countNonZero(text[y:y + h, x:x + w]) / (w * h)
            if fill < 0.08:
                continue
            out.append(Detection((x, y, x + w, y + h), "dimension_set", 0.30))
        return _merge_same_line(_nms(out, 0.3))

    def _crop(self, page: np.ndarray, bbox) -> np.ndarray:
        x1, y1, x2, y2 = bbox
        p = self.pad
        H, W = page.shape[:2]
        return page[max(0, y1 - p):min(H, y2 + p), max(0, x1 - p):min(W, x2 + p)].copy()


def _merge_same_line(dets: list[Detection], gap_factor: float = 1.6) -> list[Detection]:
    """Merge boxes on the same text line separated by a gap smaller than
    gap_factor x line height (fixes '25.4' + '+0.05' split callouts).
    Only applies to fallback proposals — a trained detector learns full boxes."""
    changed = True
    while changed:
        changed = False
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                a, b = dets[i].bbox, dets[j].bbox
                ha, hb = a[3] - a[1], b[3] - b[1]
                v_overlap = min(a[3], b[3]) - max(a[1], b[1])
                if v_overlap < 0.5 * min(ha, hb):
                    continue
                gap = max(a[0], b[0]) - min(a[2], b[2])
                if gap > gap_factor * max(ha, hb):
                    continue
                dets[i].bbox = (min(a[0], b[0]), min(a[1], b[1]),
                                max(a[2], b[2]), max(a[3], b[3]))
                dets[i].conf = max(dets[i].conf, dets[j].conf)
                del dets[j]
                changed = True
                break
            if changed:
                break
    return dets


def _nms(dets: list[Detection], iou_t: float) -> list[Detection]:
    dets = sorted(dets, key=lambda d: -d.conf)
    keep: list[Detection] = []
    for d in dets:
        if all(_iou(d.bbox, k.bbox) < iou_t for k in keep):
            keep.append(d)
    return keep


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0
