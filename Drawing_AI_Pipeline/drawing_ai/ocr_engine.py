"""Stage 2 — OCR each small crop.

Running OCR on a tight ~20x50 px callout crop (upscaled) instead of the full
1600x2000 drawing makes symbols (Ø, ±, °) a large fraction of the image so
they cannot be silently dropped, and removes confusing context (dimension
lines, hatching).
"""
from __future__ import annotations
import cv2
import numpy as np


class OcrEngine:
    def __init__(self, cfg: dict):
        o = cfg["ocr"]
        self.min_conf = o["min_conf"]
        self.target_h = o["upscale_crop_to_px"]
        self.rotations = o.get("rotations", [0])
        self.engine = o.get("engine", "paddle")
        self._paddle = None
        if self.engine == "paddle":
            try:
                from paddleocr import PaddleOCR
                self._paddle = PaddleOCR(use_angle_cls=True, lang=o.get("lang", "en"),
                                         show_log=False)
            except Exception:
                self.engine = "tesseract"   # graceful degrade

    # ------------------------------------------------------------------ #
    def read(self, crop: np.ndarray) -> tuple[str, float]:
        """Best-of OCR over configured rotations. Returns (text, confidence)."""
        best = ("", 0.0)
        for rot in self.rotations:
            img = self._prep(_rotate(crop, rot))
            txt, conf = self._ocr(img)
            score = conf * (1 + 0.02 * len(txt))   # prefer longer coherent reads
            if txt and score > best[1] * (1 + 0.02 * len(best[0])):
                best = (txt, conf)
        return best

    # ------------------------------------------------------------------ #
    def _prep(self, crop: np.ndarray) -> np.ndarray:
        h = crop.shape[0]
        if h < self.target_h:
            s = self.target_h / h
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        gray = cv2.copyMakeBorder(gray, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

    def _ocr(self, img: np.ndarray) -> tuple[str, float]:
        if self.engine == "paddle" and self._paddle is not None:
            res = self._paddle.ocr(img, cls=True)
            if not res or not res[0]:
                return "", 0.0
            parts = [(line[1][0], line[1][1]) for line in res[0] if line[1][1] >= self.min_conf]
            if not parts:
                return "", 0.0
            return " ".join(p[0] for p in parts), float(np.mean([p[1] for p in parts]))
        # tesseract fallback
        import pytesseract
        import os, sys
        # Point to the Windows default install location if tesseract is not in PATH
        _tess_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if sys.platform == "win32" and os.path.isfile(_tess_default):
            pytesseract.pytesseract.tesseract_cmd = _tess_default
        # NOTE: no character whitelist — a whitelist silently deletes symbols
        # it doesn't cover (the exact failure mode we're fixing). Stage 3
        # symbol recovery normalizes lookalikes instead.
        data = pytesseract.image_to_data(img, config="--psm 7",
                                         output_type=pytesseract.Output.DICT)
        words, confs = [], []
        for w, c in zip(data["text"], data["conf"]):
            c = float(c)
            if w.strip() and c >= self.min_conf * 100:
                words.append(w.strip()); confs.append(c / 100)
        return (" ".join(words), float(np.mean(confs))) if words else ("", 0.0)


def _rotate(img: np.ndarray, deg: int) -> np.ndarray:
    if deg == 0:
        return img
    code = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_CLOCKWISE}[deg]
    return cv2.rotate(img, code)
