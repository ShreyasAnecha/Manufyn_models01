"""
Extraction layer. Produces a flat list of Token(text, bbox, confidence) for a page,
from whichever source is available.

Two backends behind one interface, so v1 can swap OCR for a fine-tuned local VLM
without touching the rest of the pipeline:
  - vector_tokens(): free, exact - used when a PDF has a real text layer.
  - PaddleOCRBackend: local OCR for image-only pages (your current case).

NOTE: PaddleOCR downloads its models on first run and needs to run on your machine
(it is not exercised in this sandbox). Install with: pip install paddleocr paddlepaddle
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class Token:
    text: str
    bbox: Tuple[float, float, float, float]  # x0, y0, x1, y1 in image pixels
    conf: float


def vector_tokens(vector_text) -> List[Token]:
    """Tokens straight from a vector PDF text layer - exact, confidence 1.0."""
    return [Token(text=t, bbox=bb, conf=1.0) for t, bb in vector_text]


class PaddleOCRBackend:
    """Local OCR. Lazily constructs the engine so importing this module is cheap.
    Compatible with PaddleOCR 3.x (current) API.
    """

    def __init__(self, lang: str = "en", min_conf: float = 0.30):
        self.lang = lang
        self.min_conf = min_conf
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from paddleocr import PaddleOCR
            # Lower the recognition score threshold so borderline values (e.g. faint
            # dimension text) aren't silently dropped. Arg name differs by version.
            for kwargs in (
                dict(use_doc_orientation_classify=True, use_doc_unwarping=False,
                     lang=self.lang, text_rec_score_thresh=0.2),
                dict(use_doc_orientation_classify=True, use_doc_unwarping=False,
                     lang=self.lang, drop_score=0.2),
                dict(use_doc_orientation_classify=True, use_doc_unwarping=False,
                     lang=self.lang),
                dict(lang=self.lang, drop_score=0.2),
                dict(lang=self.lang),
            ):
                try:
                    self._engine = PaddleOCR(**kwargs)
                    break
                except (TypeError, ValueError):
                    continue
        return self._engine

    def tokens(self, ocr_image: np.ndarray) -> List[Token]:
        engine = self._get_engine()
        result = engine.ocr(ocr_image)
        out: List[Token] = []
        if not result:
            return out
        # PaddleOCR can return None pages or nested None
        pages = result if isinstance(result[0], list) else [result]
        for page in pages:
            if page is None:
                continue
            for line in page:
                try:
                    if isinstance(line, dict):
                        # 3.x dict format
                        text = line.get("rec_text") or line.get("transcription") or ""
                        conf = float(line.get("rec_score") or line.get("score") or 1.0)
                        box  = line.get("det_poly") or line.get("points") or []
                    else:
                        # 2.x list format: [box, (text, conf)]
                        box, (text, conf) = line
                    if not text or not text.strip():
                        continue
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    if float(conf) >= self.min_conf:
                        out.append(Token(
                            text=text.strip(),
                            bbox=(min(xs), min(ys), max(xs), max(ys)),
                            conf=float(conf)
                        ))
                except Exception:
                    continue
        return out
