"""
Ingestion. Turns any PDF or image file into a list of Page objects (RGB numpy arrays),
and reports whether a PDF actually has a usable text layer (vector) or is image-only (raster).

Even though your files are raster today, this check future-proofs the pipeline: any vector
PDF that slips in gets the high-accuracy text-extraction path for free.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import numpy as np


@dataclass
class Page:
    index: int
    image: np.ndarray            # RGB, uint8
    dpi: int
    is_vector: bool              # True if this page had extractable text
    vector_text: Optional[list]  # list of (text, (x0,y0,x1,y1)) in image pixels, if vector


def _fitz():
    import fitz  # PyMuPDF, imported lazily so image-only installs still work
    return fitz


def load(path: str, render_dpi: int = 300, vector_text_threshold: int = 8) -> List[Page]:
    """Load a file into pages. `vector_text_threshold` = min text spans for a page to count as vector."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}:
        return [_load_image(p)]
    if ext == ".pdf":
        return _load_pdf(p, render_dpi, vector_text_threshold)
    raise ValueError(f"Unsupported file type: {ext}")


def _load_image(p: Path) -> Page:
    import cv2
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Could not read image: {p}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Page(index=0, image=rgb, dpi=0, is_vector=False, vector_text=None)


def _load_pdf(p: Path, render_dpi: int, vector_text_threshold: int) -> List[Page]:
    fitz = _fitz()
    doc = fitz.open(str(p))
    pages: List[Page] = []
    zoom = render_dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for i, page in enumerate(doc):
        # Render to image
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = img[:, :, :3]
        img = np.ascontiguousarray(img)

        # Probe for a real text layer
        words = page.get_text("words")  # [x0,y0,x1,y1,word,...] in PDF points
        is_vector = len(words) >= vector_text_threshold
        vtext = None
        if is_vector:
            vtext = [(w[4], (w[0] * zoom, w[1] * zoom, w[2] * zoom, w[3] * zoom)) for w in words]

        pages.append(Page(index=i, image=img, dpi=render_dpi, is_vector=is_vector, vector_text=vtext))
    doc.close()
    return pages
