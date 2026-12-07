"""Stage 0 — load a drawing (PDF or image) into normalized page images.

Works on any PDF/JPG/PNG/TIFF; nothing drawing-specific.
"""
from __future__ import annotations
import io
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def load_pages(path: str | Path, dpi: int = 400, max_side_px: int = 6000) -> list[np.ndarray]:
    """Return list of BGR page images for a PDF or a single image file."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        pages = _pdf_to_images(path, dpi)
    elif path.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {path}")
        pages = [img]
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return [_normalize(p, max_side_px) for p in pages]


def _pdf_to_images(path: Path, dpi: int) -> list["np.ndarray"]:
    import fitz  # PyMuPDF

    doc = fitz.open(str(path))
    out = []
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        out.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    doc.close()
    return out


def _normalize(img: np.ndarray, max_side_px: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side_px / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    # mild denoise + contrast normalization helps both detector and OCR
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
