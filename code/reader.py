"""Step 1 - read a drawing file (PDF / JPG / PNG) into OpenCV images."""
from __future__ import annotations
import os
import numpy as np
import cv2


def load(path: str, dpi: int = 300):
    """Return a list of BGR numpy images, one per page.

    PDFs are rasterised with pdf2image (needs the `poppler` system binary).
    Images are read directly.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        try:
            from pdf2image import convert_from_path
        except ImportError as e:
            raise RuntimeError("pdf2image is required for PDF input") from e
        try:
            pages = convert_from_path(path, dpi=dpi)
        except Exception as e:  # poppler missing
            raise RuntimeError(
                "Could not rasterise PDF. Install poppler "
                "(`apt-get install poppler-utils` / `brew install poppler`)."
            ) from e
        return [cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR) for p in pages]

    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return [img]
