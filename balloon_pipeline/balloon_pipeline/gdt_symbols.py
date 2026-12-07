"""
GD&T geometric-symbol recognition - the piece OCR cannot do.

The 14 symbols are standardized (ASME Y14.5 / ISO 1101), so we DRAW canonical templates
from geometry (no per-drawing hardcoding, no font dependency) and classify a frame's first
compartment by shape. This works today with zero training data.

The same generator, with augmentation, produces a labelled synthetic training set for the
tiny-CNN upgrade (approach 3) - render -> augment -> train, no manual labelling.

classify(crop) -> (name, score in 0..1). Names map to the columns written in excel_export.
"""
from __future__ import annotations
from typing import Dict, Tuple, List
import numpy as np
import cv2

S = 120  # canonical template canvas
_PAD = 18


# ---------------------------------------------------------------------------
# Canonical symbol drawings. Each returns a binary image (ink=255 on 0 bg).
# ---------------------------------------------------------------------------
def _canvas():
    return np.zeros((S, S), np.uint8)


def _straightness(i): cv2.line(i, (_PAD, S // 2), (S - _PAD, S // 2), 255, 5)


def _flatness(i):
    pts = np.array([[_PAD + 22, S - _PAD], [_PAD, _PAD], [S - _PAD - 22, _PAD],
                    [S - _PAD, S - _PAD]], np.int32)
    cv2.polylines(i, [pts], True, 255, 5)


def _circularity(i): cv2.circle(i, (S // 2, S // 2), S // 2 - _PAD, 255, 5)


def _cylindricity(i):
    cv2.circle(i, (S // 2, S // 2), S // 2 - _PAD - 6, 255, 5)
    cv2.line(i, (_PAD, S - _PAD), (S // 2, _PAD), 255, 4)
    cv2.line(i, (S // 2, S - _PAD), (S - _PAD, _PAD), 255, 4)


def _profile_line(i):
    cv2.ellipse(i, (S // 2, S - _PAD), (S // 2 - _PAD, S // 2 - _PAD), 0, 180, 360, 255, 5)


def _profile_surface(i):
    cv2.ellipse(i, (S // 2, S - _PAD), (S // 2 - _PAD, S // 2 - _PAD), 0, 180, 360, 255, 5)
    cv2.line(i, (_PAD, S - _PAD), (S - _PAD, S - _PAD), 255, 5)


def _angularity(i):
    cv2.line(i, (_PAD, S - _PAD), (S - _PAD, _PAD), 255, 5)
    cv2.line(i, (_PAD, S - _PAD), (S - _PAD, S - _PAD), 255, 5)


def _perpendicularity(i):
    cv2.line(i, (S // 2, _PAD), (S // 2, S - _PAD), 255, 5)
    cv2.line(i, (_PAD, S - _PAD), (S - _PAD, S - _PAD), 255, 5)


def _parallelism(i):
    cv2.line(i, (_PAD + 18, S - _PAD), (S // 2 + 6, _PAD), 255, 5)
    cv2.line(i, (S // 2 + 6, S - _PAD), (S - _PAD - 6, _PAD), 255, 5)


def _position(i):
    cv2.circle(i, (S // 2, S // 2), S // 2 - _PAD - 8, 255, 5)
    cv2.line(i, (S // 2, _PAD - 4), (S // 2, S - _PAD + 4), 255, 4)
    cv2.line(i, (_PAD - 4, S // 2), (S - _PAD + 4, S // 2), 255, 4)


def _concentricity(i):
    cv2.circle(i, (S // 2, S // 2), S // 2 - _PAD, 255, 4)
    cv2.circle(i, (S // 2, S // 2), (S // 2 - _PAD) // 2, 255, 4)


def _symmetry(i):
    for dy in (-16, 0, 16):
        cv2.line(i, (_PAD + 10, S // 2 + dy), (S - _PAD - 10, S // 2 + dy), 255, 4)


def _circular_runout(i):
    cv2.arrowedLine(i, (_PAD, S - _PAD), (S - _PAD, _PAD), 255, 5, tipLength=0.25)


def _total_runout(i):
    cv2.arrowedLine(i, (_PAD, S - _PAD), (S - _PAD - 16, _PAD), 255, 5, tipLength=0.25)
    cv2.arrowedLine(i, (_PAD + 16, S - _PAD), (S - _PAD, _PAD), 255, 5, tipLength=0.25)


_DRAWERS = {
    "Straightness": _straightness, "Flatness": _flatness, "Circularity": _circularity,
    "Cylindricity": _cylindricity, "Profile of a Line": _profile_line,
    "Profile of a Surface": _profile_surface, "Angularity": _angularity,
    "Perpendicularity": _perpendicularity, "Parallelism": _parallelism,
    "Position": _position, "Concentricity": _concentricity, "Symmetry": _symmetry,
    "Circular Runout": _circular_runout, "Total Runout": _total_runout,
}


def _norm(bin_img: np.ndarray, size: int = 96) -> np.ndarray:
    """Crop to ink bbox, resize preserving aspect ratio (letterbox), center, thicken."""
    ys, xs = np.where(bin_img > 0)
    if len(xs) == 0:
        return np.zeros((size, size), np.uint8)
    crop = bin_img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = (size - 12) / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    r = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size), np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    # thicken so thin-stroke IoU tolerates small misalignment
    return cv2.dilate((out > 0).astype(np.uint8) * 255,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


def build_templates() -> Dict[str, np.ndarray]:
    out = {}
    for name, fn in _DRAWERS.items():
        img = _canvas()
        fn(img)
        out[name] = _norm(img)
    return out


_TEMPLATES: Dict[str, np.ndarray] | None = None


def _to_binary(crop: np.ndarray) -> np.ndarray:
    g = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ab = (a > 0)
    bb = (b > 0)
    inter = np.logical_and(ab, bb).sum()
    union = np.logical_or(ab, bb).sum()
    return float(inter / union) if union else 0.0


def classify(crop: np.ndarray) -> Tuple[str, float]:
    """Classify a symbol-compartment crop. Returns (symbol_name, score 0..1)."""
    global _TEMPLATES
    if _TEMPLATES is None:
        _TEMPLATES = build_templates()
    q = _norm(_to_binary(crop))
    best, best_score = "GD&T (verify symbol)", 0.0
    for name, tmpl in _TEMPLATES.items():
        score = _iou(q, tmpl)
        if score > best_score:
            best_score, best = score, name
    # below a floor the shape is too ambiguous - stay honest and flag for review
    if best_score < 0.35:
        return "GD&T (verify symbol)", best_score
    return best, best_score


# ---------------------------------------------------------------------------
# Synthetic training-set generator for the tiny-CNN upgrade (approach 3).
# render -> augment -> (image, label). No manual labelling required.
# ---------------------------------------------------------------------------
def synth_samples(per_class: int = 200, out_size: int = 64) -> List[Tuple[np.ndarray, str]]:
    rng = np.random.default_rng(0)
    samples = []
    for name, fn in _DRAWERS.items():
        for _ in range(per_class):
            img = _canvas()
            fn(img)
            img = _augment(img, rng)
            samples.append((cv2.resize(img, (out_size, out_size)), name))
    return samples


def _augment(img: np.ndarray, rng) -> np.ndarray:
    h, w = img.shape
    ang = rng.uniform(-8, 8)
    sc = rng.uniform(0.85, 1.15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    img = cv2.warpAffine(img, M, (w, h))
    if rng.random() < 0.6:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.5:
        noise = rng.normal(0, 25, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img
