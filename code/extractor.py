"""Step 2 - identify every measurable parameter on ANY drawing.

All backends run ENTIRELY IN-HOUSE - no drawing data ever leaves your network.
They all return the same `Characteristic` schema:
  * ocr    - Tesseract + regex + the symbols.py logic layer. Offline/free.
             Reads values + tolerances from any drawing; semantics (which dim is
             OD vs thickness) are guessed. Partial recall on noisy scans.
  * edocr  - eDOCr2 (github.com/javvi51/edocr2): a local OCR built for
             mechanical drawings whose recognizer is trained on Ø/±/°/GD&T, so
             it reads drawing symbols natively. Runs on TensorFlow/keras-ocr on
             your own machine. This is the high-accuracy in-house path.
  * easyocr / paddleocr - optional local engines with stronger text DETECTION
             than Tesseract; symbol reading still handled by the logic layer.

Nothing here is part-specific, and nothing calls a cloud service.
"""
from __future__ import annotations
import os
import re
import json
import base64
import shutil
import cv2
import numpy as np
import pytesseract

# Locate the Tesseract binary in a platform-independent way.
# Priority: explicit TESSERACT_CMD env var -> binary already on PATH ->
# common install locations on Windows / macOS / Linux. Nothing here is tied to
# one machine; if none is found we leave pytesseract's default and let it error
# clearly at call time.
def _find_tesseract() -> str | None:
    env = os.environ.get("TESSERACT_CMD")
    if env and os.path.exists(env):
        return env
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/opt/homebrew/bin/tesseract",      # macOS (Apple Silicon)
        "/usr/local/bin/tesseract",         # macOS (Intel) / Linux
        "/usr/bin/tesseract",               # Linux
    ]
    return next((c for c in candidates if os.path.exists(c)), None)


_TESS = _find_tesseract()
if _TESS:
    pytesseract.pytesseract.tesseract_cmd = _TESS

from .config import Characteristic, Settings
from . import symbols

# value: optional diameter prefix, optional inch mark, optional ± tolerance
_NUM = r"[\u00d8\u2300\u2205\u00f8@]?\s*(\d*\.\d+)\s*\"?"
_TOL = r"(?:\s*[\u00b1+]\s*(\d*\.\d+))?"
_DIM_RE = re.compile(_NUM + _TOL)
_DIA_RE = re.compile(r"[\u00d8\u2300\u2205\u00f8@]")
_TOL_NOTE_RE = re.compile(r"DIMENSIONS?\s+ARE\s*[\u00b1+]?\s*\.?(\d+)", re.I)
_PARTNO_RE = re.compile(r"PART\s*NO\.?\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-]{2,})", re.I)
_MATERIAL_RE = re.compile(r"MATERIAL\s*[:\-]?\s*([A-Z0-9][A-Z0-9 ./\-]{2,30})", re.I)

# Common engineering materials, used to recognise a material named anywhere on
# the sheet (not just after a "MATERIAL:" label). Extend freely - this is a
# vocabulary, not a per-part rule.
_MATERIALS = (
    "nylon", "abs", "acetal", "delrin", "ptfe", "teflon", "polycarbonate", "pc",
    "polypropylene", "polyethylene", "peek", "pvc", "rubber", "silicone",
    "tpe", "tpu", "elastomer", "nitrile", "epdm", "viton",
    "steel", "stainless", "ss", "aluminum", "aluminium", "brass", "bronze",
    "copper", "titanium", "inconel", "cast iron", "carbon steel", "alloy",
)

# lines belonging to the title block / notes, not dimensions
_STOP = ("DIMENSION", "UNLESS", "OTHERWISE", "NOTED", "SCALE", "MATERIAL",
         "DRAWN", "REVISED", "APPROV", "DATE", "DUROMETER", "PART", "REV",
         "TITLE", "FINISH", "TOLERANCE", "SHEET", "NYLON", "STEEL", "ALUM")


def _prep(img, fx=2.0):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th, fx


def detect_default_tol(img, fallback: float) -> float:
    """Read a 'ALL DIMENSIONS ARE ±.005' style note if present."""
    th, _ = _prep(img)
    m = _TOL_NOTE_RE.search(pytesseract.image_to_string(th))
    if m:
        digits = m.group(1)
        try:
            return float("0." + digits)
        except ValueError:
            pass
    return fallback


def detect_material(img) -> str | None:
    """Best-effort material read from the title block / notes.

    Tries a 'MATERIAL: X' label first, then scans the whole sheet for any known
    material name. Returns None if nothing is recognised, so the caller can keep
    its own default rather than guessing. Nothing here is part-specific.
    """
    full = pytesseract.image_to_string(_prep(img)[0])
    m = _MATERIAL_RE.search(full)
    if m:
        val = m.group(1).strip(" .:-")
        low = val.lower()
        if any(k in low for k in _MATERIALS):
            return val
    low_full = full.lower()
    hit = next((k for k in _MATERIALS if k in low_full), None)
    return hit.title() if hit else None


def detect_part_no(img) -> str | None:
    """Best-effort part-number read from the title block.

    Title blocks put the part number in a corner box (usually top-right and
    bottom-right). OCR those crops first, then fall back to the whole sheet.
    """
    h, w = img.shape[:2]
    crops = [img[0:int(h * 0.18), int(w * 0.78):w],      # top-right
             img[int(h * 0.80):h, int(w * 0.55):w]]      # bottom-right
    cands: list[str] = []
    for c in crops:
        if c.size == 0:
            continue
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        txt = pytesseract.image_to_string(th, config="--psm 6")
        cands += re.findall(r"[A-Z]?\d{3,8}[A-Z0-9\-]*", txt.upper())
    # whole-sheet fallback via the 'PART NO' label
    full = pytesseract.image_to_string(_prep(img)[0])
    m = _PARTNO_RE.search(full)
    if m:
        cands.append(m.group(1))
    cands = [c.strip("-") for c in cands if any(ch.isdigit() for ch in c)]
    if not cands:
        return None
    # prefer the most frequent candidate (the part no appears in 2 boxes)
    return max(set(cands), key=lambda x: (cands.count(x), len(x)))


def _is_noteline(line: str) -> bool:
    up = line.upper()
    return any(s in up for s in _STOP)


def _emit_from_text(text: str, cx, cy, default_tol: float,
                    settings: Settings, source: str, out: list) -> None:
    """Parse one OCR text fragment (a line/box) into Characteristics.

    Runs the symbol logic layer first, then the dimension regex. Shared by the
    Tesseract path and any pluggable engine so they behave identically.
    """
    if settings.ocr_recover_symbols:
        text, _ = symbols.recover_symbols(
            text, aggressive=settings.ocr_aggressive_recovery)
    else:
        text = symbols.canonicalize(text)
    for m in _DIM_RE.finditer(text):
        val = float(m.group(1))
        if val <= 0:
            continue
        tol = float(m.group(2)) if m.group(2) else default_tol
        ctx = text[max(0, m.start() - 2):m.start() + 2]
        is_dia = symbols.has_diameter(ctx) or bool(_DIA_RE.search(ctx))
        anchor = (int(cx), int(cy)) if cx is not None else None
        out.append(Characteristic(
            balloon=0, name="", nominal=val, tol_plus=tol, tol_minus=tol,
            is_diameter=is_dia, feature="diameter" if is_dia else "linear",
            raw_text=text.strip(), anchor=anchor, source=source))


def extract_ocr(img, settings: Settings) -> list[Characteristic]:
    """OCR backend: dimensions + anchors, in reading order, no part data."""
    default_tol = detect_default_tol(img, settings.default_tol)
    th, scale = _prep(img)
    data = pytesseract.image_to_data(th, output_type=pytesseract.Output.DICT)

    # group OCR words into lines so 'Ø2.645 ±0.010' is parsed whole
    lines: dict = {}
    for i in range(len(data["text"])):
        if data["text"][i].strip():
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(i)

    chars: list[Characteristic] = []
    for idxs in lines.values():
        line = " ".join(data["text"][i] for i in idxs)
        if _is_noteline(line):
            continue
        x = int((data["left"][idxs[0]] + data["width"][idxs[0]] / 2) / scale)
        y = int((data["top"][idxs[0]] + data["height"][idxs[0]] / 2) / scale)
        _emit_from_text(line, x, y, default_tol, settings, "ocr", chars)
    return name_and_number(_dedupe(chars))


def extract_engine(img, settings: Settings, engine: str = "easyocr"
                   ) -> list[Characteristic]:
    """Pluggable better-detection backend (EasyOCR / PaddleOCR / RapidOCR).

    These engines detect oriented/scattered drawing text more reliably than
    Tesseract, which is the *detection* half of the problem. The *symbol* half
    (reading Ø / GD&T) is still handled by the logic layer in symbols.py - none
    of these are trained on drawing glyphs either. For glyph-level accuracy use
    a symbol-aware recognizer such as the local eDOCr2 backend.

    Needs the engine installed, e.g. `pip install easyocr` or
    `pip install paddleocr paddlepaddle`. Returns the same Characteristic schema.
    """
    default_tol = detect_default_tol(img, settings.default_tol)
    boxes: list[tuple] = []   # (text, cx, cy)

    if engine == "easyocr":
        import easyocr
        rdr = easyocr.Reader(["en"], gpu=False)
        for box, text, conf in rdr.readtext(img):
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            boxes.append((text, sum(xs) / 4, sum(ys) / 4))
    elif engine == "paddleocr":
        from paddleocr import PaddleOCR
        rdr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        for line in (rdr.ocr(img, cls=True) or [[]])[0]:
            box, (text, conf) = line
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            boxes.append((text, sum(xs) / 4, sum(ys) / 4))
    else:
        raise ValueError(f"unknown engine '{engine}'")

    chars: list[Characteristic] = []
    for text, cx, cy in boxes:
        if _is_noteline(text):
            continue
        _emit_from_text(text, cx, cy, default_tol, settings, engine, chars)
    return name_and_number(_dedupe(chars))


def _dedupe(chars):
    seen, out = set(), []
    for c in chars:
        k = (round(c.nominal, 4), c.is_diameter)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def name_and_number(chars: list[Characteristic]) -> list[Characteristic]:
    """Assign balloon numbers + generic semantic names to unnamed chars.

    Largest diameter -> OD, next -> ID, others -> 'Diameter N'.
    Linear dims keep any model-given name, else 'Dim N'. Nothing part-specific.
    """
    dias = sorted([c for c in chars if c.is_diameter or c.feature == "diameter"],
                  key=lambda c: -c.nominal)
    for rank, c in enumerate(dias):
        if not c.name:
            c.name = "OD" if rank == 0 else "ID" if rank == 1 else f"Diameter {rank+1}"
    for i, c in enumerate(chars, 1):
        c.balloon = i
        if not c.name:
            c.name = f"Dim {i}"
    return chars


# ------------------------------------------------- eDOCr2 backend (LOCAL, in-house)
# eDOCr2 (github.com/javvi51/edocr2) is an offline OCR built for mechanical
# drawings. Its recognizer is trained on an alphabet that includes Ø, ±, °, R
# and GD&T glyphs, so it reads drawing symbols natively. It runs entirely on
# your machine (TensorFlow + keras-ocr) - nothing is sent to any cloud service,
# which is why it replaces the old VLM backend for proprietary drawings.
#
# Install (in-house):
#   pip install tensorflow keras-ocr
#   git clone https://github.com/javvi51/edocr2   (download recognizer models
#   from its Releases page) - then point EDOCR_MODEL_DIR / Settings.edocr_model_dir
#   at the models folder, or install it so `import edocr2` works.

def _edocr_to_boxes(predictions) -> list[tuple]:
    """Normalise eDOCr2 / keras-ocr style detections to (text, cx, cy).

    keras-ocr returns a list of (text, box) where box is 4 (x,y) points; some
    builds return (box, text). We detect which element is the string so either
    order works. Each box's centroid becomes the balloon anchor.
    """
    out = []
    for item in (predictions or []):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        a, b = item[0], item[1]
        text, box = (a, b) if isinstance(a, str) else (b, a)
        try:
            pts = np.asarray(box, dtype=float).reshape(-1, 2)
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        except Exception:
            cx = cy = None
        if text and str(text).strip():
            out.append((str(text), cx, cy))
    return out


def _run_edocr(img, settings: Settings):
    """Run eDOCr2 locally and return keras-ocr-style [(text, box), ...].

    >>> THIS IS THE ONE PLACE TO ADJUST to match your installed eDOCr2 build. <<<
    The eDOCr2 API has shifted between versions; the call below targets the
    packaged dimension pipeline. If your version exposes a different entry point,
    change only this function - everything downstream (parsing, tolerances,
    symbol safety-net, Characteristics) is version-independent.
    """
    import edocr2  # local import; raises ImportError if not installed

    model_dir = (settings.edocr_model_dir
                 or os.environ.get("EDOCR_MODEL_DIR", ""))

    # Preferred: a high-level helper if the installed build provides one.
    for attr in ("ocr_drawing", "ocr_dimensions", "ocr"):
        fn = getattr(getattr(edocr2, "tools", edocr2), attr, None) or \
             getattr(edocr2, attr, None)
        if callable(fn):
            res = fn(img, model_dir=model_dir) if model_dir else fn(img)
            # helpers may return (predictions, ...) or a dict; pull predictions
            if isinstance(res, tuple):
                res = res[0]
            if isinstance(res, dict):
                res = res.get("dimensions") or res.get("predictions") or []
            return res

    raise RuntimeError(
        "eDOCr2 is importable but no known entry point was found. Adjust "
        "_run_edocr() to call your eDOCr2 build's dimension pipeline.")


def extract_edocr(img, settings: Settings) -> list[Characteristic]:
    """High-accuracy LOCAL backend via eDOCr2. Reads Ø/±/°/GD&T natively.

    eDOCr already recognises drawing symbols, so the symbols.py logic layer runs
    only as a light safety net (canonicalising glyph variants); aggressive digit
    recovery is intentionally NOT applied here.
    """
    default_tol = detect_default_tol(img, settings.default_tol)
    boxes = _edocr_to_boxes(_run_edocr(img, settings))

    # eDOCr reads symbols correctly -> keep recovery conservative for this path.
    s = settings
    if s.ocr_aggressive_recovery:
        s = type(settings)(**{**asdict_safe(settings),
                              "ocr_aggressive_recovery": False})

    chars: list[Characteristic] = []
    for text, cx, cy in boxes:
        if _is_noteline(text):
            continue
        _emit_from_text(text, cx, cy, default_tol, s, "edocr", chars)
    return name_and_number(_dedupe(chars))


def asdict_safe(settings) -> dict:
    """Shallow dict of a Settings dataclass (for cloning with one field changed)."""
    from dataclasses import asdict
    try:
        return asdict(settings)
    except Exception:
        return dict(settings.__dict__)


def anchor_from_ocr(img, chars: list[Characteristic]) -> None:
    """Fill any missing balloon anchors by locating each nominal value via OCR.

    A safety net for backends that return a value without a usable box.
    """
    if all(c.anchor for c in chars):
        return
    th, scale = _prep(img)
    data = pytesseract.image_to_data(th, output_type=pytesseract.Output.DICT)
    found = []  # (value, x, y)
    for i in range(len(data["text"])):
        for m in _DIM_RE.finditer(data["text"][i]):
            found.append((float(m.group(1)),
                          int((data["left"][i] + data["width"][i] / 2) / scale),
                          int((data["top"][i] + data["height"][i] / 2) / scale)))
    for c in chars:
        if c.anchor:
            continue
        best = min(found, key=lambda f: abs(f[0] - c.nominal), default=None)
        if best and abs(best[0] - c.nominal) < 1e-3:
            c.anchor = (best[1], best[2])