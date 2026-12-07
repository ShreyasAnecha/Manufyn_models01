from __future__ import annotations
import os
import re
import json
import math
import base64
import shutil
import struct
import argparse
import copy
from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional, Callable
import numpy as np
import cv2
import pytesseract
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

__version__ = "0.3.0-singlefile"

# ============================================================================
# ---- config.py ------------------------------------------------------
# ============================================================================
@dataclass
class Characteristic:
    """One measurable parameter taken from a drawing."""
    balloon: int
    name: str
    nominal: float
    tol_plus: float
    tol_minus: float
    is_diameter: bool = False
    feature: str = "linear"            # linear | diameter | radius | angle
    raw_text: str = ""
    anchor: Optional[tuple] = None
    source: str = "ocr"

    grade: str = ""
    is_critical: bool = False
    rel_tol_pct: float = 0.0
    rationale: str = ""

    instrument: str = ""
    instrument_note: str = ""

    @property
    def band(self) -> float:
        return self.tol_plus + self.tol_minus

    @property
    def lsl(self) -> float:
        return round(self.nominal - self.tol_minus, 6)

    @property
    def usl(self) -> float:
        return round(self.nominal + self.tol_plus, 6)

    @property
    def spec_text(self) -> str:
        unit = "\u00b0" if self.feature == "angle" else ""
        pre = "\u00d8" if self.is_diameter else ""
        if abs(self.tol_plus - self.tol_minus) < 1e-9:
            return f"{pre}{self.nominal:.3f}{unit} \u00b1 {self.tol_plus:.3f}"
        return (f"{pre}{self.nominal:.3f}{unit} "
                f"+{self.tol_plus:.3f}/-{self.tol_minus:.3f}")

    def to_dict(self):
        d = asdict(self)
        d.update(lsl=self.lsl, usl=self.usl, band=self.band, spec=self.spec_text)
        return d


@dataclass
class Settings:
    """Pipeline-wide knobs. Nothing here is tied to one drawing."""
    default_tol: float = 0.005
    angle_tol: float = 0.5             # default tolerance applied to angles (deg)
    units: str = "in"
    material: str = "Unknown"

    rel_tol_critical_pct: float = 1.0
    fit_features: tuple = ("diameter",)

    ocr_recover_symbols: bool = True
    ocr_aggressive_recovery: bool = False
    # Tesseract page-segmentation modes. Engineering drawings have sparse,
    # scattered dimension callouts that the default paragraph mode (PSM 3) does
    # not detect; PSM 11/12 ("sparse text") find text anywhere on the sheet.
    # We run several and merge for recall - never tuned to a specific drawing.
    ocr_psms: tuple = (11, 12, 6)
    # Sanity bound (in `units`) for an OCR'd nominal. Drawing/part numbers and
    # OCR garbage (e.g. 89424) are far larger than any real feature, so anything
    # at/above this is dropped. Generous so legitimate large parts still pass.
    max_plausible_dim: float = 1000.0
    # Generic recovery: a lone diameter + a diameter-magnitude linear dim is
    # almost certainly a concentric diameter whose Ø the OCR dropped. ON by
    # default; purely magnitude/topology based, never value-specific.
    recover_concentric_diameter: bool = True

    edocr_model_dir: str = ""
    # Speed: eDOCr2's CRAFT detector is O(pixels) and CPU-bound. Cap the long
    # side fed to detection so a run takes minutes, not tens of minutes.
    edocr_max_img_size: int = 1280

    # Reader resolution. Lower => faster OCR/detection, less recall on tiny text.
    min_long_side: int = 2000
    pdf_dpi: int = 300

    balloon_radius: int = 26
    balloon_color: tuple = (0, 0, 255)
    balloon_thickness: int = 3


# ============================================================================
# ---- symbols.py -----------------------------------------------------
# ============================================================================
@dataclass(frozen=True)
class Symbol:
    key: str
    canonical: str
    meaning: str
    ascii: str = ""
    variants: tuple = ()
    confusions: tuple = ()


SYMBOLS: dict[str, Symbol] = {
    "diameter": Symbol(
        "diameter", "\u2300", "Diameter (\u00d8) - a circular/round feature", "DIA",
        variants=("\u00d8", "\u00f8", "\u2205"),
        confusions=("O", "o", "Q", "D", "(", "@", "*", "\u00a9", "0", "8", "9")),
    "radius": Symbol("radius", "R", "Radius of an arc/fillet", "R",
                     confusions=("P", "A", "F")),
    "plus_minus": Symbol("plus_minus", "\u00b1", "Bilateral tolerance (\u00b1)", "+/-",
                         variants=("\u2213",),
                         confusions=("+", "t", "=", "\u00b1", "?", "I")),
    "degree": Symbol("degree", "\u00b0", "Angle in degrees (\u00b0)", "deg",
                     variants=("\u00ba",), confusions=("o", "O", "0")),
    "times": Symbol("times", "\u00d7", "Count / 'places' (e.g. 4\u00d7)", "x",
                    confusions=("x", "X", "*")),
    "depth": Symbol("depth", "\u21a7", "Depth / 'deep'", "DEEP", variants=("\u2193",)),
    "counterbore": Symbol("counterbore", "\u2334", "Counterbore", "CBORE"),
    "countersink": Symbol("countersink", "\u2335", "Countersink", "CSK"),
    "square": Symbol("square", "\u25a1", "Square feature", "SQ"),
    "straightness": Symbol("straightness", "\u23e4", "GD&T straightness", "STR"),
    "flatness":     Symbol("flatness", "\u23e5", "GD&T flatness", "FLAT"),
    "circularity":  Symbol("circularity", "\u25cb", "GD&T circularity", "ROUND"),
    "cylindricity": Symbol("cylindricity", "\u232d", "GD&T cylindricity", "CYL"),
    "profile_line": Symbol("profile_line", "\u2312", "GD&T profile of a line", "PROF-L"),
    "profile_surf": Symbol("profile_surf", "\u2313", "GD&T profile of a surface", "PROF-S"),
    "perpendicular": Symbol("perpendicular", "\u27c2", "GD&T perpendicularity", "PERP",
                            variants=("\u23ca", "\u22a5")),
    "angularity":   Symbol("angularity", "\u2220", "GD&T angularity", "ANG"),
    "parallel":     Symbol("parallel", "\u2afd", "GD&T parallelism", "PARA",
                           variants=("\u2225",)),
    "position":     Symbol("position", "\u2316", "GD&T true position", "POS"),
    "concentricity": Symbol("concentricity", "\u25ce", "GD&T concentricity", "CONC"),
    "symmetry":     Symbol("symmetry", "\u232f", "GD&T symmetry", "SYM"),
    "runout":       Symbol("runout", "\u2197", "GD&T circular runout", "RUN"),
    "total_runout": Symbol("total_runout", "\u2330", "GD&T total runout", "TRUN"),
    "mmc": Symbol("mmc", "\u24c2", "Maximum Material Condition", "(M)"),
    "lmc": Symbol("lmc", "\u24c1", "Least Material Condition", "(L)"),
    "rfs": Symbol("rfs", "\u24c8", "Regardless of Feature Size", "(S)"),
}

_VARIANT_TO_CANON: dict[str, str] = {}
for s in SYMBOLS.values():
    _VARIANT_TO_CANON[s.canonical] = s.canonical
    for v in s.variants:
        _VARIANT_TO_CANON[v] = s.canonical

DIAMETER = SYMBOLS["diameter"].canonical
_DIA = SYMBOLS["diameter"]
_DIA_SAFE = tuple(c for c in _DIA.confusions if not c.isdigit())
_DIA_DIGIT = tuple(c for c in _DIA.confusions if c.isdigit())
_DIA_VARIANTS_RE = re.compile("[" + re.escape("".join(
    [_DIA.canonical, *_DIA.variants])) + "]")


def meaning(glyph: str) -> str | None:
    canon = _VARIANT_TO_CANON.get(glyph, glyph)
    for s in SYMBOLS.values():
        if s.canonical == canon:
            return s.meaning
    return None


def canonicalize(text: str) -> str:
    return "".join(_VARIANT_TO_CANON.get(ch, ch) for ch in text)


def recover_symbols(text: str, aggressive: bool = False) -> tuple[str, list[str]]:
    notes: list[str] = []
    out = canonicalize(text)

    # ASCII tolerance operator '+/-' or '-/+'  ->  '±'  (so its value attaches as
    # a symmetric tolerance instead of leaking in as a phantom dimension).
    out2 = re.sub(r"\+\s*/\s*[-\u2212]|[-\u2212]\s*/\s*\+", "\u00b1", out)
    if out2 != out:
        notes.append("normalised '+/-' to \u00b1")
        out = out2
    # A sign glyph between a value's inch-mark and a tolerance-magnitude number
    # (0.0xx) is a \u00b1 tolerance - including \u00b1 misread by OCR as +, 4, 7, A or t.
    # Recovering it stops the tolerance leaking out as a phantom dimension.
    # Constrained to a '0.0d' magnitude so real adjacent dims aren't touched.
    out2 = re.sub(r'(["\u201d\u2033])\s*[+47AatT\u00b1]\s*(?=0\.0\d)',
                  "\\1\u00b1", out)
    if out2 != out:
        notes.append("recovered \u00b1 tolerance from a misread sign glyph")
        out = out2
    # Spelled-out diameter callout 'DIA'/'DIA.' before a number  ->  Ø glyph.
    out2 = re.sub(r"(?i)\bDIA\.?\s*(?=[\d.])", DIAMETER, out)
    if out2 != out:
        notes.append("recovered \u00d8 from 'DIA' word")
        out = out2

    safe_class = re.escape("".join(_DIA_SAFE))
    pat = re.compile(r"(?<![\w.])([" + safe_class + r"])(\s?)(\d*\.\d+)")

    def _safe_sub(m):
        notes.append(f"recovered \u00d8 from '{m.group(1)}{m.group(3)}'")
        return DIAMETER + m.group(3)
    out = pat.sub(_safe_sub, out)

    deg = re.compile(r"(?<=\d)\s?[oO](?![\w.])")
    if deg.search(out):
        out = deg.sub(SYMBOLS["degree"].canonical, out)
        notes.append("recovered \u00b0 from trailing o/O")

    if aggressive:
        digit_class = re.escape("".join(_DIA_DIGIT))
        apat = re.compile(r"(?<![\w.])([" + digit_class + r"])(\d+\.\d+)")

        def _agg_sub(m):
            notes.append(f"AGGRESSIVE: assumed \u00d8 from leading '{m.group(1)}' "
                         f"in '{m.group(1)}{m.group(2)}' (verify)")
            return DIAMETER + m.group(2)
        out = apat.sub(_agg_sub, out)

    return out, notes


def has_diameter(text: str) -> bool:
    return DIAMETER in text or bool(_DIA_VARIANTS_RE.search(text))


TESS_WHITELIST = (
    "0123456789.,+-/=\"'() "
    + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    + DIAMETER + SYMBOLS["plus_minus"].canonical
    + SYMBOLS["degree"].canonical + "".join(_DIA.variants)
)

# ============================================================================
# ---- knowledge_base.py ----------------------------------------------
# ============================================================================
"""OPT-IN verified cache. Loaded from an EXTERNAL json file, NOT hardcoded in
source. The pipeline reads it only with --cache. Point KB_PATH / --kb at your
own verified file; absent file => no cache, every drawing handled generically.
"""

KB_PATH = os.environ.get("MANUFYN_KB", "known_parts.json")


def _load_kb(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def kb_get(part_no: str, img_shape=None, path: str | None = None
           ) -> list[Characteristic] | None:
    data = _load_kb(path or KB_PATH)
    rec = data.get(str(part_no))
    if not rec:
        return None
    h, w = (img_shape[:2] if img_shape is not None else (1, 1))
    out = []
    for i, ch in enumerate(rec.get("chars", []), 1):
        fx, fy = ch.get("anchor_frac", [0.5, 0.5])
        out.append(Characteristic(
            balloon=i, name=ch["name"], nominal=ch["nominal"],
            tol_plus=ch.get("tol_plus", 0.005), tol_minus=ch.get("tol_minus", 0.005),
            is_diameter=ch.get("is_diameter", False),
            feature=ch.get("feature", "linear"), source="knowledge_base",
            anchor=(int(fx * w), int(fy * h))))
    return out

# ============================================================================
# ---- reader.py ------------------------------------------------------
# ============================================================================
DEFAULT_MIN_LONG_SIDE = 2000


def _imread_any(path: str):
    img = cv2.imread(path)
    if img is not None:
        return img
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _maybe_upscale(img, min_long_side: int):
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side >= min_long_side or min_long_side <= 0:
        return img, 1.0
    f = min_long_side / float(long_side)
    out = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return out, f


def load(path: str, dpi: int = 300, min_long_side: int = DEFAULT_MIN_LONG_SIDE):
    """Return a LIST of BGR images, one per page (all pages, not just the first)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        try:
            from pdf2image import convert_from_path
        except ImportError as e:
            raise RuntimeError("pdf2image is required for PDF input") from e
        try:
            pages = convert_from_path(path, dpi=dpi)
        except Exception as e:
            raise RuntimeError(
                "Could not rasterise PDF. Install poppler "
                "(`apt-get install poppler-utils` / `brew install poppler`).") from e
        imgs = [cv2.cvtColor(np.array(p), cv2.COLOR_RGB2BGR) for p in pages]
        return [_maybe_upscale(im, min_long_side)[0] for im in imgs]

    img = _imread_any(path)
    if img is None:
        raise FileNotFoundError(
            f"Could not read image: {path}. Supported: PDF, JPG, PNG, WEBP, "
            f"BMP, TIFF.")
    return [_maybe_upscale(img, min_long_side)[0]]

# ============================================================================
# ---- extractor.py ---------------------------------------------------
# ============================================================================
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
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        "/usr/bin/tesseract",
    ]
    return next((c for c in candidates if os.path.exists(c)), None)


_TESS = _find_tesseract()
if _TESS:
    pytesseract.pytesseract.tesseract_cmd = _TESS

# ---- NEW dimension grammar ----
# prefix glyph (captured), number (INTEGER or decimal), optional inch mark,
# optional degree mark, then optional tolerance: bilateral (+a/-b) OR symmetric.
_DIA_CLASS = re.escape("".join([DIAMETER, *_DIA.variants]) + "@\u00a9")
_PFX  = r"([" + _DIA_CLASS + r"]?)"
_VAL  = r"(\d+(?:\.\d+)?)"
_INCH = r'(?:\s*["\u201d\u2033])?'
_DEGm = r"(\u00b0)?"
_BIL  = r"(?:\s*\+\s*(\d+(?:\.\d+)?)\s*/?\s*[-\u2212]\s*(\d+(?:\.\d+)?))"
_SYM  = r"(?:\s*[\u00b1]\s*(\d+(?:\.\d+)?))"
_DIM_RE = re.compile(_PFX + _VAL + _INCH + _DEGm + r"(?:" + _BIL + r"|" + _SYM + r")?")
_DIA_RE = re.compile("[" + _DIA_CLASS + "]")
# limit-pair form: 2.005/2.000 (two full decimals of similar magnitude)
_LIMIT_RE = re.compile(r"(\d+\.\d+)\s*/\s*(\d+\.\d+)")

_TOL_NOTE_RE = re.compile(r"DIMENSIONS?\s+ARE\s*[\u00b1+]?\s*\.?(\d+)", re.I)
_PARTNO_RE = re.compile(r"PART\s*NO\.?\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-]{2,})", re.I)
_MATERIAL_RE = re.compile(r"MATERIAL\s*[:\-]?\s*([A-Z0-9][A-Z0-9 ./\-]{2,30})", re.I)

_MATERIALS = (
    "nylon", "abs", "acetal", "delrin", "ptfe", "teflon", "polycarbonate", "pc",
    "polypropylene", "polyethylene", "peek", "pvc", "rubber", "silicone",
    "tpe", "tpu", "elastomer", "nitrile", "epdm", "viton",
    "steel", "stainless", "ss", "aluminum", "aluminium", "brass", "bronze",
    "copper", "titanium", "inconel", "cast iron", "carbon steel", "alloy",
)

_STOP = ("DIMENSION", "UNLESS", "OTHERWISE", "NOTED", "SCALE", "MATERIAL",
         "DRAWN", "REVISED", "APPROV", "DATE", "DUROMETER", "PART", "REV",
         "TITLE", "FINISH", "TOLERANCE", "SHEET", "NYLON", "STEEL", "ALUM")


def _prep(img, fx=1.5):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=fx, fy=fx, interpolation=cv2.INTER_CUBIC)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th, fx


def detect_default_tol(img, fallback: float) -> float:
    th, _ = _prep(img)
    m = _TOL_NOTE_RE.search(pytesseract.image_to_string(th))
    if m:
        try:
            return float("0." + m.group(1))
        except ValueError:
            pass
    return fallback


def detect_material(img) -> str | None:
    full = pytesseract.image_to_string(_prep(img)[0])
    m = _MATERIAL_RE.search(full)
    if m:
        val = m.group(1).strip(" .:-")
        if any(k in val.lower() for k in _MATERIALS):
            return val
    low_full = full.lower()
    hit = next((k for k in _MATERIALS if k in low_full), None)
    return hit.title() if hit else None


def detect_part_no(img) -> str | None:
    h, w = img.shape[:2]
    crops = [img[0:int(h * 0.18), int(w * 0.78):w],
             img[int(h * 0.80):h, int(w * 0.55):w]]
    cands: list[str] = []
    for c in crops:
        if c.size == 0:
            continue
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        txt = pytesseract.image_to_string(th, config="--psm 6")
        cands += re.findall(r"[A-Z]?\d{3,8}[A-Z0-9\-]*", txt.upper())
    full = pytesseract.image_to_string(_prep(img)[0])
    m = _PARTNO_RE.search(full)
    if m:
        cands.append(m.group(1))
    cands = [c.strip("-") for c in cands if any(ch.isdigit() for ch in c)]
    if not cands:
        return None
    return max(set(cands), key=lambda x: (cands.count(x), len(x)))


def _is_noteline(line: str) -> bool:
    up = line.upper()
    return any(s in up for s in _STOP)


def _emit_from_text(text: str, cx, cy, default_tol: float,
                    settings: Settings, source: str, out: list) -> None:
    """Parse one OCR fragment into Characteristics.

    Fixes vs original:
      * captures INTEGER nominals and angles, not just decimals
      * keeps ASYMMETRIC +a/-b tolerances (no longer forced symmetric)
      * the matched tolerance span is consumed, so the '-b' number can no longer
        re-emit as a phantom dimension
      * limit pairs (2.005/2.000) become nominal +/- half-range
    """
    if settings.ocr_recover_symbols:
        text, _ = recover_symbols(text, aggressive=settings.ocr_aggressive_recovery)
    else:
        text = canonicalize(text)

    anchor = (int(cx), int(cy)) if cx is not None else None
    consumed = []  # (start, end) spans already turned into a characteristic

    # 1) limit pairs first (so their two numbers aren't double-counted)
    for m in _LIMIT_RE.finditer(text):
        hi, lo = sorted((float(m.group(1)), float(m.group(2))), reverse=True)
        if hi <= 0 or (hi - lo) > 0.5 * hi:      # must be a tight pair to qualify
            continue
        nominal = round((hi + lo) / 2, 6)
        half = round((hi - lo) / 2, 6)
        ctx = text[max(0, m.start() - 4):m.start() + 1]
        is_dia = has_diameter(ctx) or bool(_DIA_RE.search(ctx))
        out.append(Characteristic(
            balloon=0, name="", nominal=nominal, tol_plus=half, tol_minus=half,
            is_diameter=is_dia, feature="diameter" if is_dia else "linear",
            raw_text=text.strip(), anchor=anchor, source=source))
        consumed.append((m.start(), m.end()))

    # 2) prefix + value + tolerance
    for m in _DIM_RE.finditer(text):
        if any(s <= m.start() < e for s, e in consumed):
            continue
        pfx, val_s, deg, bp, bm, sym = m.groups()
        val = float(val_s)
        if val <= 0:
            continue
        if bp is not None:
            tol_plus, tol_minus = float(bp), float(bm)
        elif sym is not None:
            tol_plus = tol_minus = float(sym)
        elif deg:
            tol_plus = tol_minus = settings.angle_tol
        else:
            tol_plus = tol_minus = default_tol
        ctx = text[max(0, m.start() - 4):m.start() + 1]
        is_dia = bool(pfx and _DIA_RE.match(pfx)) or has_diameter(ctx)
        feature = "angle" if deg else ("diameter" if is_dia else "linear")
        out.append(Characteristic(
            balloon=0, name="", nominal=val, tol_plus=tol_plus, tol_minus=tol_minus,
            is_diameter=is_dia, feature=feature, raw_text=text.strip(),
            anchor=anchor, source=source))


def recover_concentric_diameters(chars: list[Characteristic],
                                 notes: list[str] | None = None) -> None:
    """Generic Ø-recovery: if exactly ONE diameter is detected and a linear dim
    is of diameter magnitude (0.5x..<1x of it), it is almost certainly a
    concentric diameter whose Ø symbol the OCR dropped. Topology/magnitude based,
    never tied to specific values, so it works for any ring/washer drawing."""
    dias = [c for c in chars if c.is_diameter or c.feature == "diameter"]
    if len(dias) != 1:
        return
    d = dias[0].nominal
    for c in chars:
        if c in dias:
            continue
        if (not (c.is_diameter or c.feature == "diameter")
                and 0.5 * d <= c.nominal < d):
            c.is_diameter = True
            c.feature = "diameter"
            if notes is not None:
                notes.append(f"recovered concentric diameter {c.nominal:.3f} "
                             "(\u00d8 likely dropped by OCR)")


def _ocr_words(th, scale: float, psm: int, min_conf: float = 25.0) -> list[dict]:
    """One Tesseract pass -> word boxes in ORIGINAL-image coordinates.

    Returns dicts with text and box (x, y, w, h) plus the centre. Low-confidence
    detections are dropped. `scale` undoes the _prep upscaling.
    """
    data = pytesseract.image_to_data(th, config=f"--psm {psm}",
                                     output_type=pytesseract.Output.DICT)
    words = []
    for i in range(len(data["text"])):
        t = data["text"][i].strip()
        if not t:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf < min_conf:
            continue
        x = data["left"][i] / scale
        y = data["top"][i] / scale
        w = data["width"][i] / scale
        h = data["height"][i] / scale
        words.append({"t": t, "x": x, "y": y, "w": w, "h": h, "conf": conf,
                      "cx": x + w / 2, "cy": y + h / 2})
    return words


def _merge_word_passes(passes: list[list[dict]]) -> list[dict]:
    """Merge words from several PSM passes via non-max suppression.

    Different PSM passes read the SAME callout slightly differently (e.g. 0.350
    vs 0.360, +0.010 vs 40.010). Deduping by text would keep both and corrupt the
    callout, so instead we keep only the highest-confidence token at each location
    (overlap judged by centre distance relative to glyph size)."""
    words = sorted((w for p in passes for w in p),
                   key=lambda d: d["conf"], reverse=True)
    kept: list[dict] = []
    for wd in words:
        if any(abs(wd["cx"] - k["cx"]) < 0.6 * max(wd["w"], k["w"])
               and abs(wd["cy"] - k["cy"]) < 0.6 * max(wd["h"], k["h"])
               for k in kept):
            continue
        kept.append(wd)
    return kept


def _cluster_words(words: list[dict]) -> list[dict]:
    """Group spatially-adjacent words into callouts (one dimension + its
    tolerance), so '2.645' and a separate '±0.010' join, while dimensions in
    different places stay separate. Greedy union by vertical overlap + small
    horizontal gap, scaled by glyph height so it adapts to any drawing/DPI."""
    remaining = sorted(words, key=lambda d: (d["cy"], d["x"]))
    clusters = []
    while remaining:
        seed = remaining.pop(0)
        grp = [seed]
        x0, y0 = seed["x"], seed["y"]
        x1, y1 = seed["x"] + seed["w"], seed["y"] + seed["h"]
        changed = True
        while changed:
            changed = False
            for wd in remaining[:]:
                h = max(wd["h"], 1.0)
                v_overlap = min(y1, wd["y"] + wd["h"]) - max(y0, wd["y"])
                h_gap = max(wd["x"] - x1, x0 - (wd["x"] + wd["w"]))
                if v_overlap > 0.3 * min(y1 - y0, wd["h"]) and h_gap < 1.5 * h:
                    grp.append(wd)
                    remaining.remove(wd)
                    x0, y0 = min(x0, wd["x"]), min(y0, wd["y"])
                    x1 = max(x1, wd["x"] + wd["w"])
                    y1 = max(y1, wd["y"] + wd["h"])
                    changed = True
        grp.sort(key=lambda d: d["x"])
        clusters.append({"text": " ".join(g["t"] for g in grp),
                         "cx": int((x0 + x1) / 2), "cy": int((y0 + y1) / 2)})
    return clusters


def extract_ocr(img, settings: Settings) -> list[Characteristic]:
    default_tol = detect_default_tol(img, settings.default_tol)
    th, scale = _prep(img)
    # Several sparse-text passes catch scattered callouts the default mode misses;
    # merge, then group nearby words so each callout becomes one anchored char.
    words = _merge_word_passes([_ocr_words(th, scale, psm)
                                for psm in settings.ocr_psms])
    chars: list[Characteristic] = []
    for cl in _cluster_words(words):
        if _is_noteline(cl["text"]):
            continue
        _emit_from_text(cl["text"], cl["cx"], cl["cy"], default_tol,
                        settings, "ocr", chars)
    chars = [c for c in chars if 0 < c.nominal < settings.max_plausible_dim]
    chars = _dedupe(chars)
    if settings.recover_concentric_diameter:
        recover_concentric_diameters(chars)
    return name_and_number(chars)


def extract_engine(img, settings: Settings, engine: str = "easyocr"
                   ) -> list[Characteristic]:
    default_tol = detect_default_tol(img, settings.default_tol)
    boxes: list[tuple] = []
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
    chars = _dedupe(chars)
    if settings.recover_concentric_diameter:
        recover_concentric_diameters(chars)
    return name_and_number(chars)


def _dedupe(chars):
    """Dedupe on value+type+APPROX LOCATION, so two genuinely different dims that
    share a nominal (e.g. two 0.350 features at different places) are kept."""
    seen, out = set(), []
    for c in chars:
        ax, ay = (c.anchor or (None, None))
        bucket = (round(ax / 40) if ax is not None else None,
                  round(ay / 40) if ay is not None else None)
        k = (round(c.nominal, 4), c.is_diameter, c.feature, bucket)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def name_and_number(chars: list[Characteristic]) -> list[Characteristic]:
    dias = sorted([c for c in chars if c.is_diameter or c.feature == "diameter"],
                  key=lambda c: -c.nominal)
    for rank, c in enumerate(dias):
        # overwrite generic auto-names; keep any descriptive name from a backend
        if not c.name or c.name.startswith(("Dim ", "Diameter ")) or c.name in ("OD", "ID"):
            c.name = "OD" if rank == 0 else "ID" if rank == 1 else f"Diameter {rank+1}"
    for i, c in enumerate(chars, 1):
        c.balloon = i
        if not c.name:
            c.name = f"Dim {i}"
    return chars

# ------------------------------------------------- eDOCr2 backend (LOCAL)
def _edocr_to_boxes(predictions) -> list[tuple]:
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


def _patch_numpy2_for_edocr() -> None:
    if not hasattr(np, "sctypes"):
        # pyrefly: ignore [missing-attribute]  # intentional NumPy<2 shim
        np.sctypes = {
            "int": [np.int8, np.int16, np.int32, np.int64],
            "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
            "float": [np.float16, np.float32, np.float64],
            "complex": [np.complex64, np.complex128],
            "others": [bool, object, bytes, str, np.void],
        }
    for _alias, _typ in (("bool", bool), ("int", int), ("float", float),
                         ("complex", complex)):
        if not hasattr(np, _alias):
            setattr(np, _alias, _typ)


def _read_edocr_alphabet(model_path: str) -> str:
    with open(os.path.splitext(model_path)[0] + ".txt", encoding="utf-8") as fh:
        return fh.readline().strip()


def _graft_keras3_weights(model, keras_path: str) -> tuple[int, int]:
    import zipfile, io, re, h5py

    def _natkey(s):
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]

    h5 = h5py.File(io.BytesIO(zipfile.ZipFile(keras_path).read("model.weights.h5")),
                   "r")
    layers = h5["layers"]
    entries = []
    for name in sorted(layers.keys(), key=_natkey):
        if "vars" in layers[name]:
            vg = layers[name]["vars"]
            arrs = [vg[k][()] for k in sorted(vg.keys(), key=int)]
            if arrs:
                entries.append(([a.shape for a in arrs], arrs))
    used, grafted = set(), 0
    for layer in model.layers:
        cur = layer.get_weights()
        if not cur:
            continue
        sig = [w.shape for w in cur]
        for i, (shapes, arrs) in enumerate(entries):
            if i not in used and shapes == sig:
                layer.set_weights(arrs)
                used.add(i)
                grafted += 1
                break
    return grafted, len(entries)


def _load_edocr_recognizer(Recognizer, model_path: str, alphabet: str):
    rec = Recognizer(alphabet=alphabet, weights=None)
    grafted, total = _graft_keras3_weights(rec.model, model_path)
    if grafted < total:
        try:
            rec.model.load_weights(model_path)
        except Exception:
            pass
    return rec


def _run_edocr(img, settings: Settings):
    """Run eDOCr2 locally; return keras-ocr-style [(text, box), ...].

    Robustness fix: each stage (tables / GD&T / dimensions) is individually
    guarded, so a TesseractError raised by eDOCr2's internal Tesseract call no
    longer aborts the whole symbol-aware read (which is what forced the silent
    fallback to plain Tesseract in your run). Speed fix: detection is run on a
    copy whose long side is capped at settings.edocr_max_img_size, and boxes are
    scaled back to original coordinates.
    """
    _patch_numpy2_for_edocr()
    import edocr2
    from edocr2 import tools
    from edocr2.keras_ocr.recognition import Recognizer
    from edocr2.keras_ocr.detection import Detector

    _pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(tools.__file__)))
    model_dir = (settings.edocr_model_dir
                 or os.environ.get("EDOCR_MODEL_DIR", "")
                 or os.path.join(_pkg_dir, "models"))
    dim_model = os.path.join(model_dir, "recognizer_dimensions_2.keras")
    gdt_model = os.path.join(model_dir, "recognizer_gdts.keras")
    if not os.path.exists(dim_model):
        raise RuntimeError(
            f"eDOCr2 dimension model not found: {dim_model}. Download the "
            "recognizer_*.keras/.txt files from javvi51/edocr2 releases into "
            "that folder, or set EDOCR_MODEL_DIR / Settings.edocr_model_dir.")

    # ---- speed cap: shrink for detection, remember the scale to undo it ----
    work = img
    scale = 1.0
    long_side = max(img.shape[:2])
    cap = settings.edocr_max_img_size
    if cap and long_side > cap:
        scale = cap / float(long_side)
        work = cv2.resize(img, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA)

    _, frame, gdt_boxes, tables, dim_boxes = tools.layer_segm.segment_img(
        work, autoframe=True, frame_thres=0.7, GDT_thres=0.02, binary_thres=127)

    alphabet_dim = _read_edocr_alphabet(dim_model)
    recognizer_dim = _load_edocr_recognizer(Recognizer, dim_model, alphabet_dim)
    detector = Detector()

    preds: list = []   # (text, box) tuples and [text, (x, y)] gd&t pairs
    process_img = work.copy()

    try:                                # title-block tables (uses Tesseract)
        _, _, process_img = tools.ocr_pipelines.ocr_tables(tables, process_img, "eng")
    except Exception:
        pass

    if gdt_boxes and os.path.exists(gdt_model):
        try:
            recognizer_gdt = _load_edocr_recognizer(
                Recognizer, gdt_model, _read_edocr_alphabet(gdt_model))
            gdt_results, _, process_img = tools.ocr_pipelines.ocr_gdt(
                process_img, gdt_boxes, recognizer_gdt)
            preds.extend(gdt_results)
        except Exception:
            pass                        # GD&T optional; never abort the run

    ox, oy = (frame.x, frame.y) if frame else (0, 0)
    if frame:
        process_img = process_img[frame.y:frame.y + frame.h,
                                  frame.x:frame.x + frame.w]
    try:
        dimensions, _o, _i, _t = tools.ocr_pipelines.ocr_dimensions(
            process_img, detector, recognizer_dim, alphabet_dim, frame, dim_boxes,
            cluster_thres=20, max_img_size=settings.edocr_max_img_size,
            language="eng", backg_save=False)
    except Exception as e:
        # dimensions stage failed (e.g. its internal Tesseract call): degrade
        # to whatever GD&T we already have rather than killing extraction.
        dimensions = []

    inv = 1.0 / scale if scale else 1.0
    for text, box in dimensions:
        shifted = [((float(px) + ox) * inv, (float(py) + oy) * inv)
                   for px, py in np.asarray(box, dtype=float).reshape(-1, 2)]
        preds.append((text, shifted))
    # scale GD&T centroids back too (they were in `work` coords)
    if scale != 1.0:
        rescaled = []
        for text, box in preds[:len(preds) - len(dimensions)]:
            try:
                rescaled.append((text, (np.asarray(box, float) * inv).tolist()))
            except Exception:
                rescaled.append((text, box))
        preds = rescaled + preds[len(preds) - len(dimensions):]
    return preds


def extract_edocr(img, settings: Settings) -> list[Characteristic]:
    default_tol = detect_default_tol(img, settings.default_tol)
    boxes = _edocr_to_boxes(_run_edocr(img, settings))
    s = settings
    if s.ocr_aggressive_recovery:
        s = copy.replace(settings, ocr_aggressive_recovery=False) \
            if hasattr(copy, "replace") else _clone(settings, ocr_aggressive_recovery=False)
    chars: list[Characteristic] = []
    for text, cx, cy in boxes:
        if _is_noteline(text):
            continue
        _emit_from_text(text, cx, cy, default_tol, s, "edocr", chars)
    chars = _dedupe(chars)
    if settings.recover_concentric_diameter:
        recover_concentric_diameters(chars)
    return name_and_number(chars)


def _clone(settings, **changes):
    d = asdict(settings)
    d.update(changes)
    return Settings(**d)


def anchor_from_ocr(img, chars: list[Characteristic]) -> None:
    if all(c.anchor for c in chars):
        return
    th, scale = _prep(img)
    data = pytesseract.image_to_data(th, output_type=pytesseract.Output.DICT)
    found = []
    for i in range(len(data["text"])):
        for m in _DIM_RE.finditer(data["text"][i]):
            found.append((float(m.group(2)),
                          int((data["left"][i] + data["width"][i] / 2) / scale),
                          int((data["top"][i] + data["height"][i] / 2) / scale)))
    for c in chars:
        if c.anchor:
            continue
        best = min(found, key=lambda f: abs(f[0] - c.nominal), default=None)
        if best and abs(best[0] - c.nominal) < 1e-3:
            c.anchor = (best[1], best[2])

# ============================================================================
# ---- classifier.py --------------------------------------------------
# ============================================================================
def classify(chars: list[Characteristic], settings: Settings) -> list[Characteristic]:
    if not chars:
        return chars
    for c in chars:
        c.rel_tol_pct = round(100.0 * c.band / c.nominal, 3) if c.nominal else 0.0
    rels = sorted(c.rel_tol_pct for c in chars)
    tight_cut = rels[max(0, len(rels) // 3)]
    for c in chars:
        is_fit = c.feature in settings.fit_features
        is_precise = c.rel_tol_pct <= settings.rel_tol_critical_pct
        is_tight = c.rel_tol_pct <= tight_cut
        reasons = []
        if is_fit:
            reasons.append("fit/function (mating diameter)")
        if is_precise:
            reasons.append(f"precision-critical (rel tol {c.rel_tol_pct:.2f}%)")
        elif is_tight:
            reasons.append("among the tightest tolerances on the part")
        if is_fit or is_precise:
            c.grade, c.is_critical = "CC", True
        elif is_tight:
            c.grade, c.is_critical = "SC", False
        else:
            c.grade, c.is_critical = "", False
        c.rationale = "; ".join(reasons) if reasons else "general dimension"
    return chars

# ============================================================================
# ---- ballooner.py ---------------------------------------------------
# ============================================================================
def balloon(img, chars: list[Characteristic], settings: Settings):
    out = img.copy()
    h, w = out.shape[:2]
    r = settings.balloon_radius
    col = settings.balloon_color
    th = settings.balloon_thickness
    gap = 2 * r + 6                       # min centre-to-centre spacing
    placed: list[tuple] = []             # balloon centres already drawn

    def _free(bx, by):
        """Nudge (bx, by) until it doesn't overlap an already-placed balloon.

        Several dimensions read from the same OCR line share one anchor; without
        this they'd stack exactly and only the last would be visible. We keep the
        leader line pointing at the true anchor and just fan the circles out.
        """
        for px, py in placed:
            if (bx - px) ** 2 + (by - py) ** 2 < gap * gap:
                break
        else:
            return bx, by
        for k in range(1, len(placed) + 2):        # spiral outward: up/down/side
            for dx, dy in ((0, -k), (0, k), (-k, 0), (k, 0),
                           (-k, -k), (k, -k), (-k, k), (k, k)):
                nx = int(np.clip(bx + dx * gap, r + 2, w - r - 2))
                ny = int(np.clip(by + dy * gap, r + 2, h - r - 2))
                if all((nx - px) ** 2 + (ny - py) ** 2 >= gap * gap
                       for px, py in placed):
                    return nx, ny
        return bx, by

    for c in chars:
        if not c.anchor:
            continue
        ax, ay = c.anchor
        bx = int(np.clip(ax - 2 * r, r + 2, w - r - 2))
        by = int(np.clip(ay - 2 * r, r + 2, h - r - 2))
        bx, by = _free(bx, by)
        placed.append((bx, by))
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

# ============================================================================
# ---- measuring_aids.py ----------------------------------------------
# ============================================================================
SOFT = ("nylon", "rubber", "tpe", "tpu", "silicone", "pp", "pe", "elastomer")


def recommend(chars: list[Characteristic], settings: Settings) -> list[Characteristic]:
    soft = any(s in settings.material.lower() for s in SOFT)
    for c in chars:
        band = c.band
        if c.feature == "angle":
            c.instrument = "Optical comparator / protractor / CMM"
        elif c.feature == "diameter":
            if soft:
                c.instrument = "Optical comparator / Vision CMM (non-contact)"
                c.instrument_note = ("Non-contact preferred: soft part deforms "
                                     "under caliper/micrometer pressure.")
            elif band <= 0.001:
                c.instrument = "CMM / air ring gauge"
            else:
                c.instrument = "Bore/snap gauge or caliper"
        elif band <= 0.002:
            c.instrument = "Micrometer (0.0001\") or optical comparator"
        elif c.nominal < 0.250:
            c.instrument = "Optical comparator / pin gauge"
            if soft:
                c.instrument_note = "Non-contact recommended for soft material."
        else:
            c.instrument = "Vernier caliper"
        if not c.instrument_note:
            c.instrument_note = "-"
    return chars

# ============================================================================
# ---- excel_writer.py ------------------------------------------------
# ============================================================================
FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F4E78")
CC_FILL = PatternFill("solid", fgColor="FFC7CE")
SC_FILL = PatternFill("solid", fgColor="FFEB9C")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def _hdr(cell, text):
    cell.value = text
    cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
    cell.fill = HDR_FILL
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = BORDER


def write(path: str, part_no: str, chars: list[Characteristic],
          settings: Settings, vendor: str = "", inspector: str = ""):
    wb = Workbook()
    ws = wb.active or wb.create_sheet()  # a fresh Workbook always has an active sheet
    ws.title = "Layout Inspection"
    meta = [("Part Number", part_no), ("Vendor Name", vendor),
            ("Material", settings.material),
            ("Date of Inspection", date.today().isoformat()),
            ("Inspected by", inspector)]
    ws["A1"] = "Layout Inspection"
    ws["A1"].font = Font(name=FONT, bold=True, size=13)
    for i, (k, v) in enumerate(meta, 3):
        ws.cell(i, 1, k).font = Font(name=FONT, bold=True, size=10)
        ws.cell(i, 3, v).font = Font(name=FONT, size=10)
    hrow = 9
    cols = ["Balloon\nNo.", "Parameter", "Specification\n(Inches)", "SC/CC",
            "Nominal", "LSL", "USL", "Inspection Instrument",
            "Reading 1", "Reading 2", "Reading 3", "Reading 4", "Reading 5", "Remarks"]
    for j, c in enumerate(cols, 1):
        _hdr(ws.cell(hrow, j), c)
    for r, ch in enumerate(chars, hrow + 1):
        nom_cell = f"E{r}"
        vals = [ch.balloon, ch.name, ch.spec_text, ch.grade or "-",
                ch.nominal, f"={nom_cell}-{ch.tol_minus}", f"={nom_cell}+{ch.tol_plus}",
                ch.instrument, "", "", "", "", "", ""]
        for j, v in enumerate(vals, 1):
            cell = ws.cell(r, j, v)
            cell.font = Font(name=FONT, size=10)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="center" if j != 8 else "left",
                                       vertical="center", wrap_text=(j == 8))
            if j in (5, 6, 7):
                cell.number_format = "0.000"
        if ch.grade == "CC":
            ws.cell(r, 4).fill = CC_FILL
        elif ch.grade == "SC":
            ws.cell(r, 4).fill = SC_FILL
    widths = [9, 16, 18, 7, 9, 9, 9, 30, 9, 9, 9, 9, 9, 14]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = f"A{hrow + 1}"

    aw = wb.create_sheet("Criticality Analysis")
    ah = ["Balloon", "Parameter", "Nominal", "Tol Band", "Relative Tol %",
          "Grade", "Critical?", "Rationale"]
    for j, c in enumerate(ah, 1):
        _hdr(aw.cell(1, j), c)
    for r, ch in enumerate(sorted(chars, key=lambda x: x.rel_tol_pct), 2):
        row = [ch.balloon, ch.name, ch.nominal, round(ch.band, 4),
               ch.rel_tol_pct, ch.grade or "-",
               "YES" if ch.is_critical else "no", ch.rationale]
        for j, v in enumerate(row, 1):
            cell = aw.cell(r, j, v)
            cell.font = Font(name=FONT, size=10, bold=(ch.is_critical and j <= 7))
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="left" if j == 8 else "center",
                                       vertical="center", wrap_text=(j == 8))
        if ch.is_critical:
            aw.cell(r, 7).fill = CC_FILL
    for j, w in enumerate([9, 16, 10, 10, 14, 8, 10, 46], 1):
        aw.column_dimensions[get_column_letter(j)].width = w
    aw.freeze_panes = "A2"
    wb.save(path)
    return path

# ============================================================================
# ---- cad_builder.py -------------------------------------------------
# ============================================================================
def _named(chars):
    return {c.name.lower(): c.nominal for c in chars}


def _kw(by: dict, *keys):
    for name, val in by.items():
        if all(k in name for k in keys):
            return val
    return None


def _thickness(by: dict, lins: list, fallback: float):
    """Find axial thickness. Priority: a named thickness-like dim; else the
    SMALLEST leftover linear value (a washer's thickness is its smallest dim);
    else a thin-wall estimate. Returns (value, was_named)."""
    for key in ("thickness", "thick", "thk", "height", "depth", "deep"):
        v = _kw(by, key)
        if v:
            return v, True
    if lins:
        return min(lins), False          # smallest linear ~ thickness, flagged approx
    return fallback, False


def params_from_chars(chars: list[Characteristic]) -> dict:
    by = _named(chars)
    dias = sorted([c.nominal for c in chars
                   if c.is_diameter or c.feature == "diameter"], reverse=True)
    lins = sorted(c.nominal for c in chars
                  if not (c.is_diameter or c.feature == "diameter"))
    od = _kw(by, "od") or _kw(by, "outer", "dia") or (dias[0] if dias else 2.0)
    idia = (_kw(by, "id") or _kw(by, "inner", "dia")
            or (dias[1] if len(dias) > 1 else od * 0.8))
    thin_wall = round(max((od - idia) / 2 * 0.20, 0.01), 4)
    thickness, named = _thickness(by, lins, thin_wall)
    cap_terms = ("tab", "cap", "lug", "boss", "ear", "tang", "flange")

    def cap(*qualifier):
        for t in cap_terms:
            v = _kw(by, t, *qualifier)
            if v:
                return v
        return 0.0
    return {
        "kind": "ring", "od": od, "id": idia, "thickness": thickness,
        "approx_thickness": not named,
        "cap_width": cap("width"),
        "cap_radial": cap("thick") or cap("radial"),
        "cap_project": (_kw(by, "total", "length") or _kw(by, "overall")
                        or _kw(by, "project") or cap("length") or 0.0),
        "cap_lip": (_kw(by, "step") or _kw(by, "lip") or _kw(by, "shoulder") or 0.0),
    }


def params_from_disc(chars: list[Characteristic]) -> dict:
    by = _named(chars)
    dias = sorted([c.nominal for c in chars
                   if c.is_diameter or c.feature == "diameter"], reverse=True)
    lins = sorted(c.nominal for c in chars
                  if not (c.is_diameter or c.feature == "diameter"))
    od = dias[0] if dias else (max(lins) if lins else 2.0)
    length = (_kw(by, "length") or _kw(by, "thick") or _kw(by, "height")
              or _kw(by, "depth"))
    approx = length is None
    if length is None:
        # Pick the SMALLEST linear (avoids the old fat-cylinder from max(lins));
        # shafts that really are long carry an explicit, named length.
        length = min(lins) if lins else round(od * 0.25, 4)
    return {"kind": "disc", "od": od, "length": length, "approx_thickness": approx}


def params_from_plate(chars: list[Characteristic]) -> dict:
    by = _named(chars)
    lins = sorted((c.nominal for c in chars
                   if not (c.is_diameter or c.feature == "diameter")), reverse=True)
    length = _kw(by, "length") or (lins[0] if lins else 1.0)
    width = _kw(by, "width") or (lins[1] if len(lins) > 1 else length * 0.6)
    thickness = (_kw(by, "thick") or _kw(by, "thk") or _kw(by, "height")
                 or _kw(by, "depth"))
    approx = thickness is None
    if thickness is None:
        thickness = lins[-1] if lins else round(length * 0.1, 4)
    return {"kind": "plate", "length": length, "width": width,
            "thickness": thickness, "approx_thickness": approx}


def _has_cap(p) -> bool:
    return p.get("cap_width", 0) > 0 and p.get("cap_project", 0) > 0


def build_step(params: dict, path: str) -> str:
    import cadquery as cq
    kind = params.get("kind", "ring")
    if kind == "disc":
        result = cq.Workplane("XY").circle(params["od"] / 2).extrude(params["length"])
    elif kind == "plate":
        result = (cq.Workplane("XY")
                  .box(params["length"], params["width"], params["thickness"],
                       centered=(True, True, False)))
    else:
        od, idia, t = params["od"], params["id"], params["thickness"]
        ro = od / 2.0
        ring = cq.Workplane("XY").circle(ro).circle(idia / 2).extrude(t)
        if not _has_cap(params):
            result = ring
        else:
            cw, cr, cp, cl = (params["cap_width"], params["cap_radial"],
                              params["cap_project"], params["cap_lip"])
            post = (cq.Workplane("XY").center(0, ro - cr / 2)
                    .box(cw, cr, t + cp, centered=(True, True, False)))
            lip = (cq.Workplane("XY").workplane(offset=t + cp - cl)
                   .center(0, ro - cr / 2)
                   .box(cw, cr * 2.2, cl, centered=(True, True, False)))
            result = ring.union(post).union(lip)
    # pyrefly: ignore [missing-attribute]  # cq stub: .val() union, runtime Shape has exportStep
    result.val().exportStep(path)
    return path


def _annulus_mesh(ro, ri, z0, z1, n=240):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    co, si = np.cos(ang), np.sin(ang)
    ob = np.c_[ro * co, ro * si, np.full(n, z0)]
    ot = np.c_[ro * co, ro * si, np.full(n, z1)]
    ib = np.c_[ri * co, ri * si, np.full(n, z0)]
    it = np.c_[ri * co, ri * si, np.full(n, z1)]
    tris = []

    def quad(a, b, c, d):
        tris.append((a, b, c)); tris.append((a, c, d))
    for i in range(n):
        j = (i + 1) % n
        quad(ob[i], ob[j], ot[j], ot[i])
        quad(ib[j], ib[i], it[i], it[j])
        quad(ot[i], ot[j], it[j], it[i])
        quad(ob[j], ob[i], ib[i], ib[j])
    return tris


def _box_mesh(xc, yc, zc, dx, dy, dz):
    x0, x1 = xc - dx / 2, xc + dx / 2
    y0, y1 = yc - dy / 2, yc + dy / 2
    z0, z1 = zc - dz / 2, zc + dz / 2
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]
    tris = []
    for a, b, c, d in faces:
        tris.append((v[a], v[b], v[c])); tris.append((v[a], v[c], v[d]))
    return tris


def build_stl(params: dict, path: str, n=240) -> tuple:
    kind = params.get("kind", "ring")
    if kind == "disc":
        tris = _annulus_mesh(params["od"] / 2, 0.0, 0, params["length"], n)
    elif kind == "plate":
        L, W, t = params["length"], params["width"], params["thickness"]
        tris = _box_mesh(0, 0, t / 2, L, W, t)
    else:
        ro, ri, t = params["od"] / 2, params["id"] / 2, params["thickness"]
        tris = _annulus_mesh(ro, ri, 0, t, n)
        if _has_cap(params):
            cw, cr, cp, cl = (params["cap_width"], params["cap_radial"],
                              params["cap_project"], params["cap_lip"])
            yc = ro - cr / 2
            tris += _box_mesh(0, yc, (t + cp) / 2, cw, cr, t + cp)
            tris += _box_mesh(0, yc, (t + cp) - cl / 2, cw, cr * 2.2, cl)
    tris = np.array(tris, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(struct.pack("<I", len(tris)))
        for tri in tris:
            v1, v2, v3 = tri
            nrm = np.cross(v2 - v1, v3 - v1)
            ln = np.linalg.norm(nrm)
            nrm = nrm / ln if ln else nrm
            f.write(struct.pack("<3f", *nrm))
            for v in tri:
                f.write(struct.pack("<3f", *v))
            f.write(struct.pack("<H", 0))
    return path, tris


def render_png(tris, path: str, title: str = "") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    pts = tris.reshape(-1, 3)
    mn, mx = pts.min(0), pts.max(0)
    ctr, rng = (mn + mx) / 2, (mx - mn).max() / 2
    fig = plt.figure(figsize=(13.5, 4.6))
    views = [(90, -90, "Plan (down axis)"),
             (2, 0, "Side view (compare to drawing)"),
             (26, -72, "Isometric")]
    for k, (elev, azim, lab) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, k, projection="3d")
        ax.add_collection3d(Poly3DCollection(
            tris, facecolor="#9FB7D4", edgecolor="#3B5572", linewidths=0.1, alpha=0.97))
        for s, c in zip("xyz", ctr):
            getattr(ax, f"set_{s}lim")(c - rng, c + rng)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path

# ============================================================================
# ---- templates.py ---------------------------------------------------
# ============================================================================
@dataclass
class Template:
    name: str
    matches: Callable[[list], bool]
    to_params: Callable[[list], dict]
    note: str = ""


def _dias(chars):
    return sorted([c.nominal for c in chars
                   if c.is_diameter or c.feature == "diameter"], reverse=True)


def _lins(chars):
    return [c.nominal for c in chars
            if not (c.is_diameter or c.feature == "diameter")]


def _ring_match(chars) -> bool:
    return len(_dias(chars)) >= 2


def _disc_match(chars) -> bool:
    return len(_dias(chars)) == 1


def _plate_match(chars) -> bool:
    return len(_dias(chars)) == 0 and len(_lins(chars)) >= 2


REGISTRY: list[Template] = [
    Template("ring", _ring_match, params_from_chars,
             "Flat ring / washer (optionally with a cap/lug feature, if named)."),
    Template("disc", _disc_match, params_from_disc,
             "Solid of revolution: disc / shaft / pin / spacer (one diameter)."),
    Template("plate", _plate_match, params_from_plate,
             "Prismatic part: rectangular plate / block / bar (no diameters)."),
]


def detect(chars: list[Characteristic]) -> Template | None:
    for t in REGISTRY:
        try:
            if t.matches(chars):
                return t
        except Exception:
            continue
    return None


def get(name: str) -> Template | None:
    for t in REGISTRY:
        if t.name == name:
            return t
    return None

# ============================================================================
# ---- pipeline.py ----------------------------------------------------
# ============================================================================
@dataclass
class Result:
    part_no: str
    chars: list
    family: str | None = None
    balloon_image: str | None = None
    excel: str | None = None
    step: str | None = None
    stl: str | None = None
    preview: str | None = None
    json: str | None = None
    notes: list | None = None


class Pipeline:
    def __init__(self, settings: Settings | None = None):
        self.base = settings or Settings()

    def run(self, drawing_path: str, part_no: str | None = None, outdir: str = "out",
            backend: str = "auto", family: str = "auto", use_cache: bool = False,
            vendor: str = "", inspector: str = "") -> Result:
        os.makedirs(outdir, exist_ok=True)
        # per-run copy so detected material/state never leaks into the next file
        s = _clone(self.base)
        notes: list[str] = []

        pages = load(drawing_path, dpi=s.pdf_dpi, min_long_side=s.min_long_side)
        # choose the sheet with the most readable dimensions (handles multi-page
        # PDFs where page 1 may be a cover/notes sheet)
        img, page_idx = self._pick_page(pages, s, backend, notes)
        if len(pages) > 1:
            notes.append(f"{len(pages)} pages; used page {page_idx + 1} "
                         "(most dimensions). Re-run per page if others matter.")

        ow, oh = _orig_size(drawing_path)
        if ow and oh and max(ow, oh) < 1200:
            notes.append(
                f"low-resolution source ({ow}x{oh}px). OCR reads dimension text "
                "poorly below ~1200px; usual cause of low/zero extraction. Use a "
                "higher-res scan or the original PDF, or --backend edocr.")

        if not part_no:
            part_no = detect_part_no(img) or "UNKNOWN"
            notes.append(f"part number auto-detected: {part_no}")

        if s.material in ("", "Unknown"):
            mat = detect_material(img)
            if mat:
                s.material = mat
                notes.append(f"material auto-detected: {mat}")
            else:
                notes.append("material not detected; using generic gauging rules")

        chars = self._extract(img, part_no, backend, use_cache, s, notes)

        if not chars:
            notes.append(
                "NO DIMENSIONS EXTRACTED - nothing to balloon/tabulate/model. "
                "Likely: not a dimensioned drawing, resolution too low, or "
                "stylised text. Try a higher-res file or --backend edocr/easyocr.")

        chars = classify(chars, s)
        chars = recommend(chars, s)
        res = Result(part_no=part_no, chars=chars, notes=notes)

        annotated = balloon(img, chars, s)
        res.balloon_image = os.path.join(outdir, f"{part_no}_ballooned.png")
        cv2.imwrite(res.balloon_image, annotated)
        if any(c.anchor is None for c in chars):
            notes.append("some balloons unplaced (value not located on image)")

        res.excel = os.path.join(outdir, f"Control_Plan_{part_no}.xlsx")
        write(res.excel, part_no, chars, s, vendor, inspector)

        self._build_3d(chars, part_no, outdir, family, res, notes)

        res.json = os.path.join(outdir, f"{part_no}_characteristics.json")
        with open(res.json, "w") as f:
            json.dump([c.to_dict() for c in chars], f, indent=2)
        return res

    def _pick_page(self, pages, s, backend, notes):
        if len(pages) == 1:
            return pages[0], 0
        best_i, best_n = 0, -1
        for i, im in enumerate(pages):
            try:
                n = len(extract_ocr(im, s))     # cheap Tesseract probe per page
            except Exception:
                n = 0
            if n > best_n:
                best_i, best_n = i, n
        return pages[best_i], best_i

    def _extract(self, img, part_no, backend, use_cache, s, notes):
        if use_cache:
            kb = kb_get(part_no, img.shape)
            if kb:
                notes.append(f"using verified cache for {part_no}")
                return kb
        if backend == "auto":
            backend = "edocr" if _edocr_available() else "ocr"
        if backend == "edocr":
            try:
                chars = extract_edocr(img, s)
                anchor_from_ocr(img, chars)
                notes.append(f"eDOCr2 (local) extraction: {len(chars)} "
                             "characteristics; reads \u00d8/\u00b1/\u00b0/GD&T natively")
                if chars:
                    return chars
                notes.append("eDOCr2 returned 0 dims; falling back to Tesseract OCR")
            except Exception as e:
                notes.append(f"eDOCr2 unavailable ({e.__class__.__name__}); "
                             "using Tesseract OCR")
        if backend in ("easyocr", "paddleocr"):
            try:
                chars = extract_engine(img, s, engine=backend)
                notes.append(f"{backend} extraction: {len(chars)} characteristics "
                             "(symbols via logic layer; verify before use)")
                return chars
            except Exception as e:
                notes.append(f"{backend} unavailable ({e.__class__.__name__}); "
                             "falling back to Tesseract OCR")
        chars = extract_ocr(img, s)
        notes.append(f"ocr extraction: {len(chars)} characteristics (verify before use)")
        return chars

    def _build_3d(self, chars, part_no, outdir, family, res, notes):
        if family == "none":
            notes.append("3D skipped (--family none)")
            return
        if not chars:
            notes.append("3D/STEP skipped: no dimensions to model")
            return
        tpl = get(family) if family != "auto" else detect(chars)
        if not tpl:
            notes.append("3D skipped: no part-family template matched "
                         "(built-in: ring/disc/plate)")
            return
        res.family = tpl.name
        params = tpl.to_params(chars)
        if params.get("approx_thickness"):
            est = params.get("thickness", params.get("length", "?"))
            notes.append(f"3D axial size INFERRED ({est}\"); add a named "
                         "'Thickness'/'Length' dim or use --backend edocr for exact")
        res.step = os.path.join(outdir, f"{part_no}.step")
        try:
            build_step(params, res.step)
            notes.append(f"3D: STEP via '{tpl.name}' template")
        except Exception as e:
            res.step = None
            res.stl = os.path.join(outdir, f"{part_no}.stl")
            _, tris = build_stl(params, res.stl)
            res.preview = os.path.join(outdir, f"{part_no}_3d_preview.png")
            try:
                render_png(tris, res.preview, f"{part_no} - '{tpl.name}' template")
            except Exception:
                res.preview = None
            notes.append(f"3D: STEP needs `pip install cadquery` "
                         f"({e.__class__.__name__}); wrote STL"
                         f"{'+preview' if res.preview else ''} via '{tpl.name}'")


def _orig_size(path: str):
    if os.path.splitext(path)[1].lower() == ".pdf":
        return None, None
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        try:
            im = cv2.imread(path)
            return (im.shape[1], im.shape[0]) if im is not None else (None, None)
        except Exception:
            return None, None


def _edocr_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("edocr2") is not None
    except Exception:
        return False


def run(drawing_path: str, part_no: str | None = None, outdir: str = "out", **kw):
    return Pipeline(kw.pop("settings", None)).run(drawing_path, part_no, outdir, **kw)

# ============================================================================
# ---- CLI ------------------------------------------------------------
# ============================================================================
def main():
    ap = argparse.ArgumentParser(
        description="2D drawing (PDF/JPG/PNG) -> inspection package + 3D (any drawing)")
    ap.add_argument("drawing", help="PDF / JPG / PNG drawing")
    ap.add_argument("part_no", nargs="?", default=None)
    ap.add_argument("outdir", nargs="?", default="out")
    ap.add_argument("--backend",
                    choices=["auto", "ocr", "edocr", "easyocr", "paddleocr"],
                    default="auto",
                    help="auto = eDOCr2 if installed, else Tesseract. All in-house.")
    ap.add_argument("--aggressive-symbols", action="store_true")
    ap.add_argument("--no-concentric-recover", action="store_true",
                    help="disable generic Ø-dropped concentric-diameter recovery")
    ap.add_argument("--family", default="auto",
                    help="auto | ring | disc | plate | none")
    ap.add_argument("--cache", action="store_true",
                    help="use external verified knowledge_base (known_parts.json)")
    ap.add_argument("--fast", action="store_true",
                    help="lower resolution for much faster (less thorough) runs")
    ap.add_argument("--dpi", type=int, default=300, help="PDF rasterisation DPI")
    ap.add_argument("--min-long-side", type=int, default=2000)
    ap.add_argument("--edocr-max-img", type=int, default=1280,
                    help="cap long side fed to eDOCr2 detection (speed)")
    ap.add_argument("--material", default="")
    ap.add_argument("--vendor", default="")
    ap.add_argument("--inspector", default="")
    a = ap.parse_args()

    mls = 1400 if a.fast else a.min_long_side
    dpi = 200 if a.fast else a.dpi
    s = Settings(material=a.material or "Unknown",
                 ocr_aggressive_recovery=a.aggressive_symbols,
                 recover_concentric_diameter=not a.no_concentric_recover,
                 edocr_max_img_size=a.edocr_max_img, min_long_side=mls, pdf_dpi=dpi)
    res = Pipeline(s).run(a.drawing, a.part_no, a.outdir, backend=a.backend,
                          family=a.family, use_cache=a.cache,
                          vendor=a.vendor, inspector=a.inspector)

    print(f"\nPart {res.part_no}: {len(res.chars)} characteristics"
          f"{f'  | family: {res.family}' if res.family else ''}")
    for c in res.chars:
        flag = f"[{c.grade}]" if c.grade else "   "
        print(f"  {c.balloon:>2} {flag} {c.name:<13} {c.spec_text:<24} "
              f"rel {c.rel_tol_pct:>5.2f}%  -> {c.instrument}")
    print("\noutputs:")
    for k in ("balloon_image", "excel", "step", "stl", "preview", "json"):
        v = getattr(res, k)
        if v:
            print(f"  {k:<14}: {v}")
    if res.notes:
        print("\nnotes:")
        for n in res.notes:
            print(f"  - {n}")


if __name__ == "__main__":
    main()