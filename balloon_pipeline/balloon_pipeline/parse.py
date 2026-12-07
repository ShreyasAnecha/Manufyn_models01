"""
Parsing - the domain core. Converts raw OCR/vector text into structured, typed
Characteristics with nominal value, tolerances, and a classification.

This is deliberately backend-agnostic: it works the same whether tokens came from OCR
or from a future fine-tuned VLM. It is also the most testable part of the system, so it
carries the domain knowledge (GD&T symbols, fits, thread callouts, tolerance math).

OCR routinely mangles engineering glyphs, so we normalize common confusions first
(e.g. a diameter symbol read as 'O'/'0'/'⌀', ± read as '+-').
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import re

# --- glyph normalization: map what OCR tends to emit back to canonical symbols ---
_NORMALIZE = {
    "⌀": "DIA", "Ø": "DIA", "ø": "DIA", "φ": "DIA", "Φ": "DIA",
    "±": "+/-", "∓": "+/-",
    "°": "DEG", "º": "DEG",
    "×": "x", "✕": "x",
    "▱": "", "□": "",  # basic-dimension boxes: strip, flag separately below
}

GDT_SYMBOLS = {
    "position", "flatness", "straightness", "circularity", "cylindricity",
    "perpendicularity", "parallelism", "angularity", "profile", "runout",
    "concentricity", "symmetry", "⌖", "⏥", "⌒", "∥", "⊥", "∠",
}

# number like 25, 25.4, .5, 12,50 (comma decimal), .857 (leading decimal, common on inch drawings)
_NUM = r"[-+]?(?:\d{1,4}(?:[.,]\d{1,4})?|[.,]\d{1,4})"


@dataclass
class Characteristic:
    serial: Optional[int] = None
    raw_text: str = ""
    type: str = "linear"                 # linear|diameter|radius|angular|thread|chamfer|gdt|surface|note
    nominal: Optional[float] = None
    tol_upper: Optional[float] = None
    tol_lower: Optional[float] = None
    unit: str = "mm"
    is_basic: bool = False               # boxed / theoretically exact dimension
    is_reference: bool = False           # parenthesized reference dim (not inspected)
    fit: Optional[str] = None            # e.g. "H7", "g6"
    classification: str = "Minor"        # Critical|Major|Minor
    instrument: str = ""
    bbox: Tuple[float, float, float, float] = (0, 0, 0, 0)
    confidence: float = 1.0

    @property
    def tol_band(self) -> Optional[float]:
        if self.tol_upper is not None and self.tol_lower is not None:
            return abs(self.tol_upper - self.tol_lower)
        return None


def _to_float(s: str) -> Optional[float]:
    if s is None:
        return None
    s = s.strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def normalize(text: str) -> str:
    for k, v in _NORMALIZE.items():
        text = text.replace(k, v)
    return re.sub(r"\s+", " ", text).strip()


_NOTE_WORDS = {"WALL", "ONLY", "PLACE", "PLACES", "REF", "TYPICAL", "TYP", "NOTE",
               "UNLESS", "OTHERWISE", "SPECIFIED", "TRUE", "PROFILE", "BASIC"}


def looks_like_dimension(text: str) -> bool:
    """
    Cheap gate: does this token plausibly contain a measurable value?
    Rejects:
      - pure integers 1-99 with no decimal/symbol context (likely balloon IDs or zone labels)
      - tokens containing common note words (e.g. '1 WALL ONLY')
    Keeps angles: a bare integer WITH a degree marker (30 DEG / 30°) is a valid dimension.
    """
    t = normalize(text)
    if re.search(_NUM, t) is None:
        return False
    has_degree = "DEG" in t.upper() or "\u00b0" in text
    # reject if any note word is present
    words = set(re.findall(r"[A-Z]+", t.upper())) - {"DEG"}
    if words & _NOTE_WORDS:
        return False
    # pure bare integer with no engineering context -> balloon/zone label, UNLESS it's an angle
    if re.fullmatch(r"\s*\d{1,3}\s*", t):
        if has_degree:
            return True
        if int(t.strip()) < 100:
            return False
    return True


def classify_type(t: str) -> str:
    low = t.lower()
    if any(sym in low for sym in GDT_SYMBOLS):
        return "gdt"
    if re.search(r"\bM\s?\d+(\.\d+)?\s?x\s?\d", t) or re.search(r"\bM\d+\b", t):
        return "thread"
    if "DIA" in t:
        return "diameter"
    if re.match(r"\s*R\s*[.\d]", t) and not re.match(r"\s*R[az]\b", t):
        return "radius"
    if "DEG" in t or "°" in t:
        return "angular"
    if re.search(r"\bx\s?45\b", low) or "chamfer" in low:
        return "chamfer"
    if re.search(r"\bR[az]\b", t) or "µm" in low or "surface" in low:
        return "surface"
    return "linear"


def parse_token(text: str, bbox=(0, 0, 0, 0), conf: float = 1.0) -> Optional[Characteristic]:
    """Parse one text token into a Characteristic, or None if it isn't a measurable parameter."""
    if not looks_like_dimension(text):
        return None
    t = normalize(text)
    # strip a leading QUANTITY multiplier like "2X" / "4X" (X directly after the digits)
    # so the count is not mistaken for the nominal; chamfer "2 x 45" (spaced) is preserved.
    quantity = None
    qm = re.match(r"^\s*(\d+)[xX]\s+", t)
    if qm:
        quantity = int(qm.group(1))
        t = t[qm.end():]

    # OCR leading-decimal drop recovery: "627" on an inch drawing is almost certainly ".627"
    # Heuristic: bare 3-4 digit integer whose value / 1000 is plausible as a dimension (< 10.0)
    # We insert the decimal rather than silently keeping a nonsense value.
    bare_int = re.fullmatch(r"(\d{3,4})", t.strip())
    if bare_int:
        v = int(bare_int.group(1))
        if v < 9999:           # could be .627, .281, .3070, etc.
            t = "." + t.strip()

    c = Characteristic(raw_text=text, bbox=bbox, confidence=conf)
    c.is_basic = bool(re.search(r"\[.*\d.*\]", text)) or "▱" in text or "□" in text
    c.is_reference = bool(re.search(r"\(\s*" + _NUM + r"\s*\)", t))
    # OCR often reads the diameter symbol as a leading capital O; recover it when a
    # tolerance/decimal makes "a number" the likely intent (still ambiguous vs. balloon ids).
    if c.type == "linear" and re.match(r"^O\d", t) and ("+/-" in t or "+" in t or "." in t):
        c.type = "diameter"

    c.type = c.type if c.type != "linear" else classify_type(t)

    # fit callout, e.g. 20 H7 / 20H7 / 20 g6 - but NOT thread callouts like M8x1.25
    if c.type != "thread":
        fit_m = re.search(r"(" + _NUM + r")\s*([A-Za-z]{1,2}\d{1,2})\b", t)
        if fit_m and fit_m.group(2)[0].isalpha() and fit_m.group(2)[0].lower() != "x":
            c.fit = fit_m.group(2)

    # ---- tolerance forms ----
    # 1) symmetric: 25 +/- 0.1
    m = re.search(r"(" + _NUM + r")\s*\+/-\s*(" + _NUM + r")", t)
    if m:
        c.nominal = _to_float(m.group(1))
        band = _to_float(m.group(2))
        if band is not None:
            c.tol_upper, c.tol_lower = band, -band
    if c.nominal is None:
        # 2) bilateral: 25 +0.2 -0.1  (also handles +0.2/-0.1)
        m = re.search(r"(" + _NUM + r")\s*\+\s*(" + _NUM + r")\s*/?\s*-\s*(" + _NUM + r")", t)
        if m:
            c.nominal = _to_float(m.group(1))
            c.tol_upper = _to_float(m.group(2))
            lo = _to_float(m.group(3))
            c.tol_lower = -lo if lo is not None else None
    if c.nominal is None:
        # 3) LIMIT dimension: two bare numbers (e.g. .857 stacked over .843) = upper/lower
        #    limits. nominal = midpoint, tolerance = +/- half the range.
        nums = re.findall(_NUM, t)
        vals = [v for v in (_to_float(n) for n in nums) if v is not None]
        if len(vals) >= 2 and "+/-" not in t:
            hi, lo = max(vals[0], vals[1]), min(vals[0], vals[1])
            range_ = hi - lo
            # plausible as limits: values are close (< 20% of the larger), both same sign
            if hi != lo and range_ < 0.20 * abs(hi) and (hi > 0) == (lo >= 0):
                c.nominal = round((hi + lo) / 2, 6)
                c.tol_upper = round(hi - c.nominal, 6)
                c.tol_lower = round(lo - c.nominal, 6)
    if c.nominal is None:
        # 4) plain nominal, no explicit tol (general tolerance applies later)
        m = re.search(_NUM, t)
        if m:
            c.nominal = _to_float(m.group(0))

    return c


def apply_general_tolerance(c: Characteristic, general_band_mm: float, unit: str = "mm") -> None:
    """Fill missing tolerance from a general-tolerance table when absent, scaled to the unit."""
    if c.tol_band is None and c.type in {"linear", "diameter", "radius"} and not c.is_basic and not c.is_reference:
        band = general_band_mm * (1.0 / 25.4 if unit == "in" else 1.0)
        c.tol_upper, c.tol_lower = band, -band


def _unit_factor(unit: str) -> float:
    """mm thresholds are the reference; scale to inches so tolerances compare correctly."""
    return (1.0 / 25.4) if unit == "in" else 1.0


def classify_criticality(c: Characteristic, cfg, unit: str = "mm") -> None:
    if c.type == "gdt" or c.fit:
        c.classification = "Critical"
        return
    crit = cfg.critical_tol_band_mm * _unit_factor(unit)
    band = c.tol_band
    if band is not None and band <= crit:
        c.classification = "Critical"
    elif band is not None and band <= crit * 4:
        c.classification = "Major"
    else:
        c.classification = "Minor"


def assign_instrument(c: Characteristic, cfg, unit: str = "mm") -> None:
    f = _unit_factor(unit)
    band = c.tol_band
    for rule in cfg.measuring_aid_rules:
        if rule["type"] != c.type:
            continue
        if "tol_band_max_mm" in rule and not (band is not None and band <= rule["tol_band_max_mm"] * f):
            continue
        c.instrument = rule["instrument"]
        return
    c.instrument = cfg.default_instrument
