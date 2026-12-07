"""Stage 4a — parse normalized callout text into a structured Characteristic.

Grammar-based (regex), drawing-agnostic. Handles:
  Ø25.4 ±0.05 | 12.5 +0.1/-0.05 | M8x1.25-6H | R3 | 2 x 45° | Ø30 H7 | Ra 1.6
  GD&T frames: |⌖|Ø0.1|A|B|  and limit dims 25.05/24.95
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

from .symbols import GDT_NAMES

INCH_TO_MM = 25.4

_NUM = r"(\d+(?:[.,]\d+)?|\.\d+)"

RE_FIT = re.compile(r"\b([A-Za-z]{1,2}\d{1,2})\b")           # H7, g6, js9
RE_THREAD = re.compile(rf"\bM{_NUM}(?:\s*[xX]\s*{_NUM})?(?:-\d?[A-Za-z]{{1,2}})?")
RE_DIA = re.compile(rf"Ø\s*{_NUM}")
RE_RADIUS = re.compile(rf"\bR\s*{_NUM}")
RE_ANGLE = re.compile(rf"{_NUM}\s*°")
RE_SYM_TOL = re.compile(rf"±\s*{_NUM}")
RE_ASYM_TOL = re.compile(rf"\+\s*{_NUM}\s*/?\s*-\s*{_NUM}")
RE_LIMIT = re.compile(rf"^{_NUM}\s*/\s*{_NUM}$")
RE_SURFACE = re.compile(rf"\bRa\s*{_NUM}", re.I)
RE_CHAMFER = re.compile(rf"{_NUM}\s*[xX]\s*45\s*°")
RE_PLAIN = re.compile(rf"{_NUM}")
RE_GDT = re.compile(rf"([{''.join(re.escape(c) for c in GDT_NAMES)}])\s*Ø?\s*{_NUM}((?:\s*\|?\s*[A-Z])*)")
RE_UNI_TOL = re.compile(rf"(?<=[\d\s])([+\-])\s*{_NUM}\s*$")   # trailing +0.05 or -0.02

NOTE_KEYWORDS = ("MATERIAL", "MATL", "SCALE", "DRAWN", "CHECKED", "APPROVED",
                 "TITLE", "SHEET", "REV", "TOLERANCE UNLESS", "ALL DIMENSIONS",
                 "FINISH:", "QTY", "PART NO", "DWG", "PROJECTION", "NOTES")


@dataclass
class Characteristic:
    raw_text: str
    feature: str = "linear"        # linear|diameter|diameter_internal|radius|angle|thread|chamfer|surface_finish|gdt|note
    nominal: float | None = None   # mm (or um for Ra)
    upper_tol: float | None = None
    lower_tol: float | None = None
    unit: str = "mm"
    fit_class: str | None = None
    gdt_symbol: str | None = None
    gdt_name: str | None = None
    datums: list[str] = field(default_factory=list)
    ocr_conf: float = 0.0
    bbox: tuple[int, int, int, int] | None = None
    balloon_no: int | None = None
    criticality: str = "Minor"
    measuring_aid: str = ""

    @property
    def band(self) -> float | None:
        if self.upper_tol is None or self.lower_tol is None:
            return None
        return self.upper_tol - self.lower_tol


def _f(s: str) -> float:
    return float(s.replace(",", "."))


def parse(text: str, det_cls: str, unit_hint: str = "mm") -> Characteristic | None:
    t = text.strip()
    if not t:
        return None
    # Title-block / general-note text is NOT a measurable characteristic.
    # Heuristics: known keywords, or text that is mostly letters.
    tu = t.upper()
    if any(kw in tu for kw in NOTE_KEYWORDS):
        return None
    letters = sum(ch.isalpha() for ch in t)
    digits = sum(ch.isdigit() for ch in t)
    if letters >= 4 and letters > 2 * max(digits, 1) and not RE_THREAD.search(t):
        return None
    c = Characteristic(raw_text=t, unit=unit_hint)

    # --- GD&T frame -----------------------------------------------------
    m = RE_GDT.search(t)
    if m or det_cls == "gdt_frame":
        c.feature = "gdt"
        if m:
            c.gdt_symbol = m.group(1)
            c.gdt_name = GDT_NAMES.get(m.group(1), "GD&T")
            c.nominal = _f(m.group(2))
            c.upper_tol, c.lower_tol = c.nominal, 0.0
            c.datums = re.findall(r"[A-Z]", m.group(3) or "")
        return c

    # --- surface finish -------------------------------------------------
    m = RE_SURFACE.search(t)
    if m or det_cls == "surface_finish":
        c.feature = "surface_finish"
        if m:
            c.nominal = _f(m.group(1)); c.unit = "µm"
        return c

    # --- thread ---------------------------------------------------------
    m = RE_THREAD.search(t)
    if m:
        c.feature = "thread"
        c.nominal = _f(m.group(1))
        return c

    # --- chamfer / angle / radius / diameter ----------------------------
    if RE_CHAMFER.search(t):
        c.feature = "chamfer"; c.nominal = _f(RE_CHAMFER.search(t).group(1))
    elif (m := RE_DIA.search(t)):
        c.feature = "diameter"; c.nominal = _f(m.group(1))
    elif (m := RE_RADIUS.search(t)):
        c.feature = "radius"; c.nominal = _f(m.group(1))
    elif (m := RE_ANGLE.search(t)) and not RE_SYM_TOL.search(t[:m.start()]):
        c.feature = "angle"; c.nominal = _f(m.group(1)); c.unit = "°"

    # --- tolerances -----------------------------------------------------
    if (m := RE_ASYM_TOL.search(t)):
        c.upper_tol, c.lower_tol = _f(m.group(1)), -_f(m.group(2))
    elif (m := RE_SYM_TOL.search(t)):
        v = _f(m.group(1)); c.upper_tol, c.lower_tol = v, -v
    elif (m := RE_UNI_TOL.search(t)) and c.nominal != _f(m.group(2)):
        v = _f(m.group(2))
        c.upper_tol, c.lower_tol = (v, 0.0) if m.group(1) == "+" else (0.0, -v)
    elif (m := RE_LIMIT.match(t)):
        hi, lo = sorted((_f(m.group(1)), _f(m.group(2))), reverse=True)
        c.nominal = round((hi + lo) / 2, 4)
        c.upper_tol, c.lower_tol = round(hi - c.nominal, 4), round(lo - c.nominal, 4)
        if c.feature == "linear" and "Ø" in t:
            c.feature = "diameter"

    # --- ISO fit class (H7 etc.) ----------------------------------------
    m = RE_FIT.search(t)
    if m and c.feature in ("diameter", "linear") and m.group(1)[0].isalpha():
        token = m.group(1)
        if token[0].upper() in "ABCDEFGHJKMNPRSTUVXYZ" and not token.upper().startswith(("R", "M")):
            c.fit_class = token
            if token[0].isupper():
                c.feature = "diameter_internal" if c.feature == "diameter" else c.feature

    # --- plain number fallback -------------------------------------------
    if c.nominal is None:
        m = RE_PLAIN.search(t)
        if not m:
            c.feature = "note"
            return c if det_cls == "note" else None
        c.nominal = _f(m.group(1))

    if unit_hint == "inch" and c.unit == "mm":
        c.nominal = round(c.nominal * INCH_TO_MM, 4)
        if c.upper_tol is not None:
            c.upper_tol = round(c.upper_tol * INCH_TO_MM, 4)
            c.lower_tol = round(c.lower_tol * INCH_TO_MM, 4)
    return c
