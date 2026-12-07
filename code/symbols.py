"""Engineering / GD&T symbol dictionary + an OCR 'logic layer'.

WHY THIS EXISTS
---------------
General OCR engines (Tesseract, EasyOCR, PaddleOCR, keras-ocr, Google Vision)
are NOT trained on the symbols that appear on engineering drawings, so they
systematically misread them:

    Ø2.059   ->  O2.059 / Q2.059 / 02.059 / 92.059 / D2.059 / (2.059
    45°      ->  45o / 45O / 450
    ±0.005   ->  +0.005 / t0.005 / =0.005
    R0.250   ->  P0.250 / A0.250

This module does two jobs, neither of them specific to any one drawing:

  1. A CANONICAL DICTIONARY of the symbols a quality engineer cares about -
     their unicode code points, ASCII fall-backs, the misread variants seen in
     the wild, and a plain-English meaning. Downstream code can look up a
     meaning instead of hard-coding it.

  2. A RECOVERY / NORMALISATION pass (a 'logic layer') that repairs the common,
     well-documented confusions using the surrounding dimension context - the
     same idea purpose-built drawing-OCR tools use to beat raw OCR.

It is a complement to a better recognizer, not a replacement: pure digit-for-
symbol confusions (a Ø read as the digit 9) cannot be repaired safely from text
alone - that needs a symbol-aware recognizer (e.g. eDOCr2) or the VLM backend.
The recovery here fixes the *safe* letter/bracket confusions by default and
offers an opt-in aggressive mode for the rest, always flagged.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class Symbol:
    key: str                      # internal name, e.g. "diameter"
    canonical: str                # preferred unicode glyph, e.g. "\u2300" (⌀)
    meaning: str                  # human description
    ascii: str = ""               # safe ASCII fall-back, e.g. "DIA"
    variants: tuple = ()          # other unicode spellings that mean the same
    confusions: tuple = ()        # glyphs OCR emits *instead of* this symbol


# --------------------------------------------------------------------------- #
# Canonical symbol table. Extend freely - this is a vocabulary, not a rule set.
# Code points are given as escapes so the file stays ASCII-safe to edit.
# --------------------------------------------------------------------------- #
SYMBOLS: dict[str, Symbol] = {
    "diameter": Symbol(
        "diameter", "\u2300", "Diameter (Ø) - a circular/round feature", "DIA",
        variants=("\u00d8", "\u00f8", "\u2205"),          # Ø ø ∅
        # letters/brackets OCR emits for a slashed circle. Digits 0/8/9 are
        # listed but only used in aggressive mode (they are ambiguous).
        confusions=("O", "o", "Q", "D", "(", "@", "*", "\u00a9", "0", "8", "9")),
    "radius": Symbol(
        "radius", "R", "Radius of an arc/fillet", "R",
        confusions=("P", "A", "F")),
    "plus_minus": Symbol(
        "plus_minus", "\u00b1", "Bilateral tolerance (±)", "+/-",
        variants=("\u2213",),                             # ∓
        confusions=("+", "t", "=", "\u00b1", "?", "I", "\u00b11")),
    "degree": Symbol(
        "degree", "\u00b0", "Angle in degrees (°)", "deg",
        variants=("\u00ba",),                             # º
        confusions=("o", "O", "0")),
    "times": Symbol(
        "times", "\u00d7", "Count / 'places' (e.g. 4×)", "x",
        confusions=("x", "X", "*")),
    "depth": Symbol(
        "depth", "\u21a7", "Depth / 'deep' of a feature", "DEEP",
        variants=("\u2193",)),                            # ↓
    "counterbore": Symbol(
        "counterbore", "\u2334", "Counterbore", "CBORE"),
    "countersink": Symbol(
        "countersink", "\u2335", "Countersink", "CSK"),
    "square": Symbol(
        "square", "\u25a1", "Square feature", "SQ"),
    # ---- GD&T form / orientation / location / runout (ISO 1101 / ASME Y14.5)
    "straightness": Symbol("straightness", "\u23e4", "GD&T straightness", "STR"),
    "flatness":     Symbol("flatness", "\u23e5", "GD&T flatness", "FLAT"),
    "circularity":  Symbol("circularity", "\u25cb", "GD&T circularity/roundness", "ROUND"),
    "cylindricity": Symbol("cylindricity", "\u232d", "GD&T cylindricity", "CYL"),
    "profile_line": Symbol("profile_line", "\u2312", "GD&T profile of a line", "PROF-L"),
    "profile_surf": Symbol("profile_surf", "\u2313", "GD&T profile of a surface", "PROF-S"),
    "perpendicular": Symbol("perpendicular", "\u27c2", "GD&T perpendicularity", "PERP",
                            variants=("\u23ca", "\u22a5")),   # ⏊ ⊥
    "angularity":   Symbol("angularity", "\u2220", "GD&T angularity", "ANG"),
    "parallel":     Symbol("parallel", "\u2afd", "GD&T parallelism", "PARA",
                           variants=("\u2225",)),             # ∥
    "position":     Symbol("position", "\u2316", "GD&T true position", "POS"),
    "concentricity": Symbol("concentricity", "\u25ce", "GD&T concentricity", "CONC"),
    "symmetry":     Symbol("symmetry", "\u232f", "GD&T symmetry", "SYM"),
    "runout":       Symbol("runout", "\u2197", "GD&T circular runout", "RUN"),
    "total_runout": Symbol("total_runout", "\u2330", "GD&T total runout", "TRUN"),
    # ---- material-condition modifiers
    "mmc": Symbol("mmc", "\u24c2", "Maximum Material Condition", "(M)"),
    "lmc": Symbol("lmc", "\u24c1", "Least Material Condition", "(L)"),
    "rfs": Symbol("rfs", "\u24c8", "Regardless of Feature Size", "(S)"),
}

# Reverse lookups built once.
_VARIANT_TO_CANON: dict[str, str] = {}
for s in SYMBOLS.values():
    _VARIANT_TO_CANON[s.canonical] = s.canonical
    for v in s.variants:
        _VARIANT_TO_CANON[v] = s.canonical

DIAMETER = SYMBOLS["diameter"].canonical          # "\u2300"  (⌀)
_DIA = SYMBOLS["diameter"]
# safe (letter/bracket) vs ambiguous (digit) diameter confusions
_DIA_SAFE = tuple(c for c in _DIA.confusions if not c.isdigit())
_DIA_DIGIT = tuple(c for c in _DIA.confusions if c.isdigit())

# A token that looks like a dimension value: optional prefix glyph, then a
# decimal (or integer) number, optionally with an inch mark.
_VALUE = re.compile(r"(\d+(?:\.\d+)?)")
_DIA_VARIANTS_RE = re.compile("[" + re.escape("".join(
    [_DIA.canonical, *_DIA.variants])) + "]")


def meaning(glyph: str) -> str | None:
    """Plain-English meaning of any known symbol glyph (canonical or variant)."""
    canon = _VARIANT_TO_CANON.get(glyph, glyph)
    for s in SYMBOLS.values():
        if s.canonical == canon:
            return s.meaning
    return None


def canonicalize(text: str) -> str:
    """Map every unicode spelling of a symbol to its canonical glyph.

    e.g. 'Ø2.059', '∅2.059', 'ø2.059' all become '⌀2.059'. Pure, lossless,
    always safe to run.
    """
    return "".join(_VARIANT_TO_CANON.get(ch, ch) for ch in text)


def recover_symbols(text: str, aggressive: bool = False) -> tuple[str, list[str]]:
    """Repair common OCR symbol misreads using dimension context.

    Returns (repaired_text, notes). Conservative by default: only letter/bracket
    glyphs that precede a number are treated as a dropped diameter symbol, and
    a degree symbol is recovered from a trailing 'o'/'O' after an angle.

    With aggressive=True, a leading single digit immediately before a decimal
    value (e.g. '92.059' -> '⌀2.059') is also treated as a dropped Ø. This is
    inherently risky (the digit might be real) so every such change is recorded
    in `notes` for human review.
    """
    notes: list[str] = []
    out = canonicalize(text)

    # 1. letter/bracket prefix immediately before a number  ->  diameter
    safe_class = re.escape("".join(_DIA_SAFE))
    pat = re.compile(r"(?<![\w.])([" + safe_class + r"])(\s?)(\d*\.\d+)")
    def _safe_sub(m):
        notes.append(f"recovered Ø from '{m.group(1)}{m.group(3)}'")
        return DIAMETER + m.group(3)
    out = pat.sub(_safe_sub, out)

    # 2. trailing letter o/O right after an integer angle  ->  degree.
    #    NB: only the LETTERS o/O, never the digit 0 - a tolerance like 0.010
    #    ends in 0 and must not be turned into 0.01°.
    deg = re.compile(r"(?<=\d)\s?[oO](?![\w.])")
    if deg.search(out):
        out = deg.sub(SYMBOLS["degree"].canonical, out)
        notes.append("recovered ° from trailing o/O")

    # 3. aggressive: a leading lone digit GLUED IN FRONT OF a value that still
    #    has its own integer part (e.g. '92.059' = 9 + 2.059) -> dropped Ø.
    #    Requiring '\d+\.\d+' (not '\d*\.\d+') means a normal leading zero like
    #    '0.350' is left alone - only an extra digit before a real number is
    #    treated as a misread diameter symbol.
    if aggressive:
        digit_class = re.escape("".join(_DIA_DIGIT))
        apat = re.compile(r"(?<![\w.])([" + digit_class + r"])(\d+\.\d+)")
        def _agg_sub(m):
            notes.append(f"AGGRESSIVE: assumed Ø from leading '{m.group(1)}' "
                         f"in '{m.group(1)}{m.group(2)}' (verify)")
            return DIAMETER + m.group(2)
        out = apat.sub(_agg_sub, out)

    return out, notes


def has_diameter(text: str) -> bool:
    """True if the (already-recovered) text carries a diameter marker."""
    return DIAMETER in text or bool(_DIA_VARIANTS_RE.search(text))


# Character whitelist to hand Tesseract so it at least keeps the symbol glyphs
# it *can* produce, instead of dropping them. (It still won't invent glyphs it
# was never trained on - that is what recover_symbols / a better engine is for.)
TESS_WHITELIST = (
    "0123456789.,+-/=\"'() "
    + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    + DIAMETER + SYMBOLS["plus_minus"].canonical
    + SYMBOLS["degree"].canonical + "".join(_DIA.variants)
)