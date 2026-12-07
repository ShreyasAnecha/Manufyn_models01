"""
Unit detection. Per the requirement, the drawing's stated unit wins: if the title block
says the drawing is in millimeters or inches, use that. Otherwise infer from value format
(decimal-inch drawings are dominated by sub-1.0 values like .847, .062).

Nothing is converted - values are written as drawn; only the unit LABEL is set correctly.
"""
from __future__ import annotations
from typing import List, Optional


def detect_units(texts: List[str], nominals: List[Optional[float]]) -> str:
    """Return 'mm' or 'in'. Title-block statement is authoritative; else infer."""
    up = " ".join(t.upper() for t in texts)
    # authoritative: explicit statement in the title block / notes
    if "MILLIMET" in up or " MM" in f" {up}" or up.strip().endswith("MM"):
        return "mm"
    if "INCH" in up:
        return "in"
    # inference from value format
    vals = [abs(v) for v in nominals if v is not None]
    if vals:
        sub1 = sum(1 for v in vals if v < 1.0) / len(vals)
        if sub1 >= 0.3:            # many leading-decimal values -> inch drawing
            return "in"
    return "mm"                    # safe default


def unit_label(code: str) -> str:
    return "Inches" if code == "in" else "mm"
