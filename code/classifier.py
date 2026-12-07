"""Step 3 - define critical parameters (narrow tolerance + fit/function).

Two independent signals make a characteristic critical:

  * Fit / function  - mating features (diameters here) control how the part
    assembles.  These are functionally critical regardless of band width.

  * Precision        - *relative* tolerance = band / nominal.  This is the
    honest measure of how hard a dim is to hold.  Example on part 89424:
        OD  2.645 ±0.010 -> band 0.020, rel 0.76%   <- tight in practice
        Tab 0.080 ±0.005 -> band 0.010, rel 12.5%   <- loose in practice
    The absolute band on the tab is smaller, yet the diameter is the
    precision-critical feature.  Ranking by relative tolerance surfaces that.

Grades follow common SC/CC convention:
  CC  - Critical Characteristic (fit/function, or tightest precision)
  SC  - Significant Characteristic (notably tighter than the rest)
  ''  - standard
"""
from __future__ import annotations
from .config import Characteristic, Settings


def classify(chars: list[Characteristic], settings: Settings) -> list[Characteristic]:
    if not chars:
        return chars

    for c in chars:
        c.rel_tol_pct = round(100.0 * c.band / c.nominal, 3) if c.nominal else 0.0

    rels = sorted(c.rel_tol_pct for c in chars)
    tight_cut = rels[max(0, len(rels) // 3)]  # tightest ~third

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
