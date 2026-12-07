"""Verified, human-approved data for signed-off parts (OPT-IN cache).

    This is NOT used by default. The pipeline reads it only with --cache /
    use_cache=True. It exists so that once an engineer verifies a part, future
    runs are exact and repeatable. New/unseen drawings never depend on it.

OCR/VLM extraction is fast but must be *verified* before it drives an
inspection report.  Once a part is signed off, store its truth here so future
runs are exact and balloon numbering is stable.  Anchors are stored as
fractions of (width, height) so they scale to any rendering resolution.
"""
from __future__ import annotations
from .config import Characteristic


# part_no -> list of verified characteristics (balloon order = drawing order)
KNOWN_PARTS = {
    "89424": {
        "material": "Nylon 66",
        "default_tol": 0.005,
        "chars": [
            # name,         nominal, tol+,  tol-,  dia,   feature,    anchor frac
            ("Tab Thickness", 0.080, 0.005, 0.005, False, "linear",   (0.27, 0.24)),
            ("Tab Width",     0.350, 0.005, 0.005, False, "linear",   (0.36, 0.12)),
            ("Step",          0.010, 0.005, 0.005, False, "linear",   (0.47, 0.18)),
            ("Total Length",  0.244, 0.005, 0.005, False, "linear",   (0.62, 0.11)),
            ("Thickness",     0.056, 0.005, 0.005, False, "linear",   (0.60, 0.47)),
            ("ID",            2.059, 0.010, 0.010, True,  "diameter", (0.42, 0.53)),
            ("OD",            2.645, 0.010, 0.010, True,  "diameter", (0.13, 0.53)),
        ],
    }
}


def get(part_no: str, img_shape=None) -> list[Characteristic] | None:
    rec = KNOWN_PARTS.get(str(part_no))
    if not rec:
        return None
    h, w = (img_shape[:2] if img_shape is not None else (1, 1))
    out = []
    for i, (name, nom, tp, tm, dia, feat, (fx, fy)) in enumerate(rec["chars"], 1):
        out.append(Characteristic(
            balloon=i, name=name, nominal=nom, tol_plus=tp, tol_minus=tm,
            is_diameter=dia, feature=feat, source="knowledge_base",
            anchor=(int(fx * w), int(fy * h)),
        ))
    return out
