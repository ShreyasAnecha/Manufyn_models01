"""
Central configuration. Everything that could vary between drawings lives here as a
rule or threshold, NOT hardcoded in the logic. Tune these once for your drawing set.
"""
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Config:
    # --- Ingestion ---
    render_dpi: int = 300            # DPI to rasterize PDF pages. 300 is a safe floor; go 400+ for dense/small text.
    min_ocr_dpi: int = 250           # below this we upscale before OCR

    # --- Preprocessing ---
    deskew_enabled: bool = True
    max_deskew_deg: float = 15.0     # ignore "rotations" larger than this (likely a real portrait/landscape page)
    denoise_enabled: bool = True
    binarize_enabled: bool = True

    # --- OCR ---
    ocr_lang: str = "en"
    ocr_min_confidence: float = 0.30  # keep low: we want RECALL. A human deletes false positives; misses are the danger.

    # --- Critical-characteristic classification rules ---
    # A dimension is flagged CRITICAL if its total tolerance band is tighter than this (mm),
    # OR it carries a fit callout, OR it is GD&T-controlled. Tune to your shop's capability.
    critical_tol_band_mm: float = 0.05
    fit_callout_grades: List[str] = field(default_factory=lambda: [
        "H", "h", "g", "f", "e", "js", "k", "m", "n", "p", "s"  # ISO fit letters, matched with a digit
    ])

    # --- Measuring-aid rule table (feature/type/tolerance -> instrument) ---
    # Evaluated top-to-bottom; first match wins. Keep general.
    measuring_aid_rules: List[Dict] = field(default_factory=lambda: [
        {"type": "gdt",       "instrument": "CMM"},
        {"type": "thread",    "instrument": "Thread plug/ring gauge"},
        {"type": "angular",   "instrument": "Protractor / CMM"},
        {"type": "radius",    "instrument": "Radius gauge / optical comparator"},
        {"type": "diameter",  "tol_band_max_mm": 0.02, "instrument": "Bore gauge / CMM"},
        {"type": "diameter",  "instrument": "Micrometer / caliper"},
        {"type": "linear",    "tol_band_max_mm": 0.02, "instrument": "Micrometer / CMM"},
        {"type": "linear",    "instrument": "Vernier caliper"},
        {"type": "surface",   "instrument": "Surface roughness tester"},
    ])

    default_instrument: str = "Vernier caliper"

    # --- Control-plan header metadata ---
    # part_number and material are auto-filled from the title block when found;
    # these operational fields aren't on the drawing, so set them here.
    meta_vendor: str = ""
    meta_trial_date: str = ""
    meta_inspection_date: str = ""
    meta_inspected_by: str = ""

    # --- Feasibility / cost (step 3 & 4) ---
    process: str = "cnc_machining"   # cnc_machining | injection_molding | sheet_metal | casting_forging
    cost_quantity: int = 100         # annual/lot qty for amortizing setup & tooling
