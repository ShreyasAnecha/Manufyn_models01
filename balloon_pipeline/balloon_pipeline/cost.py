"""
Step 4 - Parametric should-cost estimate (pluggable rates).

Transparent line items: material + processing + setup/tooling (amortized) + inspection.
Inspection cost ties directly to the ballooned characteristic count this pipeline produces.

Two honest limits:
  * Part VOLUME is only a rough bounding-stock estimate from the largest nominal dimensions
    until the 2D->3D STEP step exists; real mass needs the solid model.
  * ALL RATES BELOW ARE EXAMPLE PLACEHOLDERS. Replace RATES / MATERIAL_DB with your
    finance/process data. Never present these example outputs as a real quote.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# EXAMPLE placeholders - REPLACE WITH YOUR ACTUALS.
MATERIAL_DB: Dict[str, Dict[str, float]] = {
    # name_substring: {density g/cm3, price per kg}
    "aluminum": {"density": 2.70, "price_kg": 4.0},
    "steel":    {"density": 7.85, "price_kg": 1.5},
    "nylon":    {"density": 1.14, "price_kg": 6.0},
    "abs":      {"density": 1.05, "price_kg": 3.0},
}
DEFAULT_MATERIAL = {"density": 2.70, "price_kg": 4.0}


@dataclass
class Rates:
    machine_rate_per_hr: float = 60.0     # EXAMPLE
    setup_cost: float = 50.0              # EXAMPLE, amortized over qty
    tooling_cost: float = 0.0             # EXAMPLE (molding/casting), amortized over qty
    base_time_min: float = 5.0            # EXAMPLE fixed handling time
    time_per_feature_min: float = 1.5     # EXAMPLE per characteristic
    tight_tol_multiplier: float = 1.8     # EXAMPLE extra time for critical features
    gdt_time_min: float = 3.0             # EXAMPLE per GD&T frame
    inspection_cost_per_char: float = 0.5 # EXAMPLE
    inspection_cost_per_gdt: float = 2.0  # EXAMPLE
    scrap_factor: float = 0.15            # EXAMPLE
    overhead_margin: float = 0.25         # EXAMPLE applied to subtotal


def _material(material: str) -> Dict[str, float]:
    for key, props in MATERIAL_DB.items():
        if key in (material or "").lower():
            return props
    return DEFAULT_MATERIAL


def _bounding_volume_cm3(chars, unit: str) -> Optional[float]:
    """Rough envelope from the three largest nominal dims. Placeholder until 3D exists."""
    dims = sorted((c.nominal for c in chars if c.nominal), reverse=True)
    if len(dims) < 3:
        return None
    to_cm = 2.54 if unit == "in" else 0.1
    a, b, cc = (d * to_cm for d in dims[:3])
    return a * b * cc


def estimate(chars: List, material: str, unit: str, quantity: int = 100,
             rates: Rates = None, gdt_count: int = 0) -> dict:
    rates = rates or Rates()
    props = _material(material)

    vol = _bounding_volume_cm3(chars, unit)
    mass_kg = (vol * props["density"] / 1000.0) if vol else None
    material_cost = (mass_kg * props["price_kg"] * (1 + rates.scrap_factor)) if mass_kg else None

    n = len(chars)
    n_tight = sum(getattr(c, "classification", "") == "Critical" for c in chars)
    time_min = (rates.base_time_min + n * rates.time_per_feature_min
                + n_tight * rates.time_per_feature_min * (rates.tight_tol_multiplier - 1)
                + gdt_count * rates.gdt_time_min)
    processing_cost = time_min / 60.0 * rates.machine_rate_per_hr
    amortized = (rates.setup_cost + rates.tooling_cost) / max(1, quantity)
    inspection_cost = n * rates.inspection_cost_per_char + gdt_count * rates.inspection_cost_per_gdt

    subtotal = (material_cost or 0) + processing_cost + amortized + inspection_cost
    total = subtotal * (1 + rates.overhead_margin)

    return {
        "is_placeholder": True,
        "quantity": quantity,
        "volume_cm3": vol,
        "mass_kg": mass_kg,
        "line_items": {
            "Material": material_cost,
            "Processing": processing_cost,
            "Setup/Tooling (amortized)": amortized,
            "Inspection": inspection_cost,
        },
        "subtotal": subtotal,
        "overhead_margin": rates.overhead_margin,
        "total_per_part": total,
    }
