"""
Step 3 - Material / manufacturing feasibility (RULE ENGINE, pluggable data).

For each characteristic it asks: can the chosen process + material actually hold this
tolerance? Anything tighter than standard process capability is flagged as needing a
special process (grind / EDM / etc.) or engineering review. It also checks the drawing's
material against an approved-material list.

>>> THE NUMBERS BELOW ARE EXAMPLE PLACEHOLDERS. Replace PROCESS_CAPABILITY and
    APPROVED_MATERIALS with your company's real capability study / material master.
    The ENGINE is the deliverable; the DATA must be yours. <<<
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Finest tolerance (mm) each process holds routinely ("standard") and at best ("fine",
# below which you need a special process). EXAMPLE VALUES - replace with your data.
PROCESS_CAPABILITY: Dict[str, Dict[str, float]] = {
    "cnc_machining":    {"standard_mm": 0.025, "fine_mm": 0.005},
    "injection_molding": {"standard_mm": 0.10,  "fine_mm": 0.03},
    "sheet_metal":      {"standard_mm": 0.20,  "fine_mm": 0.10},
    "casting_forging":  {"standard_mm": 0.50,  "fine_mm": 0.20},
}

# Approved materials (empty = skip the check). EXAMPLE - replace with your material master.
APPROVED_MATERIALS: List[str] = []


@dataclass
class FeasibilityResult:
    serial: int
    status: str          # OK | SPECIAL_PROCESS | INFEASIBLE | UNKNOWN
    note: str = ""


def _to_mm(band: Optional[float], unit: str) -> Optional[float]:
    if band is None:
        return None
    return band * 25.4 if unit == "in" else band


def check_characteristic(c, process: str) -> FeasibilityResult:
    cap = PROCESS_CAPABILITY.get(process)
    band = _to_mm(c.tol_band, getattr(c, "unit", "mm"))
    if cap is None:
        return FeasibilityResult(c.serial or 0, "UNKNOWN", f"No capability data for '{process}'")
    if band is None:
        return FeasibilityResult(c.serial or 0, "OK", "No explicit tolerance (general tol applies)")
    if band < cap["fine_mm"]:
        return FeasibilityResult(c.serial or 0, "INFEASIBLE",
                                 f"Tol band {band:.4f}mm below best {process} capability "
                                 f"({cap['fine_mm']}mm) - review / alternative process")
    if band < cap["standard_mm"]:
        return FeasibilityResult(c.serial or 0, "SPECIAL_PROCESS",
                                 f"Tol band {band:.4f}mm tighter than standard "
                                 f"({cap['standard_mm']}mm) - needs grinding/EDM/etc.")
    return FeasibilityResult(c.serial or 0, "OK", "Within standard process capability")


def assess(chars: List, process: str, material: str = "") -> dict:
    results = [check_characteristic(c, process) for c in chars]
    material_ok = (not APPROVED_MATERIALS) or any(
        m.lower() in (material or "").lower() for m in APPROVED_MATERIALS)
    summary = {
        "process": process,
        "material": material,
        "material_approved": material_ok if APPROVED_MATERIALS else None,
        "n_total": len(results),
        "n_special": sum(r.status == "SPECIAL_PROCESS" for r in results),
        "n_infeasible": sum(r.status == "INFEASIBLE" for r in results),
        "results": results,
    }
    return summary
