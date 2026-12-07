"""Material feasibility + cost estimation.

Feasibility: compares every characteristic's tolerance band / surface finish
against process-capability limits for the identified material family.

Cost: parametric model —
  raw material  = stock volume x density x rate
  machining     = setup + per-characteristic minutes (by criticality) / machinability
  inspection    = per-characteristic minutes (by criticality) at CMM/inspection rate
  total         = (material + machining + inspection) x (1+overhead) x (1+profit)

Rates live in configs/pipeline.yaml — replace with Manufyn's actual rates.
"""
from __future__ import annotations
from dataclasses import dataclass

from .parser import Characteristic


@dataclass
class FeasibilityIssue:
    balloon_no: int | None
    text: str
    reason: str


def check_feasibility(chars: list[Characteristic], mat_props: dict, cfg: dict) -> list[FeasibilityIssue]:
    fz = cfg["feasibility"]
    family = mat_props.get("family", "steel")
    min_tol = fz["min_tolerance_mm"].get(family, 0.005)
    best_ra = min(fz["min_surface_ra_um"].values())
    issues: list[FeasibilityIssue] = []
    for c in chars:
        if c.band is not None and c.band < 2 * min_tol:
            issues.append(FeasibilityIssue(
                c.balloon_no, c.raw_text,
                f"Tolerance band {c.band:.4f} mm below shop capability "
                f"({2 * min_tol:.3f} mm) for {family}"))
        if c.feature == "surface_finish" and c.nominal is not None and c.nominal < best_ra:
            issues.append(FeasibilityIssue(
                c.balloon_no, c.raw_text,
                f"Ra {c.nominal} µm finer than best process ({best_ra} µm)"))
    return issues


def estimate_cost(chars: list[Characteristic], mat_props: dict, cfg: dict,
                  envelope_mm: tuple[float, float, float] | None = None) -> dict:
    co = cfg["cost"]
    # ---- raw material -------------------------------------------------
    if envelope_mm is None:
        dims = sorted((c.nominal for c in chars
                       if c.feature in ("linear", "diameter", "diameter_internal")
                       and c.nominal), reverse=True)
        d = (dims + [50.0, 50.0, 50.0])[:3]
        envelope_mm = (d[0], d[1], d[2])
    a = co["stock_allowance_mm"]
    vol_m3 = ((envelope_mm[0] + a) * (envelope_mm[1] + a) * (envelope_mm[2] + a)) * 1e-9
    density = mat_props.get("density_kg_m3", 7850)
    rate_kg = mat_props.get("rate_inr_kg", 80)
    mass_kg = vol_m3 * density
    material_cost = mass_kg * rate_kg

    # ---- machining ----------------------------------------------------
    machinability = mat_props.get("machinability", 0.7)
    mach_min = co["base_setup_min"] + sum(
        co["min_per_characteristic"].get(c.criticality, 2) for c in chars) / machinability
    has_dia = any(c.feature.startswith("diameter") for c in chars)
    mach_rate = co["machine_rate_per_hr"]["turning" if has_dia else "milling"]
    machining_cost = mach_min / 60 * mach_rate

    # ---- inspection ---------------------------------------------------
    insp_min = sum(co["inspection_min_per_characteristic"].get(c.criticality, 1) for c in chars)
    inspection_cost = insp_min / 60 * co["machine_rate_per_hr"]["cmm_inspection"]

    subtotal = material_cost + machining_cost + inspection_cost
    total = subtotal * (1 + co["overhead_pct"]) * (1 + co["profit_pct"])
    return {
        "currency": co["currency"],
        "stock_envelope_mm": envelope_mm,
        "stock_mass_kg": round(mass_kg, 3),
        "material_cost": round(material_cost, 2),
        "machining_min": round(mach_min, 1),
        "machining_cost": round(machining_cost, 2),
        "inspection_min": round(insp_min, 1),
        "inspection_cost": round(inspection_cost, 2),
        "overhead_pct": co["overhead_pct"],
        "profit_pct": co["profit_pct"],
        "total_estimate": round(total, 2),
    }
