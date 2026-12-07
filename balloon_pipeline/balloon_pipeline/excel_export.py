"""
Excel export - "Layout Inspection" / Control Plan sheet, matching the company template
(MANUFYN header block + inspection table). Values are written as drawn in the detected
unit; limits are Nominal +/- tolerance. Professional font, no formulas (so zero formula
errors), template conventions preserved.
"""
from __future__ import annotations
from typing import List, Optional
from dataclasses import dataclass, field
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

NAVY = "1F3864"
PEACH = "FCE4D6"
REVIEW = "FFF2CC"
CRIT = "F8CBAD"
GREY = "D9D9D9"

FONT = "Arial"
_thin = Side(style="thin", color="BFBFBF")
BORDER = Border(_thin, _thin, _thin, _thin)

# instrument -> short code used on control plans
INSTRUMENT_ABBR = {
    "Vernier caliper": "V.C",
    "Micrometer / caliper": "Mic.",
    "Micrometer / CMM": "Mic./CMM",
    "Bore gauge / CMM": "Bore/CMM",
    "CMM": "CMM",
    "Thread plug/ring gauge": "Thread gauge",
    "Radius gauge / optical comparator": "Radius gauge",
    "Protractor / CMM": "Protractor",
    "Surface roughness tester": "SRT",
}
# geometric type -> Parameter-name placeholder (human renames to functional names)
TYPE_TO_PARAM = {
    "diameter": "Diameter", "linear": "Length", "radius": "Radius",
    "angular": "Angle", "chamfer": "Chamfer", "thread": "Thread",
    "surface": "Surface Finish", "gdt": "GD&T",
}
SCCC = {"Critical": "CC", "Major": "SC", "Minor": "-"}


@dataclass
class Meta:
    part_number: str = ""
    vendor: str = ""
    trial_date: str = ""
    material: str = ""
    inspection_date: str = ""
    inspected_by: str = ""


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return ""
    return f"{v:.4f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))


def _spec_string(c) -> str:
    if c.type == "gdt":
        return c.raw_text
    if c.nominal is None:
        return c.raw_text
    if c.tol_upper is not None and c.tol_lower is not None:
        if abs(c.tol_upper) == abs(c.tol_lower):
            return f"{_fmt(c.nominal)} \u00b1 {_fmt(abs(c.tol_upper))}"
        return f"{_fmt(c.nominal)} +{_fmt(c.tol_upper)} / {_fmt(c.tol_lower)}"
    return _fmt(c.nominal)


def _limits(c):
    if c.nominal is None:
        return None, None
    lo = c.nominal + c.tol_lower if c.tol_lower is not None else None
    hi = c.nominal + c.tol_upper if c.tol_upper is not None else None
    return lo, hi


def export(chars: List, out_path: str, meta: Meta, unit_lbl: str = "mm",
           n_readings: int = 5, review_conf_threshold: float = 0.75,
           feasibility: dict = None, cost: dict = None) -> str:
    wb = Workbook()
    ws = wb.active
    ws.title = (meta.part_number or "Layout Inspection")[:31]

    headers = ["Ballooning No.", "Parameter", f"Specification ({unit_lbl})", "SC/CC",
               "Nominal Value", "Lower Specification Limit", "Upper Specification Limit",
               "Inspection Instrument"] + ["Measured Reading"] * n_readings + ["Remarks"]
    ncol = len(headers)
    last = get_column_letter(ncol)

    # ---- Title ----
    ws.merge_cells(f"A1:{last}1")
    t = ws.cell(1, 1, "Layout Inspection")
    t.font = Font(name=FONT, bold=True, size=16)
    t.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 26

    # ---- Metadata block ----
    rows = [("Part Number", meta.part_number), ("Vendor Name", meta.vendor),
            ("Trial no / Date", meta.trial_date), ("Material", meta.material),
            ("Date of Inspection", meta.inspection_date), ("Inspected by", meta.inspected_by)]
    for i, (label, val) in enumerate(rows, start=2):
        lc = ws.cell(i, 1, label)
        lc.fill = PatternFill("solid", fgColor=NAVY)
        lc.font = Font(name=FONT, bold=True, color="FFFFFF")
        lc.border = BORDER
        ws.merge_cells(start_row=i, start_column=2, end_row=i, end_column=ncol)
        vc = ws.cell(i, 2, val)
        vc.font = Font(name=FONT)
        vc.alignment = Alignment(horizontal="left", vertical="center")

    # ---- Table header ----
    hrow = 9
    for col, h in enumerate(headers, 1):
        cell = ws.cell(hrow, col, h)
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[hrow].height = 42

    # ---- Data ----
    r = hrow
    for c in sorted(chars, key=lambda c: (c.serial or 0)):
        r += 1
        lo, hi = _limits(c)
        param = TYPE_TO_PARAM.get(c.type, "")
        if c.type == "gdt" and c.raw_text:
            param = c.raw_text
        vals = [c.serial, param, _spec_string(c), SCCC.get(c.classification, "-"),
                _fmt(c.nominal) if c.nominal is not None else "",
                _fmt(lo), _fmt(hi),
                INSTRUMENT_ABBR.get(c.instrument, c.instrument)]
        vals += [""] * n_readings + [""]
        needs_review = c.confidence < review_conf_threshold
        for col, v in enumerate(vals, 1):
            cell = ws.cell(r, col, v)
            cell.font = Font(name=FONT, size=10)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if c.classification == "Critical" and col <= 8:
                cell.fill = PatternFill("solid", fgColor=CRIT)
            if 9 <= col <= 8 + n_readings:                     # measured-reading cells
                cell.fill = PatternFill("solid", fgColor=PEACH)
        if needs_review:
            rc = ws.cell(r, ncol)                              # Remarks flags uncertainty
            rc.value = "VERIFY"
            rc.fill = PatternFill("solid", fgColor=REVIEW)

    widths = [13, 16, 20, 7, 12, 14, 14, 16] + [12] * n_readings + [12]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = f"A{hrow + 1}"

    if feasibility is not None:
        _feasibility_sheet(wb, feasibility)
    if cost is not None:
        _cost_sheet(wb, cost, unit_lbl)

    wb.save(out_path)
    return out_path


def _hdr(cell, size=10):
    cell.fill = PatternFill("solid", fgColor=NAVY)
    cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=size)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = BORDER


def _feasibility_sheet(wb, fz: dict) -> None:
    ws = wb.create_sheet("Feasibility")
    ws["A1"] = "Manufacturing Feasibility"
    ws["A1"].font = Font(name=FONT, bold=True, size=14)
    info = [("Process", fz.get("process", "")), ("Material", fz.get("material", "")),
            ("Material approved", fz.get("material_approved")),
            ("Needs special process", fz.get("n_special")),
            ("Potentially infeasible", fz.get("n_infeasible"))]
    r = 2
    for k, v in info:
        ws.cell(r, 1, k).font = Font(name=FONT, bold=True)
        ws.cell(r, 2, "" if v is None else v).font = Font(name=FONT)
        r += 1
    r += 1
    for col, h in enumerate(["Ballooning No.", "Status", "Note"], 1):
        _hdr(ws.cell(r, col, h))
    for res in fz.get("results", []):
        r += 1
        for col, v in enumerate([res.serial, res.status, res.note], 1):
            cell = ws.cell(r, col, v)
            cell.font = Font(name=FONT, size=10); cell.border = BORDER
            if res.status == "INFEASIBLE":
                cell.fill = PatternFill("solid", fgColor=CRIT)
            elif res.status == "SPECIAL_PROCESS":
                cell.fill = PatternFill("solid", fgColor=REVIEW)
    for i, w in enumerate([14, 16, 70], 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _cost_sheet(wb, cost: dict, unit_lbl: str) -> None:
    ws = wb.create_sheet("Cost Estimate")
    ws["A1"] = "Should-Cost Estimate"
    ws["A1"].font = Font(name=FONT, bold=True, size=14)
    if cost.get("is_placeholder"):
        ws["A2"] = "PLACEHOLDER RATES - replace cost.Rates / MATERIAL_DB with your data."
        ws["A2"].font = Font(name=FONT, italic=True, color="C00000")
    rows = [("Quantity", cost.get("quantity")),
            (f"Est. volume (cm3, from extents)", _num(cost.get("volume_cm3"))),
            ("Est. mass (kg)", _num(cost.get("mass_kg")))]
    r = 4
    for k, v in rows:
        ws.cell(r, 1, k).font = Font(name=FONT, bold=True)
        ws.cell(r, 2, v).font = Font(name=FONT); r += 1
    r += 1
    for col, h in enumerate(["Cost line item", "Amount"], 1):
        _hdr(ws.cell(r, col, h))
    for k, v in cost.get("line_items", {}).items():
        r += 1
        ws.cell(r, 1, k).font = Font(name=FONT); ws.cell(r, 1).border = BORDER
        ws.cell(r, 2, _num(v)).font = Font(name=FONT); ws.cell(r, 2).border = BORDER
    r += 1
    ws.cell(r, 1, "Subtotal").font = Font(name=FONT, bold=True)
    ws.cell(r, 2, _num(cost.get("subtotal"))).font = Font(name=FONT, bold=True)
    r += 1
    ws.cell(r, 1, f"Overhead+margin ({cost.get('overhead_margin', 0):.0%})").font = Font(name=FONT)
    r += 1
    ws.cell(r, 1, "TOTAL per part").font = Font(name=FONT, bold=True, size=12)
    tot = ws.cell(r, 2, _num(cost.get("total_per_part")))
    tot.font = Font(name=FONT, bold=True, size=12)
    tot.fill = PatternFill("solid", fgColor=GREY)
    for i, w in enumerate([30, 16], 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _num(v):
    return round(v, 4) if isinstance(v, (int, float)) else ("" if v is None else v)
