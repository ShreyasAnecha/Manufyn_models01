"""Excel report — one workbook per drawing.

Sheets:
  Balloon Report : serial no. matching balloons, characteristic, nominal,
                   tolerances, criticality, measuring aid, OCR confidence
  Feasibility    : issues flagged against material capability
  Cost Estimate  : parametric breakdown (totals as live Excel formulas)
"""
from __future__ import annotations
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .parser import Characteristic
from .costing import FeasibilityIssue

FONT = "Arial"
HDR_FILL = PatternFill("solid", start_color="1F4E78")
CRIT_FILL = {"Critical": PatternFill("solid", start_color="FFC7CE"),
             "Major": PatternFill("solid", start_color="FFEB9C")}
THIN = Border(*[Side(style="thin", color="B0B0B0")] * 4)


def write_balloon_report(path: str, drawing_name: str,
                         chars: list[Characteristic], material: str) -> None:
    """Stages 1-2 deliverable: balloon table + material + review sheet."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Balloon Report"
    _balloon_sheet(ws, drawing_name, chars, material)

    # Review sheet — every low-confidence read an inspector must verify
    ws2 = wb.create_sheet("Review (verify these)")
    ws2.append(["Balloon No.", "OCR Text", "OCR Conf", "Verified OK? (Y/N)",
                "Corrected Value"])
    for j in range(1, 6):
        c = ws2.cell(1, j)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HDR_FILL; c.border = THIN
    for ch in sorted(chars, key=lambda x: x.balloon_no or 0):
        if ch.ocr_conf < 0.85:
            ws2.append([ch.balloon_no, ch.raw_text, round(ch.ocr_conf, 2), "", ""])
            for j in range(1, 6):
                ws2.cell(ws2.max_row, j).font = Font(name=FONT)
                ws2.cell(ws2.max_row, j).border = THIN
    if ws2.max_row == 1:
        ws2.append(["-", "No low-confidence reads", "-", "-", "-"])
    for col, w in zip("ABCDE", (12, 30, 10, 18, 18)):
        ws2.column_dimensions[col].width = w
    wb.save(path)


def _balloon_sheet(ws, drawing_name, chars, material):
    ws["A1"] = f"Drawing: {drawing_name}"
    ws["A2"] = f"Material: {material}"
    for cell in ("A1", "A2"):
        ws[cell].font = Font(name=FONT, bold=True, size=12)
    headers = ["Sl. No. (Balloon)", "Characteristic (as drawn)", "Type", "Nominal",
               "Upper Tol", "Lower Tol", "Unit", "Fit/GD&T", "Criticality",
               "Measuring Aid", "OCR Conf"]
    ws.append([]); ws.append(headers)
    hrow = ws.max_row
    for j in range(1, len(headers) + 1):
        c = ws.cell(hrow, j)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HDR_FILL; c.border = THIN
        c.alignment = Alignment(horizontal="center", wrap_text=True)
    for ch in sorted(chars, key=lambda x: x.balloon_no or 0):
        extra = ch.fit_class or (f"{ch.gdt_symbol} {ch.gdt_name}" if ch.gdt_symbol else "")
        ws.append([ch.balloon_no, ch.raw_text, ch.feature, ch.nominal,
                   ch.upper_tol, ch.lower_tol, ch.unit, extra,
                   ch.criticality, ch.measuring_aid, round(ch.ocr_conf, 2)])
        r = ws.max_row
        for j in range(1, len(headers) + 1):
            cell = ws.cell(r, j)
            cell.font = Font(name=FONT); cell.border = THIN
        if ch.criticality in CRIT_FILL:
            ws.cell(r, 9).fill = CRIT_FILL[ch.criticality]
    widths = [14, 30, 16, 10, 10, 10, 7, 16, 12, 28, 9]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    n0, n1 = hrow + 1, ws.max_row
    ws.append([])
    ws.append(["Total characteristics", f"=COUNTA(A{n0}:A{n1})"])
    ws.append(["Critical count", f'=COUNTIF(I{n0}:I{n1},"Critical")'])
    for r in (ws.max_row - 1, ws.max_row):
        ws.cell(r, 1).font = Font(name=FONT, bold=True)
        ws.cell(r, 2).font = Font(name=FONT)


def write_full_report(path: str, drawing_name: str, chars: list[Characteristic],
                      material: str, mat_props: dict,
                      issues: list[FeasibilityIssue], cost: dict) -> None:
    wb = Workbook()

    # ---------------- Balloon Report ----------------
    ws = wb.active
    ws.title = "Balloon Report"
    _balloon_sheet(ws, drawing_name, chars, material)

    # ---------------- Feasibility ----------------
    ws2 = wb.create_sheet("Feasibility")
    ws2.append(["Balloon", "Characteristic", "Issue"])
    for j in range(1, 4):
        c = ws2.cell(1, j)
        c.font = Font(name=FONT, bold=True, color="FFFFFF"); c.fill = HDR_FILL
    if issues:
        for i in issues:
            ws2.append([i.balloon_no, i.text, i.reason])
    else:
        ws2.append(["-", "-", "All characteristics within process capability for "
                    f"{material} ({mat_props.get('family', 'n/a')})"])
    for col, w in zip("ABC", (10, 30, 80)):
        ws2.column_dimensions[col].width = w
    for row in ws2.iter_rows(min_row=2):
        for c in row:
            c.font = Font(name=FONT)

    # ---------------- Cost Estimate ----------------
    ws3 = wb.create_sheet("Cost Estimate")
    blue = Font(name=FONT, color="0000FF")
    rows = [
        ("Currency", cost["currency"], ""),
        ("Stock envelope (mm)", "x".join(f"{v:.0f}" for v in cost["stock_envelope_mm"]),
         "Auto from largest dims + allowance — verify"),
        ("Stock mass (kg)", cost["stock_mass_kg"], "input"),
        ("Material cost", cost["material_cost"], "input"),
        ("Machining time (min)", cost["machining_min"], "input"),
        ("Machining cost", cost["machining_cost"], "input"),
        ("Inspection time (min)", cost["inspection_min"], "input"),
        ("Inspection cost", cost["inspection_cost"], "input"),
        ("Overhead %", cost["overhead_pct"], "input"),
        ("Profit %", cost["profit_pct"], "input"),
    ]
    for name, val, note in rows:
        ws3.append([name, val, note])
        r = ws3.max_row
        ws3.cell(r, 1).font = Font(name=FONT, bold=True)
        ws3.cell(r, 2).font = blue if note == "input" else Font(name=FONT)
        ws3.cell(r, 3).font = Font(name=FONT, italic=True, size=9)
    ws3.append(["Subtotal", "=B4+B6+B8", "material+machining+inspection"])
    ws3.append(["Total estimate", "=B11*(1+B9)*(1+B10)", "subtotal x overhead x profit"])
    for r in (ws3.max_row - 1, ws3.max_row):
        ws3.cell(r, 1).font = Font(name=FONT, bold=True)
        ws3.cell(r, 2).font = Font(name=FONT, bold=True)
    ws3.column_dimensions["A"].width = 24
    ws3.column_dimensions["B"].width = 16
    ws3.column_dimensions["C"].width = 44

    wb.save(path)
