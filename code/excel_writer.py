"""Step 5 - write the inspection Excel (control plan).

Sheet 1 "Layout Inspection" reproduces the customer's existing control-plan
layout (so it drops straight into their process) and adds 5 blank measured-
reading columns.  LSL/USL are Excel formulas, not hardcoded.
Sheet 2 "Criticality Analysis" shows the tolerance ranking the tool derives.
"""
from __future__ import annotations
from datetime import date
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from .config import Characteristic, Settings

FONT = "Arial"
HDR_FILL = PatternFill("solid", fgColor="1F4E78")
CC_FILL = PatternFill("solid", fgColor="FFC7CE")
SC_FILL = PatternFill("solid", fgColor="FFEB9C")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def _hdr(cell, text):
    cell.value = text
    cell.font = Font(name=FONT, bold=True, color="FFFFFF", size=10)
    cell.fill = HDR_FILL
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell.border = BORDER


def write(path: str, part_no: str, chars: list[Characteristic],
          settings: Settings, vendor: str = "", inspector: str = ""):
    wb = Workbook()
    ws = wb.active
    ws.title = "Layout Inspection"

    meta = [("Part Number", part_no), ("Vendor Name", vendor),
            ("Material", settings.material),
            ("Date of Inspection", date.today().isoformat()),
            ("Inspected by", inspector)]
    ws["A1"] = "Layout Inspection"
    ws["A1"].font = Font(name=FONT, bold=True, size=13)
    for i, (k, v) in enumerate(meta, 3):
        ws.cell(i, 1, k).font = Font(name=FONT, bold=True, size=10)
        ws.cell(i, 3, v).font = Font(name=FONT, size=10)

    hrow = 9
    cols = ["Balloon\nNo.", "Parameter", "Specification\n(Inches)", "SC/CC",
            "Nominal", "LSL", "USL", "Inspection Instrument",
            "Reading 1", "Reading 2", "Reading 3", "Reading 4", "Reading 5",
            "Remarks"]
    for j, c in enumerate(cols, 1):
        _hdr(ws.cell(hrow, j), c)

    for r, ch in enumerate(chars, hrow + 1):
        nom_cell = f"E{r}"
        vals = [ch.balloon, ch.name, ch.spec_text, ch.grade or "-",
                ch.nominal, f"={nom_cell}-{ch.tol_minus}", f"={nom_cell}+{ch.tol_plus}",
                ch.instrument, "", "", "", "", "", ""]
        for j, v in enumerate(vals, 1):
            cell = ws.cell(r, j, v)
            cell.font = Font(name=FONT, size=10)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="center" if j != 8 else "left",
                                       vertical="center", wrap_text=(j == 8))
            if j in (5, 6, 7):
                cell.number_format = "0.000"
        if ch.grade == "CC":
            ws.cell(r, 4).fill = CC_FILL
        elif ch.grade == "SC":
            ws.cell(r, 4).fill = SC_FILL

    widths = [9, 16, 18, 7, 9, 9, 9, 30, 9, 9, 9, 9, 9, 14]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = f"A{hrow + 1}"

    # ---- analysis sheet ----
    aw = wb.create_sheet("Criticality Analysis")
    ah = ["Balloon", "Parameter", "Nominal", "Tol Band", "Relative Tol %",
          "Grade", "Critical?", "Rationale"]
    for j, c in enumerate(ah, 1):
        _hdr(aw.cell(1, j), c)
    for r, ch in enumerate(sorted(chars, key=lambda x: x.rel_tol_pct), 2):
        row = [ch.balloon, ch.name, ch.nominal, round(ch.band, 4),
               ch.rel_tol_pct, ch.grade or "-",
               "YES" if ch.is_critical else "no", ch.rationale]
        for j, v in enumerate(row, 1):
            cell = aw.cell(r, j, v)
            cell.font = Font(name=FONT, size=10, bold=(ch.is_critical and j <= 7))
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="left" if j == 8 else "center",
                                       vertical="center", wrap_text=(j == 8))
        if ch.is_critical:
            aw.cell(r, 7).fill = CC_FILL
    for j, w in enumerate([9, 16, 10, 10, 14, 8, 10, 46], 1):
        aw.column_dimensions[get_column_letter(j)].width = w
    aw.freeze_panes = "A2"

    wb.save(path)
    return path
