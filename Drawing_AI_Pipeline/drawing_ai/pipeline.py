"""Manufyn drawing pipeline — CLI entry point.

FOCUS MODE (default): Stage 1 (callout detection) + Stage 2 (crop OCR)
+ GD&T symbol recovery + ballooning + Excel with balloon serial numbers
and material. Feasibility / cost / STEP are implemented but DISABLED until
detection+OCR accuracy is proven (enable later with --full).

Usage:
    python -m drawing_ai.pipeline drawing.pdf --out out/
    python -m drawing_ai.pipeline drawing.pdf --out out/ --debug   # dump crops
    python -m drawing_ai.pipeline drawing.pdf --out out/ --full    # stages 3-4 too
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import cv2
import yaml

from . import loader, symbols
from .detector import CalloutDetector
from .ocr_engine import OcrEngine
from .parser import parse
from .criticality import annotate
from .ballooning import assign_numbers, draw
from .material import find_material
from .excel_report import write_balloon_report, write_full_report


def run(drawing: str, out_dir: str, cfg_path: str,
        unit: str = "mm", debug: bool = False, full: bool = False) -> dict:
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    name = Path(drawing).stem
    dbg_dir = out / f"{name}_debug"
    if debug:
        dbg_dir.mkdir(exist_ok=True)

    pages = loader.load_pages(drawing, cfg["io"]["dpi"], cfg["io"]["max_side_px"])
    detector = CalloutDetector(cfg)
    ocr = OcrEngine(cfg)

    all_chars, all_texts, ballooned_paths, audit_rows = [], [], [], []
    for pno, page in enumerate(pages, 1):
        # ---------------- Stage 1: detect every callout ----------------
        dets = detector.detect(page)
        if debug:
            overlay = page.copy()
            for d in dets:
                x1, y1, x2, y2 = d.bbox
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(overlay, f"{d.cls}:{d.conf:.2f}", (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
            cv2.imwrite(str(dbg_dir / f"p{pno}_detections.png"), overlay)

        # -------- Stage 2: OCR each tight crop (+symbol recovery) -------
        chars = []
        for i, det in enumerate(dets):
            raw, conf = ocr.read(det.crop)
            text = symbols.recover(raw, det.crop)
            if debug:
                cv2.imwrite(str(dbg_dir / f"p{pno}_crop{i:03d}.png"), det.crop)
            audit_rows.append({"page": pno, "crop": i, "det_class": det.cls,
                               "det_conf": round(det.conf, 2), "bbox": det.bbox,
                               "ocr_raw": raw, "ocr_recovered": text,
                               "ocr_conf": round(conf, 2)})
            if not text:
                continue
            all_texts.append(text)
            ch = parse(text, det.cls, unit)
            if ch is None:
                continue
            ch.bbox, ch.ocr_conf = det.bbox, conf
            chars.append(ch)

        chars = annotate(assign_numbers(chars), cfg)   # numbering + criticality
        bpath = out / f"{name}_p{pno}_ballooned.png"
        cv2.imwrite(str(bpath), draw(page, chars, cfg))
        ballooned_paths.append(str(bpath))
        all_chars.extend(chars)

    material, mat_props = find_material(all_texts, cfg)

    # audit CSV: EVERY detection with raw vs recovered OCR — the tuning loop
    audit_csv = out / f"{name}_ocr_audit.csv"
    with open(audit_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()) if audit_rows
                           else ["page"])
        w.writeheader(); w.writerows(audit_rows)

    xlsx = out / f"{name}_balloon_report.xlsx"
    if full:
        from .costing import check_feasibility, estimate_cost
        issues = check_feasibility(all_chars, mat_props, cfg)
        cost = estimate_cost(all_chars, mat_props, cfg)
        write_full_report(str(xlsx), name, all_chars, material, mat_props, issues, cost)
    else:
        write_balloon_report(str(xlsx), name, all_chars, material)

    review = [{"balloon": c.balloon_no, "page_bbox": c.bbox, "text": c.raw_text,
               "conf": round(c.ocr_conf, 2)}
              for c in all_chars if c.ocr_conf < 0.85]
    summary = {
        "mode": "full" if full else "balloon+excel (stages 1-2 focus)",
        "drawing": name, "pages": len(pages),
        "detections": len(audit_rows),
        "characteristics_parsed": len(all_chars),
        "critical": sum(1 for c in all_chars if c.criticality == "Critical"),
        "material": material,
        "excel": str(xlsx), "ballooned_images": ballooned_paths,
        "ocr_audit_csv": str(audit_csv),
        "needs_human_review": review,
    }
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser(description="Manufyn balloon-drawing pipeline")
    ap.add_argument("drawing", help="PDF/JPG/PNG drawing file")
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--unit", choices=["mm", "inch"], default="mm")
    ap.add_argument("--debug", action="store_true",
                    help="dump per-crop images + detection overlay for tuning")
    ap.add_argument("--full", action="store_true",
                    help="also run stages 3-4 (feasibility + cost) — later phase")
    args = ap.parse_args()
    s = run(args.drawing, args.out, args.config, args.unit, args.debug, args.full)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
