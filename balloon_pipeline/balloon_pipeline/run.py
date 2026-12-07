from __future__ import annotations
import os
import sys
import cv2

INPUT_PATHS = [
    r"D:\Code\Projects\Manufyn_models\inputs/auto_ballooned_dwg.png",
]
OUTPUT_DIR = r"D:\Code\Projects\Manufyn_models\out"
GENERAL_TOL_MM = 0.1

try:
    # pyrefly: ignore [missing-import]
    from .config import Config
    # pyrefly: ignore [missing-import]
    from . import (ingest, preprocess, extract, parse, balloon, excel_export,
                   regions, cluster, gdt, units, feasibility, cost, symbols)
except ImportError:
    # allow `python balloon_pipeline/run.py` (no -m) by fixing up sys.path
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from balloon_pipeline.config import Config
    from balloon_pipeline import (ingest, preprocess, extract, parse, balloon,
                                   excel_export, regions, cluster, gdt, units,
                                   feasibility, cost, symbols)


def find_field(tokens, keys) -> str:
    """Pick the value token to the right of a title-block label matching any of `keys`."""
    labels = [t for t in tokens if any(k in t.text.upper() for k in keys)]
    if not labels:
        return ""
    lbl = labels[0]
    ly = (lbl.bbox[1] + lbl.bbox[3]) / 2
    same_line = [t for t in tokens if t is not lbl and abs((t.bbox[1] + t.bbox[3]) / 2 - ly) < 15
                 and t.bbox[0] > lbl.bbox[0]]
    same_line.sort(key=lambda t: t.bbox[0])
    return same_line[0].text if same_line else ""


def find_material(tokens) -> str:
    return find_field(tokens, ("MATERIAL", "MATL", "MAT'L"))



def process_file(path: str, out_dir: str, cfg: Config, general_tol_mm: float,
                 ocr_backend=None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    pages = ingest.load(path, render_dpi=cfg.render_dpi)

    all_chars, overlay_img, material, part_number, raw_texts = [], None, "", "", []
    for page in pages:
        gray = None
        if page.is_vector:
            tokens = extract.vector_tokens(page.vector_text)
            overlay_rgb = page.image
            gray = preprocess.to_gray(overlay_rgb)
        else:
            pp = preprocess.run(page.image, page.dpi, cfg)
            overlay_rgb = pp["overlay_rgb"]
            gray = pp["ocr_image"] if pp["ocr_image"].ndim == 2 else preprocess.to_gray(overlay_rgb)
            if ocr_backend is None:
                ocr_backend = extract.PaddleOCRBackend(cfg.ocr_lang, cfg.ocr_min_confidence)
            tokens = ocr_backend.tokens(pp["ocr_image"])

        raw_texts += [t.text for t in tokens]           # keep title-block text for unit detection
        if not material:
            material = find_material(tokens)
        if not part_number:
            part_number = find_field(tokens, ("DWG NO", "DWG.NO", "PART NO", "PART NUMBER", "DRAWING NO"))

        # 1) drop tokens inside title block / border margin, and field-label words
        excl = regions.build_exclusions(gray)
        tokens = [t for t in tokens
                  if not regions.in_any(t.bbox, excl) and not regions.is_field_word(t.text)]

        # 2) detect GD&T feature control frames as single characteristics
        fcfs = gdt.detect(gray)
        for f in fcfs:
            c = parse.Characteristic(raw_text=f.symbol, type="gdt", bbox=f.bbox,
                                     confidence=f.confidence)
            parse.classify_criticality(c, cfg)
            parse.assign_instrument(c, cfg)
            all_chars.append(c)
        fcf_rects = [f.bbox for f in fcfs]
        tokens = [t for t in tokens if not regions.in_any(t.bbox, fcf_rects, frac=0.3)]

        # 3) merge remaining tokens; recover Ø/° that OCR dropped, from image evidence
        #    next to each token; then parse.
        for m in cluster.cluster(tokens):
            text = symbols.recover_text(gray, m.bbox, m.text)
            c = parse.parse_token(text, m.bbox, m.conf)
            if c is None:
                continue
            parse.classify_criticality(c, cfg)
            parse.assign_instrument(c, cfg)
            all_chars.append(c)

        if overlay_img is None:
            overlay_img = overlay_rgb

    # detect unit (title-block statement wins; else infer), then finalise each characteristic
    unit_code = units.detect_units(raw_texts, [c.nominal for c in all_chars])
    for c in all_chars:
        c.unit = unit_code
        parse.apply_general_tolerance(c, general_tol_mm, unit_code)
        parse.classify_criticality(c, cfg, unit_code)
        parse.assign_instrument(c, cfg, unit_code)

    balloon.assign_serials(all_chars)
    png_path = os.path.join(out_dir, f"{base}_ballooned.png")
    if overlay_img is not None:
        annotated = balloon.draw(overlay_img, all_chars)
        cv2.imwrite(png_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    meta = excel_export.Meta(part_number=part_number, vendor=cfg.meta_vendor,
                             trial_date=cfg.meta_trial_date, material=material,
                             inspection_date=cfg.meta_inspection_date,
                             inspected_by=cfg.meta_inspected_by)

    gdt_count = sum(c.type == "gdt" for c in all_chars)
    fz = feasibility.assess(all_chars, cfg.process, material)
    cst = cost.estimate(all_chars, material, unit_code, cfg.cost_quantity, gdt_count=gdt_count)

    xlsx_path = os.path.join(out_dir, f"{base}_boc.xlsx")
    excel_export.export(all_chars, xlsx_path, meta, unit_lbl=units.unit_label(unit_code),
                        feasibility=fz, cost=cst)

    return {"characteristics": len(all_chars), "material": material, "unit": unit_code,
            "ballooned": png_path, "excel": xlsx_path}


def main():
    cfg = Config()
    if not INPUT_PATHS:
        print("No input files set. Edit INPUT_PATHS at the top of run.py.")
        return
    for path in INPUT_PATHS:
        if not os.path.isfile(path):
            print(f"SKIP (not found): {path}")
            continue
        res = process_file(path, OUTPUT_DIR, cfg, GENERAL_TOL_MM)
        print(f"{path}: {res['characteristics']} characteristics | material='{res['material']}'")
        print(f"  -> {res['ballooned']}")
        print(f"  -> {res['excel']}")


if __name__ == "__main__":
    main()
