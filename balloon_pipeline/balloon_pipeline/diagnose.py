"""
DIAGNOSTIC: dump exactly what OCR sees, so symbol failures can be debugged from real
data instead of guessed. Edit DRAWING below and run:

    python -m balloon_pipeline.diagnose

It prints every raw OCR token (text, confidence, position), flags any token that looks
like it carries a degree or diameter symbol, and reports what the shape detectors find.
Saves the full token list to <name>_ocr_tokens.csv next to the drawing.
"""
from __future__ import annotations
import os
import sys
import csv

try:
    from .config import Config
    from . import ingest, preprocess, extract, gdt
except ImportError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from balloon_pipeline.config import Config
    from balloon_pipeline import ingest, preprocess, extract, gdt

# ---- EDIT THIS ----
DRAWING = r"D:\Code\Projects\Manufyn_models\inputs\auto_ballooned_dwg.png"
# -------------------

DEGREE_HINTS = ("\u00b0", "DEG", "o", "0")           # what a mangled ° might look like
DIA_HINTS = ("\u2300", "\u00d8", "DIA", "O", "0", "Q", "@")  # what a mangled Ø might look like


def main():
    if not os.path.isfile(DRAWING):
        print(f"Not found: {DRAWING}  (edit DRAWING at the top of diagnose.py)")
        return
    cfg = Config()
    pages = ingest.load(DRAWING, render_dpi=cfg.render_dpi)
    backend = extract.PaddleOCRBackend(cfg.ocr_lang, min_conf=0.0)  # keep EVERYTHING

    all_rows = []
    for pi, page in enumerate(pages):
        if page.is_vector:
            gray = preprocess.to_gray(page.image)
            tokens = extract.vector_tokens(page.vector_text)
        else:
            pp = preprocess.run(page.image, page.dpi, cfg)
            gray = pp["ocr_image"] if pp["ocr_image"].ndim == 2 else preprocess.to_gray(pp["overlay_rgb"])
            tokens = backend.tokens(pp["ocr_image"])

        print(f"\n===== PAGE {pi}: {len(tokens)} raw OCR tokens =====")
        print(f"{'text':<24} {'conf':>5}  bbox(x0,y0,x1,y1)")
        print("-" * 60)
        for t in sorted(tokens, key=lambda t: (round(t.bbox[1] / 20), t.bbox[0])):
            up = t.text.upper()
            flag = ""
            if any(h in t.text for h in ("\u00b0",)) or "DEG" in up:
                flag += " <ANGLE?>"
            if any(h in t.text for h in ("\u2300", "\u00d8")) or up.strip() in ("O", "DIA"):
                flag += " <DIA?>"
            print(f"{t.text[:24]:<24} {t.conf:5.2f}  ({t.bbox[0]:.0f},{t.bbox[1]:.0f},{t.bbox[2]:.0f},{t.bbox[3]:.0f}){flag}")
            all_rows.append([pi, t.text, round(t.conf, 3), *[round(v) for v in t.bbox], flag.strip()])

        dia = gdt.detect_diameter_symbols(gray)
        fcfs = gdt.detect(gray)
        print(f"\nShape detectors on page {pi}:")
        print(f"  diameter (Ø) glyphs found by shape: {len(dia)}")
        print(f"  GD&T feature control frames found:  {len(fcfs)}")

    out_csv = os.path.splitext(DRAWING)[0] + "_ocr_tokens.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["page", "text", "conf", "x0", "y0", "x1", "y1", "flag"])
        w.writerows(all_rows)
    print(f"\nSaved all tokens -> {out_csv}")
    print("\nPaste the lines around your angle (30) and diameter (.3075 / .815) values so the")
    print("real OCR behaviour can be seen. That tells us the exact fix instead of a guess.")


if __name__ == "__main__":
    main()
