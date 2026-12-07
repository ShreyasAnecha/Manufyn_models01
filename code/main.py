"""CLI: python -m manufyn_drawing_ai DRAWING [PART_NO] [OUTDIR] [options]

Works on any balloon drawing. PART_NO is optional (auto-detected from the
title block if omitted).
"""
import argparse
from .pipeline import Pipeline
from .config import Settings

def main():
    ap = argparse.ArgumentParser(
        description="2D drawing -> inspection package + 3D (any drawing)")
    ap.add_argument("drawing", help="PDF / JPG / PNG drawing")
    ap.add_argument("part_no", nargs="?", default=None,
                    help="part number (optional; auto-detected if omitted)")
    ap.add_argument("outdir", nargs="?", default="out")
    ap.add_argument("--backend",
                    choices=["auto", "ocr", "easyocr", "paddleocr", "vlm"],
                    default="auto",
                    help="auto = vlm if ANTHROPIC_API_KEY set, else ocr")
    ap.add_argument("--aggressive-symbols", action="store_true",
                    help="also treat a leading lone digit as a dropped Ø "
                         "(risky; each guess is flagged in notes)")
    ap.add_argument("--family", default="auto",
                    help="3D part-family template: auto | ring | disc | plate | none")
    ap.add_argument("--cache", action="store_true",
                    help="use verified knowledge_base entry if the part exists")
    ap.add_argument("--material", default="")
    ap.add_argument("--vendor", default="")
    ap.add_argument("--inspector", default="")
    a = ap.parse_args()

    res = Pipeline(Settings(material=a.material or "Unknown",
                            ocr_aggressive_recovery=a.aggressive_symbols)).run(
        a.drawing, a.part_no, a.outdir, backend=a.backend, family=a.family,
        use_cache=a.cache, vendor=a.vendor, inspector=a.inspector)

    print(f"\nPart {res.part_no}: {len(res.chars)} characteristics"
          f"{f'  | family: {res.family}' if res.family else ''}")
    for c in res.chars:
        flag = f"[{c.grade}]" if c.grade else "   "
        print(f"  {c.balloon:>2} {flag} {c.name:<13} {c.spec_text:<22} "
              f"rel {c.rel_tol_pct:>5.2f}%  -> {c.instrument}")
    print("\noutputs:")
    for k in ("balloon_image", "excel", "step", "stl", "preview", "json"):
        v = getattr(res, k)
        if v:
            print(f"  {k:<14}: {v}")
    if res.notes:
        print("\nnotes:")
        for n in res.notes:
            print(f"  - {n}")


if __name__ == "__main__":
    main()