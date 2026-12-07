"""Orchestrator: drawing -> inspection package + 3D, for ANY drawing."""
from __future__ import annotations
import os
import json
from dataclasses import dataclass

import cv2

from . import (reader, extractor, knowledge_base, classifier, ballooner,
               measuring_aids, excel_writer, cad_builder, templates)
from .config import Settings, Characteristic


@dataclass
class Result:
    part_no: str
    chars: list
    family: str | None = None
    balloon_image: str | None = None
    excel: str | None = None
    step: str | None = None
    stl: str | None = None
    preview: str | None = None
    json: str | None = None
    notes: list | None = None


class Pipeline:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()

    def run(self, drawing_path: str, part_no: str | None = None, outdir: str = "out",
            backend: str = "auto", family: str = "auto", use_cache: bool = False,
            vendor: str = "", inspector: str = "") -> Result:
        os.makedirs(outdir, exist_ok=True)
        img = reader.load(drawing_path)[0]                  # 1. read first page
        notes: list[str] = []

        # Resolution diagnostic: warn if the SOURCE was small (a common cause of
        # zero extraction - e.g. a 500x500 web thumbnail). reader.load upscales
        # for OCR, but upscaling cannot recover detail the original never had.
        ow, oh = _orig_size(drawing_path)
        if ow and max(ow, oh) < 1200:
            notes.append(
                f"low-resolution source ({ow}x{oh}px). OCR reads dimension text "
                "poorly below ~1200px; this is the usual reason 0 dimensions are "
                "found. Use a higher-resolution scan or the original PDF "
                "(150-300 DPI), or install eDOCr2 for symbol-trained reading.")

        if not part_no:                                     # auto part number
            part_no = extractor.detect_part_no(img) or "UNKNOWN"
            notes.append(f"part number auto-detected: {part_no}")

        # Auto-read material from the title block when the caller left it
        # unset, so measuring-aid choice fits the real part (metal vs plastic).
        if self.s.material in ("", "Unknown"):
            mat = extractor.detect_material(img)
            if mat:
                self.s.material = mat
                notes.append(f"material auto-detected: {mat}")
            else:
                notes.append("material not detected; using generic gauging rules")

        chars = self._extract(img, part_no, backend, use_cache, notes)  # 2

        if not chars:
            notes.append(
                "NO DIMENSIONS EXTRACTED - so there is nothing to balloon, "
                "tabulate or model (this is why no STEP/3D file is produced; "
                "it is not a 3D bug). Likely causes: (a) the file is not a "
                "dimensioned engineering drawing (e.g. a logo/thumbnail), "
                "(b) resolution too low, (c) stylised text OCR can't read. "
                "Fixes: feed a real high-res drawing, or install eDOCr2 "
                "(--backend edocr) / --backend easyocr - all run in-house.")

        chars = classifier.classify(chars, self.s)          # 3 critical params
        chars = measuring_aids.recommend(chars, self.s)     # 6 measuring aids

        res = Result(part_no=part_no, chars=chars, notes=notes)

        annotated = ballooner.balloon(img, chars, self.s)   # 4 balloon
        res.balloon_image = os.path.join(outdir, f"{part_no}_ballooned.png")
        cv2.imwrite(res.balloon_image, annotated)
        if any(c.anchor is None for c in chars):
            notes.append("some balloons unplaced (value not located on image)")

        res.excel = os.path.join(outdir, f"Control_Plan_{part_no}.xlsx")   # 5
        excel_writer.write(res.excel, part_no, chars, self.s, vendor, inspector)

        self._build_3d(chars, part_no, outdir, family, res, notes)         # 7

        res.json = os.path.join(outdir, f"{part_no}_characteristics.json")
        with open(res.json, "w") as f:
            json.dump([c.to_dict() for c in chars], f, indent=2)
        return res

    # ---- extraction: eDOCr2/OCR (all local), cache only if asked ----
    def _extract(self, img, part_no, backend, use_cache, notes):
        if use_cache:
            kb = knowledge_base.get(part_no, img.shape)
            if kb:
                notes.append(f"using verified cache for {part_no}")
                return kb
        if backend == "auto":
            backend = "edocr" if _edocr_available() else "ocr"
        if backend == "edocr":
            try:
                chars = extractor.extract_edocr(img, self.s)
                extractor.anchor_from_ocr(img, chars)   # backfill any missing anchors
                notes.append(f"eDOCr2 (local) extraction: {len(chars)} "
                             "characteristics; reads Ø/±/°/GD&T natively, in-house")
                return chars
            except Exception as e:
                notes.append(f"eDOCr2 unavailable ({e.__class__.__name__}); "
                             "using Tesseract OCR")
        if backend in ("easyocr", "paddleocr"):
            try:
                chars = extractor.extract_engine(img, self.s, engine=backend)
                notes.append(f"{backend} extraction: {len(chars)} characteristics "
                             "(symbols recovered via logic layer; verify before use)")
                return chars
            except Exception as e:
                notes.append(f"{backend} unavailable ({e.__class__.__name__}); "
                             "falling back to Tesseract OCR")
        chars = extractor.extract_ocr(img, self.s)
        notes.append(f"ocr extraction: {len(chars)} characteristics (verify before use)")
        return chars

    # ---- 3D via part-family templates ----
    def _build_3d(self, chars, part_no, outdir, family, res, notes):
        if family == "none":
            notes.append("3D skipped (--family none)")
            return
        if not chars:
            notes.append("3D/STEP skipped: no dimensions to model "
                         "(fix extraction first - see note above)")
            return
        tpl = templates.get(family) if family != "auto" else templates.detect(chars)
        if not tpl:
            notes.append("3D skipped: dimensions found but no part-family "
                         "template matched (only ring/disc/plate are built-in; "
                         "add one in templates.py, or use --backend edocr)")
            return
        res.family = tpl.name
        params = tpl.to_params(chars)
        if params.get("approx_thickness"):
            est = params.get("thickness", params.get("length", "?"))
            notes.append(f"3D axial size estimated ({est}\"); set a "
                         "'Thickness'/'Length' dim or use --backend edocr for exact")
        res.step = os.path.join(outdir, f"{part_no}.step")
        try:
            cad_builder.build_step(params, res.step)
            notes.append(f"3D: STEP via '{tpl.name}' template")
        except Exception as e:
            res.step = None
            res.stl = os.path.join(outdir, f"{part_no}.stl")
            _, tris = cad_builder.build_stl(params, res.stl)
            res.preview = os.path.join(outdir, f"{part_no}_3d_preview.png")
            cad_builder.render_png(tris, res.preview,
                                   f"{part_no} - '{tpl.name}' template")
            notes.append(f"3D: STEP needs `pip install cadquery` "
                         f"({e.__class__.__name__}); wrote STL+preview instead "
                         f"via '{tpl.name}' template")


def _orig_size(path: str):
    """(width, height) of the source image without fully decoding it; (None,
    None) for PDFs or on any failure. Used only for the low-res warning."""
    if os.path.splitext(path)[1].lower() == ".pdf":
        return None, None
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size            # (w, h), lazy - no pixel load
    except Exception:
        try:
            import cv2
            im = cv2.imread(path)
            return (im.shape[1], im.shape[0]) if im is not None else (None, None)
        except Exception:
            return None, None


def _edocr_available() -> bool:
    """True if the local eDOCr2 package is importable. No network, no API key."""
    try:
        import importlib.util
        return importlib.util.find_spec("edocr2") is not None
    except Exception:
        return False


def run(drawing_path: str, part_no: str | None = None, outdir: str = "out",
        **kw) -> Result:
    return Pipeline(kw.pop("settings", None)).run(drawing_path, part_no, outdir, **kw)