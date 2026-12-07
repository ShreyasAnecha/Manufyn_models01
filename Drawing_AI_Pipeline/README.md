# Manufyn Drawing-AI Pipeline

Automates balloon-drawing quality workflow from a PDF/JPG engineering drawing:

```
Full drawing ──► Stage 1  Object detector (YOLOv8-nano) finds each callout box
                 Stage 2  Tight crop per characteristic → OCR (PaddleOCR)
                 Stage 3  Symbol recovery backstop (Ø, ±, °, GD&T)
                 Stage 4  Parser → Criticality → Balloon → Excel
                          → Material → Feasibility → Cost [→ STEP]
```

Nothing is hardcoded per drawing — all thresholds, rates, material data and
measuring-aid rules live in `configs/pipeline.yaml`.

## Install

```bash
pip install -r requirements.txt
# optional for 2D→3D STEP:
pip install cadquery
```

## Run — PHASE 1 (current focus: detection + OCR + ballooning + Excel)

```bash
python -m drawing_ai.pipeline path/to/drawing.pdf --out out/
python -m drawing_ai.pipeline part.jpg --out out/ --debug     # dumps every crop + detection overlay
```

Feasibility & cost (stages 3-4) are implemented but OFF by default;
enable later with `--full` once stage 1-2 accuracy is proven.

## Measuring accuracy (the whole point of phase 1)

1. Pick 20-50 representative drawings as a frozen TEST SET (never train on these).
2. For each, create `<name>.json` listing every true callout box (+ its text).
3. Run: `python scripts/evaluate.py gt/`
   → detection recall (missed callouts listed explicitly), precision,
     OCR exact-match rate, character error rate.
4. Tuning loop: `--debug` run → inspect `*_detections.png` and `*_ocr_audit.csv`
   (raw vs symbol-recovered text per crop) → fix → re-evaluate.

Target: detection recall ≈ 100% on the test set before trusting any report.

Outputs per drawing:
- `*_ballooned.png` — drawing with numbered balloons (color-coded by type)
- `*_balloon_report.xlsx` — Sl.No. matching balloons, characteristic, nominal,
  ±tolerances, criticality, measuring aid, material; Feasibility sheet;
  Cost Estimate sheet (live formulas)
- `*_summary.json` — counts, cost, and the **human-review queue**
  (every characteristic with OCR confidence < 0.85)
- `*.step` — optional nominal 3D model (turned parts)

## Why detector-first (vs full-page OCR)

Full-page OCR fragments callouts and silently drops symbols. When OCR runs on
a ~20×50 px crop of just `Ø.3075`, the symbol is a large fraction of the image
and can't be skipped, and dimension lines/hatching no longer confuse it.

## Accuracy strategy (missing a parameter is the failure mode)

1. **Recall-tuned detector** — trained with low conf threshold; val script
   reports recall explicitly. Missed box = missed dimension.
2. **Classical fallback proposer** — pipeline runs day one before the model is
   trained; the morphological proposer over-generates and the parser filters.
3. **Symbol backstop** — image-level Hough/frame tests repair Ø and GD&T even
   when OCR text misses them.
4. **Human-review queue** — anything under 0.85 OCR confidence is listed in
   `summary.json`; the report is not "done" until an inspector clears it.
   Do **not** remove this gate — no OCR stack is 100% and ballooned reports
   feed inspection.

## Training the detector

See `scripts/train_detector.py`. You need 200–500 annotated drawings
(LabelImg/Roboflow, YOLO format, 6 classes). Until `models/callout_yolov8n.pt`
exists, the classical fallback keeps the pipeline functional.

## Known limits (by design, flagged not hidden)

- **Semantic naming** (calling a dim "Tab Thickness"/"ID"/"OD") needs human
  knowledge or a later LLM-vision stage — the Excel uses the drawn text.
- **2D→3D STEP** is assistive only: reliable for turned parts (Ø/length
  stacking) and simple prismatic extrusions; general reconstruction from a
  raster drawing is an open problem. Always verify the STEP.
- **Cost numbers** are parametric placeholders until you put Manufyn's real
  machine rates and material prices into `configs/pipeline.yaml`.

## Repo layout

```

drawing_ai/
  loader.py        Stage 0: PDF/JPG → normalized page images
  detector.py      Stage 1: YOLO callout detector + classical fallback
  ocr_engine.py    Stage 2: crop-level OCR (Paddle, rotation best-of)
  symbols.py       Stage 3: text normalization + image-level Ø/GD&T backstop
  parser.py        Stage 4a: text → structured Characteristic
  criticality.py   Stage 4b: Critical/Major/Minor + measuring-aid rules
  ballooning.py    Stage 4c: numbered balloons, collision-avoided
  material.py      title-block material lexicon match
  costing.py       feasibility check + parametric cost model
  excel_report.py  3-sheet XLSX report
  step_export.py   optional 2D→3D STEP (CadQuery)
  pipeline.py      CLI orchestrator
configs/pipeline.yaml   ALL tunables/rates/rules
scripts/train_detector.py
```
