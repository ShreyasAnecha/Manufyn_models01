# Local Auto-Ballooning Pipeline — v0 baseline

Fully on-premise pipeline for image-only (scanned PDF / JPG) engineering drawings:
**preprocess → local OCR → parse → balloon → Excel Bill of Characteristics.**
No cloud calls. No per-drawing hardcoding — all tunables live in `config.py`.

> **This is a baseline for human review, not a finished FAI.** Current auto-ballooning
> tools recover ~85–90% of explicit dimensions and only partial GD&T. Treat the output as
> a first pass a quality engineer verifies. Optimise for *recall* (catch everything, delete
> false positives) — a missed characteristic is far more dangerous than an extra balloon.

## Install
```
pip install -r requirements.txt
```
`paddleocr`/`paddlepaddle` download models on first run (all local thereafter).
Use `paddlepaddle-gpu` if you have CUDA.

## Run
```
python -m balloon_pipeline.run drawing1.pdf drawing2.jpg --out ./out --general-tol 0.1
```
Per file you get `<name>_ballooned.png` and `<name>_boc.xlsx` (critical rows shaded;
low-confidence rows flagged `Review? = YES`).

## Modules
- `ingest.py` — file → page images; detects vector vs raster (vector gets exact text for free)
- `preprocess.py` — deskew / denoise / upscale / binarize (raster quality caps recall)
- `regions.py` — detect title block + border margin (geometry + field-word vocabulary) and drop their text
- `gdt.py` — detect feature control frames; split compartments; classify the symbol
- `gdt_symbols.py` — GD&T symbol recognition (the piece OCR can't do): geometry-drawn
  templates + shape classifier, plus `synth_samples()` to generate a labelled training
  set for a tiny-CNN upgrade with zero manual labelling
- `cluster.py` — merge stacked/prefixed tokens so each real characteristic gets ONE balloon
- `extract.py` — pluggable backend: PaddleOCR now, **swap in a fine-tuned local VLM for v1**
- `parse.py` — domain core: tolerance forms incl. limit dims, GD&T, fits, threads, criticality, instruments
- `balloon.py` — serial numbering + overlay (swap `order_key` for your numbering standard)
- `excel_export.py` — Control Plan / Layout Inspection sheet + Feasibility + Cost sheets
- `feasibility.py` — step 3 rule engine (pluggable capability + material data)
- `cost.py` — step 4 parametric should-cost (pluggable rates)
- `units.py` — inch vs mm detection (title-block statement wins, else inferred)
- `config.py` — every threshold, rule table, and header/metadata field

## Your pipeline → what's built
1. Read PDF/JPG ............................. done (`ingest`)
2. Identify measurable parameters ........... done (OCR → `regions`→`gdt`→`cluster`→`parse`)
3. Define critical params (tol/fit) ......... done (`parse.classify_criticality`, unit-aware)
4. Ballooning ............................... done (`balloon`)
5. Excel with dims per serial + material .... done (`excel_export`, Control Plan format)
6. Identify measuring aids .................. done (`parse.assign_instrument`)
7. Material feasibility ..................... SCAFFOLD — fill `feasibility.py` tables
8. Cost estimation .......................... SCAFFOLD — fill `cost.py` rates (needs 3D for true mass)
9. 2D → 3D STEP ............................. NOT built (separate hard problem; see notes)

## Pipeline order (per page)
OCR → drop title-block / border text → detect GD&T frames (1 char each) →
cluster remaining tokens into characteristics → parse → number → balloon + Excel.

## Known v0 limitations (by design — this is where v1 invests)
- **GD&T symbol naming** now uses a shape classifier (`gdt_symbols.py`): reliable on
  clean/vector-like frames, sensitive on noisy scans, where it falls back to
  "verify symbol" rather than guessing. The accurate upgrade is a tiny CNN trained on
  `gdt_symbols.synth_samples()` output (render→augment→train, no manual labelling).
  Reading the tolerance value + datum letters in the other compartments is standard OCR.
- Region masking is heuristic (geometry + vocabulary). Verify on your own scans;
  tune `band`/`edge` in `regions.py` if a title block is missed or over-grabbed.
- `⌀` read as letter `O` is only partially recoverable (ambiguous vs. balloon ids).
- Deskew accuracy is content-dependent; verify on your real scans.

## Path to v1 (the real accuracy gain)
1. Run v0 on ~50 real drawings, hand-score recall → your baseline number.
2. Annotate a few hundred drawings (characteristic text + bbox + type).
3. Fine-tune a local VLM (Florence-2, GPU-light; or Qwen2.5-VL) and plug it into
   `extract.py` behind the same `Token` interface. Everything downstream stays as-is.
