# Manufyn Drawing AI

Turns a 2D engineering drawing (PDF / JPG / PNG) into an inspection package:

1. **Read** the drawing
2. **Extract** every measurable parameter (+ auto-detect the part number)
3. **Classify** critical (fit/function + narrow-tolerance) characteristics
4. **Balloon** the drawing (numbered overlay)
5. **Excel** inspection control plan (serial-numbered, ready to fill)
6. **Measuring aids** recommended per characteristic
7. **3D model** reconstructed (STEP) via part-family templates

**Runs on any balloon drawing — nothing is hardcoded to a specific part.**

## What generalises, and what doesn't (read this)

* **Steps 1–6 generalise fully.** Reading dimensions/tolerances, detecting the
  part number, ballooning, the Excel and the measuring-aid rules work on any
  drawing with no per-part data.
* **Step 7 (3D) is the honest exception.** Turning dimensions into a solid needs
  *semantics* — which value is the thickness? is there a cap/slot? Two methods:
  - **`vlm` backend** returns *named* dimensions (OD, ID, Thickness, Tab…), so
    templates can build an accurate solid. This is the reliable path.
  - **`ocr` backend** returns values only. The pipeline still builds the family
    solid (e.g. a ring from OD/ID) but **estimates** unknowns (thickness) and
    omits features it can't infer — clearly flagged in the run notes.
  True freeform reconstruction of arbitrary shapes needs a CAD-generation model;
  this tool uses a **template registry** (`templates.py`) instead — add a family
  by writing one `Template`.

## Install

```bash
pip install -r manufyn_drawing_ai/requirements.txt
# system deps:
#   tesseract  (apt-get install tesseract-ocr | brew install tesseract)
#   poppler    (apt-get install poppler-utils | brew install poppler)   # PDFs
# for accurate extraction on unseen drawings:
pip install anthropic           # then: export ANTHROPIC_API_KEY=...
# for true STEP output (else STL + preview is produced):
pip install cadquery
```

## Run (any drawing)

```bash
python -m manufyn_drawing_ai DRAWING [PART_NO] [OUTDIR] [options]

# part number is OPTIONAL — auto-detected from the title block if omitted:
python -m manufyn_drawing_ai some_drawing.pdf
python -m manufyn_drawing_ai widget.png 12345 out --material "6061-T6"
```

Options:

| flag | meaning |
|------|---------|
| `--backend auto\|ocr\|vlm` | `auto` = vlm if `ANTHROPIC_API_KEY` is set, else ocr |
| `--family auto\|ring\|none` | 3D template; `auto` picks by geometry, `none` skips 3D |
| `--cache` | use a verified `knowledge_base.py` entry if the part exists |
| `--material NAME` | drives measuring-aid choice (soft plastics → non-contact) |
| `--vendor` / `--inspector` | filled into the Excel header |

From Python:

```python
from manufyn_drawing_ai import Pipeline
res = Pipeline().run("widget.png")          # part_no auto-detected
print(res.part_no, res.chars, res.step or res.stl)
print(*res.notes, sep="\n")                  # what was estimated / skipped
```

## Backends

* **ocr** — Tesseract + regex. Offline, free, general. Partial recall on noisy
  scans (misreads, missed dims) and no semantics → **verify before use**.
* **vlm** — Claude vision. Reads values + tolerances AND labels features, which
  makes ballooning, the Excel and especially 3D reliable on unseen parts.
* **`--cache`** — once an engineer signs off a part, store its verified
  characteristics in `knowledge_base.py` so future runs are exact and repeatable.

Recommended production flow: `vlm` → verify in the Excel → commit approved values
to the cache.

## Outputs (per part)

| File | What |
|------|------|
| `PART_ballooned.png`            | drawing with numbered balloons |
| `Control_Plan_PART.xlsx`        | inspection sheet + criticality analysis |
| `PART.step` (or `.stl`+preview) | reconstructed 3D solid (if a template matched) |
| `PART_characteristics.json`     | machine-readable extraction |

`res.notes` records every auto-decision: detected part number, backend used,
estimated thickness, unplaced balloons, 3D skips. Nothing happens silently.

## Adding a part family (for 3D)

In `templates.py`:

```python
Template(
    name="flanged_bushing",
    matches=lambda chars: ...,           # recognise it from the characteristics
    to_params=lambda chars: {...},       # map dims -> your builder's parameters
)
```
Then add the matching builder in `cad_builder.py`. The pipeline auto-detects it.

## Limits

* OCR needs human verification; don't ship an inspection plan from raw OCR.
* 3D from 2 views is under-constrained for fine features; templates encode the
  family's intent, the vlm backend supplies the semantics. Unknowns are
  estimated and flagged, never hidden.
* GD&T frames, datums and surface finish aren't parsed yet — add detectors in
  `extractor.py` (the `Characteristic` model has room for them).
