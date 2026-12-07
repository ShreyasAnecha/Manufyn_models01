"""
Manufyn Drawing AI
==================
An AI-assisted pipeline that turns a 2D engineering drawing (PDF / JPG / PNG)
into a complete inspection package:

  1. Read the drawing                      -> reader.py
  2. Extract every measurable parameter    -> extractor.py  (+ knowledge_base.py)
  3. Flag critical / fit-function dims     -> classifier.py
  4. Balloon the drawing                   -> ballooner.py
  5. Build the inspection Excel            -> excel_writer.py
  6. Recommend measuring aids              -> measuring_aids.py
  7. Reconstruct a 3D STEP model           -> cad_builder.py

Orchestrated by pipeline.run().
"""

from .pipeline import run, Pipeline
from .config import Characteristic, Settings

__all__ = ["run", "Pipeline", "Characteristic", "Settings"]
__version__ = "0.1.0"
