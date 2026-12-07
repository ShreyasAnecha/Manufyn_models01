"""Core data model and tunable settings."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Characteristic:
    """One measurable parameter taken from a drawing."""
    balloon: int                      # balloon / serial number
    name: str                         # e.g. "OD", "Tab Width"
    nominal: float                    # nominal value (drawing units)
    tol_plus: float                   # upper tolerance (+)
    tol_minus: float                  # lower tolerance (-)
    is_diameter: bool = False         # was the value prefixed with Ø
    feature: str = "linear"           # linear | diameter | radius | angle
    raw_text: str = ""                # raw OCR string it came from
    anchor: Optional[tuple] = None    # (x, y) px where the balloon points
    source: str = "ocr"               # ocr | edocr | easyocr | knowledge_base | manual

    # ---- filled in by the classifier ----
    grade: str = ""                   # CC | SC | "" (standard)
    is_critical: bool = False
    rel_tol_pct: float = 0.0          # 100 * band / nominal
    rationale: str = ""

    # ---- filled in by measuring_aids ----
    instrument: str = ""
    instrument_note: str = ""

    @property
    def band(self) -> float:
        return self.tol_plus + self.tol_minus

    @property
    def lsl(self) -> float:
        return round(self.nominal - self.tol_minus, 6)

    @property
    def usl(self) -> float:
        return round(self.nominal + self.tol_plus, 6)

    @property
    def spec_text(self) -> str:
        pre = "\u00d8" if self.is_diameter else ""
        if abs(self.tol_plus - self.tol_minus) < 1e-9:
            return f"{pre}{self.nominal:.3f} \u00b1 {self.tol_plus:.3f}"
        return f"{pre}{self.nominal:.3f} +{self.tol_plus:.3f}/-{self.tol_minus:.3f}"

    def to_dict(self):
        d = asdict(self)
        d.update(lsl=self.lsl, usl=self.usl, band=self.band, spec=self.spec_text)
        return d


@dataclass
class Settings:
    """Pipeline-wide knobs."""
    # default tolerance applied when the drawing notes "ALL DIMS ± X"
    default_tol: float = 0.005
    units: str = "in"
    # Material drives the measuring-aid choice (soft plastics -> non-contact).
    # Default is "Unknown" so NO part-specific assumption is baked in: pass the
    # real material via --material / Settings(material=...) or let the extractor
    # read it from the title block (detect_material). Leaving this part-neutral
    # keeps the pipeline correct for metal, plastic and elastomer parts alike.
    material: str = "Unknown"

    # a characteristic is "critical / fit-function" if EITHER:
    #   - it is a diameter / mating feature (fit), OR
    #   - its relative tolerance is among the tightest on the part
    rel_tol_critical_pct: float = 1.0   # <= this %  -> precision-critical
    fit_features: tuple = ("diameter",)

    # OCR 'logic layer' (see symbols.py): repair misread drawing symbols.
    #   ocr_recover_symbols      - safe letter/bracket -> Ø, trailing o -> ° (on)
    #   ocr_aggressive_recovery  - also treat a leading lone digit as a dropped
    #                              Ø (e.g. '92.059' -> Ø2.059). Risky; every such
    #                              guess is flagged for human review. Off by default.
    ocr_recover_symbols: bool = True
    ocr_aggressive_recovery: bool = False

    # eDOCr2 (local, in-house) recognizer-models folder. Empty = let `import
    # edocr2` resolve them, or set the EDOCR_MODEL_DIR env var. No cloud calls.
    edocr_model_dir: str = ""

    # ballooning appearance
    balloon_radius: int = 26
    balloon_color: tuple = (0, 0, 255)  # BGR red
    balloon_thickness: int = 3