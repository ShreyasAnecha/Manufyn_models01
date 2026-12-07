"""Step 7 helper - part-family templates for 3D reconstruction.

True freeform 2D->3D from arbitrary drawings needs a CAD-generation model.
What generalises reliably is *parametric templates*: a small library of part
families, each of which knows how to (a) recognise itself from the extracted
characteristics and (b) map those characteristics to its build parameters.

Add a family by writing a Template and appending it to REGISTRY. The pipeline
auto-detects the family, or the user forces one with --family.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
from .config import Characteristic
from . import cad_builder


@dataclass
class Template:
    name: str
    matches: Callable[[list], bool]          # heuristic recogniser
    to_params: Callable[[list], dict]        # chars -> geometry params
    note: str = ""


def _dias(chars):
    return sorted([c.nominal for c in chars
                   if c.is_diameter or c.feature == "diameter"], reverse=True)


def _lins(chars):
    return [c.nominal for c in chars
            if not (c.is_diameter or c.feature == "diameter")]


def _ring_match(chars) -> bool:
    return len(_dias(chars)) >= 2          # two concentric diameters => ring/washer


def _disc_match(chars) -> bool:
    return len(_dias(chars)) == 1          # single diameter => disc / shaft / pin


def _plate_match(chars) -> bool:
    # no diameters but at least two linear dims => rectangular plate / block / bar
    return len(_dias(chars)) == 0 and len(_lins(chars)) >= 2


REGISTRY: list[Template] = [
    Template(
        name="ring",
        matches=_ring_match,
        to_params=cad_builder.params_from_chars,
        note="Flat ring / washer (optionally with a cap/lug feature, if named)."),
    Template(
        name="disc",
        matches=_disc_match,
        to_params=cad_builder.params_from_disc,
        note="Solid of revolution: disc / shaft / pin / spacer (one diameter)."),
    Template(
        name="plate",
        matches=_plate_match,
        to_params=cad_builder.params_from_plate,
        note="Prismatic part: rectangular plate / block / bar (no diameters)."),
]


def detect(chars: list[Characteristic]) -> Template | None:
    for t in REGISTRY:
        try:
            if t.matches(chars):
                return t
        except Exception:
            continue
    return None


def get(name: str) -> Template | None:
    for t in REGISTRY:
        if t.name == name:
            return t
    return None