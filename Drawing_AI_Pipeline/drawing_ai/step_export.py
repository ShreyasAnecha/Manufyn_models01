"""2D → 3D STEP export (assistive, not fully automatic).

Honest scope: general 2D→3D reconstruction from raster drawings is an open
research problem. What IS reliable and useful today:

  * Turned (axisymmetric) parts: build the part as a stack of cylinders from
    the parsed Ø/length pairs, revolve → STEP.
  * Prismatic parts: extrude the outer profile (largest contour) detected in
    the main view, using a thickness dimension.

Both paths require CadQuery (pip install cadquery). The output STEP carries
nominal geometry only — a human must verify before use.
"""
from __future__ import annotations
from pathlib import Path

import cv2
import numpy as np

from .parser import Characteristic


def export_turned(chars: list[Characteristic], out_path: str) -> str | None:
    """Stack diameters along an axis: pairs the sorted Ø list with linear dims.
    Needs at least one diameter and one length; returns path or None."""
    try:
        import cadquery as cq
    except ImportError:
        return None
    dias = [c.nominal for c in chars if c.feature in ("diameter", "diameter_internal") and c.nominal]
    lens = [c.nominal for c in chars if c.feature == "linear" and c.nominal]
    if not dias or not lens:
        return None
    n = min(len(dias), len(lens))
    solid = None
    z = 0.0
    for d, L in zip(sorted(dias, reverse=True)[:n], sorted(lens, reverse=True)[:n]):
        seg = cq.Workplane("XY").workplane(offset=z).circle(d / 2).extrude(L)
        solid = seg if solid is None else solid.union(seg)
        z += L
    cq.exporters.export(solid, out_path)
    return out_path


def export_prismatic(page: np.ndarray, thickness_mm: float,
                     px_per_mm: float, out_path: str) -> str | None:
    """Extrude the largest closed contour of the main view by thickness_mm."""
    try:
        import cadquery as cq
    except ImportError:
        return None
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    eps = 0.002 * cv2.arcLength(c, True)
    pts = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float) / px_per_mm
    pts[:, 1] *= -1  # image y-down -> CAD y-up
    if len(pts) < 3:
        return None
    wp = cq.Workplane("XY").polyline([tuple(p) for p in pts]).close().extrude(thickness_mm)
    cq.exporters.export(wp, out_path)
    return out_path
