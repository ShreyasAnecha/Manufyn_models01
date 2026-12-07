"""Criticality classification and measuring-aid assignment.

All thresholds and rules come from configs/pipeline.yaml — nothing hardcoded
per drawing. Criticality logic:
  Critical: GD&T | ISO fit class | thread | band <= critical threshold | keyword
  Major:    band <= major threshold
  Minor:    everything else (incl. untoleranced general-tolerance dims)
"""
from __future__ import annotations
from .parser import Characteristic


def classify(c: Characteristic, cfg: dict) -> str:
    k = cfg["criticality"]
    text_u = c.raw_text.upper()
    if any(kw in text_u for kw in k["keywords_critical"]):
        return "Critical"
    if c.feature == "gdt" and k["gdt_always_critical"]:
        return "Critical"
    if c.fit_class and k["fit_dimensions_critical"]:
        return "Critical"
    if c.feature == "thread" and k["thread_critical"]:
        return "Critical"
    band = c.band
    if band is not None:
        if band <= k["tolerance_band_critical_mm"]:
            return "Critical"
        if band <= k["tolerance_band_major_mm"]:
            return "Major"
    return "Minor"


def measuring_aid(c: Characteristic, cfg: dict) -> str:
    ma = cfg["measuring_aids"]
    band = c.band if c.band is not None else ma["default_tolerance_band_mm"]
    for rule in ma["rules"]:
        if rule["feature"] != c.feature:
            continue
        if "band_le_mm" in rule and band > rule["band_le_mm"]:
            continue
        return rule["aid"]
    return ma["default_aid"]


def annotate(chars: list[Characteristic], cfg: dict) -> list[Characteristic]:
    for c in chars:
        c.criticality = classify(c, cfg)
        c.measuring_aid = measuring_aid(c, cfg)
    return chars
