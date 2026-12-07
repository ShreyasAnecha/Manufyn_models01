"""Material identification — scans all recovered text (title block, notes)
against the config lexicon + aliases. Drawing-agnostic.
"""
from __future__ import annotations
import re


def find_material(all_texts: list[str], cfg: dict) -> tuple[str, dict]:
    mats = cfg["materials"]["lexicon"]
    aliases = {k.upper(): v for k, v in cfg["materials"].get("aliases", {}).items()}
    blob = " | ".join(t.upper() for t in all_texts)

    # try "MATERIAL: XXX" pattern first (highest confidence)
    m = re.search(r"(?:MATERIAL|MATL|MAT)\s*[:\-]?\s*([A-Z0-9 \-]{2,25})", blob)
    hits: list[str] = []
    search_space = [m.group(1)] if m else []
    search_space.append(blob)
    for space in search_space:
        for alias, canon in aliases.items():
            if alias in space:
                hits.append(canon)
        for name in mats:
            if re.search(rf"(?<![A-Z0-9]){re.escape(name)}(?![A-Z0-9])", space):
                hits.append(name)
        if hits:
            break
    if not hits:
        return "UNKNOWN", {}
    # prefer the longest (most specific) match
    best = max(hits, key=len)
    return best, mats[best]
