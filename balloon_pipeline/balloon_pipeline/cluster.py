"""
Token clustering. OCR emits one token per number/symbol, so a single limit dimension
(.857 stacked over .843) or a prefixed dimension (Ø  12.00) arrives as 2-4 tokens.
Ballooning each token is the main cause of duplicate balloons.

We greedily merge tokens that are visually one characteristic:
  - vertically stacked (x-ranges overlap, small vertical gap)  -> limit dimension
  - inline adjacent (y-ranges overlap, small horizontal gap)   -> prefix + value
Merged text is ordered top-to-bottom then left-to-right; bbox is the union.
Gaps scale with token height, so nothing is tuned to a specific drawing.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class MergedToken:
    text: str
    bbox: Tuple[float, float, float, float]
    conf: float


def _overlap_1d(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _should_merge(a, b, y_gap_factor=0.8, x_gap_factor=1.2) -> bool:
    ax0, ay0, ax1, ay1 = a.bbox
    bx0, by0, bx1, by1 = b.bbox
    ah = max(1.0, ay1 - ay0)
    # vertical stack: horizontal overlap, small vertical gap
    if _overlap_1d(ax0, ax1, bx0, bx1) > 0.4 * min(ax1 - ax0, bx1 - bx0):
        gap = max(by0 - ay1, ay0 - by1)
        if gap <= y_gap_factor * ah:
            return True
    # inline: vertical overlap, small horizontal gap
    if _overlap_1d(ay0, ay1, by0, by1) > 0.4 * min(ay1 - ay0, by1 - by0):
        gap = max(bx0 - ax1, ax0 - bx1)
        # a lone prefix symbol (Ø / DIA / O / R) sits slightly further from its value,
        # so allow a wider gap when either token is just a prefix
        prefix_factor = 2.2 if (_is_prefix(a.text) or _is_prefix(b.text)) else x_gap_factor
        if gap <= prefix_factor * ah:
            return True
    return False


def _is_prefix(text: str) -> bool:
    t = text.strip().upper().replace("\u2300", "DIA").replace("\u00d8", "DIA")
    return t in {"DIA", "O", "R", "\u2300", "\u00d8"} or t.rstrip(".") in {"DIA", "O", "R"}


def cluster(tokens) -> List[MergedToken]:
    """Union-find style greedy merge of Token(text,bbox,conf) into MergedTokens."""
    n = len(tokens)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if _should_merge(tokens[i], tokens[j]):
                parent[find(i)] = find(j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(tokens[i])

    merged = []
    for members in groups.values():
        members.sort(key=lambda t: (round(t.bbox[1] / 10), t.bbox[0]))  # reading order
        text = " ".join(m.text for m in members)
        x0 = min(m.bbox[0] for m in members)
        y0 = min(m.bbox[1] for m in members)
        x1 = max(m.bbox[2] for m in members)
        y1 = max(m.bbox[3] for m in members)
        conf = min(m.conf for m in members)
        merged.append(MergedToken(text=text, bbox=(x0, y0, x1, y1), conf=conf))
    return merged
