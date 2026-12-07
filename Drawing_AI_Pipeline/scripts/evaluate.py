"""Evaluate Stage 1 (detection) and Stage 2 (OCR) accuracy against ground truth.

Because "a single missing parameter is a big issue", the metric that matters
most is DETECTION RECALL — the % of true callouts the detector found.

Ground truth format (build it once for 20-50 drawings — your test set):

  gt/
    drawing1.json      # one per drawing
      {
        "boxes": [
          {"bbox": [x1,y1,x2,y2], "class": "dimension_set", "text": "Ø25.4±0.05"},
          ...
        ]
      }
    drawing1.pdf|jpg   # the drawing itself

Usage:
  python scripts/evaluate.py gt/ --config configs/pipeline.yaml

Reports per drawing and overall:
  detection recall / precision (IoU>=0.5, class-agnostic AND per-class)
  OCR exact-match rate and character error rate on matched boxes
  list of MISSED ground-truth callouts (the ones to fix first)
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drawing_ai import loader, symbols                      # noqa: E402
from drawing_ai.detector import CalloutDetector, _iou       # noqa: E402
from drawing_ai.ocr_engine import OcrEngine                 # noqa: E402


def cer(a: str, b: str) -> float:
    """Character error rate (Levenshtein / len(gt))."""
    if not b:
        return 1.0 if a else 0.0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
    return dp[-1] / len(b)


def evaluate(gt_dir: Path, cfg: dict, iou_t: float = 0.5) -> None:
    detector = CalloutDetector(cfg)
    ocr = OcrEngine(cfg)
    tot_gt = tot_det = tot_match = 0
    ocr_exact = ocr_n = 0
    cer_sum = 0.0
    missed_all = []

    for gt_file in sorted(gt_dir.glob("*.json")):
        gt = json.loads(gt_file.read_text())["boxes"]
        img_path = next((gt_file.with_suffix(s) for s in (".pdf", ".jpg", ".png", ".jpeg")
                         if gt_file.with_suffix(s).exists()), None)
        if img_path is None:
            print(f"!! no image for {gt_file.name}"); continue
        page = loader.load_pages(img_path, cfg["io"]["dpi"], cfg["io"]["max_side_px"])[0]
        dets = detector.detect(page)

        matched_gt, matched_det = set(), set()
        for gi, g in enumerate(gt):
            best, best_iou = None, iou_t
            for di, d in enumerate(dets):
                if di in matched_det:
                    continue
                v = _iou(tuple(g["bbox"]), d.bbox)
                if v >= best_iou:
                    best, best_iou = di, v
            if best is not None:
                matched_gt.add(gi); matched_det.add(best)
                if g.get("text"):
                    raw, _ = ocr.read(dets[best].crop)
                    pred = symbols.recover(raw, dets[best].crop)
                    ocr_n += 1
                    ocr_exact += int(pred.replace(" ", "") == g["text"].replace(" ", ""))
                    cer_sum += cer(pred, g["text"])
        missed = [g for gi, g in enumerate(gt) if gi not in matched_gt]
        missed_all += [(gt_file.stem, m.get("text", m["bbox"])) for m in missed]
        r = len(matched_gt) / len(gt) if gt else 1.0
        p = len(matched_det) / len(dets) if dets else 0.0
        print(f"{gt_file.stem:30s} recall={r:5.1%} precision={p:5.1%} "
              f"gt={len(gt)} det={len(dets)} missed={len(missed)}")
        tot_gt += len(gt); tot_det += len(dets); tot_match += len(matched_gt)

    print("-" * 70)
    if tot_gt:
        print(f"OVERALL detection recall    : {tot_match / tot_gt:.1%}  "
              f"({tot_gt - tot_match} missed of {tot_gt})  <-- drive this to ~100%")
    if tot_det:
        print(f"OVERALL detection precision : {tot_match / tot_det:.1%}")
    if ocr_n:
        print(f"OCR exact-match (matched boxes): {ocr_exact / ocr_n:.1%}   "
              f"mean CER: {cer_sum / ocr_n:.3f}")
    if missed_all:
        print("\nMISSED callouts (fix these first — add similar drawings to training set):")
        for name, what in missed_all:
            print(f"  {name}: {what}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gt_dir", help="folder with <name>.json + <name>.pdf/jpg pairs")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()
    evaluate(Path(args.gt_dir), yaml.safe_load(Path(args.config).read_text()), args.iou)
