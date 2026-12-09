"""Empty-gap labelling, step 1 and 3: candidates between hand-corrected product boxes -> review sheets -> gaps.

Report 5 rejected an automatic gap check between DETECTED products: almost every "gap" was a missed product.
Here the candidates come from the hand-corrected product LABELS (data/labels_review/labels), so a space between
two labelled products is not a missed product. It can still be a price tag, a divider, a pillar, the shelf end or
the next aisle, so every candidate is checked by eye before it becomes an `empty_gap` label.

  candidates  per frame: product boxes -> shelves (src/report/audit.shelf_rows); per shelf the union of the boxes'
              x-ranges; every hole in it at least `--min-rel` x the shelf's median product width (and >= 12 px) is a
              candidate, as tall as the shelf (median top .. median bottom of its boxes)
              -> data/labels_review/gaps/candidates.json + sheets/gaps_NNN.jpg (numbered tiles with context)
  apply       data/labels_review/gaps/verdicts.json  {"<id>": "gap" | "no" | [x1%, y1%, x2%, y2%] (redrawn)}
              -> data/labels_review/corrections/gaps.json ({frame stem: [[x1%, y1%, x2%, y2%], ...]}) which
              scripts/label_review.py apply adds as class 1 (empty_gap); then label_review export.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.report.audit import frame_candidates, holes  # noqa: E402,F401

LR = ROOT / "data/labels_review"
OUT = LR / "gaps"


def read_products(lbl, w, h):
    boxes = []
    for line in lbl.read_text().splitlines():
        p = line.split()
        if len(p) == 5 and p[0] == "0":
            cx, cy, bw, bh = (float(v) for v in p[1:])
            boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def step_candidates(a):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    order = (LR / "order.txt").read_text().split()
    cands = []
    for split in ("train", "test"):
        for ip in sorted((LR / "export" / split / "images").glob("*.jpg")):
            img = cv2.imread(str(ip))
            h, w = img.shape[:2]
            boxes = read_products(LR / "export" / split / "labels" / f"{ip.stem}.txt", w, h)
            for c in frame_candidates(boxes, w, h, a.min_rel):
                cands.append({"id": len(cands), "frame": ip.stem, "split": split, "w": w, "h": h, "box": c[:4],
                              "shelf": c[4], "index": order.index(ip.stem) if ip.stem in order else None})
    (OUT / "candidates.json").write_text(json.dumps(cands, indent=0))
    # review sheets: 24 tiles (6 x 4), each the candidate with context; red box = candidate
    per, tw, th = 24, 240, 200
    imgs = {}
    for p0 in range(0, len(cands), per):
        tiles = []
        for c in cands[p0:p0 + per]:
            if c["frame"] not in imgs:
                imgs = {c["frame"]: cv2.imread(str(LR / "export" / c["split"] / "images" / f"{c['frame']}.jpg"))}
            img = imgs[c["frame"]]
            x1, y1, x2, y2 = c["box"]
            cw, ch = x2 - x1, y2 - y1
            X1, Y1 = int(max(0, x1 - max(cw, 60))), int(max(0, y1 - 0.6 * ch))
            X2, Y2 = int(min(c["w"], x2 + max(cw, 60))), int(min(c["h"], y2 + 0.6 * ch))
            crop = img[Y1:Y2, X1:X2].copy()
            cv2.rectangle(crop, (int(x1 - X1), int(y1 - Y1)), (int(x2 - X1), int(y2 - Y1)), (0, 0, 255), 2)
            s = min(tw / crop.shape[1], (th - 18) / crop.shape[0])
            crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
            t = np.full((th, tw, 3), 255, np.uint8)
            t[18:18 + crop.shape[0], :crop.shape[1]] = crop
            cv2.putText(t, f"{c['id']}", (3, 14), 0, 0.5, (0, 0, 0), 1)
            tiles.append(t)
        while len(tiles) % 6:
            tiles.append(np.full((th, tw, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
        cv2.imwrite(str(OUT / "sheets" / f"gaps_{p0 // per:03d}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    n_tr = sum(c["split"] == "train" for c in cands)
    print(f"{len(cands)} candidates ({n_tr} train, {len(cands) - n_tr} test) -> {OUT}, "
          f"{(len(cands) + per - 1) // per} sheets")


def step_apply(a):
    cands = {str(c["id"]): c for c in json.loads((OUT / "candidates.json").read_text())}
    verdicts = json.loads((OUT / "verdicts.json").read_text())
    gaps = {}
    n = {"gap": 0, "no": 0, "redrawn": 0, "unreviewed": 0}
    for cid, c in cands.items():
        v = verdicts.get(cid)
        if v is None:
            n["unreviewed"] += 1
            continue
        if v == "no":
            n["no"] += 1
            continue
        if v == "gap":
            x1, y1, x2, y2 = c["box"]
            box = [x1 / c["w"] * 100, y1 / c["h"] * 100, x2 / c["w"] * 100, y2 / c["h"] * 100]
            n["gap"] += 1
        else:
            box = v
            n["redrawn"] += 1
        gaps.setdefault(c["frame"], []).append([round(x, 2) for x in box])
    (LR / "corrections" / "gaps.json").write_text(json.dumps(gaps, indent=0))
    print(n, "frames with gaps:", len(gaps))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["candidates", "apply"])
    ap.add_argument("--min-rel", type=float, default=0.5)
    a = ap.parse_args()
    {"candidates": step_candidates, "apply": step_apply}[a.step](a)


if __name__ == "__main__":
    main()
