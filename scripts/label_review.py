"""Label correction without Roboflow: detector proposals -> review sheets -> corrections -> YOLO export.

Who checks what is recorded per frame (checked_by), because the TEST frames are the accuracy evidence:
labels proposed by our own detector and corrected by one reviewer are a draft; test frames should also be
checked by a person from the team before their mAP is reported.

Steps (project root, venv active):
  propose  both SKU detectors (4k + zoom, conf 0.25) on every frame of the annotation batches, merged
           (overlapping boxes: the higher score is kept) -> data/labels_review/proposals/<frame>.json and a
           review sheet per frame: numbered boxes on a 10 % grid -> data/labels_review/sheets/<frame>.jpg
  apply    data/labels_review/corrections/<frame>.json:
             {"drop": [3, 17], "add": [[x1, y1, x2, y2], ...], "gaps": [[x1, y1, x2, y2], ...],
              "checked_by": "claude", "note": "..."}   (add / gaps in % of the frame width / height)
           -> data/labels_review/labels/<frame>.txt (YOLO: 0 product, 1 empty_gap)
  export   Roboflow-style folder data/labels_review/export/{train,test}/{images,labels} + data.yaml
           (names product, empty_gap) for src/detection/finetune_ours.py --export

Usage:
  python scripts/label_review.py propose
  python scripts/label_review.py apply
  python scripts/label_review.py export
"""
import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import cv2

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BATCHES = [ROOT / "data" / "annotation_batch", ROOT / "data" / "annotation_batch2"]
OUT = ROOT / "data" / "labels_review"
MODELS = ["runs/detect/sku110k_v8n_4k/weights/best.pt", "runs/detect/sku110k_v8n_zoom/weights/best.pt"]


def frames():
    for b in BATCHES:
        for split in ("train", "test"):
            for p in sorted((b / split).glob("*.jpg")):
                yield split, p


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def sheet(img, boxes):
    h, w = img.shape[:2]
    s = 1280 / h
    im = cv2.resize(img, (round(w * s), 1280))
    H, W = im.shape[:2]
    for k in range(1, 10):                        # 10 % grid with labels, to give coordinates for added boxes
        x, y = round(W * k / 10), round(H * k / 10)
        cv2.line(im, (x, 0), (x, H), (255, 255, 0), 1)
        cv2.line(im, (0, y), (W, y), (255, 255, 0), 1)
        cv2.putText(im, str(k * 10), (x + 2, 14), 0, 0.45, (255, 255, 0), 1)
        cv2.putText(im, str(k * 10), (2, y - 3), 0, 0.45, (255, 255, 0), 1)
    for i, b in enumerate(boxes):
        p1, p2 = (round(b[0] * s), round(b[1] * s)), (round(b[2] * s), round(b[3] * s))
        cv2.rectangle(im, p1, p2, (0, 0, 255), 2)
        cv2.putText(im, str(i), (p1[0] + 3, p1[1] + 16), 0, 0.55, (0, 0, 0), 4)
        cv2.putText(im, str(i), (p1[0] + 3, p1[1] + 16), 0, 0.55, (0, 255, 255), 1)
    return im


def propose(args):
    from ultralytics import YOLO
    models = [YOLO(str(ROOT / m)) for m in MODELS]
    (OUT / "proposals").mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(parents=True, exist_ok=True)
    for split, p in frames():
        if (OUT / "proposals" / f"{p.stem}.json").exists() and not args.force:
            continue
        img = cv2.imread(str(p))
        cand = []
        for m in models:
            r = m.predict(img, imgsz=1024, conf=0.25, max_det=1000, device=args.device, verbose=False)[0]
            cand += [(b, c) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        cand.sort(key=lambda x: -x[1])
        keep = []
        for b, c in cand:
            if all(iou(b, k[0]) < 0.5 for k in keep):
                keep.append((b, c))
        keep.sort(key=lambda x: ((x[0][1] + x[0][3]) / 2 // 60, x[0][0]))   # number rows top to bottom
        h, w = img.shape[:2]
        (OUT / "proposals" / f"{p.stem}.json").write_text(json.dumps(
            {"frame": p.name, "split": split, "batch": p.parent.parent.name, "w": w, "h": h,
             "boxes": [[round(v, 1) for v in b] + [round(c, 3)] for b, c in keep]}))
        cv2.imwrite(str(OUT / "sheets" / f"{p.stem}.jpg"), sheet(img, [b for b, _ in keep]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(split, p.name, len(keep))


def yolo_line(cls, b, w, h):
    x1, y1, x2, y2 = (max(0.0, min(v, m)) for v, m in zip(b, (w, h, w, h)))
    return f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"


def auto_drop(boxes, w, h):
    """Indices of likely non-products: wire-basket bars = rows of >= 4 thin tall boxes (width < 7 % of the frame,
    height > 2.2 x width) whose vertical centres lie within 4 % of each other; and boxes nested inside a bigger
    box (>= 85 % of their area inside it) that are much smaller (< 35 % of its area): label/cap pieces."""
    thin = [i for i, b in enumerate(boxes) if (b[2] - b[0]) < 0.07 * w and (b[3] - b[1]) > 2.2 * (b[2] - b[0])]
    drop = set()
    for i in thin:
        cy = (boxes[i][1] + boxes[i][3]) / 2
        row = [j for j in thin if abs((boxes[j][1] + boxes[j][3]) / 2 - cy) < 0.04 * h]
        if len(row) >= 4:
            drop.add(i)
    area = lambda b: max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes):
            if i == j or j in drop:
                continue
            iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            if iw * ih >= 0.85 * area(a) and area(a) < 0.35 * area(b):
                drop.add(i)
                break
    return sorted(drop)


def apply(args):
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    # corrections/<frame>.json (one frame) or corrections/batch_*.json ({frame stem: correction, ...})
    corrections = {}
    for cj in sorted((OUT / "corrections").glob("*.json")):
        c = json.loads(cj.read_text(encoding="utf-8"))
        if cj.name.startswith("batch_"):
            order = (OUT / "order.txt").read_text().split() if (OUT / "order.txt").exists() else []
            # keys are frame stems, or numbers = position in order.txt (train frames first, then test)
            corrections.update({(order[int(k)] if k.isdigit() else k): v for k, v in c.items()})
        else:
            corrections[cj.stem] = c
    rows = []
    for pj in sorted((OUT / "proposals").glob("*.json")):
        prop = json.loads(pj.read_text())
        if pj.stem not in corrections:
            if not args.auto:
                continue
            # not reviewed by hand: automatic clean-up only, marked as such in the log
            corrections[pj.stem] = {"drop": auto_drop([b[:4] for b in prop["boxes"]], prop["w"], prop["h"]),
                                    "checked_by": "auto-rules", "note": "basket bars + nested pieces removed"}
        corr = corrections[pj.stem]
        w, h = prop["w"], prop["h"]
        drop = set(corr.get("drop", []))
        lines = [yolo_line(0, b[:4], w, h) for i, b in enumerate(prop["boxes"]) if i not in drop]
        pct = lambda b: [b[0] / 100 * w, b[1] / 100 * h, b[2] / 100 * w, b[3] / 100 * h]
        lines += [yolo_line(0, pct(b), w, h) for b in corr.get("add", [])]
        lines += [yolo_line(1, pct(b), w, h) for b in corr.get("gaps", [])]
        (OUT / "labels" / f"{pj.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        rows.append({"frame": prop["frame"], "split": prop["split"], "batch": prop["batch"],
                     "proposed": len(prop["boxes"]), "dropped": len(drop), "added": len(corr.get("add", [])),
                     "gaps": len(corr.get("gaps", [])), "checked_by": corr.get("checked_by", ""),
                     "note": corr.get("note", "")})
    with open(OUT / "review_log.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["frame"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} frames corrected -> {OUT / 'labels'}")


def export(args):
    ex = OUT / "export"
    if ex.exists():
        shutil.rmtree(ex)
    n = {"train": 0, "test": 0}
    for split, p in frames():
        lbl = OUT / "labels" / f"{p.stem}.txt"
        if not lbl.exists():
            continue
        for sub in ("images", "labels"):
            (ex / split / sub).mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, ex / split / "images" / p.name)
        shutil.copy2(lbl, ex / split / "labels" / lbl.name)
        n[split] += 1
    (ex / "data.yaml").write_text("names:\n  0: product\n  1: empty_gap\n")
    print(f"export: {n} -> {ex}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["propose", "apply", "export"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--auto", action="store_true", help="apply: frames without a correction get the automatic rules")
    args = ap.parse_args()
    {"propose": propose, "apply": apply, "export": export}[args.step](args)


if __name__ == "__main__":
    main()
