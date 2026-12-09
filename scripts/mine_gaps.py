"""Empty-gap mining over ALL keyframes: our footage is well stocked (20 real gaps in the 303 labelled frames, none in
the 47 test frames), so gaps are searched in every kept keyframe of every own video.

  mine    detector (config detection.weights) on data/frames/<video>/frame_*.jpg -> shelves -> holes between detected
          products (scripts/gap_candidates.frame_candidates) -> "emptiness" score (low edge density, dark, grey:
          AUC 0.82 for edge density on the 160 hand-checked candidates) -> the best `--per-video` holes of each video
          (at least 1 s apart) -> data/labels_review/gaps_mined/{candidates.json, crops/, sheets/}
  The verdicts (data/labels_review/gaps_mined/verdicts.json, "gap" / "no") are made by eye on the sheets.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.report.audit import frame_candidates  # noqa: E402

OUT = ROOT / "data/labels_review/gaps_mined"


def emptiness(img, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    r = img[max(0, y1):y2, max(0, x1):x2]
    if r.size == 0:
        return None
    g = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV)
    e = cv2.Canny(g, 60, 150).mean() / 255
    return {"edges": round(float(e), 4), "bright": round(float(hsv[..., 2].mean()), 1),
            "sat": round(float(hsv[..., 1].mean()), 1)}


def tile_of(img, box, label, tw=240, th=200):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cw, ch = x2 - x1, y2 - y1
    X1, Y1 = int(max(0, x1 - max(cw, 60))), int(max(0, y1 - 0.6 * ch))
    X2, Y2 = int(min(w, x2 + max(cw, 60))), int(min(h, y2 + 0.6 * ch))
    crop = img[Y1:Y2, X1:X2].copy()
    cv2.rectangle(crop, (int(x1 - X1), int(y1 - Y1)), (int(x2 - X1), int(y2 - Y1)), (0, 0, 255), 2)
    s = min(tw / crop.shape[1], (th - 18) / crop.shape[0])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
    t = np.full((th, tw, 3), 255, np.uint8)
    t[18:18 + crop.shape[0], :crop.shape[1]] = crop
    cv2.putText(t, label, (3, 14), 0, 0.5, (0, 0, 0), 1)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-video", type=int, default=3)
    ap.add_argument("--min-rel", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from ultralytics import YOLO
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    det = YOLO(str(ROOT / cfg["detection"]["weights"]))
    man = [r for r in csv.DictReader(open(ROOT / "data/annotations/video_manifest.csv", encoding="utf-8"))
           if r["split"] in ("train", "test")]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    picked = []
    for r in man:
        frames = sorted((ROOT / "data/frames" / r["video"]).glob("frame_*.jpg"))
        cands = []
        for fp in frames:
            img = cv2.imread(str(fp))
            h, w = img.shape[:2]
            res = det.predict(img, imgsz=1024, conf=cfg["detection"]["count_conf"], max_det=1000,
                              device=a.device, verbose=False)[0]
            boxes = [tuple(b) for b in res.boxes.xyxy.tolist()]
            t = float(fp.stem.split("_t")[-1])
            for c in frame_candidates(boxes, w, h, a.min_rel):
                f = emptiness(img, c[:4])
                if f:
                    cands.append({"video": r["video"], "split": r["split"], "frame": fp.name, "t": t,
                                  "w": w, "h": h, "box": c[:4], **f})
        # emptiness score: mean rank of (edges, brightness, saturation), lower = emptier
        if not cands:
            continue
        for key in ("edges", "bright", "sat"):
            order = sorted(range(len(cands)), key=lambda i: cands[i][key])
            for rank, i in enumerate(order):
                cands[i].setdefault("rank", 0)
                cands[i]["rank"] += rank / len(cands)
        cands.sort(key=lambda c: c["rank"] / 3 * 0.5 + c["edges"] * 5)
        chosen = []
        for c in cands:
            if c["edges"] > 0.12:  # busy texture: a product, not empty space (gaps: median 0.06, others 0.15)
                continue
            if all(abs(c["t"] - d["t"]) >= 1.0 for d in chosen):
                chosen.append(c)
            if len(chosen) == a.per_video:
                break
        picked += chosen
        print(r["video"], r["split"], len(frames), "frames", len(cands), "holes", len(chosen), "picked", flush=True)
    for i, c in enumerate(picked):
        c["id"] = i
    (OUT / "candidates.json").write_text(json.dumps(picked, indent=0))
    per = 24
    for p0 in range(0, len(picked), per):
        tiles = []
        for c in picked[p0:p0 + per]:
            img = cv2.imread(str(ROOT / "data/frames" / c["video"] / c["frame"]))
            tiles.append(tile_of(img, c["box"], f"{c['id']} {c['split'][:2]}"))
        while len(tiles) % 6:
            tiles.append(np.full((200, 240, 3), 255, np.uint8))
        cv2.imwrite(str(OUT / "sheets" / f"mined_{p0 // per:03d}.jpg"),
                    np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    n_te = sum(c["split"] == "test" for c in picked)
    print(len(picked), "picked,", n_te, "from test videos;", (len(picked) + per - 1) // per, "sheets")


if __name__ == "__main__":
    main()
