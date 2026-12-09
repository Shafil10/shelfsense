"""Out-of-stock: is this hole between detected products really empty shelf? (Sprint 6)

Report 5 rejected "every hole between detected products is a gap": almost every hole was a missed product, a price
tag, a divider or the next aisle. So a hole only becomes an out-of-stock finding when a nano image classifier
(YOLOv8n-cls, like the NutriCoco cup step) says the crop shows empty shelf.

Steps (PowerShell, project root):
  python -m src.detection.gap_classifier crops            # hand-checked holes + automatic holes -> data/gaps/
  python -m src.detection.gap_classifier train --gpu      # YOLOv8n-cls 128 px
  python -m src.detection.gap_classifier eval             # hand-checked test-video holes -> data/results/gap_classifier_eval.json
  python -m src.detection.gap_classifier sweep            # EVERY hole in the test videos: how many alarms, sheet to check

Data (data/gaps/, gitignored). Holes come from src/report/audit.frame_candidates (between products of a shelf).
  pos  "gap" verdicts: data/labels_review/gaps (holes between hand-labelled products, train frames only) and
       data/labels_review/gaps_mined (holes between detected products in all keyframes, chosen by an emptiness score)
  neg  "no" verdicts from both, plus automatic holes from 4 keyframes per train video (`auto_*`, not checked by eye:
       real gaps are rare, ~3 % of holes, so a little label noise)
  "skip" verdicts (cannot tell at this resolution) are left out of training and testing.
  Split by video like everything else (data/annotations/video_manifest.csv).
"""
import argparse
import csv
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]
from src.detection.cup_classifier import DEGRADE_SCALES, cheap_phone  # noqa: E402
from src.report.audit import frame_candidates, gap_crop, gap_shape_ok  # noqa: E402

OUT = ROOT / "data/gaps"
LR = ROOT / "data/labels_review"


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def reviewed():
    """All hand-checked holes: dicts with img path, box, split, video, verdict."""
    out = []
    c = load_json(LR / "gaps/candidates.json")
    v = load_json(LR / "gaps/verdicts.json")
    for x in c:
        vd = v.get(str(x["id"]))
        if isinstance(vd, list):  # redrawn box in % -> it is a gap
            vd, box = "gap", [vd[0] * x["w"] / 100, vd[1] * x["h"] / 100, vd[2] * x["w"] / 100, vd[3] * x["h"] / 100]
        else:
            box = x["box"]
        out.append({"src": "lab", "id": x["id"], "img": LR / "export" / x["split"] / "images" / f"{x['frame']}.jpg",
                    "box": box, "split": x["split"], "video": x["frame"].split("__")[0], "verdict": vd,
                    "frame": x["frame"].split("__")[-1] + ".jpg"})
    c = load_json(LR / "gaps_mined/candidates.json")
    v = load_json(LR / "gaps_mined/verdicts.json")
    for x in c:
        out.append({"src": "mined", "id": x["id"], "img": ROOT / "data/frames" / x["video"] / x["frame"],
                    "box": x["box"], "split": x["split"], "video": x["video"], "verdict": v.get(str(x["id"])),
                    "frame": x["frame"]})
    return out


def detector():
    from ultralytics import YOLO
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    return YOLO(str(ROOT / cfg["detection"]["weights"])), cfg


def video_holes(det, cfg, video, n_frames, device, min_rel=0.5):
    """All holes in `n_frames` evenly spaced keyframes of a video (0 = every keyframe)."""
    frames = sorted((ROOT / "data/frames" / video).glob("frame_*.jpg"))
    if n_frames and len(frames) > n_frames:
        frames = [frames[round(i * (len(frames) - 1) / (n_frames - 1))] for i in range(n_frames)]
    for fp in frames:
        img = cv2.imread(str(fp))
        h, w = img.shape[:2]
        r = det.predict(img, imgsz=1024, conf=cfg["detection"]["count_conf"], max_det=1000, device=device,
                        verbose=False)[0]
        boxes = [tuple(b) for b in r.boxes.xyxy.tolist()]
        yield fp, img, [c[:4] for c in frame_candidates(boxes, w, h, min_rel)]


def manifest():
    return [r for r in csv.DictReader(open(ROOT / "data/annotations/video_manifest.csv", encoding="utf-8"))
            if r["split"] in ("train", "test")]


def step_crops(a):
    if OUT.exists():
        for d in ("pos", "neg"):
            shutil.rmtree(OUT / d, ignore_errors=True)
    n = {}
    rev = reviewed()
    for x in rev:
        if x["verdict"] not in ("gap", "no"):
            continue
        img = cv2.imread(str(x["img"]))
        crop = gap_crop(img, x["box"])
        if crop is None:
            continue
        kind = "pos" if x["verdict"] == "gap" else "neg"
        d = OUT / kind / x["split"]
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{x['src']}{x['id']:04d}_{x['video']}.jpg"), crop)
        n[f"{kind}/{x['split']}"] = n.get(f"{kind}/{x['split']}", 0) + 1
    # automatic negatives from train videos, minus holes that overlap a reviewed one in the same frame
    det, cfg = detector()
    seen = {}
    for x in rev:
        seen.setdefault((x["video"], x["frame"]), []).append(x["box"])
    d = OUT / "neg/train"
    for r in manifest():
        if r["split"] != "train":
            continue
        k = 0
        for fp, img, holes in video_holes(det, cfg, r["video"], a.auto_frames, a.device):
            for b in holes:
                if any(iou(b, s) > 0.3 for s in seen.get((r["video"], fp.name), [])):
                    continue
                crop = gap_crop(img, b)
                if crop is not None:
                    cv2.imwrite(str(d / f"auto_{r['video']}_{fp.stem}_{k}.jpg"), crop)
                    k += 1
        n["neg/train auto"] = n.get("neg/train auto", 0) + k
    print(n)
    (OUT / "crop_counts.json").write_text(json.dumps(n, indent=1))


def build_cls_dataset(a):
    """cls/{train,val,test}/{empty_gap,other}; val = 15 % of the train VIDEOS; positives repeated with
    cheap-phone copies so the two classes are less unbalanced."""
    ds = OUT / "cls"
    if ds.exists():
        shutil.rmtree(ds)
    rng = random.Random(0)
    vids = sorted({f.name.split("_", 1)[1] for k in ("pos", "neg") for f in (OUT / k / "train").glob("*.jpg")
                   if not f.name.startswith("auto_")}
                  | {f.name[5:].split("_frame_")[0] for f in (OUT / "neg/train").glob("auto_*.jpg")})
    vids = sorted({v.replace(".jpg", "") for v in vids})
    rng.shuffle(vids)
    val_vids = set(vids[:int(len(vids) * 0.15)])
    counts = {}
    for kind, cname in (("pos", "empty_gap"), ("neg", "other")):
        for split in ("train", "test"):
            for f in sorted((OUT / kind / split).glob("*.jpg")):
                vid = f.name[5:].split("_frame_")[0] if f.name.startswith("auto_") else f.stem.split("_", 1)[1]
                s = "test" if split == "test" else ("val" if vid in val_vids else "train")
                dd = ds / s / cname
                dd.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dd / f.name)
                if s == "train":
                    img = cv2.imread(str(f))
                    copies = a.pos_copies if kind == "pos" else (1 if a.degrade else 0)
                    for j in range(copies):
                        out = cheap_phone(img, DEGRADE_SCALES[j % len(DEGRADE_SCALES)], rng) if a.degrade else img
                        if kind == "pos" and j % 2:
                            out = cv2.flip(out, 1)
                        cv2.imwrite(str(dd / f"{f.stem}_c{j}.jpg"), out)
    for p in ds.glob("*/*"):
        counts[f"{p.parent.name}/{p.name}"] = len(list(p.glob("*.jpg")))
    print(counts, "val videos", len(val_vids))
    return ds, counts


def step_train(a):
    from ultralytics import YOLO
    ds, counts = build_cls_dataset(a)
    m = YOLO("yolov8n-cls.pt")
    m.train(data=str(ds), epochs=a.epochs, imgsz=a.imgsz, batch=32, workers=1, device=0 if a.gpu else "cpu",
            project=str(ROOT / "runs/classify"), name=a.name, exist_ok=True, seed=0,
            degrees=5, fliplr=0.5, hsv_v=0.4, hsv_s=0.5, erasing=0.0, plots=True, verbose=False)
    (OUT / f"train_counts_{a.name}.json").write_text(json.dumps(counts, indent=1))


def p_gap(model, imgs, imgsz=128):
    rs = model.predict(imgs, imgsz=imgsz, verbose=False)
    i = list(rs[0].names.values()).index("empty_gap")
    return [float(r.probs.data[i]) for r in rs]


def auc(pos, neg):
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def step_eval(a):
    """Hand-checked holes of the TEST videos (never trained on): classifier vs the edge-density rule."""
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "runs/classify" / a.name / "weights/best.pt"))
    rows = []
    for x in reviewed():
        if x["split"] != "test" or x["verdict"] not in ("gap", "no"):
            continue
        img = cv2.imread(str(x["img"]))
        crop = gap_crop(img, x["box"])
        if crop is None:
            continue
        x1, y1, x2, y2 = (int(v) for v in x["box"])
        g = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        rows.append({"src": x["src"], "id": x["id"], "video": x["video"], "gap": x["verdict"] == "gap",
                     "shape_ok": gap_shape_ok(x["box"]),
                     "p": round(p_gap(m, [crop], a.imgsz)[0], 3),
                     "edges": round(float(cv2.Canny(g, 60, 150).mean() / 255), 4)})
    pos = [r for r in rows if r["gap"]]
    neg = [r for r in rows if not r["gap"]]
    res = {"model": a.name, "n_gap": len(pos), "n_other": len(neg),
           "auc_classifier": round(auc([r["p"] for r in pos], [r["p"] for r in neg]), 3),
           "auc_edges": round(auc([-r["edges"] for r in pos], [-r["edges"] for r in neg]), 3),
           "by_threshold": {}}
    for t in (0.5, 0.7, 0.8, 0.9):
        for rule in (False, True):
            tp = sum(r["p"] >= t and (r["shape_ok"] or not rule) for r in pos)
            fp = sum(r["p"] >= t and (r["shape_ok"] or not rule) for r in neg)
            res["by_threshold"][f"{t}{' + shape rule' if rule else ''}"] = {
                "found": f"{tp}/{len(pos)}", "false": f"{fp}/{len(neg)}",
                "precision": round(tp / (tp + fp), 3) if tp + fp else None}
    res["rows"] = sorted(rows, key=lambda r: -r["p"])
    out = ROOT / f"data/results/gap_classifier_eval_{a.name}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
    print("top:", [(r["src"], r["id"], r["gap"], r["p"]) for r in res["rows"][:12]])
    print("->", out)


def step_sweep(a):
    """Every hole in every keyframe of the test videos -> alarms at the threshold + a sheet to check them by eye."""
    import numpy as np
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "runs/classify" / a.name / "weights/best.pt"))
    det, cfg = detector()
    alarms, n_holes, n_frames, per_video = [], 0, 0, {}
    for r in manifest():
        if r["split"] != "test":
            continue
        k = 0
        for fp, img, holes in video_holes(det, cfg, r["video"], 0, a.device):
            n_frames += 1
            crops = [(b, gap_crop(img, b)) for b in holes if a.no_shape or gap_shape_ok(b)]
            crops = [(b, c) for b, c in crops if c is not None]
            n_holes += len(crops)
            if not crops:
                continue
            for (b, c), p in zip(crops, p_gap(m, [c for _, c in crops], a.imgsz)):
                if p >= a.threshold:
                    alarms.append({"video": r["video"], "frame": fp.name, "box": [round(v, 1) for v in b],
                                   "p": round(p, 3)})
                    k += 1
        per_video[r["video"]] = k
    res = {"model": a.name, "threshold": a.threshold, "shape_rule": not a.no_shape, "keyframes": n_frames, "holes": n_holes,
           "alarms": len(alarms), "videos_with_alarm": sum(v > 0 for v in per_video.values()),
           "videos": len(per_video), "per_video": per_video, "alarm_list": alarms}
    tag = a.name + ("" if a.no_shape else "_shape")
    out = ROOT / f"data/results/gap_sweep_{tag}.json"
    out.write_text(json.dumps(res, indent=1))
    sys.path.insert(0, str(ROOT / "scripts"))
    from mine_gaps import tile_of
    tiles = []
    for i, x in enumerate(alarms[:96]):
        img = cv2.imread(str(ROOT / "data/frames" / x["video"] / x["frame"]))
        tiles.append(tile_of(img, x["box"], f"{i} {x['p']:.2f}"))
    if tiles:
        while len(tiles) % 6:
            tiles.append(np.full((200, 240, 3), 255, np.uint8))
        (OUT / "sweep").mkdir(parents=True, exist_ok=True)
        for p0 in range(0, len(tiles), 24):
            part = tiles[p0:p0 + 24]
            cv2.imwrite(str(OUT / "sweep" / f"alarms_{tag}_{p0 // 24}.jpg"),
                        np.vstack([np.hstack(part[i:i + 6]) for i in range(0, len(part), 6)]))
    print(json.dumps({k: v for k, v in res.items() if k not in ("alarm_list", "per_video")}, indent=1), "->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["crops", "train", "eval", "sweep"])
    ap.add_argument("--auto-frames", type=int, default=4, help="crops: keyframes per train video for auto negatives")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--degrade", action="store_true", help="train: cheap-phone copies")
    ap.add_argument("--pos-copies", type=int, default=12, help="train: extra copies of every positive crop")
    ap.add_argument("--name", default="empty_gap")
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--no-shape", action="store_true", help="sweep: judge every hole (no shape rule)")
    a = ap.parse_args()
    {"crops": step_crops, "train": step_train, "eval": step_eval, "sweep": step_sweep}[a.step](a)


if __name__ == "__main__":
    main()
