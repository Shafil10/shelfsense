"""NutriCoco cup recogniser: is this detected product a NutriCoco cup? (Sprint 6, requirement 3)

Two stages, like the brand reading: the product detector (ours_yolov8n) finds every product, then a nano image
classifier (YOLOv8n-cls) labels each crop `nutricoco_cup` or `other`. Then cups can be counted per shelf and compared
with the agreement (src/rules/agreement.py).

Steps (PowerShell, project root):
  python -m src.detection.cup_classifier crops   # frames of the NutriCoco videos + our supermarket frames -> crops
  python -m src.detection.cup_classifier sheet   # contact sheets of the positive crops, for checking by eye
  python -m src.detection.cup_classifier train   # YOLOv8n-cls, GPU if available
  python -m src.detection.cup_classifier eval    # accuracy on the held-out videos -> data/results/cup_classifier_eval.json

Data (data/cups/, gitignored):
  positives  = detector crops of the cup in IMG_0031 (turned on a table, every angle) and IMG_0027 (cups in a fridge)
               -> train/val; IMG_0032 (in the hand, other room) and IMG_0026 (fridge, other take) -> test.
  negatives  = detector crops from our supermarket videos (data/labels_review: train frames -> train/val, test frames
               -> test). None of them shows a NutriCoco cup.
Honest limit: IMG_0026 and IMG_0027 film the same fridge on the same day, so the fridge test is optimistic. A real
test needs shop fridges with NutriCoco cups among other products.
"""
import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[2]
VID = ROOT / "data/samples/nutricoco/videos"
OUT = ROOT / "data/cups"
SPLIT = {  # video -> (split, frames per second, mode)
    "IMG_0031": ("train", 6, "single"),
    "IMG_0027": ("train", 4, "fridge"),
    "IMG_0032": ("test", 4, "single"),
    "IMG_0026": ("test", 4, "fridge"),
}
EXCLUDE = OUT / "exclude.txt"  # crop file names that are not cups (found by eye on the sheets)


def detector():
    from ultralytics import YOLO
    cfg = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    return YOLO(str(ROOT / cfg["detection"]["weights"]))


def pad_crop(img, xyxy, pad=0.06, min_side=40):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = xyxy
    if min(x1 - x0, y1 - y0) < min_side:
        return None
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    return img[max(0, int(y0 - py)):min(h, int(y1 + py)), max(0, int(x0 - px)):min(w, int(x1 + px))]


def video_frames(path, fps):
    c = cv2.VideoCapture(str(path))
    n, vf = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), c.get(cv2.CAP_PROP_FPS)
    step = max(1, round(vf / fps))
    for i in range(0, n, step):
        c.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = c.read()
        if ok:
            yield i / vf, cv2.resize(fr, (576, 1024))  # same size as our WhatsApp footage


def step_crops(a):
    m = detector()
    if OUT.exists() and a.fresh:
        shutil.rmtree(OUT)
    rows = []
    for vid, (split, fps, mode) in SPLIT.items():
        d = OUT / "pos" / split
        d.mkdir(parents=True, exist_ok=True)
        for t, fr in video_frames(VID / f"{vid}.MOV", fps):
            r = m.predict(fr, imgsz=1024, conf=0.30, max_det=1000, verbose=False)[0]
            boxes = [(b.xyxy[0].tolist(), float(b.conf)) for b in r.boxes]
            if mode == "single":
                # the one cup: the most confident box that is not the whole frame, near the middle
                cand = [(xy, cf) for xy, cf in boxes if (xy[2] - xy[0]) * (xy[3] - xy[1]) < 0.5 * 576 * 1024
                        and 0.15 * 576 < (xy[0] + xy[2]) / 2 < 0.85 * 576]
                cand = sorted(cand, key=lambda b: -b[1] * ((b[0][2] - b[0][0]) * (b[0][3] - b[0][1])) ** 0.5)[:1]
            else:
                # fridge: confident boxes, no giant boxes, cup-like shape
                cand = [(xy, cf) for xy, cf in boxes if cf >= 0.45
                        and (xy[2] - xy[0]) * (xy[3] - xy[1]) < 0.04 * 576 * 1024
                        and 0.6 < (xy[3] - xy[1]) / max(1, xy[2] - xy[0]) < 1.6]
            for k, (xy, cf) in enumerate(cand):
                crop = pad_crop(fr, xy)
                if crop is None:
                    continue
                name = f"{vid}_{t:05.1f}s_{k:02d}.jpg"
                cv2.imwrite(str(d / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"file": f"pos/{split}/{name}", "video": vid, "split": split, "t": round(t, 2),
                             "conf": round(cf, 3), "xyxy": [round(v) for v in xy]})
        print(vid, split, sum(r["video"] == vid for r in rows), "cup crops")

    # negatives: labelled product boxes on our supermarket frames (no NutriCoco there)
    rng = random.Random(0)
    for split, src in (("train", "train"), ("test", "test")):
        d = OUT / "neg" / split
        d.mkdir(parents=True, exist_ok=True)
        imgs = sorted((ROOT / "data/labels_review/export" / src / "images").glob("*.jpg"))
        n = 0
        for ip in imgs:
            lp = ROOT / "data/labels_review/export" / src / "labels" / (ip.stem + ".txt")
            if not lp.exists():
                continue
            img = cv2.imread(str(ip))
            h, w = img.shape[:2]
            lines = [l.split() for l in lp.read_text().splitlines() if l.strip()]
            lines = [l for l in lines if l[0] == "0"]  # product class
            rng.shuffle(lines)
            for j, (_, cx, cy, bw, bh) in enumerate(lines[:a.neg_per_frame]):
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                crop = pad_crop(img, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2))
                if crop is None:
                    continue
                cv2.imwrite(str(d / f"{ip.stem}_{j:02d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                n += 1
        print("negatives", split, n, "crops from", len(imgs), "frames")
    with open(OUT / "pos_crops.csv", "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)


def step_sheet(a):
    import numpy as np
    for split in ("train", "test"):
        files = sorted((OUT / "pos" / split).glob("*.jpg"))
        for p0 in range(0, len(files), 80):
            tiles = []
            for f in files[p0:p0 + 80]:
                im = cv2.resize(cv2.imread(str(f)), (96, 112))
                cv2.putText(im, str(files.index(f)), (2, 12), 0, 0.4, (0, 0, 255), 1)
                tiles.append(im)
            while len(tiles) % 10:
                tiles.append(np.zeros((112, 96, 3), np.uint8))
            sheet = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
            out = OUT / f"sheet_{split}_{p0 // 80}.jpg"
            cv2.imwrite(str(out), sheet)
            print(out, f"{p0}-{p0 + len(files[p0:p0 + 80]) - 1}")


DEGRADE_SCALES = (0.6, 0.45, 0.3)  # a 576p frame seen at ~350p, ~260p, ~170p


def cheap_phone(img, scale, rng):
    """The crop as a worse phone would deliver it: fewer pixels, JPEG blocks, sometimes a horizontal smear."""
    h, w = img.shape[:2]
    out = cv2.resize(img, (max(8, round(w * scale)), max(8, round(h * scale))), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.3:
        import numpy as np
        k = np.zeros((5, 5), np.float32)
        k[2, :] = 0.2
        out = cv2.filter2D(out, -1, k)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(20, 60)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def build_cls_dataset(a):
    """YOLO classification layout: cls/{train,val,test}/{nutricoco_cup,other}/; val = 15 % of the train crops."""
    ex = set(EXCLUDE.read_text().split()) if EXCLUDE.exists() else set()
    ds = OUT / "cls"
    if ds.exists():
        shutil.rmtree(ds)
    rng = random.Random(0)
    counts = {}
    for kind, cname in (("pos", "nutricoco_cup"), ("neg", "other")):
        for split in ("train", "test"):
            files = sorted(f for f in (OUT / kind / split).glob("*.jpg") if f.name not in ex)
            if split == "train":
                rng.shuffle(files)
                nv = int(len(files) * 0.15)
                parts = {"val": files[:nv], "train": files[nv:]}
            else:
                parts = {"test": files}
            for s, fs in parts.items():
                d = ds / s / cname
                d.mkdir(parents=True, exist_ok=True)
                for f in fs:
                    shutil.copy2(f, d / f.name)
                    if a.degrade and s in ("train", "val"):  # cheap-phone copies (both classes alike)
                        img = cv2.imread(str(f))
                        for j, scale in enumerate(DEGRADE_SCALES):
                            cv2.imwrite(str(d / f"{f.stem}_q{j}.jpg"), cheap_phone(img, scale, rng))
                counts[f"{s}/{cname}"] = len(list(d.glob("*.jpg")))
    print(counts, "excluded", len(ex))
    return ds, counts


def step_train(a):
    from ultralytics import YOLO
    ds, counts = build_cls_dataset(a)
    m = YOLO("yolov8n-cls.pt" if not a.init else a.init)
    m.train(data=str(ds), epochs=a.epochs, imgsz=a.imgsz, batch=32, workers=1, device=0 if a.gpu else "cpu",
            project=str(ROOT / "runs/classify"), name=a.name, exist_ok=True, seed=0,
            degrees=10, fliplr=0.5, hsv_v=0.4, hsv_s=0.5, erasing=0.3, plots=True, verbose=False)
    (OUT / f"train_counts_{a.name}.json").write_text(json.dumps(counts, indent=1))


def step_eval(a):
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "runs/classify" / a.name / "weights/best.pt"))
    ds = OUT / "cls" / "test"
    res, wrong = {}, []
    for cname in ("nutricoco_cup", "other"):
        files = sorted((ds / cname).glob("*.jpg"))
        ok = 0
        by_vid = {}
        for f in files:
            r = m.predict(str(f), imgsz=a.imgsz, verbose=False)[0]
            p = r.probs
            pred = r.names[int(p.top1)]
            cup_p = float(p.data[list(r.names.values()).index("nutricoco_cup")])
            hit = (cup_p >= a.threshold) == (cname == "nutricoco_cup")
            ok += hit
            key = f.name.split("_")[0] + "_" + f.name.split("_")[1] if cname == "nutricoco_cup" else "supermarket"
            v = by_vid.setdefault(key, [0, 0])
            v[0] += hit
            v[1] += 1
            if not hit:
                wrong.append({"file": f"{cname}/{f.name}", "p_cup": round(cup_p, 3), "top1": pred})
        res[cname] = {"correct": ok, "n": len(files), "acc": round(ok / max(1, len(files)), 3),
                      "by_source": {k: f"{x}/{n}" for k, (x, n) in by_vid.items()}}
    tp = res["nutricoco_cup"]["correct"]
    fp = res["other"]["n"] - res["other"]["correct"]
    res["precision_cup"] = round(tp / max(1, tp + fp), 3)
    res["recall_cup"] = res["nutricoco_cup"]["acc"]
    res["threshold"] = a.threshold
    res["wrong"] = wrong
    out = ROOT / ("data/results/cup_classifier_eval.json" if a.name == "nutricoco_cup" else f"data/results/cup_classifier_eval_{a.name}.json")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "wrong"}, indent=1))
    print(len(wrong), "wrong ->", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["crops", "sheet", "train", "eval"])
    ap.add_argument("--fresh", action="store_true", help="crops: delete data/cups first")
    ap.add_argument("--neg-per-frame", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--init", default=None)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--degrade", action="store_true", help="train: add 3 cheap-phone copies of every crop")
    ap.add_argument("--name", default="nutricoco_cup", help="train/eval: run name under runs/classify")
    ap.add_argument("--threshold", type=float, default=0.5, help="eval: p(cup) needed to call it a NutriCoco cup")
    a = ap.parse_args()
    {"crops": step_crops, "sheet": step_sheet, "train": step_train, "eval": step_eval}[a.step](a)


if __name__ == "__main__":
    main()
