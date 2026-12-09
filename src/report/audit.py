"""Sprint 5 (first version): one shelf video -> JSON audit report with evidence.

Connects the parts built so far, all on the CPU:
  1. Integrity: SHA-256, video metadata, and a re-use check (do this video's keyframes match the
     keyframes of an earlier audit of a different video? A rep could re-submit old footage).
  2. Keyframes: the Sprint 2 extractor (sampling, blur filter, duplicate filter).
  3. Products: the Sprint 4 detector on every keyframe, with the confidence threshold that counted
     best on SKU-110K validation images (detection.count_conf). Boxes are grouped into shelves.
  4. Coverage: the longest stretch of the video lost to blur (a section the auditor cannot check).
  5. Evidence: every keyframe saved with its boxes and shelf numbers (R1 = top), so each number in the report
     points to an image and a timestamp a person can check.

KPIs that need parts not trained yet (empty_gap class, brand reading on crops) are listed with
status "pending" and the reason, instead of a guessed value.

Output: data/reports/<video>/audit.json and data/reports/<video>/evidence/*.jpg

Usage (project root, venv active):
  python -m src.report.audit --video Test_Videos/VID-20261018-WA0061.mp4      # detector: detection.weights
"""
import argparse
import csv
import hashlib
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import imagehash
import yaml

from src.extraction.extract_frames import extract_video, phash, video_info

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
REPORTS = ROOT / "data" / "reports"
ROW_COLOURS = [(214, 120, 42), (52, 104, 235), (122, 175, 27), (0, 161, 237), (164, 123, 232), (72, 73, 227)]


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def shelf_rows(boxes, merge_gap=0.25):
    """Group boxes (x1, y1, x2, y2) into shelves, top shelf = 0. Returns one shelf index per box.

    1. Layers: boxes sorted by vertical centre; a box starts a new layer when its centre is more
       than 0.6 of the median box height below the centre of the layer being built.
    2. Shelves: boxes stacked on one shelf (toothpaste, biscuit packs) form several layers that
       touch, while the next shelf down starts after a visible gap (shelf edge, price strip). So
       neighbouring layers are merged when the gap between them (median top of the lower layer minus
       median bottom of the upper layer) is below `merge_gap` of the median box height.
    """
    if not boxes:
        return []
    med_h = statistics.median(y2 - y1 for _, y1, _, y2 in boxes)
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i][1] + boxes[i][3]) / 2)
    layers, centres = [[]], []
    for i in order:
        c = (boxes[i][1] + boxes[i][3]) / 2
        if centres and c - statistics.mean(centres) > 0.6 * med_h:
            layers.append([])
            centres = []
        centres.append(c)
        layers[-1].append(i)
    rows, shelf = [0] * len(boxes), 0
    for n, layer in enumerate(layers):
        if n:
            gap = (statistics.median(boxes[i][1] for i in layer)
                   - statistics.median(boxes[i][3] for i in layers[n - 1]))
            shelf += gap >= merge_gap * med_h
        for i in layer:
            rows[i] = shelf
    return rows


def reuse_check(video_name, hashes, reports_dir, max_distance, min_share):
    """Compare this video's keyframe pHashes with the keyframes of earlier audits of OTHER videos.

    Returns the earlier audits in which at least `min_share` of this video's keyframes have a
    near-identical keyframe (Hamming distance <= max_distance), most similar first.
    """
    mine = [imagehash.hex_to_hash(h) for h in hashes]
    matches = []
    for report in Path(reports_dir).glob("*/audit.json"):
        old = json.loads(report.read_text(encoding="utf-8"))
        if old["video"]["file"] == video_name or not mine:
            continue
        theirs = [imagehash.hex_to_hash(k["phash"]) for k in old["keyframes"]]
        hit = sum(any(a - b <= max_distance for b in theirs) for a in mine)
        if hit / len(mine) >= min_share:
            matches.append({"video": old["video"]["file"], "sha256": old["video"]["sha256"],
                            "matching_keyframes": f"{hit}/{len(mine)}"})
    return sorted(matches, key=lambda m: -int(m["matching_keyframes"].split("/")[0]))


def reuse_check_local(video_name, hashes, new_frames, reports_dir, rep):
    """Second re-use check for copies the pHash misses (cropped / zoomed): local features + pixel check after
    alignment (src/report/reuse.py). To stay at a few seconds per video it runs only on the rep["orb_candidates"]
    earlier audits whose keyframe pHashes are closest (a cropped copy is still nearer than unrelated videos),
    with 3 keyframes of this video and up to 5 of each candidate."""
    from src.report.reuse import best_matches, prepare, same_picture
    if not new_frames or not hashes:
        return []
    mine = [imagehash.hex_to_hash(h) for h in hashes]
    ranked = []
    for report in Path(reports_dir).glob("*/audit.json"):
        old = json.loads(report.read_text(encoding="utf-8"))
        if old["video"]["file"] == video_name or not old["keyframes"]:
            continue
        theirs = [imagehash.hex_to_hash(k["phash"]) for k in old["keyframes"]]
        d = statistics.median(min(a - b for b in theirs) for a in mine)
        if d <= rep["orb_max_phash_distance"]:  # unrelated videos are far away: no need to look closer
            ranked.append((d, report, old))
    pick = lambda xs, n: [xs[round(i * (len(xs) - 1) / max(n - 1, 1))] for i in range(min(n, len(xs)))]  # noqa: E731
    new = [prepare(f) for f in pick(new_frames, 3)]
    matches = []
    for _, report, old in sorted(ranked, key=lambda r: r[0])[:rep["orb_candidates"]]:
        files = [report.parent / "frames" / Path(old["video"]["file"]).stem / k["frame"] for k in old["keyframes"]]
        frames = [cv2.imread(str(f)) for f in pick([f for f in files if f.exists()], 5)]
        if not frames:
            continue
        hits = sum(same_picture(m, rep) for m in best_matches(new, [prepare(f) for f in frames if f is not None]))
        if hits / len(new) >= rep["reuse_min_share"]:
            matches.append({"video": old["video"]["file"], "sha256": old["video"]["sha256"],
                            "matching_keyframes": f"{hits}/{len(new)}", "method": "local features (cropped or resized copy)"})
    return matches


def longest_blur_gap(log_rows):
    """Longest run of consecutive sampled frames dropped as blurry, in seconds of video."""
    best, start = 0.0, None
    for r in log_rows:
        t = float(r["time_sec"])
        if r["status"] == "dropped_blur":
            start = t if start is None else start
            best = max(best, t - start)
        else:
            start = None
    return round(best, 2)


def draw_evidence(frame, boxes, rows, label):
    out = frame.copy()
    for (x1, y1, x2, y2), row in zip(boxes, rows):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), ROW_COLOURS[row % len(ROW_COLOURS)], 2)
    for row in sorted(set(rows)):
        ys = [boxes[i][1] for i, r in enumerate(rows) if r == row]
        x = int(min(boxes[i][0] for i, r in enumerate(rows) if r == row))
        cv2.putText(out, f"R{row + 1}", (max(x - 34, 2), int(min(ys)) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 4)
        cv2.putText(out, f"R{row + 1}", (max(x - 34, 2), int(min(ys)) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    ROW_COLOURS[row % len(ROW_COLOURS)], 2)
    for colour, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(out, label, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, width)
    return out


def classify_cups(frame, boxes, cup_model, cup_i, threshold, device="cpu", min_side=40, aspect=(0.5, 1.8)):
    """Label detector boxes that the cup classifier is sure about as `nutricoco_cup` (adds `p_cup` to every box
    it looked at). Boxes under `min_side` px, covering half the frame, or with a height/width outside `aspect` (a cup
    is about as tall as wide: real cup boxes 0.56-1.74; false cups were slivers of cartons and cans, >= 2.1) are not
    judged. Returns the number of cups."""
    h, w = frame.shape[:2]
    crops, idx = [], []
    for i, b in enumerate(boxes):
        x0, y0, x1, y1 = b["xyxy"]
        if min(x1 - x0, y1 - y0) < min_side or (x1 - x0) * (y1 - y0) > 0.5 * w * h \
                or not aspect[0] <= (y1 - y0) / max(x1 - x0, 1e-6) <= aspect[1]:
            continue
        px, py = (x1 - x0) * 0.06, (y1 - y0) * 0.06
        crops.append(frame[max(0, int(y0 - py)):min(h, int(y1 + py)), max(0, int(x0 - px)):min(w, int(x1 + px))])
        idx.append(i)
    n = 0
    if crops:
        for i, r in zip(idx, cup_model.predict(crops, imgsz=128, device=device, verbose=False)):
            p = float(r.probs.data[cup_i])
            boxes[i]["p_cup"] = round(p, 3)
            if p >= threshold:
                boxes[i]["cls"] = "nutricoco_cup"
                n += 1
    return n


def holes(intervals, lo, hi):
    """Uncovered stretches of [lo, hi] given covered intervals."""
    out, x = [], lo
    for a, b in sorted(intervals):
        if a > x:
            out.append((x, a))
        x = max(x, b)
    return out


def frame_candidates(boxes, w, h, min_rel=0.5):
    """Holes between the products of each shelf: per shelf (shelf_rows) the union of the boxes' x-ranges; every hole
    at least `min_rel` x the shelf's median product width (and >= 12 px), as tall as the shelf (median top .. median
    bottom). Only between products: what lies beyond the first and last product is unknown (shelf end, next aisle).
    Returns [x1, y1, x2, y2, shelf_index]."""
    rows = shelf_rows(boxes)
    cands = []
    for s in sorted(set(rows)):
        bs = [b for b, r in zip(boxes, rows) if r == s]
        if len(bs) < 2:
            continue
        mw = statistics.median(b[2] - b[0] for b in bs)
        top = statistics.median(b[1] for b in bs)
        bot = statistics.median(b[3] for b in bs)
        lo, hi = min(b[0] for b in bs), max(b[2] for b in bs)
        for a, b in holes([(x[0], x[2]) for x in bs], lo, hi):
            if b - a >= max(min_rel * mw, 12):
                cands.append([round(a, 1), round(top, 1), round(b, 1), round(bot, 1), s])
    return cands


def gap_crop(img, box, pad_x=0.25, pad_y=0.1):
    """A hole with a little context on each side (the neighbours show that it is a shelf)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box[:4]
    px, py = max(6.0, (x2 - x1) * pad_x), (y2 - y1) * pad_y
    X1, Y1, X2, Y2 = int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(w, x2 + px)), int(min(h, y2 + py))
    if X2 - X1 < 8 or Y2 - Y1 < 8:
        return None
    return img[Y1:Y2, X1:X2]


def gap_shape_ok(box, aspect_min=0.5, min_h=40):
    """Flat strips (height/width < 0.5) were shelf-height mistakes over stacked bags or rows of dark bottles, and
    holes under 40 px high are too small to judge; real gaps passed this in 41/45 train and 7/8 test cases."""
    x1, y1, x2, y2 = box[:4]
    return y2 - y1 >= min_h and (y2 - y1) / max(x2 - x1, 1e-6) >= aspect_min


def find_gaps(frame, boxes, gap_model, gap_i, threshold, device="cpu", aspect_min=0.5, min_h=40):
    """Possible empty shelf space in one keyframe: holes between detected products that pass the shape rule and that
    the empty-gap classifier is sure about. Returns [{"xyxy", "shelf", "p_empty"}]."""
    h, w = frame.shape[:2]
    cands = [c for c in frame_candidates(boxes, w, h) if gap_shape_ok(c, aspect_min, min_h)]
    crops = [(c, gap_crop(frame, c)) for c in cands]
    crops = [(c, x) for c, x in crops if x is not None]
    out = []
    if crops:
        for (c, _), r in zip(crops, gap_model.predict([x for _, x in crops], imgsz=128, device=device,
                                                      verbose=False)):
            p = float(r.probs.data[gap_i])
            if p >= threshold:
                out.append({"xyxy": c[:4], "shelf": c[4] + 1, "p_empty": round(p, 3)})
    return out


def gap_findings(keyframes, max_dt=1.0):
    """Keyframes with possible gaps less than `max_dt` s apart are one finding (the same hole filmed while panning);
    the keyframe with the surest gap is its evidence."""
    events = []
    for k in keyframes:
        if not k.get("empty_gaps"):
            continue
        if events and k["time_sec"] - events[-1]["last"] <= max_dt:
            events[-1]["last"] = k["time_sec"]
            events[-1]["kfs"].append(k)
        else:
            events.append({"last": k["time_sec"], "kfs": [k]})
    out = []
    for e in events:
        best = max(e["kfs"], key=lambda k: max(g["p_empty"] for g in k["empty_gaps"]))
        g = max(best["empty_gaps"], key=lambda g: g["p_empty"])
        out.append({"time_sec": best["time_sec"], "keyframe": best["frame"], "shelf": g["shelf"], "xyxy": g["xyxy"],
                    "p_empty": g["p_empty"], "keyframes_seen": len(e["kfs"]),
                    "from_sec": e["kfs"][0]["time_sec"], "to_sec": e["last"]})
    return out


def audit(video, weights, full, device="cpu", reports_dir=REPORTS):
    from ultralytics import YOLO

    start = time.perf_counter()
    video = Path(video)
    det, rep = full["detection"], full["report"]
    out_dir = Path(reports_dir) / video.stem
    (out_dir / "evidence").mkdir(parents=True, exist_ok=True)

    stats = extract_video(video, full["extraction"], out_root=out_dir / "frames")
    frame_dir = out_dir / "frames" / video.stem
    log_rows = list(csv.DictReader(open(frame_dir / "frames_log.csv", encoding="utf-8")))

    model = YOLO(weights)
    cup_model, cup_i = None, None
    cw = det.get("cup_classifier")
    if cw and (ROOT / cw).exists():  # second stage: which products are NutriCoco cups
        cup_model = YOLO(str(ROOT / cw))
        cup_i = [k for k, v in cup_model.names.items() if v == "nutricoco_cup"][0]
    gap_model, gap_i = None, None
    gw = det.get("gap_classifier")
    if gw and (ROOT / gw).exists():  # out-of-stock: is a hole between products really empty shelf?
        gap_model = YOLO(str(ROOT / gw))
        gap_i = [k for k, v in gap_model.names.items() if v == "empty_gap"][0]
    keyframes, kept_frames = [], []
    for r in (r for r in log_rows if r["status"] == "kept"):
        frame = cv2.imread(str(frame_dir / r["file"]))
        kept_frames.append(frame)
        res = model.predict(frame, imgsz=full["sku110k"]["img_size"], conf=det["count_conf"],
                            max_det=det["max_det"], device=device, verbose=False)[0]
        boxes = [tuple(round(v, 1) for v in b) for b in res.boxes.xyxy.tolist()]
        rows = shelf_rows(boxes)
        t = float(r["time_sec"])
        evidence = f"evidence/{Path(r['file']).stem}.jpg"
        cv2.imwrite(str(out_dir / evidence),
                    draw_evidence(frame, boxes, rows, f"t={t:.1f}s  products: {len(boxes)}"),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        keyframes.append({
            "time_sec": t, "frame": r["file"], "evidence": evidence, "phash": str(phash(frame)),
            "products": len(boxes),
            "products_per_shelf": [rows.count(i) for i in range(max(rows) + 1)] if rows else [],
            "boxes": [{"xyxy": b, "conf": round(c, 3), "shelf": row + 1, "cls": model.names[int(k)]}
                      for b, c, row, k in zip(boxes, res.boxes.conf.tolist(), rows, res.boxes.cls.tolist())],
        })
        if cup_model is not None and boxes:
            n = classify_cups(frame, keyframes[-1]["boxes"], cup_model, cup_i, det.get("cup_threshold", 0.8), device,
                              det.get("cup_min_side", 40), tuple(det.get("cup_aspect", (0.5, 1.8))))
            keyframes[-1]["nutricoco_cups"] = n
        if gap_model is not None and len(boxes) >= 2:
            keyframes[-1]["empty_gaps"] = find_gaps(frame, boxes, gap_model, gap_i, det.get("gap_threshold", 0.8),
                                                    device, det.get("gap_aspect_min", 0.5), det.get("gap_min_h", 40))

    gaps = gap_findings(keyframes) if gap_model is not None else []
    for i, g in enumerate(gaps):  # evidence: the keyframe with the hole marked
        k = next(k for k in keyframes if k["frame"] == g["keyframe"])
        img = cv2.imread(str(out_dir / k["evidence"]))
        x1, y1, x2, y2 = (int(v) for v in g["xyxy"])
        for colour, width in (((255, 255, 255), 6), ((0, 0, 255), 3)):
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, width)
        cv2.putText(img, f"empty? {g['p_empty']:.2f}", (x1, max(y1 - 8, 50)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255), 2)
        g["evidence"] = f"evidence/gap_{i + 1}.jpg"
        cv2.imwrite(str(out_dir / g["evidence"]), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if gap_model is not None:
        out_of_stock = {"status": "measured", "possible_gaps": len(gaps), "findings": gaps,
                        "method": "holes between detected products, shape rule, empty-gap classifier "
                                  f"(p >= {det.get('gap_threshold', 0.8)})",
                        "note": "possible empty shelf space: a person checks each evidence image before any action. "
                                "Only spaces BETWEEN products are checked (not shelf ends or whole empty shelves)."}
    else:
        out_of_stock = {"status": "pending", "reason": "no empty-gap classifier (detection.gap_classifier)"}

    counts = [k["products"] for k in keyframes]
    reuse = reuse_check(video.name, [k["phash"] for k in keyframes], reports_dir,
                        rep["reuse_hash_distance"], rep["reuse_min_share"])
    if not reuse:  # the quick pHash check found nothing: look for cropped or resized copies
        reuse = reuse_check_local(video.name, [k["phash"] for k in keyframes], kept_frames, reports_dir, rep)
    blur_gap = longest_blur_gap(log_rows)
    flags = []
    if reuse:
        flags.append({"check": "reused_footage", "severity": "critical",
                      "detail": f"keyframes match an earlier audit of {reuse[0]['video']}"})
    if blur_gap > rep["max_blur_gap_sec"]:
        flags.append({"check": "coverage", "severity": "warning",
                      "detail": f"{blur_gap} s of the video is blurred in one stretch"})
    if not keyframes:
        flags.append({"check": "coverage", "severity": "critical", "detail": "no usable keyframe"})
    elif min(counts) == 0:
        flags.append({"check": "coverage", "severity": "warning",
                      "detail": f"{counts.count(0)} keyframe(s) show no products (floor, ceiling or too close)"})

    report = {
        "report_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "video": {"file": video.name, "sha256": sha256(video), "bytes": video.stat().st_size,
                  "modified_utc": datetime.fromtimestamp(video.stat().st_mtime, timezone.utc)
                  .isoformat(timespec="seconds"), **video_info(video)},
        "pipeline": {"detector": str(weights),
                     "classes": list(model.names.values()) + (["nutricoco_cup"] if cup_model is not None else []),
                     "cup_classifier": cw if cup_model is not None else None,
                     "gap_classifier": gw if gap_model is not None else None, "count_conf": det["count_conf"],
                     "extraction": full["extraction"], "device": device},
        "integrity": {"reuse_matches": reuse, "longest_blur_gap_sec": blur_gap, "flags": flags,
                      "verdict": "re-audit" if any(f["severity"] == "critical" for f in flags)
                      else "review" if flags else "ok"},
        "summary": {"sampled_frames": stats["sampled"], "keyframes": len(keyframes),
                    "dropped_blur": stats["dropped_blur"], "dropped_duplicate": stats["dropped_duplicate"],
                    "products_per_keyframe": {"median": statistics.median(counts) if counts else 0,
                                              "max": max(counts, default=0)},
                    "shelves_median": statistics.median([len(k["products_per_shelf"]) for k in keyframes])
                    if keyframes else 0},
        "kpis": {
            "out_of_stock": out_of_stock,
            "share_of_shelf": {"status": "pending", "reason": "needs a brand per product crop (VLM on GPU)"},
            "paid_placement": {"status": "pending", "reason": "needs brand per crop and the shop contract"},
            "price_tags": {"status": "pending", "reason": "needs a price-tag class or OCR"},
        },
        "keyframes": keyframes,
        "processing_sec": round(time.perf_counter() - start, 1),
    }
    (out_dir / "audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report, out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", nargs="+", required=True)
    ap.add_argument("--weights", help="default: detection.weights in the config")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    full = yaml.safe_load(open(args.config, encoding="utf-8"))
    for v in args.video:
        report, out_dir = audit(v, args.weights or ROOT / full["detection"]["weights"], full, args.device)
        s, i = report["summary"], report["integrity"]
        print(f"{Path(v).name}: {s['keyframes']} keyframes, median {s['products_per_keyframe']['median']} products, "
              f"{s['shelves_median']} shelves, verdict {i['verdict']} {[f['check'] for f in i['flags']]} "
              f"({report['processing_sec']} s) -> {out_dir / 'audit.json'}")


if __name__ == "__main__":
    main()
