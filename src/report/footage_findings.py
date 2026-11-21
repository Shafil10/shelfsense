"""Findings an auditor can check on the footage itself: each one has a keyframe time and a box on that frame.

Works on an audit.json (src/report/audit.py) and the keyframe images, so everything shown comes from the video:
  1. integrity  the audit's own flags (re-used footage, blur gaps, missed shelves)
  2. brands     text read on the keyframe (EasyOCR, English+Bangla and English+Thai readers, upright and
                sideways) is given to the product box that holds it and snapped to configs/brand_catalogue.txt.
                OCR never named a wrong brand on the 67 readable test crops, so an OCR brand counts as seen.
  3. competitor with an expected owner (the shelf's paying company): a product whose OCR brand belongs to a
                different company (configs/brands_seen.csv) on that shelf.

Not included: empty space. A "wide gap between detected products" rule was tried (find_gaps) and checked by
eye on 12 random hits from the 115 real audits: almost all were products the detector had missed (bottles,
Pringles tubes, cereal boxes), not empty shelf. Accusing a shop of empty shelves from that would break
precision over recall, so empty space waits for the trained empty_gap class.

Usage: from src.report.footage_findings import findings_for_audit
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def brand_owners(path=ROOT / "configs" / "brands_seen.csv"):
    """{brand (lower case): company} for brands whose company is known."""
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r["company"].strip():
            out[r["brand"].strip().lower()] = r["company"].strip()
    return out


def find_gaps(boxes, shelves, min_ratio=1.0, frame_w=1.0):
    """boxes (x1, y1, x2, y2), shelves = shelf index per box -> [(shelf, gap box)] of wide gaps in a row."""
    gaps = []
    for sh in sorted(set(shelves)):
        row = sorted((b for b, s in zip(boxes, shelves) if s == sh), key=lambda b: b[0])
        if len(row) < 3:
            continue
        med_w = statistics.median(b[2] - b[0] for b in row)
        top = statistics.median(b[1] for b in row)
        bottom = statistics.median(b[3] for b in row)
        for a, b in zip(row, row[1:]):
            gap = b[0] - a[2]
            if gap > min_ratio * med_w and a[2] > 0.02 * frame_w and b[0] < 0.98 * frame_w:
                gaps.append((sh, (a[2], top, b[0], bottom), round(gap / med_w, 1)))
    return gaps


class BrandReader:
    """Whole-keyframe OCR (two readers, upright + sideways), texts handed to product boxes, snapped to brands."""

    def __init__(self, gpu=False):
        import easyocr
        from src.vlm.ocr_brands import MODEL_DIR, load_catalogue
        self.catalogue = load_catalogue()
        self.readers = [easyocr.Reader(langs, gpu=gpu, model_storage_directory=str(MODEL_DIR / "model"),
                                       user_network_directory=str(MODEL_DIR / "user_network"), verbose=False)
                        for langs in (["en", "bn"], ["en", "th"])]

    def __call__(self, img, boxes, min_conf=0.2):
        import cv2
        from src.vlm.ocr_brands import assign_texts, match_brand
        h = img.shape[0]
        texts = []
        for deg, rot in ((0, None), (90, cv2.ROTATE_90_CLOCKWISE)):
            im = img if rot is None else cv2.rotate(img, rot)
            for reader in self.readers:
                for quad, text, conf in reader.readtext(im):
                    if conf < min_conf:
                        continue
                    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
                    if deg == 90:
                        xs, ys = ys, [h - 1 - x for x in xs]
                    texts.append({"text": text, "conf": float(conf), "box": [min(xs), min(ys), max(xs), max(ys)]})
        per_box = assign_texts(texts, {i: b for i, b in enumerate(boxes)})
        out = []
        for i in range(len(boxes)):
            brand, score = match_brand(" ".join(t["text"] for t in per_box[i]), self.catalogue)
            out.append(brand)
        return out


def findings_for_audit(audit, frames_dir, owner=None, reader=None, keyframe_times=None):
    """audit: dict from audit.json; frames_dir: folder holding audit['keyframes'][i]['frame'].
    owner: the company paying for this shelf (competitor check); reader: BrandReader or None (no brands).
    keyframe_times: only these keyframes get OCR (it costs ~1 min per frame on a CPU). Returns
    (findings, per-keyframe brands)."""
    import cv2
    from src.report.audit import shelf_rows
    owners = brand_owners()
    findings = []
    for f in audit["integrity"]["flags"]:
        findings.append({"type": "integrity", "severity": f["severity"], "check": f["check"], "text": f["detail"],
                         "t": None, "box": None})
    w, h = audit["video"]["width"], audit["video"]["height"]
    brands_by_kf = {}
    for kf in audit["keyframes"]:
        boxes = [tuple(b["xyxy"]) for b in kf["boxes"]]
        shelves = shelf_rows(boxes)
        if reader is not None and (keyframe_times is None or kf["time_sec"] in keyframe_times):
            img = cv2.imread(str(Path(frames_dir) / kf["frame"]))
            brands = reader(img, boxes) if img is not None else [None] * len(boxes)
            brands_by_kf[kf["time_sec"]] = brands
            for b, br, sh in zip(boxes, brands, shelves):
                co = owners.get(br or "")
                if owner and br and co and co != owner:
                    findings.append({"type": "competitor", "severity": "critical", "t": kf["time_sec"],
                                     "shelf": sh + 1, "brand": br, "company": co,
                                     "box": [round(b[0] / w, 4), round(b[1] / h, 4), round((b[2] - b[0]) / w, 4),
                                             round((b[3] - b[1]) / h, 4)],
                                     "text": f"{br} ({co}) on a shelf paid for by {owner}"})
    return findings, brands_by_kf


if __name__ == "__main__":
    import sys
    a = json.load(open(sys.argv[1], encoding="utf-8"))
    fs, _ = findings_for_audit(a, Path(sys.argv[1]).parent / "frames" / Path(a["video"]["file"]).stem)
    print(json.dumps(fs[:20], indent=2))
