"""Real footage for the dashboard mockup: the video, its keyframes, the detector boxes and the real findings.

For each chosen video of OUR supermarket recordings:
  1. the real audit (src/report/audit.py -> data/reports/<video>/audit.json): integrity checks + boxes per keyframe
  2. 4 keyframes spread over the clip, brands read on them with OCR (src/report/footage_findings.py)
  3. real findings: integrity flags, and for branded drink shelves (owner below) products of another company
  4. app/mockup/img/: the MP4 (v/), the 4 keyframes as 405x720 JPEGs, photos.js (window.SS_PHOTOS)
scripts/build_mockup_site.py copies img/ next to the built page. Our footage: gitignored, share via Drive.

Usage (project root, venv active):  python scripts/make_dashboard_photos.py [--gpu]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import yaml

os.environ.setdefault("YOLO_AUTOINSTALL", "False")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "app" / "mockup" / "img"
VIDEO_DIRS = [ROOT / "Test_Videos_2", ROOT / "Test_Videos"]

# "shelf" = open supermarket shelves (NutriCoco-style shelf deals); "fridge" = branded drink shelves, with the
# company that owns the branded shelf (from the shelf's own signs) for the competitor check
VIDEOS = {
    "shelf": {"VID-20261114-WA0140": None, "VID-20261114-WA0127": None, "VID-20261114-WA0158": None,
              "VID-20261114-WA0121": None, "VID-20261114-WA0124": None, "VID-20261114-WA0143": None,
              "VID-20261114-WA0136": None, "VID-20261114-WA0166": None},
    "fridge": {"VID-20261114-WA0120": "Coca-Cola Bangladesh", "VID-20261114-WA0119": "Coca-Cola Bangladesh",
               "VID-20261114-WA0115": "Transcom Beverages (PepsiCo bottler)",
               "VID-20261114-WA0116": "Transcom Beverages (PepsiCo bottler)",
               "VID-20261114-WA0118": "Transcom Beverages (PepsiCo bottler)",
               "VID-20261114-WA0117": "Transcom Beverages (PepsiCo bottler)"},
}
PER_VIDEO = 4
SIZE = (405, 720)


def spread(kfs, n):
    if len(kfs) <= n:
        return kfs
    return [kfs[round(i * (len(kfs) - 1) / (n - 1))] for i in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true", help="OCR and detector on the GPU")
    args = ap.parse_args()
    from src.report.audit import audit
    from src.report.footage_findings import BrandReader, findings_for_audit

    full = yaml.safe_load(open(ROOT / "configs" / "config.yaml", encoding="utf-8"))
    weights = str(ROOT / full["detection"]["weights"])
    reader = BrandReader(gpu=args.gpu)
    (OUT / "v").mkdir(parents=True, exist_ok=True)
    data = {}
    for kind, videos in VIDEOS.items():
        data[kind] = []
        for v, owner in videos.items():
            src = next((d / f"{v}.mp4" for d in VIDEO_DIRS if (d / f"{v}.mp4").exists()), None)
            if src is None:
                print("skip (no video):", v)
                continue
            rep_path = ROOT / "data" / "reports" / v / "audit.json"
            if not rep_path.exists():
                audit(src, weights, full, device=0 if args.gpu else "cpu")
            a = json.loads(rep_path.read_text(encoding="utf-8"))
            frames_dir = rep_path.parent / "frames" / v
            chosen = spread(a["keyframes"], PER_VIDEO)
            times = {k["time_sec"] for k in chosen[1:3]}   # OCR costs 1-2 CPU min per keyframe: the 2 middle ones
            findings, brands = findings_for_audit(a, frames_dir, owner=owner, reader=reader, keyframe_times=times)
            w, h = a["video"]["width"], a["video"]["height"]
            frames = []
            for i, k in enumerate(chosen):
                img = cv2.imread(str(frames_dir / k["frame"]))
                name = f"{v.split('-')[-1]}_{i}.jpg"
                cv2.imwrite(str(OUT / name), cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 74])
                bl = brands.get(k["time_sec"], [None] * len(k["boxes"]))
                frames.append({"src": "img/" + name, "t": k["time_sec"],
                               "boxes": [[round(b["xyxy"][0] / w, 4), round(b["xyxy"][1] / h, 4),
                                          round((b["xyxy"][2] - b["xyxy"][0]) / w, 4),
                                          round((b["xyxy"][3] - b["xyxy"][1]) / h, 4), br or ""]
                                         for b, br in zip(k["boxes"], bl)]})
            shutil.copy2(src, OUT / "v" / src.name)
            seen = sorted({br for bl in brands.values() for br in bl if br})
            data[kind].append({"video": v, "mp4": f"img/v/{src.name}", "duration": a["video"]["duration_sec"],
                               "owner": owner, "verdict": a["integrity"]["verdict"], "frames": frames,
                               "findings": findings, "brands": seen,
                               "keyframes_total": len(a["keyframes"]), "sha256": a["video"]["sha256"]})
            print(kind, v, "brands:", seen, "| findings:", [f["type"] for f in findings])
    (OUT / "photos.js").write_text("window.SS_PHOTOS = " + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
                                   + ";\n", encoding="utf-8")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"-> {OUT} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
