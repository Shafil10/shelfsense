"""Team check of the empty-gap labels (out-of-stock training and test data), which Claude judged from small crops.

  page   data/labels_review/gap_check/index.html: one tile per hand-judged hole (red box, with the shelf around it),
         Claude's verdict, and buttons Gap / Not a gap / Can't tell. Order: Claude's "gap" first (they teach and test
         the classifier, so they matter most), then "can't tell", then "not a gap". Choices stay in the browser;
         "Download results" saves gap_check_<name>.csv.
  apply  python scripts/make_gap_check.py apply <gap_check_<name>.csv>: the checker's answer replaces Claude's verdict
         (data/labels_review/gaps*/verdicts.json, old files kept as verdicts_before_check.json) and every answer is
         logged in data/labels_review/gap_check/check_log.csv. Then rebuild and retrain:
           python -m src.detection.gap_classifier crops
           python -m src.detection.gap_classifier train --gpu --degrade
           python -m src.detection.gap_classifier eval

Keys on the page: G = gap, N = not a gap, S = can't tell, arrows = previous / next tile.

Usage (project root, venv active):
  python scripts/make_gap_check.py page
  start data\\labels_review\\gap_check\\index.html
"""
import argparse
import csv
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.detection.gap_classifier import reviewed  # noqa: E402

LR = ROOT / "data/labels_review"
OUT = LR / "gap_check"
SETS = {"lab": LR / "gaps", "mined": LR / "gaps_mined"}
ORDER = {"gap": 0, "skip": 1, "no": 2}


def tile(img, box, tw=420, th=340):
    """The hole (red box) with the shelf around it, scaled up so small holes can be judged."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cw, ch = x2 - x1, y2 - y1
    X1, Y1 = int(max(0, x1 - max(cw, 80))), int(max(0, y1 - 0.8 * ch))
    X2, Y2 = int(min(w, x2 + max(cw, 80))), int(min(h, y2 + 0.8 * ch))
    crop = img[Y1:Y2, X1:X2].copy()
    s = min(tw / crop.shape[1], th / crop.shape[0])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(crop, (int((x1 - X1) * s), int((y1 - Y1) * s)), (int((x2 - X1) * s), int((y2 - Y1) * s)), (0, 0, 255), 2)
    out = np.full((th, tw, 3), 30, np.uint8)
    out[:crop.shape[0], :crop.shape[1]] = crop
    return out


def step_page(a):
    (OUT / "tiles").mkdir(parents=True, exist_ok=True)
    items = []
    for x in reviewed():
        if x["verdict"] not in ORDER:
            continue
        img = cv2.imread(str(x["img"]))
        if img is None:
            continue
        key = f"{x['src']}_{x['id']}"
        cv2.imwrite(str(OUT / "tiles" / f"{key}.jpg"), tile(img, x["box"]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        items.append({"key": key, "claude": x["verdict"], "split": x["split"], "video": x["video"],
                      "frame": x["frame"], "src": f"tiles/{key}.jpg"})
    items.sort(key=lambda i: (ORDER[i["claude"]], i["video"], i["key"]))
    (OUT / "index.html").write_text(TEMPLATE.replace("__DATA__", json.dumps(items)), encoding="utf-8")
    n = {v: sum(i["claude"] == v for i in items) for v in ORDER}
    print(f"{len(items)} tiles (Claude: {n['gap']} gap, {n['skip']} can't tell, {n['no']} not a gap) -> {OUT / 'index.html'}")


def step_apply(a):
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    verdicts = {}
    for k, d in SETS.items():
        verdicts[k] = json.loads((d / "verdicts.json").read_text(encoding="utf-8-sig"))
        backup = d / "verdicts_before_check.json"
        if not backup.exists():
            shutil.copy2(d / "verdicts.json", backup)
    changed = 0
    log = OUT / "check_log.csv"
    new_log = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["date", "checked_by", "key", "claude", "checker", "note"])
        for r in rows:
            ans = r.get("answer", "")
            if ans not in ORDER:
                continue
            src, cid = r["key"].rsplit("_", 1)
            old = verdicts[src].get(cid)
            if old != ans:
                verdicts[src][cid] = ans
                changed += 1
            w.writerow([date.today().isoformat(), r.get("checked_by", ""), r["key"], old, ans, r.get("note", "")])
    for k, d in SETS.items():
        (d / "verdicts.json").write_text(json.dumps(verdicts[k], indent=0), encoding="utf-8")
    agree = sum(r.get("answer") == r.get("claude") for r in rows if r.get("answer") in ORDER)
    done = sum(r.get("answer") in ORDER for r in rows)
    print(f"{done} answers, {agree} agree with Claude, {changed} verdicts changed -> retrain (see the top of this file)")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ShelfSense: empty-gap label check</title>
<style>
 body{margin:0;font:14px system-ui,sans-serif;background:#1d2024;color:#e8e8e8}
 header{position:sticky;top:0;z-index:2;background:#24282d;border-bottom:1px solid #333;padding:10px 14px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
 header input{padding:6px 8px;border-radius:6px;border:1px solid #555;background:#1d2024;color:inherit}
 button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid #555;background:#2b3036;color:inherit;cursor:pointer}
 .help{padding:10px 14px;color:#aab;max-width:1100px;line-height:1.5}
 h2{margin:18px 14px 6px;font-size:15px}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(430px,1fr));gap:12px;padding:0 14px 14px}
 .t{background:#262a2f;border:2px solid #333;border-radius:10px;padding:6px;display:flex;flex-direction:column;gap:6px}
 .t.cur{border-color:#4ea1ff} .t img{width:100%;border-radius:6px;display:block}
 .t .row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;font-size:12px;color:#aab}
 .t .row b{color:#e8e8e8} .t input{flex:1;min-width:120px;padding:5px;border-radius:6px;border:1px solid #444;background:#1d2024;color:inherit}
 .on-gap{background:#1f7a4a!important;border-color:#2fbf72!important} .on-no{background:#7a2b33!important;border-color:#d0505e!important}
 .on-skip{background:#5c5320!important;border-color:#c9b23a!important}
 .diff{outline:2px dashed #ffb84d}
</style></head><body>
<header><b>Empty-gap check</b><label>Your name <input id="who" placeholder="e.g. Sadid"></label>
<span id="prog"></span><span style="flex:1"></span><button id="dl">Download results</button></header>
<div class="help">Each picture shows a space between two products (red box). Is the shelf <b>really empty</b> there (a product is
missing: you see the shelf floor, the back wall, pegboard or the dark inside of the shelf)? Not a gap: a product (also a dark
or blurred one), a price tag, a divider or pillar, the next aisle, the shelf edge. If you cannot decide from the picture, choose
<b>Can't tell</b> (it is then left out of training and testing). Claude's answer is shown; please judge for yourself.
Keys: <b>G</b> gap, <b>N</b> not a gap, <b>S</b> can't tell, arrows move. Your answers stay in this browser until you download them.
The first section (Claude said "gap") matters most.</div>
<div id="list"></div>
<script>
const DATA = __DATA__;
const KEY = "gapcheck_v1", st = JSON.parse(localStorage.getItem(KEY) || "{}");
const who = document.getElementById("who"); who.value = localStorage.getItem(KEY + "_who") || "";
who.oninput = () => localStorage.setItem(KEY + "_who", who.value);
const NAMES = { gap: "Gap", no: "Not a gap", skip: "Can't tell" }, SECT = { gap: 'Claude said "gap"', skip: 'Claude said "can\'t tell"', no: 'Claude said "not a gap"' };
let cur = 0;
function save() { localStorage.setItem(KEY, JSON.stringify(st)); prog(); }
function prog() {
  const done = DATA.filter(d => st[d.key]?.a).length, agree = DATA.filter(d => st[d.key]?.a === d.claude).length;
  document.getElementById("prog").textContent = done + " of " + DATA.length + " checked · " + agree + " agree with Claude";
}
function draw() {
  let html = "", last = null;
  DATA.forEach((d, i) => {
    if (d.claude !== last) { if (last) html += "</div>"; html += "<h2>" + SECT[d.claude] + " (" + DATA.filter(x => x.claude === d.claude).length + ")</h2><div class=grid>"; last = d.claude; }
    const a = st[d.key]?.a;
    html += '<div class="t' + (i === cur ? " cur" : "") + (a && a !== d.claude ? " diff" : "") + '" id="t' + i + '"><img loading="lazy" src="' + d.src + '">' +
      '<div class="row"><b>' + d.key + "</b> " + d.video.replace("VID-", "") + " · " + d.split + " · Claude: " + NAMES[d.claude] + "</div>" +
      '<div class="row">' + ["gap", "no", "skip"].map(k => '<button data-i="' + i + '" data-a="' + k + '" class="' + (a === k ? "on-" + k : "") + '">' + NAMES[k] + "</button>").join("") +
      '<input data-n="' + i + '" placeholder="note (optional)" value="' + (st[d.key]?.n || "").replace(/"/g, "&quot;") + '"></div></div>';
  });
  document.getElementById("list").innerHTML = html + "</div>"; prog();
}
function setA(i, a) {
  const d = DATA[i]; st[d.key] = { ...(st[d.key] || {}), a }; save();
  const el = document.getElementById("t" + i);
  el.querySelectorAll("button").forEach(b => b.className = b.dataset.a === a ? "on-" + a : "");
  el.classList.toggle("diff", a !== d.claude);
  go(i + 1);
}
function go(i) {
  if (i < 0 || i >= DATA.length) return;
  document.getElementById("t" + cur)?.classList.remove("cur"); cur = i;
  const el = document.getElementById("t" + cur); el.classList.add("cur"); el.scrollIntoView({ block: "center", behavior: "smooth" });
}
document.addEventListener("click", e => { const b = e.target.closest("button[data-a]"); if (b) { cur = +b.dataset.i; setA(cur, b.dataset.a); } });
document.addEventListener("input", e => { if (e.target.dataset.n) { const d = DATA[+e.target.dataset.n]; st[d.key] = { ...(st[d.key] || {}), n: e.target.value }; save(); } });
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const k = e.key.toLowerCase();
  if (k === "g") setA(cur, "gap"); else if (k === "n") setA(cur, "no"); else if (k === "s") setA(cur, "skip");
  else if (e.key === "ArrowRight" || e.key === "ArrowDown") { e.preventDefault(); go(cur + 1); }
  else if (e.key === "ArrowLeft" || e.key === "ArrowUp") { e.preventDefault(); go(cur - 1); }
});
document.getElementById("dl").onclick = () => {
  if (!who.value.trim()) { alert("Please enter your name first."); return who.focus(); }
  const q = s => '"' + String(s ?? "").replace(/"/g, '""') + '"';
  const csv = "key,claude,answer,note,checked_by\n" + DATA.map(d => [d.key, d.claude, st[d.key]?.a || "", st[d.key]?.n || "", who.value.trim()].map(q).join(",")).join("\n");
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  a.download = "gap_check_" + who.value.trim().replace(/\W+/g, "_") + ".csv"; a.click();
};
draw();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["page", "apply"])
    ap.add_argument("csv", nargs="?", help="apply: the downloaded gap_check_<name>.csv")
    a = ap.parse_args()
    if a.step == "apply" and not a.csv:
        ap.error("apply needs the CSV file")
    {"page": step_page, "apply": step_apply}[a.step](a)


if __name__ == "__main__":
    main()
