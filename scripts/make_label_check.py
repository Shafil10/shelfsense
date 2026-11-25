"""Review page for the team check of the exported TEST labels (the accuracy evidence).

Writes data/labels_review/test_check/index.html: every test frame with its labelled boxes drawn on top
(numbered, product = green, empty_gap = orange), Claude's labelling note, and per frame
"OK" / "Needs fix" + a note. Choices are kept in the browser (localStorage); "Download results" saves
label_check_<name>.csv, which `scripts/label_review.py` can use to record who checked what.

Keys: left/right = previous/next frame, B = boxes on/off (to spot missed products), O = OK, F = needs fix.

Usage (project root, venv active):
  python scripts/make_label_check.py
  start data\\labels_review\\test_check\\index.html
"""
import csv
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "data" / "labels_review"
EX = REV / "export" / "test"
OUT = REV / "test_check"


def main():
    notes = {}
    log = REV / "review_log.csv"
    if log.exists():
        with open(log, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                notes[r["frame"]] = {k: r.get(k, "") for k in ("proposed", "dropped", "added", "checked_by", "note")}
    items = []
    for img in sorted((EX / "images").glob("*.jpg")):
        h, w = cv2.imread(str(img)).shape[:2]
        boxes = []
        lbl = EX / "labels" / f"{img.stem}.txt"
        for line in lbl.read_text().split("\n") if lbl.exists() else []:
            p = line.split()
            if len(p) == 5:
                c, x, y, bw, bh = int(p[0]), *map(float, p[1:])
                boxes.append([c, round(x - bw / 2, 5), round(y - bh / 2, 5), round(bw, 5), round(bh, 5)])
        items.append({"name": img.name, "src": f"../export/test/images/{img.name}", "w": w, "h": h,
                      "boxes": boxes, "info": notes.get(img.name, {})})
    OUT.mkdir(parents=True, exist_ok=True)
    html = TEMPLATE.replace("__DATA__", json.dumps(items))
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print(f"{len(items)} test frames, {sum(len(i['boxes']) for i in items)} boxes -> {OUT / 'index.html'}")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>ShelfSense: test label check</title>
<style>
 body{margin:0;font:14px system-ui,sans-serif;background:#1d2024;color:#e8e8e8;display:flex;height:100vh}
 #side{width:300px;overflow:auto;border-right:1px solid #333;flex:none}
 #side div{padding:6px 10px;cursor:pointer;border-bottom:1px solid #2a2d31;font-size:12px;display:flex;gap:6px}
 #side div.cur{background:#2f4a6b} #side span.st{width:18px;text-align:center}
 #main{flex:1;display:flex;flex-direction:column;min-width:0}
 #top{padding:8px 12px;border-bottom:1px solid #333;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
 #view{flex:1;display:flex;justify-content:center;align-items:center;overflow:hidden;padding:8px}
 #wrap{position:relative;height:100%} #wrap img{height:100%;display:block}
 #wrap svg{position:absolute;inset:0;width:100%;height:100%}
 #panel{width:330px;flex:none;border-left:1px solid #333;padding:12px;overflow:auto}
 button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid #555;background:#2c3036;color:#eee;cursor:pointer}
 button.ok.on{background:#2e7d32;border-color:#2e7d32} button.fix.on{background:#c62828;border-color:#c62828}
 textarea,input{width:100%;box-sizing:border-box;font:inherit;background:#15171a;color:#eee;border:1px solid #444;border-radius:6px;padding:6px}
 textarea{height:160px} .muted{color:#9aa} h3{margin:14px 0 6px;font-size:13px;text-transform:uppercase;color:#9aa}
</style></head><body>
<div id="side"></div>
<div id="main">
 <div id="top"><b id="title"></b><span class="muted" id="count"></span>
  <span style="flex:1"></span>
  <label><input type="checkbox" id="showb" checked style="width:auto"> boxes (B)</label>
  <label><input type="checkbox" id="shown" checked style="width:auto"> numbers</label>
  <button id="prev">&larr; Prev</button><button id="next">Next &rarr;</button></div>
 <div id="view"><div id="wrap"><img id="img"><svg id="svg" preserveAspectRatio="none"></svg></div></div>
</div>
<div id="panel">
 <h3>Your name</h3><input id="who" placeholder="e.g. Sadid">
 <h3>This frame</h3>
 <button class="ok" id="bok">OK (O)</button> <button class="fix" id="bfix">Needs fix (F)</button>
 <h3>What is wrong?</h3>
 <textarea id="note" placeholder="Use the box numbers, e.g.&#10;- box 12 is a price tag, remove&#10;- 3 cans on the right of box 30 not boxed&#10;- box 7 covers two products"></textarea>
 <h3>Labeller's note</h3><div id="info" class="muted"></div>
 <h3>Progress</h3><div id="prog"></div><br>
 <button id="dl">Download results (CSV)</button>
 <p class="muted">Check: every product facing has one box; no box on price tags, signs, shelf edges or
 background; one box per product (not two halves, not two products in one). Empty gaps are not labelled yet.</p>
</div>
<script>
const D=__DATA__; const KEY="shelfsense_testcheck";
let S=JSON.parse(localStorage.getItem(KEY)||'{"who":"","f":{}}'); let i=0;
const $=id=>document.getElementById(id); const save=()=>localStorage.setItem(KEY,JSON.stringify(S));
function side(){ $("side").innerHTML=D.map((d,k)=>{const s=(S.f[d.name]||{}).s;
  return `<div class="${k==i?'cur':''}" onclick="go(${k})"><span class="st">${s=='ok'?'&#10003;':s=='fix'?'&#10007;':'&middot;'}</span>${k+1}. ${d.name.replace('__frame_',' ').replace('.jpg','')}</div>`}).join("");
  const v=Object.values(S.f); $("prog").textContent=`${v.filter(x=>x.s=='ok').length} OK, ${v.filter(x=>x.s=='fix').length} need fix, ${D.length-v.filter(x=>x.s).length} not checked`; }
function draw(){ const d=D[i]; const svg=$("svg"); svg.setAttribute("viewBox",`0 0 ${d.w} ${d.h}`);
  if(!$("showb").checked){svg.innerHTML="";return}
  svg.innerHTML=d.boxes.map((b,k)=>{const [c,x,y,w,h]=b, col=c?'#ff9800':'#00e676';
   const X=x*d.w,Y=y*d.h; return `<rect x="${X}" y="${Y}" width="${w*d.w}" height="${h*d.h}" fill="none" stroke="${col}" stroke-width="2"/>`+
   ($("shown").checked?`<text x="${X+2}" y="${Y+13}" font-size="13" font-weight="700" fill="${col}" stroke="#000" stroke-width="3" paint-order="stroke">${k+1}</text>`:"")}).join(""); }
function go(k){ i=(k+D.length)%D.length; const d=D[i], f=S.f[d.name]||{};
  $("img").src=d.src; $("title").textContent=`${i+1}/${D.length}  ${d.name}`;
  $("count").textContent=`${d.boxes.length} boxes`; $("note").value=f.note||"";
  $("bok").classList.toggle("on",f.s=="ok"); $("bfix").classList.toggle("on",f.s=="fix");
  const n=d.info; $("info").textContent=n.note?`${n.note} (proposed ${n.proposed}, dropped ${n.dropped}, added ${n.added}, by ${n.checked_by})`:
   (n.checked_by?`proposed ${n.proposed}, dropped ${n.dropped}, added ${n.added}, by ${n.checked_by}`:"none");
  draw(); side(); }
function mark(s){ const d=D[i]; S.f[d.name]={...(S.f[d.name]||{}),s,t:new Date().toISOString()}; save(); go(i); }
$("who").value=S.who; $("who").oninput=e=>{S.who=e.target.value;save()};
$("note").oninput=e=>{const d=D[i];S.f[d.name]={...(S.f[d.name]||{}),note:e.target.value};save()};
$("bok").onclick=()=>mark("ok"); $("bfix").onclick=()=>mark("fix");
$("prev").onclick=()=>go(i-1); $("next").onclick=()=>go(i+1); $("showb").onchange=draw; $("shown").onchange=draw;
document.onkeydown=e=>{ if(e.target.tagName=="TEXTAREA"||e.target.tagName=="INPUT"&&e.target.type!="checkbox")return;
  if(e.key=="ArrowRight")go(i+1); else if(e.key=="ArrowLeft")go(i-1);
  else if(e.key=="b"||e.key=="B"){$("showb").checked=!$("showb").checked;draw()}
  else if(e.key=="o"||e.key=="O")mark("ok"); else if(e.key=="f"||e.key=="F")mark("fix"); };
$("dl").onclick=()=>{ if(!S.who){alert("Enter your name first");return}
  const q=s=>'"'+String(s||"").replace(/"/g,'""')+'"';
  const rows=[["frame","status","boxes","note","checked_by","time"]].concat(D.map(d=>{const f=S.f[d.name]||{};
   return [d.name,f.s||"",d.boxes.length,f.note,S.who,f.t]}));
  const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob([rows.map(r=>r.map(q).join(",")).join("\n")],{type:"text/csv"}));
  a.download=`label_check_${S.who.replace(/\W+/g,"_")}.csv`; a.click(); };
go(0);
</script></body></html>
"""

if __name__ == "__main__":
    main()
