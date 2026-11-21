"""Copy the brand list in configs/brands_seen.csv into the OCR catalogue and the dashboard.

configs/brands_seen.csv = brands read on the shelves in OUR supermarket videos (one row per brand: English
name, Bangla spellings separated by ';', category, company, origin, videos it was seen in, ocr yes/no).
Company / origin left empty = not confirmed yet (to be filled by the team, never guessed). ocr=no keeps a
brand out of the OCR catalogue when its name is an ordinary word on packs (Pure, Life).

  1. configs/brand_catalogue.txt: brands that are missing get a line, and every Bangla spelling becomes an
     alias ("পেপসি = pepsi") so text read by the Bangla OCR reader snaps to the brand. Written between
     marker lines, so running the script again replaces the block instead of adding it twice.
  2. app/mockup/index.html: the list as `const BRANDS_SEEN = [...]` between markers; the Brand owners page
     shows it as a searchable table.

Usage (project root):  python scripts/sync_brands.py   then   python scripts/build_mockup_site.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "configs" / "brands_seen.csv"
CATALOGUE = ROOT / "configs" / "brand_catalogue.txt"
MOCKUP = ROOT / "app" / "mockup" / "index.html"
START, END = "# --- seen in our supermarket videos (configs/brands_seen.csv, scripts/sync_brands.py)", "# --- end of seen brands"
JS_START, JS_END = "/*BRANDS_SEEN_START*/", "/*BRANDS_SEEN_END*/"


def existing_spellings(text):
    names = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip().lower()
        if line:
            names.update(s.strip() for s in line.split("=", 1))
    return names


def main():
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    cat = CATALOGUE.read_text(encoding="utf-8")
    cat = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n?", "", cat, flags=re.S).rstrip() + "\n"
    have = existing_spellings(cat)
    lines = []
    for r in rows:
        if r.get("ocr", "yes").strip().lower() == "no":   # ordinary words on packs ("100% pure", "shelf life"):
            continue                                       # as catalogue names they would give false brand hits
        name = r["brand"].strip().lower()
        if name not in have:
            lines.append(name)
            have.add(name)
        for bn in filter(None, (s.strip() for s in r["bangla"].split(";"))):
            if bn.lower() not in have:
                lines.append(f"{bn} = {name}")
                have.add(bn.lower())
    CATALOGUE.write_text(cat + "\n" + START + "\n" + "\n".join(lines) + "\n" + END + "\n", encoding="utf-8")

    data = [{"b": r["brand"], "bn": r["bangla"], "cat": r["category"], "co": r["company"], "o": r["origin"],
             "v": r["seen_in"]} for r in rows]
    js = JS_START + "const BRANDS_SEEN = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";" + JS_END
    html = MOCKUP.read_text(encoding="utf-8")
    if JS_START in html:
        html = re.sub(re.escape(JS_START) + r".*?" + re.escape(JS_END), lambda m: js, html, flags=re.S)
    else:
        raise SystemExit(f"marker {JS_START} not found in {MOCKUP}")
    MOCKUP.write_text(html, encoding="utf-8", newline="\n")
    print(f"{len(rows)} brands: {len(lines)} new catalogue lines, dashboard list updated")


if __name__ == "__main__":
    main()
