"""Demo shop at North South University (Bashundhara) for showing the full rider flow on campus.

Adds (once) the shop "NSU Campus Store (demo)" with a geofence that covers the campus, an agreement (cups on the
front of shelf 2) and, for the given day, a delivery stop for one rider, so the demo can show:
log in -> start tracking -> automatic check-in at NSU -> record a live video -> upload -> audit -> deliver.

    python scripts/add_nsu_demo.py                 # today (Bangladesh time), rider 1 (Rahim Uddin)
    python scripts/add_nsu_demo.py --staff 2 --day 2026-12-14
    python scripts/add_nsu_demo.py --radius 200    # bigger circle if phone GPS is poor indoors

Run it while the server is stopped or running (same SQLite file). Safe to run again: the shop and agreement are
added only once; a stop is added only if the rider has none at NSU that day.
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.server.business import Business  # noqa: E402
from src.server.db import DB  # noqa: E402

NAME = "NSU Campus Store (demo)"
LAT, LON = 23.8152, 90.4257  # North South University, Plot 15 Block B, Bashundhara (Wikipedia)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--staff", type=int, default=1, help="rider who gets the NSU stop (default 1)")
    ap.add_argument("--day", help="YYYY-MM-DD, default today in Bangladesh time")
    ap.add_argument("--radius", type=float, default=150, help="geofence radius in metres (default 150: the campus)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    db_path = ROOT / cfg["server"]["database"]
    db = DB(str(db_path), cfg["tracking"])
    biz = Business(db, cfg["business"])

    row = db.q("SELECT id FROM shops WHERE name=?", (NAME,))
    if row:
        shop_id = row[0]["id"]
        db.x("UPDATE shops SET lat=?, lon=?, radius_m=?, active=1 WHERE id=?", (LAT, LON, args.radius, shop_id))
        print(f"shop exists: #{shop_id}, radius set to {args.radius:.0f} m")
    else:
        shop_id = db.add_shop(NAME, LAT, LON, area="Bashundhara", channel="retail", radius_m=args.radius, sample=True)
        print(f"shop added: #{shop_id} {NAME} at {LAT}, {LON}, radius {args.radius:.0f} m")
    if not db.agreement(shop_id):
        db.set_agreement(shop_id, 12, shelf=2, zone="front", note="demo agreement for the NSU campus demo", by="demo")
        print("agreement: 12 cups, front of shelf 2")

    day = args.day or db.today()
    staff = db.q("SELECT name FROM staff WHERE id=?", (args.staff,))
    if not staff:
        sys.exit(f"no staff member {args.staff}")
    if db.q("SELECT id FROM stops WHERE day=? AND staff_id=? AND shop_id=?", (day, args.staff, shop_id)):
        print(f"stop exists for {staff[0]['name']} on {day}")
    else:
        cup = db.q("SELECT id FROM products WHERE unit='cup' AND active=1 ORDER BY id LIMIT 1")
        box = db.q("SELECT id FROM products WHERE unit='box' AND active=1 ORDER BY id LIMIT 1")
        items = [{"product_id": cup[0]["id"], "qty": 12}] + ([{"product_id": box[0]["id"], "qty": 1}] if box else [])
        biz.add_stop(day, args.staff, shop_id, items, note="NSU demo", by="demo")
        print(f"stop added: {staff[0]['name']} on {day}: 12 cups" + (" + 1 box" if box else ""))
    capture_m = args.radius * cfg["tracking"]["checkout_factor"]
    print(f"check-in inside {args.radius:.0f} m; recording allowed within {capture_m:.0f} m of {LAT}, {LON}")


if __name__ == "__main__":
    main()
