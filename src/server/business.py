"""NutriCoco's distribution records (requirements 1, 2, 4, 7, 8), next to the tracking data in the same SQLite file.

The flow of goods, each step a record with who, when and how many:
  production (cups made at the factory)
    -> dispatch (goods loaded on a rider's motorcycle at the factory)
      -> delivery at a shop (delivered quantity; returned quantity + reason, e.g. expired or leaking)
Orders that deliveries can answer:
  - Pandamart purchase orders (POs): Pandamart checks its stock and sends a PO; deliveries against the PO show
    over- or under-delivery per product.
  - reseller orders: wholesale customers (resellers / distributors) order directly in the app with their own PIN.
Stock follows from the records: factory = made - dispatched; a rider's motorcycle today = dispatched - delivered;
returned goods come back to the factory as "returned" (not sellable). Shops are customers with a channel:
retail, supermarket, pandamart or reseller ("wholesale" = resellers, everything else is retail).
"""
from datetime import datetime, timedelta, timezone

from src.server.db import iso

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL, unit TEXT DEFAULT 'cup', price_wholesale REAL, price_retail REAL,
  price_pandamart REAL, active INTEGER DEFAULT 1, sample INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS production (
  id INTEGER PRIMARY KEY, t TEXT NOT NULL, product_id INTEGER NOT NULL REFERENCES products(id), qty INTEGER NOT NULL,
  note TEXT, created_by TEXT);
CREATE TABLE IF NOT EXISTS dispatches (
  id INTEGER PRIMARY KEY, t TEXT NOT NULL, staff_id INTEGER NOT NULL REFERENCES staff(id), note TEXT, created_by TEXT);
CREATE TABLE IF NOT EXISTS dispatch_items (
  dispatch_id INTEGER NOT NULL REFERENCES dispatches(id), product_id INTEGER NOT NULL REFERENCES products(id), qty INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS purchase_orders (
  id INTEGER PRIMARY KEY, number TEXT NOT NULL, shop_id INTEGER NOT NULL REFERENCES shops(id), po_date TEXT NOT NULL,
  due_date TEXT, status TEXT DEFAULT 'open', note TEXT, created_by TEXT);
CREATE TABLE IF NOT EXISTS po_items (
  po_id INTEGER NOT NULL REFERENCES purchase_orders(id), product_id INTEGER NOT NULL REFERENCES products(id), qty INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS orders (
  id INTEGER PRIMARY KEY, shop_id INTEGER NOT NULL REFERENCES shops(id), t TEXT NOT NULL, wanted_date TEXT,
  status TEXT DEFAULT 'new', note TEXT, placed_by TEXT);
CREATE TABLE IF NOT EXISTS order_items (
  order_id INTEGER NOT NULL REFERENCES orders(id), product_id INTEGER NOT NULL REFERENCES products(id), qty INTEGER NOT NULL,
  unit_price REAL);
CREATE TABLE IF NOT EXISTS deliveries (
  id INTEGER PRIMARY KEY, t TEXT NOT NULL, staff_id INTEGER REFERENCES staff(id), shop_id INTEGER NOT NULL REFERENCES shops(id),
  visit_id INTEGER, po_id INTEGER REFERENCES purchase_orders(id), order_id INTEGER REFERENCES orders(id), note TEXT);
CREATE TABLE IF NOT EXISTS delivery_items (
  delivery_id INTEGER NOT NULL REFERENCES deliveries(id), product_id INTEGER NOT NULL REFERENCES products(id),
  delivered INTEGER DEFAULT 0, returned INTEGER DEFAULT 0, return_reason TEXT, stock_found INTEGER);
CREATE TABLE IF NOT EXISTS stops (
  id INTEGER PRIMARY KEY, day TEXT NOT NULL, staff_id INTEGER NOT NULL REFERENCES staff(id), seq INTEGER NOT NULL,
  shop_id INTEGER NOT NULL REFERENCES shops(id), po_id INTEGER REFERENCES purchase_orders(id), order_id INTEGER REFERENCES orders(id),
  status TEXT DEFAULT 'pending', note TEXT, skip_reason TEXT, delivery_id INTEGER REFERENCES deliveries(id), done_t TEXT,
  created_by TEXT, created_t TEXT);
CREATE INDEX IF NOT EXISTS stops_day ON stops(day, staff_id);
CREATE TABLE IF NOT EXISTS stop_items (
  stop_id INTEGER NOT NULL REFERENCES stops(id), product_id INTEGER NOT NULL REFERENCES products(id), qty INTEGER NOT NULL);
"""
SKIP_REASONS = ("shop_closed", "refused", "no_stock_left", "no_time", "other")
RETURN_REASONS = ("expired", "damaged", "not_chilled", "unsold", "wrong_product", "other")
ORDER_STATUS = ("new", "confirmed", "dispatched", "delivered", "cancelled")
WHOLESALE = ("reseller",)


def now():
    return iso(datetime.now(timezone.utc))


def add_units(dicts):
    """{"cup": 2} + {"cup": 3, "box": 1} -> {"cup": 5, "box": 1}"""
    out = {}
    for d in dicts:
        for k, v in d.items():
            if v:
                out[k] = out.get(k, 0) + v
    return out


class Business:
    def __init__(self, db, cfg):
        """db: src.server.db.DB (same connection); cfg: the 'business' section of configs/config.yaml."""
        self.db, self.cfg, self.q, self.x = db, cfg, db.q, db.x
        with db.lock, db.con:
            db.con.executescript(SCHEMA)
            cols = [r[1] for r in db.con.execute("PRAGMA table_info(delivery_items)")]
            if "stock_found" not in cols:  # databases made before 2026-12-13
                db.con.execute("ALTER TABLE delivery_items ADD COLUMN stock_found INTEGER")

    def _items(self, items, field="qty", allow_zero=False):
        """[(product_id, qty), ...] with checked numbers; at least one line."""
        out = []
        for it in items or []:
            pid, qty = int(it["product_id"]), int(it.get(field) or 0)
            if qty < 0:
                raise ValueError("quantities cannot be negative")
            if qty == 0 and not allow_zero:
                continue
            if not self.q("SELECT id FROM products WHERE id=?", (pid,)):
                raise KeyError(f"unknown product {pid}")
            out.append((pid, qty))
        if not out:
            raise ValueError("add at least one product with a quantity")
        return out

    def units(self, pairs):
        """Totals per unit, never mixed: [(product_id, qty), ...] -> {"cup": 120, "box": 3} (zeros left out).
        Cups and boxes are different things for NutriCoco (user, 2026-12-13), so no total adds them together."""
        unit = {p["id"]: p["unit"] or "piece" for p in self.products(all_=True)}
        out = {}
        for pid, qty in pairs:
            if qty:
                out[unit.get(pid, "piece")] = out.get(unit.get(pid, "piece"), 0) + qty
        return out

    # ---------- products and production ----------
    def products(self, all_=False):
        return self.q("SELECT * FROM products" + ("" if all_ else " WHERE active=1") + " ORDER BY id")

    def add_product(self, name, unit="cup", price_wholesale=None, price_retail=None, price_pandamart=None, sample=False):
        return self.x("INSERT INTO products (name, unit, price_wholesale, price_retail, price_pandamart, sample) VALUES (?,?,?,?,?,?)",
                      (name, unit, price_wholesale, price_retail, price_pandamart, int(sample)))

    def update_product(self, pid, **fields):
        allowed = {k: v for k, v in fields.items() if k in ("name", "unit", "price_wholesale", "price_retail", "price_pandamart", "active")}
        for k, v in allowed.items():
            self.x(f"UPDATE products SET {k}=? WHERE id=?", (v, pid))  # k is from the fixed list above

    def add_production(self, product_id, qty, note="", by="", t=None):
        (pid, qty), = self._items([{"product_id": product_id, "qty": qty}])
        return self.x("INSERT INTO production (t, product_id, qty, note, created_by) VALUES (?,?,?,?,?)", (t or now(), pid, qty, note, by))

    # ---------- dispatch from the factory to a rider ----------
    def add_dispatch(self, staff_id, items, note="", by="", t=None):
        if not self.q("SELECT id FROM staff WHERE id=?", (staff_id,)):
            raise KeyError(f"unknown staff {staff_id}")
        lines = self._items(items)
        did = self.x("INSERT INTO dispatches (t, staff_id, note, created_by) VALUES (?,?,?,?)", (t or now(), staff_id, note, by))
        for pid, qty in lines:
            self.x("INSERT INTO dispatch_items (dispatch_id, product_id, qty) VALUES (?,?,?)", (did, pid, qty))
        return did

    def dispatches(self, day=None):
        sql, args = "SELECT d.*, s.name AS staff FROM dispatches d JOIN staff s ON s.id=d.staff_id", []
        if day:
            sql += " WHERE d.t>=? AND d.t<?"
            args += self.db.day_range(day)
        rows = self.q(sql + " ORDER BY d.t DESC, d.id DESC", args)
        for r in rows:
            r["items"] = self.q("SELECT di.product_id, p.name, di.qty FROM dispatch_items di JOIN products p ON p.id=di.product_id "
                                "WHERE di.dispatch_id=?", (r["id"],))
        return rows

    # ---------- deliveries (and returns) at shops ----------
    def add_delivery(self, shop_id, items, staff_id=None, po_id=None, order_id=None, note="", t=None):
        if not self.db.shop(shop_id):
            raise KeyError(f"unknown shop {shop_id}")
        lines = []
        for it in items or []:
            pid, delivered, returned = int(it["product_id"]), int(it.get("delivered") or 0), int(it.get("returned") or 0)
            found = it.get("stock_found")
            found = int(found) if found not in (None, "") else None  # counted in the shop before delivering
            if delivered < 0 or returned < 0 or (found is not None and found < 0):
                raise ValueError("quantities cannot be negative")
            if found is not None and returned > found:
                raise ValueError("cannot take back more than was found in the shop")
            if not delivered and not returned and found is None:
                continue
            reason = it.get("return_reason") if returned else None
            if returned and reason not in RETURN_REASONS:
                raise ValueError(f"choose a return reason: {', '.join(RETURN_REASONS)}")
            if not self.q("SELECT id FROM products WHERE id=?", (pid,)):
                raise KeyError(f"unknown product {pid}")
            lines.append((pid, delivered, returned, reason, found))
        if not lines:
            raise ValueError("add at least one product delivered or returned")
        for ref, table in ((po_id, "purchase_orders"), (order_id, "orders")):
            if ref is not None and not self.q(f"SELECT id FROM {table} WHERE id=? AND shop_id=?", (ref, shop_id)):
                raise KeyError(f"{table[:-1].replace('_', ' ')} {ref} is not for this shop")
        visit = self.db.open_visit(staff_id) if staff_id else None
        t = t or now()
        did = self.x("INSERT INTO deliveries (t, staff_id, shop_id, visit_id, po_id, order_id, note) VALUES (?,?,?,?,?,?,?)",
                     (t, staff_id, shop_id, visit["id"] if visit and visit["shop_id"] == shop_id else None, po_id, order_id, note))
        for pid, delivered, returned, reason, found in lines:
            self.x("INSERT INTO delivery_items (delivery_id, product_id, delivered, returned, return_reason, stock_found) VALUES (?,?,?,?,?,?)",
                   (did, pid, delivered, returned, reason, found))
        if order_id is not None:
            self.set_order_status(order_id, "delivered")
        return did

    def deliveries(self, day=None, shop_id=None, staff_id=None):
        sql = ("SELECT d.*, s.name AS shop, s.channel, st.name AS staff FROM deliveries d JOIN shops s ON s.id=d.shop_id "
               "LEFT JOIN staff st ON st.id=d.staff_id WHERE 1=1")
        args = []
        if day:
            sql += " AND d.t>=? AND d.t<?"
            args += self.db.day_range(day)
        for col, val in (("d.shop_id", shop_id), ("d.staff_id", staff_id)):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        rows = self.q(sql + " ORDER BY d.t DESC, d.id DESC", args)
        for r in rows:
            r["items"] = self.q("SELECT di.product_id, p.name, di.delivered, di.returned, di.return_reason, di.stock_found FROM delivery_items di "
                                "JOIN products p ON p.id=di.product_id WHERE di.delivery_id=?", (r["id"],))
            for i in r["items"]:  # stock in the shop right after this delivery (only when the rider counted)
                i["stock_after"] = i["stock_found"] + i["delivered"] - i["returned"] if i["stock_found"] is not None else None
        return rows

    # ---------- Pandamart purchase orders ----------
    def add_po(self, number, shop_id, items, po_date=None, due_date=None, note="", by=""):
        shop = self.db.shop(shop_id)
        if not shop:
            raise KeyError(f"unknown shop {shop_id}")
        lines = self._items(items)
        pid = self.x("INSERT INTO purchase_orders (number, shop_id, po_date, due_date, note, created_by) VALUES (?,?,?,?,?,?)",
                     (str(number).strip() or "?", shop_id, po_date or self.db.today(), due_date, note, by))
        for prod, qty in lines:
            self.x("INSERT INTO po_items (po_id, product_id, qty) VALUES (?,?,?)", (pid, prod, qty))
        return pid

    def pos(self, status=None):
        sql, args = "SELECT po.*, s.name AS shop FROM purchase_orders po JOIN shops s ON s.id=po.shop_id", []
        if status:
            sql += " WHERE po.status=?"
            args.append(status)
        rows = self.q(sql + " ORDER BY po.po_date DESC, po.id DESC", args)
        for r in rows:
            r["items"] = self.compare_po(r["id"])
            r["result"] = ("not delivered" if all(i["delivered"] == 0 for i in r["items"])
                           else "over-delivered" if any(i["difference"] > 0 for i in r["items"])
                           else "under-delivered" if any(i["difference"] < 0 for i in r["items"]) else "complete")
        return rows

    def compare_po(self, po_id):
        """Ordered vs delivered vs returned per product for one PO (difference > 0 = over-delivered)."""
        rows = self.q("""SELECT p.id AS product_id, p.name, COALESCE(pi.qty, 0) AS ordered,
                COALESCE((SELECT SUM(di.delivered) FROM delivery_items di JOIN deliveries d ON d.id=di.delivery_id
                          WHERE d.po_id=? AND di.product_id=p.id), 0) AS delivered,
                COALESCE((SELECT SUM(di.returned) FROM delivery_items di JOIN deliveries d ON d.id=di.delivery_id
                          WHERE d.po_id=? AND di.product_id=p.id), 0) AS returned
            FROM products p LEFT JOIN po_items pi ON pi.product_id=p.id AND pi.po_id=?
            WHERE pi.po_id IS NOT NULL OR p.id IN (SELECT di.product_id FROM delivery_items di JOIN deliveries d
                                                   ON d.id=di.delivery_id WHERE d.po_id=?)""", (po_id,) * 4)
        for r in rows:
            r["difference"] = r["delivered"] - r["ordered"]
        return rows

    def close_po(self, po_id, status="closed"):
        if status not in ("open", "closed"):
            raise ValueError("status must be open or closed")
        self.x("UPDATE purchase_orders SET status=? WHERE id=?", (status, po_id))

    # ---------- reseller (wholesale) orders ----------
    def add_order(self, shop_id, items, wanted_date=None, note="", by=""):
        shop = self.db.shop(shop_id)
        if not shop:
            raise KeyError(f"unknown customer {shop_id}")
        lines = self._items(items)
        col = "price_wholesale" if shop["channel"] in WHOLESALE else "price_pandamart" if shop["channel"] == "pandamart" else "price_retail"
        oid = self.x("INSERT INTO orders (shop_id, t, wanted_date, note, placed_by) VALUES (?,?,?,?,?)",
                     (shop_id, now(), wanted_date, note, by))
        for pid, qty in lines:
            price = self.q(f"SELECT {col} AS p FROM products WHERE id=?", (pid,))[0]["p"]  # col is one of three fixed names
            self.x("INSERT INTO order_items (order_id, product_id, qty, unit_price) VALUES (?,?,?,?)", (oid, pid, qty, price))
        return oid

    def orders(self, shop_id=None, status=None):
        sql, args = "SELECT o.*, s.name AS shop, s.channel FROM orders o JOIN shops s ON s.id=o.shop_id WHERE 1=1", []
        for col, val in (("o.shop_id", shop_id), ("o.status", status)):
            if val is not None:
                sql += f" AND {col}=?"
                args.append(val)
        rows = self.q(sql + " ORDER BY o.t DESC", args)
        for r in rows:
            r["items"] = self.q("SELECT oi.product_id, p.name, oi.qty, oi.unit_price FROM order_items oi JOIN products p ON p.id=oi.product_id "
                                "WHERE oi.order_id=?", (r["id"],))
            r["total_tk"] = round(sum(i["qty"] * (i["unit_price"] or 0) for i in r["items"]), 2)
        return rows

    def set_order_status(self, order_id, status):
        if status not in ORDER_STATUS:
            raise ValueError(f"status must be one of {', '.join(ORDER_STATUS)}")
        if not self.q("SELECT id FROM orders WHERE id=?", (order_id,)):
            raise KeyError(f"unknown order {order_id}")
        self.x("UPDATE orders SET status=? WHERE id=?", (status, order_id))

    # ---------- the day's delivery plan (requirement from the rider interview, 2026-12-10) ----------
    # The office lists each rider's stops for a day (shop, products, how many, optionally for a PO or an order);
    # the rider marks each stop delivered (= a delivery record with the real quantities) or not delivered (reason);
    # the office sees done vs remaining per rider.
    def add_stop(self, day, staff_id, shop_id, items, po_id=None, order_id=None, note="", by=""):
        if not self.q("SELECT id FROM staff WHERE id=?", (staff_id,)):
            raise KeyError(f"unknown staff {staff_id}")
        if not self.db.shop(shop_id):
            raise KeyError(f"unknown shop {shop_id}")
        lines = self._items(items)
        for ref, table in ((po_id, "purchase_orders"), (order_id, "orders")):
            if ref is not None and not self.q(f"SELECT id FROM {table} WHERE id=? AND shop_id=?", (ref, shop_id)):
                raise KeyError(f"{table[:-1].replace('_', ' ')} {ref} is not for this shop")
        seq = self.q("SELECT COALESCE(MAX(seq), 0) + 1 AS n FROM stops WHERE day=? AND staff_id=?", (day, staff_id))[0]["n"]
        sid = self.x("INSERT INTO stops (day, staff_id, seq, shop_id, po_id, order_id, note, created_by, created_t) "
                     "VALUES (?,?,?,?,?,?,?,?,?)", (day, staff_id, seq, shop_id, po_id, order_id, note, by, now()))
        for pid, qty in lines:
            self.x("INSERT INTO stop_items (stop_id, product_id, qty) VALUES (?,?,?)", (sid, pid, qty))
        return sid

    def _stop(self, stop_id, staff_id=None):
        rows = self.q("SELECT * FROM stops WHERE id=?", (stop_id,))
        if not rows or (staff_id is not None and rows[0]["staff_id"] != staff_id):
            raise KeyError(f"unknown stop {stop_id}")
        return rows[0]

    def plan(self, day, staff_id=None):
        """Per rider: the stops in order with planned and delivered quantities, and the totals per unit (planned,
        delivered, left)."""
        riders = []
        for s in self.db.staff():
            if staff_id is not None and s["id"] != staff_id:
                continue
            stops = self.q("""SELECT st.*, sh.name AS shop, sh.lat, sh.lon, sh.area, sh.channel, po.number AS po_number
                FROM stops st JOIN shops sh ON sh.id=st.shop_id LEFT JOIN purchase_orders po ON po.id=st.po_id
                WHERE st.day=? AND st.staff_id=? ORDER BY st.seq, st.id""", (day, s["id"]))
            if not stops and staff_id is None:
                continue
            for st in stops:
                st["items"] = self.q("""SELECT si.product_id, p.name, p.unit, si.qty,
                      COALESCE((SELECT SUM(di.delivered) FROM delivery_items di WHERE di.delivery_id=? AND di.product_id=si.product_id), 0) AS delivered,
                      COALESCE((SELECT SUM(di.returned) FROM delivery_items di WHERE di.delivery_id=? AND di.product_id=si.product_id), 0) AS returned
                    FROM stop_items si JOIN products p ON p.id=si.product_id WHERE si.stop_id=?""",
                                     (st["delivery_id"], st["delivery_id"], st["id"]))
                st["shop_stock"] = {x["product_id"]: x for x in self.shop_stock(st["shop_id"])}  # last count, for the rider
            n = {k: sum(st["status"] == k for st in stops) for k in ("pending", "done", "skipped")}
            riders.append({"staff_id": s["id"], "name": s["name"], "day": day, "stops": stops, **n,
                           "planned": self.units((i["product_id"], i["qty"]) for st in stops for i in st["items"]),
                           "delivered": self.units((i["product_id"], i["delivered"]) for st in stops for i in st["items"]),
                           "left": self.units((i["product_id"], i["qty"]) for st in stops if st["status"] == "pending" for i in st["items"])})
        return riders

    def complete_stop(self, stop_id, items=None, staff_id=None, note="", t=None):
        """Delivered: records a delivery with the real quantities (default: as planned). Sent twice (offline retry)
        -> the first delivery stands."""
        st = self._stop(stop_id, staff_id)
        if st["status"] == "done":
            return st["delivery_id"]
        if st["status"] != "pending":
            raise ValueError("this stop was marked not delivered")
        if items is None:
            items = [{"product_id": i["product_id"], "delivered": i["qty"]}
                     for i in self.q("SELECT product_id, qty FROM stop_items WHERE stop_id=?", (stop_id,))]
        t = t or now()
        did = self.add_delivery(st["shop_id"], items, st["staff_id"], st["po_id"], st["order_id"], note or st["note"] or "", t)
        self.x("UPDATE stops SET status='done', delivery_id=?, done_t=? WHERE id=?", (did, t, stop_id))
        self.db.event(t, "delivered", st["staff_id"], st["shop_id"])
        return did

    def skip_stop(self, stop_id, reason, staff_id=None, note="", t=None):
        st = self._stop(stop_id, staff_id)
        if reason not in SKIP_REASONS:
            raise ValueError(f"choose a reason: {', '.join(SKIP_REASONS)}")
        if st["status"] == "done":
            raise ValueError("this stop is already delivered")
        t = t or now()
        self.x("UPDATE stops SET status='skipped', skip_reason=?, note=COALESCE(NULLIF(?, ''), note), done_t=? WHERE id=?",
               (reason, note, t, stop_id))
        if st["status"] == "pending":
            self.db.event(t, "not_delivered", st["staff_id"], st["shop_id"])

    def reopen_stop(self, stop_id):
        """Office: a stop marked not delivered goes back on the list (e.g. the rider will try again later)."""
        if self._stop(stop_id)["status"] == "skipped":
            self.x("UPDATE stops SET status='pending', skip_reason=NULL, done_t=NULL WHERE id=?", (stop_id,))

    def delete_stop(self, stop_id):
        if self._stop(stop_id)["status"] == "done":
            raise ValueError("a delivered stop cannot be removed (its delivery is recorded)")
        self.x("DELETE FROM stop_items WHERE stop_id=?", (stop_id,))
        self.x("DELETE FROM stops WHERE id=?", (stop_id,))

    def move_stop(self, stop_id, step):
        """Swap with the previous (step -1) or next (+1) stop of the same rider and day."""
        st = self._stop(stop_id)
        other = self.q(f"SELECT id, seq FROM stops WHERE day=? AND staff_id=? AND seq {'<' if step < 0 else '>'} ? "
                       f"ORDER BY seq {'DESC' if step < 0 else 'ASC'} LIMIT 1", (st["day"], st["staff_id"], st["seq"]))
        if other:
            self.x("UPDATE stops SET seq=? WHERE id=?", (other[0]["seq"], stop_id))
            self.x("UPDATE stops SET seq=? WHERE id=?", (st["seq"], other[0]["id"]))

    def plan_suggestions(self):
        """What still has to go out and is not on anyone's list: open Pandamart POs (ordered - delivered - planned on
        pending stops) and reseller orders that are new / confirmed / dispatched and on no pending or done stop."""
        out = []
        for po in self.pos("open"):
            planned = {r["product_id"]: r["n"] for r in self.q(
                "SELECT si.product_id, SUM(si.qty) AS n FROM stop_items si JOIN stops st ON st.id=si.stop_id "
                "WHERE st.po_id=? AND st.status='pending' GROUP BY si.product_id", (po["id"],))}
            items = [{"product_id": i["product_id"], "name": i["name"],
                      "qty": i["ordered"] - i["delivered"] - planned.get(i["product_id"], 0)} for i in po["items"]]
            items = [i for i in items if i["qty"] > 0]
            if items:
                out.append({"shop_id": po["shop_id"], "shop": po["shop"], "po_id": po["id"], "order_id": None,
                            "label": f"Pandamart PO {po['number']}", "items": items})
        for o in self.orders():
            if o["status"] not in ("new", "confirmed", "dispatched"):
                continue
            if self.q("SELECT id FROM stops WHERE order_id=? AND status IN ('pending', 'done')", (o["id"],)):
                continue
            out.append({"shop_id": o["shop_id"], "shop": o["shop"], "po_id": None, "order_id": o["id"],
                        "label": f"Order #{o['id']} ({o['status']})",
                        "items": [{"product_id": i["product_id"], "name": i["name"], "qty": i["qty"]} for i in o["items"]]})
        return out

    # ---------- per outlet (requirements from NutriCoco's delivery worker, 2026-12-13) ----------
    def shop_stock(self, shop_id):
        """Stock left in the shop ("remaining stock" = stock in the retailer's shop, NutriCoco 2026-12-13), per product.
        The rider counts what is in the shop before delivering, so after that delivery the shop has
        counted + delivered - taken back. Sales after it are unknown until the next count; deliveries after the last
        count that were not counted are shown separately (`since`). From two counts in a row the shop's sales in
        between follow: stock after the earlier visit + uncounted deliveries since - what the next count found."""
        out = []
        for p in self.products():
            rows = self.q("""SELECT d.id, d.t, st.name AS staff, di.stock_found, di.delivered, di.returned FROM delivery_items di
                JOIN deliveries d ON d.id=di.delivery_id LEFT JOIN staff st ON st.id=d.staff_id
                WHERE d.shop_id=? AND di.product_id=? ORDER BY d.t, d.id""", (shop_id, p["id"]))
            counted = [i for i, r in enumerate(rows) if r["stock_found"] is not None]
            if not counted:
                continue
            k = counted[-1]
            r = rows[k]
            after = r["stock_found"] + r["delivered"] - r["returned"]
            since = sum(x["delivered"] - x["returned"] for x in rows[k + 1:])
            item = {"product_id": p["id"], "name": p["name"], "unit": p["unit"], "counted": r["stock_found"],
                    "delivered": r["delivered"], "returned": r["returned"], "after": after, "t": r["t"], "staff": r["staff"],
                    "since": since, "ran_out": r["stock_found"] == 0, "sold": None, "sold_from": None}
            if len(counted) > 1:
                j = counted[-2]
                q = rows[j]
                between = sum(x["delivered"] - x["returned"] for x in rows[j + 1:k])
                item["sold"] = q["stock_found"] + q["delivered"] - q["returned"] + between - r["stock_found"]
                item["sold_from"] = q["t"]  # sold between this earlier count and the last one (negative = a miscount)
            out.append(item)
        return out

    def outlets(self, day=None):
        """One row per outlet: orders received that day, open orders with what is still to deliver, the riders on
        that day's list for it, what was delivered that day and by whom, the last delivery and the shop's stock."""
        day = day or self.db.today()
        start, end = self.db.day_range(day)
        pos, orders = self.pos(), self.orders()
        rows = []
        for s in self.db.shops():
            sp = [p for p in pos if p["shop_id"] == s["id"]]
            so = [o for o in orders if o["shop_id"] == s["id"]]
            u = self.units
            received = [{"kind": "po", "ref": p["number"], "qty": u((i["product_id"], i["ordered"]) for i in p["items"])}
                        for p in sp if p["po_date"] == day] + \
                       [{"kind": "order", "ref": f"#{o['id']}", "qty": u((i["product_id"], i["qty"]) for i in o["items"])}
                        for o in so if start <= o["t"] < end]
            open_ = []
            for p in sp:
                if p["status"] == "open" and p["result"] != "complete":
                    open_.append({"kind": "po", "ref": p["number"],
                                  "ordered": u((i["product_id"], i["ordered"]) for i in p["items"]),
                                  "delivered": u((i["product_id"], i["delivered"]) for i in p["items"]),
                                  "remaining": u((i["product_id"], max(0, i["ordered"] - i["delivered"])) for i in p["items"])})
            for o in so:
                if o["status"] in ("new", "confirmed", "dispatched"):
                    q = u((i["product_id"], i["qty"]) for i in o["items"])
                    open_.append({"kind": "order", "ref": f"#{o['id']}", "status": o["status"], "ordered": q, "delivered": {}, "remaining": q})
            stops = self.q("SELECT st.id, st.status, sf.name AS staff FROM stops st JOIN staff sf ON sf.id=st.staff_id "
                           "WHERE st.day=? AND st.shop_id=? ORDER BY st.seq", (day, s["id"]))
            for x in stops:
                x["qty"] = u((r["product_id"], r["qty"]) for r in self.q("SELECT product_id, qty FROM stop_items WHERE stop_id=?", (x["id"],)))
            dels = self.deliveries(day, s["id"])
            last = self.deliveries(shop_id=s["id"])[:1]
            rows.append({
                "shop_id": s["id"], "shop": s["name"], "area": s["area"], "channel": s["channel"],
                "orders_received": len(received), "ordered": add_units(r["qty"] for r in received), "received": received,
                "open_orders": open_, "remaining_to_deliver": add_units(o["remaining"] for o in open_),
                "assigned": [{"staff": x["staff"], "status": x["status"], "qty": x["qty"]} for x in stops],
                "delivered_today": u((i["product_id"], i["delivered"]) for d in dels for i in d["items"]),
                "delivered_by": sorted({d["staff"] for d in dels if d["staff"]}),
                "last_delivery": {"t": last[0]["t"], "staff": last[0]["staff"],
                                  "qty": u((i["product_id"], i["delivered"]) for i in last[0]["items"])} if last else None,
                "stock": self.shop_stock(s["id"]),
            })
        return rows

    # ---------- stock and restock alerts ----------
    def stock(self, day=None):
        """Factory stock, today's stock on each rider's motorcycle, and returns (by reason)."""
        day = day or self.db.today()
        start, end = self.db.day_range(day)
        factory = self.q("""SELECT p.id AS product_id, p.name,
              COALESCE((SELECT SUM(qty) FROM production WHERE product_id=p.id), 0) AS made,
              COALESCE((SELECT SUM(qty) FROM dispatch_items WHERE product_id=p.id), 0) AS dispatched,
              COALESCE((SELECT SUM(di.delivered) FROM delivery_items di WHERE di.product_id=p.id), 0) AS delivered,
              COALESCE((SELECT SUM(di.returned) FROM delivery_items di WHERE di.product_id=p.id), 0) AS returned
            FROM products p WHERE p.active=1 ORDER BY p.id""")
        for f in factory:
            f["in_factory"] = f["made"] - f["dispatched"]
        riders = []
        for s in self.db.staff():
            lines = self.q("""SELECT p.id AS product_id, p.name,
                  COALESCE((SELECT SUM(di.qty) FROM dispatch_items di JOIN dispatches d ON d.id=di.dispatch_id
                            WHERE di.product_id=p.id AND d.staff_id=? AND d.t>=? AND d.t<?), 0) AS loaded,
                  COALESCE((SELECT SUM(di.delivered) FROM delivery_items di JOIN deliveries d ON d.id=di.delivery_id
                            WHERE di.product_id=p.id AND d.staff_id=? AND d.t>=? AND d.t<?), 0) AS delivered,
                  COALESCE((SELECT SUM(di.returned) FROM delivery_items di JOIN deliveries d ON d.id=di.delivery_id
                            WHERE di.product_id=p.id AND d.staff_id=? AND d.t>=? AND d.t<?), 0) AS picked_up
                FROM products p WHERE p.active=1 ORDER BY p.id""", (s["id"], start, end) * 3)
            for ln in lines:
                ln["on_bike"] = ln["loaded"] - ln["delivered"]
            if any(ln["loaded"] or ln["delivered"] or ln["picked_up"] for ln in lines):
                riders.append({"staff_id": s["id"], "name": s["name"], "items": lines})
        returns = self.q("""SELECT di.return_reason AS reason, p.name AS product, SUM(di.returned) AS qty FROM delivery_items di
              JOIN products p ON p.id=di.product_id WHERE di.returned>0 GROUP BY di.return_reason, p.name ORDER BY qty DESC""")
        return {"day": day, "factory": factory, "riders": riders, "returns": returns}

    def restock(self):
        """Shops that may need goods: open POs, reseller orders waiting, or no delivery for business.restock_days."""
        alerts, limit = [], self.cfg["restock_days"]
        cutoff = iso(datetime.now(timezone.utc) - timedelta(days=limit))
        for s in self.db.shops():
            last = self.q("SELECT MAX(t) AS t FROM deliveries WHERE shop_id=? AND id IN (SELECT delivery_id FROM delivery_items WHERE delivered>0)",
                          (s["id"],))[0]["t"]
            reasons = []
            open_pos = [p for p in self.pos("open") if p["shop_id"] == s["id"] and p["result"] != "complete"]
            if open_pos:
                reasons.append(f"Pandamart PO {', '.join(p['number'] for p in open_pos)} not fully delivered")
            waiting = [o for o in self.orders(s["id"]) if o["status"] in ("new", "confirmed")]
            if waiting:
                reasons.append(f"{len(waiting)} order(s) waiting")
            if s["channel"] != "reseller" and (last is None or last < cutoff):
                reasons.append("no delivery yet" if last is None else f"no delivery for more than {limit} days")
            if reasons:
                alerts.append({"shop_id": s["id"], "shop": s["name"], "channel": s["channel"], "last_delivery": last, "reasons": reasons})
        return alerts
