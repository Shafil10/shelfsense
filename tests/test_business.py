"""Tests for src/server/business.py: production -> dispatch -> delivery, returns, Pandamart POs, reseller orders,
stock and restock alerts.

Run from the project root:  python -m pytest -v
"""
import pytest

from src.server.business import Business
from src.server.db import DB

TRACK = {"utc_offset_hours": 6, "geofence_radius_m": 80, "checkout_factor": 1.5, "min_visit_minutes": 2, "gps_max_accuracy_m": 50, "min_step_m": 10,
         "max_speed_kmh": 90, "fuel": {"km_per_litre": 40, "price_per_litre_tk": 130}}


@pytest.fixture
def b(tmp_path):
    db = DB(tmp_path / "t.db", TRACK)
    biz = Business(db, {"restock_days": 2})
    biz.cup = biz.add_product("Coco Fresh cup", "cup", price_wholesale=40, price_retail=50, price_pandamart=45)
    biz.box = biz.add_product("Coco Fresh carton", "box", price_wholesale=900, price_pandamart=1050)
    biz.shop = db.add_shop("Al-Madina Store", 23.8212, 90.3661, "Mirpur 11", "retail")
    biz.panda = db.add_shop("Pandamart Mirpur", 23.8102, 90.3700, "Mirpur 10", "pandamart")
    biz.reseller = db.add_shop("Mirpur Wholesale", 23.8150, 90.3620, "Mirpur 11", "reseller")
    biz.rahim = db.add_staff("Rahim")
    return biz


def test_goods_flow_and_stock(b):
    b.add_production(b.cup, 500)
    b.add_dispatch(b.rahim, [{"product_id": b.cup, "qty": 120}, {"product_id": b.box, "qty": 0}])   # a 0 line is skipped
    b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 40, "returned": 3, "return_reason": "expired"}], staff_id=b.rahim)
    s = b.stock()
    cup = next(f for f in s["factory"] if f["product_id"] == b.cup)
    assert (cup["made"], cup["dispatched"], cup["in_factory"], cup["delivered"], cup["returned"]) == (500, 120, 380, 40, 3)
    bike = s["riders"][0]["items"][0]
    assert (bike["loaded"], bike["delivered"], bike["on_bike"], bike["picked_up"]) == (120, 40, 80, 3)
    assert s["returns"] == [{"reason": "expired", "product": "Coco Fresh cup", "qty": 3}]
    assert b.deliveries(shop_id=b.shop)[0]["items"][0]["return_reason"] == "expired"


def test_bad_records_are_refused(b):
    with pytest.raises(ValueError):
        b.add_dispatch(b.rahim, [{"product_id": b.cup, "qty": 0}])                                # nothing loaded
    with pytest.raises(ValueError):
        b.add_dispatch(b.rahim, [{"product_id": b.cup, "qty": -5}])
    with pytest.raises(KeyError):
        b.add_dispatch(999, [{"product_id": b.cup, "qty": 5}])
    with pytest.raises(KeyError):
        b.add_production(999, 10)
    with pytest.raises(ValueError):                                                             # a return needs a reason
        b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 5, "returned": 2}])
    with pytest.raises(ValueError):
        b.add_delivery(b.shop, [{"product_id": b.cup, "returned": 2, "return_reason": "too hot"}])


def test_pandamart_po_over_and_under_delivery(b):
    po = b.add_po("PM-1001", b.panda, [{"product_id": b.cup, "qty": 100}, {"product_id": b.box, "qty": 2}])
    assert b.pos()[0]["result"] == "not delivered"
    b.add_delivery(b.panda, [{"product_id": b.cup, "delivered": 60}], po_id=po)
    b.add_delivery(b.panda, [{"product_id": b.cup, "delivered": 50, "returned": 4, "return_reason": "damaged"},
                             {"product_id": b.box, "delivered": 1}], po_id=po)
    items = {i["name"]: i for i in b.compare_po(po)}
    assert (items["Coco Fresh cup"]["ordered"], items["Coco Fresh cup"]["delivered"], items["Coco Fresh cup"]["difference"]) == (100, 110, 10)
    assert items["Coco Fresh cup"]["returned"] == 4 and items["Coco Fresh carton"]["difference"] == -1
    assert b.pos()[0]["result"] == "over-delivered"                                            # any line over counts
    po2 = b.add_po("PM-1002", b.panda, [{"product_id": b.cup, "qty": 30}])
    b.add_delivery(b.panda, [{"product_id": b.cup, "delivered": 30}], po_id=po2)
    assert {p["number"]: p["result"] for p in b.pos()}["PM-1002"] == "complete"
    with pytest.raises(KeyError):                                                               # a PO of another shop
        b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 1}], po_id=po2)
    b.close_po(po)
    assert [p["number"] for p in b.pos("open")] == ["PM-1002"]


def test_reseller_orders_use_wholesale_prices(b):
    oid = b.add_order(b.reseller, [{"product_id": b.cup, "qty": 200}, {"product_id": b.box, "qty": 3}], by="Mirpur Wholesale")
    o = b.orders(b.reseller)[0]
    assert o["id"] == oid and o["status"] == "new" and o["total_tk"] == 200 * 40 + 3 * 900
    b.set_order_status(oid, "confirmed")
    with pytest.raises(ValueError):
        b.set_order_status(oid, "lost")
    b.add_delivery(b.reseller, [{"product_id": b.cup, "delivered": 200}], order_id=oid)      # delivering closes the order
    assert b.orders(b.reseller)[0]["status"] == "delivered"
    pid = b.add_order(b.panda, [{"product_id": b.cup, "qty": 10}])
    assert b.orders(b.panda)[0]["items"][0]["unit_price"] == 45 and pid


def test_restock_alerts(b):
    alerts = {a["shop"]: a["reasons"] for a in b.restock()}
    assert alerts["Al-Madina Store"] == ["no delivery yet"] and "Mirpur Wholesale" not in alerts
    b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 10}])
    b.add_po("PM-7", b.panda, [{"product_id": b.cup, "qty": 50}])
    b.add_order(b.reseller, [{"product_id": b.cup, "qty": 5}])
    alerts = {a["shop"]: a["reasons"] for a in b.restock()}
    assert "Al-Madina Store" not in alerts
    assert alerts["Pandamart Mirpur"][0].startswith("Pandamart PO PM-7") and alerts["Mirpur Wholesale"] == ["1 order(s) waiting"]
    old = "2026-01-01T00:00:00+00:00"
    b.x("UPDATE deliveries SET t=?", (old,))
    assert {a["shop"]: a["reasons"] for a in b.restock()}["Al-Madina Store"] == ["no delivery for more than 2 days"]


def test_delivery_plan_done_skipped_and_remaining(b):
    day = b.db.today()
    po = b.add_po("PM-77", b.panda, [{"product_id": b.cup, "qty": 60}])
    s1 = b.add_stop(day, b.rahim, b.shop, [{"product_id": b.cup, "qty": 24}])
    s2 = b.add_stop(day, b.rahim, b.panda, [{"product_id": b.cup, "qty": 60}], po_id=po)
    s3 = b.add_stop(day, b.rahim, b.reseller, [{"product_id": b.box, "qty": 2}])
    p = b.plan(day)[0]
    assert [s["id"] for s in p["stops"]] == [s1, s2, s3] and p["pending"] == 3
    assert p["planned"] == p["left"] == {"cup": 84, "box": 2}          # cups and boxes are never added together
    # delivered as planned (no quantities sent), then the offline retry does not record it twice
    did = b.complete_stop(s1, staff_id=b.rahim)
    assert b.complete_stop(s1, staff_id=b.rahim) == did and len(b.deliveries(shop_id=b.shop)) == 1
    # fewer than planned, for the PO: the PO shows the shortfall
    b.complete_stop(s2, [{"product_id": b.cup, "delivered": 54, "returned": 2, "return_reason": "expired"}], staff_id=b.rahim)
    assert b.compare_po(po)[0]["difference"] == -6
    b.skip_stop(s3, "shop_closed", staff_id=b.rahim)
    p = b.plan(day)[0]
    assert (p["done"], p["skipped"], p["pending"], p["delivered"], p["left"]) == (2, 1, 0, {"cup": 78}, {})
    assert p["stops"][1]["items"][0]["delivered"] == 54 and p["stops"][1]["po_number"] == "PM-77"
    assert [e["kind"] for e in b.db.events_since()] == ["delivered", "delivered", "not_delivered"]
    b.reopen_stop(s3)
    assert b.plan(day)[0]["pending"] == 1


def test_plan_rules(b):
    day = b.db.today()
    other = b.db.add_staff("Karim")
    s1 = b.add_stop(day, b.rahim, b.shop, [{"product_id": b.cup, "qty": 10}])
    s2 = b.add_stop(day, b.rahim, b.panda, [{"product_id": b.cup, "qty": 10}])
    with pytest.raises(KeyError):
        b.complete_stop(s1, staff_id=other)            # not Karim's stop
    with pytest.raises(ValueError):
        b.skip_stop(s1, "because", staff_id=b.rahim)   # unknown reason
    with pytest.raises(KeyError):
        b.add_stop(day, b.rahim, b.shop, [{"product_id": b.cup, "qty": 5}], po_id=b.add_po("X", b.panda, [{"product_id": b.cup, "qty": 1}]))
    b.move_stop(s2, -1)
    assert [s["id"] for s in b.plan(day)[0]["stops"]] == [s2, s1]
    b.complete_stop(s1, staff_id=b.rahim)
    with pytest.raises(ValueError):
        b.delete_stop(s1)                               # delivered: stays on record
    b.delete_stop(s2)
    assert [s["id"] for s in b.plan(day, b.rahim)[0]["stops"]] == [s1]
    assert b.plan(day, other)[0]["stops"] == []        # a rider without stops gets an empty list


def test_plan_suggestions(b):
    day = b.db.today()
    po = b.add_po("PM-1", b.panda, [{"product_id": b.cup, "qty": 60}])
    o = b.add_order(b.reseller, [{"product_id": b.box, "qty": 3}])
    sug = b.plan_suggestions()
    assert [(x["po_id"], x["order_id"], x["items"][0]["qty"]) for x in sug] == [(po, None, 60), (None, o, 3)]
    b.add_stop(day, b.rahim, b.panda, [{"product_id": b.cup, "qty": 40}], po_id=po)   # 40 of 60 planned
    b.add_stop(day, b.rahim, b.reseller, [{"product_id": b.box, "qty": 3}], order_id=o)
    assert [(x["po_id"], x["items"][0]["qty"]) for x in b.plan_suggestions()] == [(po, 20)]


def test_shop_stock_after_counted_delivery(b):
    # rider counts 5 cups in the shop, delivers 20, takes 2 expired back -> 23 in the shop
    b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 20, "returned": 2, "return_reason": "expired", "stock_found": 5}], staff_id=b.rahim)
    st = b.shop_stock(b.shop)
    assert [(x["name"], x["counted"], x["after"], x["staff"]) for x in st] == [("Coco Fresh cup", 5, 23, "Rahim")]
    assert b.deliveries(shop_id=b.shop)[0]["items"][0]["stock_after"] == 23
    # a later delivery without a count does not invent a stock figure; the last counted one stays
    b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 10}], staff_id=b.rahim)
    assert b.shop_stock(b.shop)[0]["after"] == 23 and b.deliveries(shop_id=b.shop)[0]["items"][0]["stock_after"] is None
    # a stock check without delivering is allowed; taking back more than was found is not
    b.add_delivery(b.shop, [{"product_id": b.cup, "stock_found": 7}], staff_id=b.rahim)
    assert b.shop_stock(b.shop)[0]["after"] == 7
    with pytest.raises(ValueError):
        b.add_delivery(b.shop, [{"product_id": b.cup, "returned": 9, "return_reason": "expired", "stock_found": 3}])


def test_outlets_summary(b):
    day = b.db.today()
    karim = b.db.add_staff("Karim")
    po = b.add_po("PM-9", b.panda, [{"product_id": b.cup, "qty": 50}])
    b.add_order(b.reseller, [{"product_id": b.box, "qty": 4}])
    s1 = b.add_stop(day, b.rahim, b.panda, [{"product_id": b.cup, "qty": 30}], po_id=po)
    b.add_stop(day, karim, b.reseller, [{"product_id": b.box, "qty": 4}])
    b.complete_stop(s1, [{"product_id": b.cup, "delivered": 30, "stock_found": 4}])
    rows = {r["shop"]: r for r in b.outlets(day)}
    p = rows["Pandamart Mirpur"]
    assert (p["orders_received"], p["ordered"], p["remaining_to_deliver"], p["delivered_today"]) == (1, {"cup": 50}, {"cup": 20}, {"cup": 30})
    assert p["delivered_by"] == ["Rahim"] and p["assigned"] == [{"staff": "Rahim", "status": "done", "qty": {"cup": 30}}]
    assert p["stock"][0]["after"] == 34 and p["last_delivery"]["qty"] == {"cup": 30}
    r = rows["Mirpur Wholesale"]
    assert (r["orders_received"], r["remaining_to_deliver"], r["assigned"][0]["staff"], r["delivered_today"]) == (1, {"box": 4}, "Karim", {})
    assert rows["Al-Madina Store"]["orders_received"] == 0 and rows["Al-Madina Store"]["stock"] == []


def test_units_are_kept_apart(b):
    from src.server.business import add_units
    assert b.units([(b.cup, 24), (b.box, 2), (b.cup, 6), (b.box, 0)]) == {"cup": 30, "box": 2}
    assert add_units([{"cup": 2}, {"cup": 3, "box": 1}, {}]) == {"cup": 5, "box": 1}


def test_shop_sales_between_counts_and_ran_out(b):
    # visit 1: 5 found, 20 delivered -> 25 in the shop
    b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 20, "stock_found": 5}], staff_id=b.rahim)
    # an extra drop-off without a count: +6 (shown as "since", the stock figure is not guessed)
    b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 6}], staff_id=b.rahim)
    st = b.shop_stock(b.shop)[0]
    assert (st["after"], st["since"], st["sold"]) == (25, 6, None)
    # visit 2: shop is empty -> it sold 25 + 6 = 31 since visit 1, and ran out
    b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 24, "stock_found": 0}], staff_id=b.rahim)
    st = b.shop_stock(b.shop)[0]
    assert (st["counted"], st["after"], st["since"], st["sold"], st["ran_out"]) == (0, 24, 0, 31, True)
    # visit 3: 10 left, 2 taken back expired -> sold 24 - 10 = 14; 8 + 12 delivered = 20 now
    b.add_delivery(b.shop, [{"product_id": b.cup, "delivered": 12, "returned": 2, "return_reason": "expired", "stock_found": 10}], staff_id=b.rahim)
    st = b.shop_stock(b.shop)[0]
    assert (st["after"], st["sold"], st["ran_out"]) == (20, 14, False)
    # the rider's list shows the last count for that shop
    s1 = b.add_stop(b.db.today(), b.rahim, b.shop, [{"product_id": b.cup, "qty": 10}])
    assert b.plan(b.db.today())[0]["stops"][0]["shop_stock"][b.cup]["after"] == 20 and s1
