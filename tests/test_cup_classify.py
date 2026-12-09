"""classify_cups: second-stage NutriCoco cup labelling of detector boxes (src/report/audit.py)."""
import numpy as np

from src.report.audit import classify_cups
from src.rules.agreement import check_agreement


class _Probs:
    def __init__(self, p):
        self.data = [1 - p, p]  # class 0 other, class 1 nutricoco_cup


class _Res:
    def __init__(self, p):
        self.probs = _Probs(p)


class FakeCupModel:
    """p(cup) = 0.95 for mostly-green crops, else 0.1."""

    def predict(self, crops, **kw):
        out = []
        for c in crops:
            b, g, r = c[..., 0].mean(), c[..., 1].mean(), c[..., 2].mean()
            out.append(_Res(0.95 if g > 1.5 * max(b, r, 1) else 0.1))
        return out


def frame_with(boxes_colours):
    f = np.zeros((1024, 576, 3), np.uint8)
    boxes = []
    for (x0, y0, x1, y1), col in boxes_colours:
        f[y0:y1, x0:x1] = col
        boxes.append({"xyxy": (x0, y0, x1, y1), "conf": 0.9, "shelf": 1, "cls": "product"})
    return f, boxes


def test_green_boxes_become_cups_and_others_stay():
    f, boxes = frame_with([((10, 10, 90, 110), (0, 200, 0)), ((100, 10, 180, 110), (0, 200, 0)),
                           ((200, 10, 280, 110), (0, 0, 200)), ((300, 10, 320, 30), (0, 200, 0))])  # last: < 40 px
    n = classify_cups(f, boxes, FakeCupModel(), 1, 0.8)
    assert n == 2
    assert [b["cls"] for b in boxes] == ["nutricoco_cup", "nutricoco_cup", "product", "product"]
    assert "p_cup" not in boxes[3]  # too small to judge


def test_tall_slivers_are_not_judged():
    # a green carton side 40 x 240 px (height/width 6) is never a cup, however green
    f, boxes = frame_with([((10, 10, 50, 250), (0, 200, 0)), ((100, 10, 180, 110), (0, 200, 0))])
    assert classify_cups(f, boxes, FakeCupModel(), 1, 0.8, min_side=16, aspect=(0.5, 1.8)) == 1
    assert boxes[0]["cls"] == "product" and "p_cup" not in boxes[0]
    assert boxes[1]["cls"] == "nutricoco_cup"


def test_threshold_is_respected():
    f, boxes = frame_with([((10, 10, 90, 110), (0, 200, 0))])
    assert classify_cups(f, boxes, FakeCupModel(), 1, 0.99) == 0
    assert boxes[0]["cls"] == "product" and boxes[0]["p_cup"] == 0.95


def test_agreement_measured_once_cup_class_is_listed():
    f, boxes = frame_with([((10 + 90 * i, 10, 90 + 90 * i, 110), (0, 200, 0)) for i in range(3)])
    classify_cups(f, boxes, FakeCupModel(), 1, 0.8)
    rep = {"pipeline": {"classes": ["product", "nutricoco_cup"]},
           "keyframes": [{"time_sec": 0, "evidence": "e.jpg", "boxes": boxes}],
           "integrity": {"flags": [], "verdict": "ok"}}
    r = check_agreement(rep, {"cups": 4, "shelf": 1, "zone": "any"})
    assert r["status"] == "measured" and r["cups_visible"] == 3
    rep["pipeline"]["classes"] = ["product"]
    assert check_agreement(rep, {"cups": 4, "shelf": 1, "zone": "any"})["status"] == "pending"


def test_low_resolution_shortfall_is_unclear_not_violation():
    rep = {"pipeline": {"classes": ["product", "nutricoco_cup"]}, "video": {"width": 360, "height": 640},
           "keyframes": [{"time_sec": 0, "evidence": "e.jpg",
                          "boxes": [{"xyxy": (0, 0, 50, 50), "shelf": 1, "cls": "nutricoco_cup"}]}],
           "integrity": {"flags": [], "verdict": "ok"}}
    r = check_agreement(rep, {"cups": 4, "shelf": 1, "zone": "any"})
    assert r["result"] == "unclear" and "360 px" in r["findings"][-1]
    rep["video"] = {"width": 576, "height": 1024}
    assert check_agreement(rep, {"cups": 4, "shelf": 1, "zone": "any"})["result"] == "violation"
