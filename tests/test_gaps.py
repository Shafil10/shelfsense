"""Out-of-stock step: holes between detected products, shape rule, empty-gap classifier (src/report/audit.py)."""
import numpy as np

from src.report.audit import find_gaps, frame_candidates, gap_findings, gap_shape_ok


class _Probs:
    def __init__(self, p):
        self.data = [p, 1 - p]  # class 0 empty_gap, class 1 other


class _Res:
    def __init__(self, p):
        self.probs = _Probs(p)


class FakeGapModel:
    """p(empty) = 0.95 for dark crops (the hole between bright products), else 0.1."""

    def predict(self, crops, **kw):
        return [_Res(0.95 if c.mean() < 90 else 0.1) for c in crops]


def shelf(xs, y0=300, y1=400):
    """Bright product boxes on one shelf at the given x-ranges, on a black frame."""
    f = np.zeros((1024, 576, 3), np.uint8)
    boxes = []
    for x0, x1 in xs:
        f[y0:y1, x0:x1] = 220
        boxes.append((x0, y0, x1, y1))
    return f, boxes


def test_hole_between_products_is_a_candidate_but_shelf_ends_are_not():
    _, boxes = shelf([(100, 160), (160, 220), (300, 360), (360, 420)])
    c = frame_candidates(boxes, 576, 1024)
    assert len(c) == 1
    assert c[0][:4] == [220, 300, 300, 400]  # only between products, not before 100 or after 420


def test_small_overlap_jitter_is_no_hole():
    _, boxes = shelf([(100, 160), (158, 220), (222, 280)])  # 2 px slit < half a product width
    assert frame_candidates(boxes, 576, 1024) == []


def test_shape_rule():
    assert gap_shape_ok([0, 0, 60, 100])        # tall hole
    assert not gap_shape_ok([0, 0, 300, 60])    # flat strip over stacked bags
    assert not gap_shape_ok([0, 0, 30, 30])     # too small to judge


def test_find_gaps_reports_the_empty_hole_only():
    f, boxes = shelf([(100, 160), (160, 220), (300, 360), (360, 420)])
    g = find_gaps(f, boxes, FakeGapModel(), 0, 0.8)
    assert len(g) == 1 and g[0]["xyxy"] == [220, 300, 300, 400] and g[0]["shelf"] == 1
    # the same hole filled with a (bright) product that the detector missed -> no gap
    f[300:400, 220:300] = 220
    assert find_gaps(f, boxes, FakeGapModel(), 0, 0.8) == []


def test_findings_group_neighbouring_keyframes():
    g = lambda p: [{"xyxy": [1, 2, 3, 4], "shelf": 1, "p_empty": p}]  # noqa: E731
    kfs = [{"time_sec": 1.0, "frame": "a", "empty_gaps": g(0.85)},
           {"time_sec": 1.25, "frame": "b", "empty_gaps": g(0.99)},
           {"time_sec": 1.5, "frame": "c", "empty_gaps": []},
           {"time_sec": 5.0, "frame": "d", "empty_gaps": g(0.9)}]
    out = gap_findings(kfs)
    assert len(out) == 2
    assert out[0]["keyframe"] == "b" and out[0]["keyframes_seen"] == 2 and out[0]["from_sec"] == 1.0
    assert out[1]["keyframe"] == "d"


def test_agreement_counts_classifier_gaps_on_the_agreed_shelf():
    from src.rules.agreement import frame_counts
    kf = {"time_sec": 1.0, "boxes": [{"xyxy": (0, 0, 10, 10), "shelf": 2, "cls": "nutricoco_cup"}],
          "empty_gaps": [{"xyxy": [20, 0, 40, 10], "shelf": 2, "p_empty": 0.9},
                         {"xyxy": [20, 50, 40, 60], "shelf": 3, "p_empty": 0.9}]}
    assert frame_counts(kf, {"shelf": 2, "zone": "front", "cups": 4})["gaps_on_shelf"] == 1
