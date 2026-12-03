"""
Unit tests for the inference helpers (no model needed).

Run:  python -m pytest -q
"""
import numpy as np

from src.inference.counting import UniqueCounter
from src.inference.detector import Detection, Detector
from src.inference.drawing import draw_boxes, draw_hud


def det(code, track_id=None, conf=0.5):
    return Detection(0, code, "x", conf, 10, 10, 50, 50, track_id)


def test_counter_counts_each_track_once():
    c = UniqueCounter(min_hits=3)
    for frame in range(20):                       # one pothole visible for 20 frames
        c.update([det("D40", track_id=7)], frame)
    assert c.counts()["D40"] == 1


def test_counter_ignores_short_flickers():
    c = UniqueCounter(min_hits=3)
    c.update([det("D00", track_id=1)], 0)
    c.update([det("D00", track_id=1)], 1)         # only 2 frames → not confirmed
    assert c.counts()["D00"] == 0


def test_counter_majority_vote_on_class():
    c = UniqueCounter(min_hits=3)
    for frame, code in enumerate(["D00", "D10", "D00", "D00"]):
        c.update([det(code, track_id=3)], frame)
    assert c.confirmed() == {3: "D00"}
    assert c.counts()["D10"] == 0


def test_counter_reports_newly_confirmed_once():
    c = UniqueCounter(min_hits=2)
    assert c.update([det("D20", 5)], 0) == []
    assert c.update([det("D20", 5)], 1) == [5]
    assert c.update([det("D20", 5)], 2) == []


def test_counter_skips_untracked_detections():
    c = UniqueCounter(min_hits=1)
    c.update([det("D40", track_id=None)], 0)
    assert c.counts()["D40"] == 0


def test_static_counts_and_drawing_do_not_crash():
    dets = [det("D00"), det("D40"), det("D40")]
    assert Detector.counts(dets) == {"D00": 1, "D10": 0, "D20": 0, "D40": 2}
    img = np.zeros((480, 640, 3), np.uint8)
    out = draw_hud(Detector.annotate(img, dets), ["line 1", "D00 x"], [None, "D00"])
    assert out.shape == img.shape and out.any()
    assert draw_boxes(img, [("D10", 600, 0, 700, 30)]).shape == img.shape   # box partly outside
