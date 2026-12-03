"""
Unit tests for the dataset-preparation logic (no dataset download needed).

Run:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from src.data_prep.audit import clean_box
from src.data_prep.convert import voc_to_yolo
from src.data_prep.dedup import popcount, union_find_groups
from src.data_prep.split import assign_splits


def test_voc_to_yolo_centre_and_size():
    # 100x50 box with top-left (100, 50) in a 400x200 image
    cx, cy, w, h = voc_to_yolo(100, 50, 200, 100, img_w=400, img_h=200)
    assert (cx, cy, w, h) == pytest.approx((0.375, 0.375, 0.25, 0.25))


def test_clean_box_clips_to_image():
    box, clipped, swapped = clean_box([-10, 5, 50, 300], width=100, height=200)
    assert box == [0, 5, 50, 200] and clipped and not swapped


def test_clean_box_fixes_swapped_corners():
    box, _, swapped = clean_box([60, 80, 10, 20], width=100, height=100)
    assert box == [10, 20, 60, 80] and swapped


def test_clean_box_drops_degenerate():
    box, _, _ = clean_box([10, 10, 11, 50], width=100, height=100)   # 1 px wide
    assert box is None


def test_popcount_matches_python():
    x = np.array([0, 1, 0xFF, 0xFFFFFFFFFFFFFFFF, 0b1011], dtype=np.uint64)
    assert popcount(x).tolist() == [bin(int(v)).count("1") for v in x]


def test_union_find_chains_links():
    # 0-1, 1-2 linked → {0,1,2}; 3 alone; 4-5 linked
    roots = union_find_groups(6, np.array([0, 1, 4]), np.array([1, 2, 5]))
    assert roots[0] == roots[1] == roots[2]
    assert len({roots[0], roots[3], roots[4]}) == 3 and roots[4] == roots[5]


def test_split_never_separates_a_group_and_is_70_15_15():
    rng = np.random.default_rng(0)
    n = 4000
    groups = pd.Series(rng.integers(0, 1500, size=n))                # ~2-3 images per group
    strata = pd.Series(rng.choice(["A|D00", "A|D40", "B|D10", "B|bg"], size=n))
    split = pd.Series(assign_splits(strata, groups, seed=1))
    assert (pd.DataFrame({"g": groups, "s": split}).groupby("g").s.nunique() == 1).all()
    frac = split.value_counts(normalize=True)
    assert frac["train"] == pytest.approx(0.70, abs=0.03)
    assert frac["val"] == pytest.approx(0.15, abs=0.03)
    assert frac["test"] == pytest.approx(0.15, abs=0.03)
