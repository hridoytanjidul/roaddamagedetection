"""Tests for the Phase 9 experiment helpers (no model needed)."""
from __future__ import annotations

import numpy as np
import pytest

from src.experiments.common import check_output, country_of
from src.experiments.e5_robustness import CORRUPTIONS, _rng
from src.experiments.e6_counting import parse_manual


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_corruptions_keep_shape_and_are_repeatable(name):
    img = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
    for sev in (1, 2, 3):
        a = CORRUPTIONS[name](img, sev, _rng("img", name, sev))
        b = CORRUPTIONS[name](img, sev, _rng("img", name, sev))
        assert a.shape == img.shape and a.dtype == np.uint8
        assert np.array_equal(a, b)                       # same seed, same result
        assert not np.array_equal(a, img)                 # it actually changed the image


def test_stronger_corruption_changes_more():
    img = np.full((100, 100, 3), 128, np.uint8)
    diffs = [np.abs(CORRUPTIONS["noise"](img, s, _rng("x", "noise", s)).astype(int) - 128).mean() for s in (1, 2, 3)]
    assert diffs[0] < diffs[1] < diffs[2]


def test_stand_in_numbers_cannot_enter_results(tmp_path):
    from src.config import MODELS_DIR, RESULTS_DIR
    stand_in = MODELS_DIR / "stand_in" / "yolo26s_1epoch_speedtest.pt"
    with pytest.raises(SystemExit):
        check_output(stand_in, RESULTS_DIR / "experiments" / "e2_formats")
    check_output(stand_in, tmp_path)                                  # scratch folder is fine
    check_output(MODELS_DIR / "yolo26s_640" / "weights" / "best.pt", RESULTS_DIR / "experiments")


def test_country_of():
    assert country_of("China_MotorBike_000123.jpg") == "China_MotorBike"
    assert country_of("United_States_004567") == "United_States"
    assert country_of("Japan_000001.jpg") == "Japan"


def test_parse_manual_counts():
    assert parse_manual(["D00=12", "d40=3"]) == {"D00": 12, "D10": 0, "D20": 0, "D40": 3}
    with pytest.raises(SystemExit):
        parse_manual(["D99=1"])
    with pytest.raises(SystemExit):
        parse_manual(["D00=many"])
