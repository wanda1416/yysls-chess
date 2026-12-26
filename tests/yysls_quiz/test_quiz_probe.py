"""保护出题探针：无基线、基线跳变、区域收紧。"""
from __future__ import annotations

import numpy as np
import pytest
from lvjiang.apps.yysls_quiz.core.probe import SUBMIT_REGION, SubmitProbe


def frame_with(value: int) -> np.ndarray:
    frame = np.zeros((1260, 2800, 3), dtype=np.uint8)
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = SUBMIT_REGION
    frame[int(y1 * height):int(y2 * height), int(x1 * width):int(x2 * width)] = value
    return frame


def test_present_without_baseline_uses_absolute_threshold():
    probe = SubmitProbe()

    assert probe.score(frame_with(90)) == pytest.approx(90, abs=1)
    assert probe.present(90)
    assert not probe.present(20)


def test_baseline_detects_deviation_in_both_directions():
    probe = SubmitProbe()
    probe.observe(60)

    assert probe.present(0)
    assert probe.present(120)
    assert not probe.present(50)


def test_refine_tightens_region_and_resets_baseline():
    probe = SubmitProbe()
    probe.observe(20)

    probe.refine((2456, 1144, 2634, 1196), (2800, 1260))

    assert probe.baseline is None
    x1, y1, x2, y2 = probe.region
    assert 0.84 <= x1 < 0.877
    assert x2 > 0.941
    assert 0.88 <= y1 < 0.908
    assert y2 > 0.949


def test_empty_crop_scores_zero():
    probe = SubmitProbe(region=(0.0, 0.0, 0.0, 0.0))

    assert probe.score(np.zeros((1260, 2800, 3), dtype=np.uint8)) == 0.0


def test_refined_region_score_uses_button_area():
    probe = SubmitProbe()
    probe.refine((2456, 1144, 2634, 1196), (2800, 1260))
    frame = np.zeros((1260, 2800, 3), dtype=np.uint8)
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = probe.region
    frame[int(y1 * height):int(y2 * height), int(x1 * width):int(x2 * width)] = 90

    assert probe.score(frame) == pytest.approx(90, abs=2)
