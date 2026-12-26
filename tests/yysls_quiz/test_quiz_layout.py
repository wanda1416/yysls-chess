"""保护裁图堆叠与画布坐标回映射；映射错位会直接点歪选项。"""
from __future__ import annotations

import numpy as np
import pytest
from lvjiang.apps.yysls_quiz.core.layout import (
    GAP,
    MIN_SIDE,
    SCALE,
    bbox_center,
    build_stack,
)


def make_frame() -> np.ndarray:
    return np.zeros((1260, 2800, 3), dtype=np.uint8)


def test_stack_contains_panel_then_submit_and_pads_short_side():
    stack = build_stack(make_frame())

    assert [crop.name for crop in stack.crops] == ["panel", "submit"]
    panel, submit = stack.crops
    assert panel.origin_y == 0
    assert submit.origin_y == panel.height + GAP
    assert stack.image.shape[0] >= MIN_SIDE
    assert stack.image.shape[1] >= MIN_SIDE


def test_panel_bbox_maps_back_to_original_frame():
    stack = build_stack(make_frame())
    panel = stack.crops[0]
    box = (1506, 956, 1674, 1005)

    canvas_box = _to_canvas(panel, box)

    assert stack.crop_for(canvas_box) is panel
    assert panel.to_frame_box(canvas_box) == pytest.approx(box, abs=2)


def test_submit_bbox_is_assigned_to_submit_crop():
    stack = build_stack(make_frame())
    submit = stack.crops[1]
    box = (2456, 1144, 2634, 1196)

    canvas_box = _to_canvas(submit, box)

    assert stack.crop_for(canvas_box) is submit
    assert submit.to_frame_box(canvas_box) == pytest.approx(box, abs=2)


def test_bbox_center_is_integer_midpoint():
    assert bbox_center((100, 200, 300, 400)) == (200, 300)


def _to_canvas(crop, box):
    x1, y1, x2, y2 = box
    left, top = crop.frame_box[0], crop.frame_box[1]
    return (
        int(round((x1 - left) * SCALE)),
        crop.origin_y + int(round((y1 - top) * SCALE)),
        int(round((x2 - left) * SCALE)),
        crop.origin_y + int(round((y2 - top) * SCALE)),
    )
