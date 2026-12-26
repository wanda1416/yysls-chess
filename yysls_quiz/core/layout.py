"""答题画面的裁图布局与坐标映射。

比例来自实测录像（2800×1260 横屏安卓帧）：题目和四个选项位于中央答题面板，
「提交答案」固定在右下角。裁切后按 0.5 缩放并纵向堆叠成一张画布，短边补到
736 再送 OCR——RapidOCR 会把窄条按短边放大，补齐后单次识别耗时可减半。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

#: 题目与四个选项所在的中央面板（x1, y1, x2, y2，帧内比例）。
PANEL_REGION = (0.15, 0.585, 0.85, 0.815)
#: 右下「提交答案」按钮。
SUBMIT_REGION = (0.82, 0.86, 0.99, 0.99)
#: 提交按钮文字的实测中心比例；OCR 没读到按钮时用它兜底。
SUBMIT_FALLBACK = (0.909, 0.9285)

#: 裁图缩放与画布短边下限；与 RapidOCR 的检测输入配套。
SCALE = 0.5
MIN_SIDE = 736
GAP = 8


@dataclass(frozen=True)
class StackCrop:
    """画布中的一块裁切及其回映射信息。"""

    name: str
    frame_box: tuple[int, int, int, int]
    origin_y: int
    width: int
    height: int

    def to_frame_box(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """画布坐标 → 原始帧坐标（含缩放与裁切偏移还原）。"""
        x1, y1, x2, y2 = box
        left, top = self.frame_box[0], self.frame_box[1]
        return (
            left + int(round(x1 / SCALE)),
            top + int(round((y1 - self.origin_y) / SCALE)),
            left + int(round(x2 / SCALE)),
            top + int(round((y2 - self.origin_y) / SCALE)),
        )


@dataclass(frozen=True)
class StackedCanvas:
    image: np.ndarray
    crops: tuple[StackCrop, ...]

    def crop_for(self, box: tuple[int, int, int, int]) -> StackCrop | None:
        """按纵向重叠面积判断文本属于哪块裁切。"""
        y1, y2 = box[1], box[3]
        best: StackCrop | None = None
        best_overlap = 0
        for crop in self.crops:
            bottom = crop.origin_y + crop.height
            overlap = max(0, min(y2, bottom) - max(y1, crop.origin_y))
            if overlap > best_overlap:
                best, best_overlap = crop, overlap
        return best


def build_stack(frame: np.ndarray) -> StackedCanvas:
    """把题目面板与提交按钮裁切、缩放并纵向拼成一张 OCR 画布。"""
    height, width = frame.shape[:2]
    crops: list[StackCrop] = []
    parts: list[tuple[int, np.ndarray]] = []
    origin_y = 0
    for name, region in (("panel", PANEL_REGION), ("submit", SUBMIT_REGION)):
        left, top, right, bottom = _pixel_box(region, width, height)
        part = frame[top:bottom, left:right]
        if part.size == 0:
            continue
        scaled = cv2.resize(part, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
        part_height, part_width = scaled.shape[:2]
        crops.append(StackCrop(name, (left, top, right, bottom), origin_y,
                               part_width, part_height))
        parts.append((origin_y, scaled))
        origin_y += part_height + GAP

    canvas_height = max(origin_y - GAP if parts else 0, MIN_SIDE)
    canvas_width = max([MIN_SIDE, *(crop.width for crop in crops)])
    canvas = np.zeros((canvas_height, canvas_width, 3), dtype=frame.dtype)
    for top, part in parts:
        canvas[top:top + part.shape[0], :part.shape[1]] = part
    return StackedCanvas(canvas, tuple(crops))


def bbox_center(box: tuple[int, int, int, int]) -> tuple[int, int]:
    return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2


def _pixel_box(
    region: tuple[float, float, float, float], width: int, height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = region
    return (
        max(0, int(x1 * width)),
        max(0, int(y1 * height)),
        min(width, int(round(x2 * width))),
        min(height, int(round(y2 * height))),
    )
