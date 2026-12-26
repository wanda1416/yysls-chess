"""出题探针：只统计提交按钮区域的灰度，不调用 OCR。

录像实测（2800×1260）：出题中/揭晓时该区域均值为 18.6，题目显示时为 83.6。
监控循环每 120ms 取一帧算一次均值，用来判断题目是否出现；真正的 OCR 只在
均值发生稳定跳变时执行一次。
"""
from __future__ import annotations

import cv2
import numpy as np

#: 右下「提交答案」按钮区域（帧内比例）；首次作答后会用 OCR 文字框收紧。
SUBMIT_REGION = (0.84, 0.88, 0.99, 0.99)
#: 还没有基线时的绝对阈值。
MIN_THRESHOLD = 40.0
#: 相对基线的跳变阈值；按钮出现时均值偏离背景约 65。
BASELINE_MARGIN = 25.0
#: 基线跟随速度：只在无按钮画面更新，避免把按钮亮度算进背景。
BASELINE_RATE = 0.2


class SubmitProbe:
    def __init__(self, region: tuple[float, float, float, float] = SUBMIT_REGION):
        self._region = region
        self._baseline: float | None = None
        self._refined = False

    @property
    def region(self) -> tuple[float, float, float, float]:
        return self._region

    @property
    def baseline(self) -> float | None:
        return self._baseline

    def score(self, frame: np.ndarray) -> float:
        """提交区灰度均值；空帧返回 0。"""
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = self._region
        crop = frame[int(y1 * height):int(y2 * height),
                     int(x1 * width):int(x2 * width)]
        if crop.size == 0:
            return 0.0
        return float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean())

    def present(self, score: float) -> bool:
        """均值相对背景出现明显偏离，视为提交按钮已出现。"""
        if self._baseline is None:
            return score >= MIN_THRESHOLD
        return abs(score - self._baseline) >= BASELINE_MARGIN

    def observe(self, score: float) -> None:
        """无按钮时更新背景基线。"""
        if self._baseline is None:
            self._baseline = score
        else:
            self._baseline = self._baseline * (1.0 - BASELINE_RATE) + score * BASELINE_RATE

    def refine(self, box: tuple[int, int, int, int],
               frame_size: tuple[int, int]) -> None:
        """首次拿到「提交答案」文字框后，把探针区域收紧到按钮附近。"""
        if self._refined:
            return
        width, height = frame_size
        if width <= 0 or height <= 0:
            return
        x1, y1, x2, y2 = box
        pad_x = max(8, int((x2 - x1) * 0.35))
        pad_y = max(6, int((y2 - y1) * 0.6))
        self._region = (
            max(0.0, (x1 - pad_x) / width),
            max(0.0, (y1 - pad_y) / height),
            min(1.0, (x2 + pad_x) / width),
            min(1.0, (y2 + pad_y) / height),
        )
        self._baseline = None
        self._refined = True
