"""一次识图流水线：取帧 → OCR → AI → 可选自动点击。

外部能力全部通过参数注入，UI 传入真实后端，测试传假实现。所有步骤都在
调用方给定的线程里执行，不在内部创建 Qt 对象。
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .layout import SUBMIT_FALLBACK, SUBMIT_REGION, bbox_center, build_stack
from .quiz import (
    OcrItem,
    ParseResult,
    QuizAnswer,
    QuizQuestion,
    merge_lines,
    parse_items,
    resolve_answer,
)

#: 点完选项后等界面点亮「提交答案」。
SUBMIT_DELAY = 0.2


class OcrEngine(Protocol):
    def recognize(self, image: np.ndarray) -> list[Any]: ...


@dataclass(frozen=True)
class QuizResult:
    status: str
    question: QuizQuestion | None = None
    answer: QuizAnswer | None = None
    raw_reply: str = ""
    ocr_ms: float = 0.0
    ai_ms: float = 0.0
    taps: tuple[tuple[int, int], ...] = ()
    lossless: bool = False
    submit_box: tuple[int, int, int, int] | None = None


class QuizPipeline:
    def __init__(
        self,
        *,
        capture: Callable[[], np.ndarray | None],
        lossless: Callable[[], np.ndarray | None],
        ocr: OcrEngine,
        ask: Callable[[QuizQuestion], str],
        tap: Callable[[int, int], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        parse: Callable[[list[OcrItem]], ParseResult] = parse_items,
    ) -> None:
        self._capture = capture
        self._lossless = lossless
        self._ocr = ocr
        self._ask = ask
        self._tap = tap
        self._sleep = sleep
        self._parse = parse

    def run(
        self,
        *,
        auto: bool,
        progress: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> QuizResult:
        report = progress or (lambda _key: None)
        stop = should_stop or (lambda: False)

        report("capture")
        frame = self._capture()
        if frame is None:
            return QuizResult("capture_failed")

        ocr_started = time.perf_counter()
        parsed, items, frame, lossless_used = self._read(frame, report=report)
        ocr_ms = (time.perf_counter() - ocr_started) * 1000.0
        submit_box, submit_point = self._submit_target(items, frame)

        if parsed.status != "question" or parsed.question is None:
            return QuizResult(parsed.status, question=parsed.question,
                              ocr_ms=ocr_ms, lossless=lossless_used,
                              submit_box=submit_box)
        if stop():
            return QuizResult("cancelled", question=parsed.question,
                              ocr_ms=ocr_ms, lossless=lossless_used,
                              submit_box=submit_box)

        report("ai")
        ai_started = time.perf_counter()
        reply = self._ask(parsed.question)
        ai_ms = (time.perf_counter() - ai_started) * 1000.0
        answer = resolve_answer(reply, parsed.question.options)
        if answer is None:
            return QuizResult("bad_answer", question=parsed.question,
                              raw_reply=reply, ocr_ms=ocr_ms, ai_ms=ai_ms,
                              lossless=lossless_used, submit_box=submit_box)
        if stop():
            return QuizResult("cancelled", question=parsed.question, answer=answer,
                              raw_reply=reply, ocr_ms=ocr_ms, ai_ms=ai_ms,
                              lossless=lossless_used, submit_box=submit_box)

        taps: list[tuple[int, int]] = []
        if auto and self._tap is not None and not stop():
            report("click")
            option = next(
                option for option in parsed.question.options
                if option.label == answer.label
            )
            point = bbox_center(option.box)
            self._tap(point[0], point[1])
            taps.append(point)
            self._sleep(SUBMIT_DELAY)
            if not stop():
                self._tap(submit_point[0], submit_point[1])
                taps.append(submit_point)
        return QuizResult("answered", question=parsed.question, answer=answer,
                          raw_reply=reply, ocr_ms=ocr_ms, ai_ms=ai_ms,
                          taps=tuple(taps), lossless=lossless_used,
                          submit_box=submit_box)

    def read(self, frame: np.ndarray) -> ParseResult:
        """只做一次裁图 OCR，不触发无损重试；用于启动前快速确认答题界面。"""
        return self._parse(self._stack_items(frame))

    def _read(
        self,
        frame: np.ndarray,
        *,
        report: Callable[[str], None] | None = None,
    ) -> tuple[ParseResult, list[OcrItem], np.ndarray, bool]:
        items = self._stack_items(frame)
        parsed = self._parse(items)
        lossless_used = False
        if parsed.status == "unreadable":
            if report is not None:
                report("retry")
            retry = self._lossless()
            if retry is not None:
                frame = retry
                items = self._frame_items(retry)
                parsed = self._parse(items)
                lossless_used = True
        return parsed, items, frame, lossless_used

    def _stack_items(self, frame: np.ndarray) -> list[OcrItem]:
        stack = build_stack(frame)
        grouped: dict[str, list[OcrItem]] = {crop.name: [] for crop in stack.crops}
        for result in self._ocr.recognize(stack.image):
            text = str(getattr(result, "text", "") or "").strip()
            box = _result_box(result)
            if not text or box is None:
                continue
            crop = stack.crop_for(box)
            if crop is None:
                continue
            grouped[crop.name].append(OcrItem(text, crop.to_frame_box(box)))

        items: list[OcrItem] = []
        for crop in stack.crops:
            items.extend(merge_lines(grouped[crop.name]))
        return items

    def _frame_items(self, frame: np.ndarray) -> list[OcrItem]:
        items: list[OcrItem] = []
        for result in self._ocr.recognize(frame):
            text = str(getattr(result, "text", "") or "").strip()
            box = _result_box(result)
            if text and box is not None:
                items.append(OcrItem(text, box))
        return merge_lines(items)

    @staticmethod
    def _submit_target(
        items: list[OcrItem], frame: np.ndarray,
    ) -> tuple[tuple[int, int, int, int] | None, tuple[int, int]]:
        height, width = frame.shape[:2]
        min_x = width * SUBMIT_REGION[0]
        min_y = height * SUBMIT_REGION[1]
        for item in items:
            if "提交" in item.text:
                cx, cy = bbox_center(item.box)
                if cx >= min_x and cy >= min_y:
                    return item.box, (cx, cy)
        return None, (int(round(width * SUBMIT_FALLBACK[0])),
                      int(round(height * SUBMIT_FALLBACK[1])))


def _result_box(result: Any) -> tuple[int, int, int, int] | None:
    points = getattr(result, "bbox", None) or []
    if not points:
        return None
    xs = [int(point[0]) for point in points]
    ys = [int(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)
