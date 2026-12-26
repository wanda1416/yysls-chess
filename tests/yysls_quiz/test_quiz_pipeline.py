"""保护识图流水线的分支与自动点击顺序：不连设备、出题中、取消、回复不可用。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from lvjiang.apps.yysls_quiz.core.layout import SCALE, SUBMIT_FALLBACK, build_stack
from lvjiang.apps.yysls_quiz.core.pipeline import QuizPipeline
from lvjiang.apps.yysls_quiz.core.quiz import (
    ParseResult,
    QuizOption,
    QuizQuestion,
    parse_items,
)

QUESTION = QuizQuestion("“社稷”中的“社”指的是？", (
    QuizOption("甲", "五谷神", (739, 956, 904, 1005)),
    QuizOption("乙", "天神", (1140, 956, 1265, 1005)),
    QuizOption("丙", "土地神", (1506, 956, 1674, 1005)),
    QuizOption("丁", "河神", (1910, 956, 2042, 1005)),
))

FRAME = np.zeros((1260, 2800, 3), dtype=np.uint8)


@dataclass
class FakeResult:
    text: str
    bbox: list[tuple[int, int]]


class FakeOcr:
    def __init__(self, *batches: list[FakeResult]):
        self._batches = list(batches)
        self.calls = 0

    def recognize(self, image):
        self.calls += 1
        return self._batches.pop(0) if self._batches else []


def ocr_result(text: str, box: tuple[int, int, int, int]) -> FakeResult:
    x1, y1, x2, y2 = box
    return FakeResult(text, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


def fixed_parse(result: ParseResult):
    return lambda _items: result


def make_pipeline(*, ocr=None, ask=lambda _question: "丙", tap=None, sleep=None,
                  parse=None, capture=lambda: FRAME,
                  lossless=lambda: None) -> QuizPipeline:
    return QuizPipeline(
        capture=capture,
        lossless=lossless,
        ocr=ocr if ocr is not None else FakeOcr(),
        ask=ask,
        tap=tap,
        sleep=sleep if sleep is not None else (lambda _seconds: None),
        parse=parse if parse is not None else fixed_parse(
            ParseResult("question", QUESTION)),
    )


def test_capture_failure_does_not_run_ocr():
    ocr = FakeOcr()
    result = make_pipeline(ocr=ocr, capture=lambda: None).run(auto=False)

    assert result.status == "capture_failed"
    assert ocr.calls == 0


def test_manual_mode_only_shows_answer():
    taps = []
    pipeline = make_pipeline(tap=lambda x, y: taps.append((x, y)))
    progress = []

    result = pipeline.run(auto=False, progress=progress.append)

    assert result.status == "answered"
    assert result.answer is not None
    assert (result.answer.label, result.answer.text) == ("丙", "土地神")
    assert taps == []
    assert progress == ["capture", "ai"]


def test_auto_mode_taps_option_then_submit_button():
    taps = []
    delays = []
    pipeline = make_pipeline(tap=lambda x, y: taps.append((x, y)),
                             sleep=delays.append)
    progress = []

    result = pipeline.run(auto=True, progress=progress.append)

    assert result.status == "answered"
    assert taps == [(1590, 980), (2545, 1170)]
    assert result.taps == ((1590, 980), (2545, 1170))
    assert result.submit_box is None
    assert delays == [0.2]
    assert progress == ["capture", "ai", "click"]


def test_submit_uses_ocr_text_when_available():
    stack = build_stack(FRAME)
    submit = stack.crops[1]
    submit_box = (2400, 1120, 2500, 1160)
    ocr = FakeOcr([ocr_result("提交答案", _to_canvas(submit, submit_box))])
    taps = []
    pipeline = make_pipeline(ocr=ocr, tap=lambda x, y: taps.append((x, y)))

    result = pipeline.run(auto=True)

    mapped = submit.to_frame_box(_to_canvas(submit, submit_box))
    expected = ((mapped[0] + mapped[2]) // 2, (mapped[1] + mapped[3]) // 2)

    assert result.status == "answered"
    assert result.lossless is False
    assert result.submit_box == mapped
    assert taps[-1] == expected
    assert taps[-1] != (2545, 1170)


def test_waiting_and_unreadable_do_not_call_ai():
    asked = []
    waiting = make_pipeline(parse=fixed_parse(ParseResult("waiting")))
    assert waiting.run(auto=False).status == "waiting"

    unreadable = make_pipeline(
        ocr=FakeOcr(),
        lossless=lambda: None,
        ask=lambda question: asked.append(question) or "丙",
        parse=parse_items,
    )
    assert unreadable.run(auto=False).status == "unreadable"
    assert asked == []


def test_cancel_before_ai_skips_request_and_taps():
    asked = []
    taps = []
    pipeline = make_pipeline(
        ask=lambda question: asked.append(question) or "丙",
        tap=lambda x, y: taps.append((x, y)),
    )

    result = pipeline.run(auto=True, should_stop=lambda: True)

    assert result.status == "cancelled"
    assert asked == []
    assert taps == []


def test_unusable_reply_is_reported_with_raw_text():
    result = make_pipeline(ask=lambda _question: "不知道").run(auto=False)

    assert result.status == "bad_answer"
    assert result.raw_reply == "不知道"
    assert result.answer is None


def test_lossless_fallback_parses_full_frame():
    items = [
        ocr_result("“社稷”中的“社”指的是？", (1150, 767, 1652, 810)),
        ocr_result("甲.五谷神", (739, 956, 904, 1005)),
        ocr_result("乙.天神", (1140, 956, 1265, 1005)),
        ocr_result("丙.土地神", (1506, 956, 1674, 1005)),
        ocr_result("丁.河神", (1910, 956, 2042, 1005)),
        ocr_result("提交答案", (2456, 1144, 2634, 1196)),
    ]
    ocr = FakeOcr([], items)
    taps = []
    pipeline = make_pipeline(
        ocr=ocr, tap=lambda x, y: taps.append((x, y)), parse=parse_items,
        lossless=lambda: FRAME,
    )

    result = pipeline.run(auto=True)

    assert result.status == "answered"
    assert result.lossless is True
    assert result.submit_box == (2456, 1144, 2634, 1196)
    assert result.question is not None
    assert result.question.options[2].text == "土地神"
    assert taps == [(1590, 980), (2545, 1170)]


def test_submit_fallback_ratio_matches_frame_size():
    other = np.zeros((1000, 2000, 3), dtype=np.uint8)
    taps = []
    pipeline = make_pipeline(
        capture=lambda: other, tap=lambda x, y: taps.append((x, y)),
    )

    pipeline.run(auto=True)

    assert taps[-1] == (int(round(2000 * SUBMIT_FALLBACK[0])),
                        int(round(1000 * SUBMIT_FALLBACK[1])))


def _to_canvas(crop, box):
    x1, y1, x2, y2 = box
    left, top = crop.frame_box[0], crop.frame_box[1]
    return (
        int(round((x1 - left) * SCALE)),
        crop.origin_y + int(round((y1 - top) * SCALE)),
        int(round((x2 - left) * SCALE)),
        crop.origin_y + int(round((y2 - top) * SCALE)),
    )
