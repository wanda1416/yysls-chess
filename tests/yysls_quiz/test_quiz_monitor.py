"""保护监控状态机：一题只答一次、暂停即停、失败补试与兜底 OCR。"""
from __future__ import annotations

import threading

import numpy as np
from lvjiang.apps.yysls_quiz.core.monitor import QuizMonitor
from lvjiang.apps.yysls_quiz.core.pipeline import QuizResult

FRAME = np.zeros((1260, 2800, 3), dtype=np.uint8)
SUBMIT_BOX = (2400, 1120, 2500, 1160)


class ScriptedProbe:
    def __init__(self, scores: list[float]):
        self._scores = scores
        self._index = 0
        self.refined: list[tuple[int, int, int, int]] = []

    def score(self, frame):
        value = self._scores[min(self._index, len(self._scores) - 1)]
        self._index += 1
        return value

    def present(self, score):
        return score > 50

    def observe(self, score):
        pass

    def refine(self, box, frame_size):
        self.refined.append(box)


class FakePipeline:
    def __init__(self, results: list[QuizResult]):
        self._results = list(results)
        self.calls = 0

    def run(self, *, auto, progress=None, should_stop=None):
        self.calls += 1
        if progress is not None:
            progress("ai")
        if self._results:
            return self._results.pop(0)
        return QuizResult("answered", submit_box=SUBMIT_BOX)


def make_monitor(probe, pipeline, *, on_result=None, on_state=None,
                 capture=None, should_pause=None, fallback_interval=999.0,
                 **kwargs) -> QuizMonitor:
    return QuizMonitor(
        capture=capture if capture is not None else (lambda: FRAME),
        pipeline=pipeline,
        auto=False,
        probe=probe,
        should_pause=should_pause,
        on_result=on_result,
        on_state=on_state,
        interval=0.001,
        settle_delay=0.0,
        ocr_retry_delay=0.0,
        ai_retry_delay=0.0,
        fallback_interval=fallback_interval,
        **kwargs,
    )


def test_one_answer_per_question():
    probe = ScriptedProbe([10, 10, 90, 90, 90, 10, 10, 90, 90, 10, 10])
    pipeline = FakePipeline([QuizResult("answered", submit_box=SUBMIT_BOX)])
    results = []
    done = threading.Event()

    def on_result(result):
        results.append(result)
        if len(results) >= 2:
            done.set()

    monitor = make_monitor(probe, pipeline, on_result=on_result)
    monitor.start()
    try:
        assert done.wait(2.0), "监控没有在题目出现时触发两次"
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 2
    assert len(results) == 2
    assert probe.refined == [SUBMIT_BOX, SUBMIT_BOX]


def test_stop_after_first_answer_prevents_second():
    probe = ScriptedProbe([10, 10, 90])
    pipeline = FakePipeline([QuizResult("answered", submit_box=SUBMIT_BOX)])
    done = threading.Event()

    monitor = make_monitor(probe, pipeline, on_result=lambda _r: done.set())
    monitor.start()
    try:
        assert done.wait(2.0)
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 1


def test_host_task_blocks_monitor_without_answering():
    probe = ScriptedProbe([90] * 10)
    pipeline = FakePipeline([])
    states = []
    done = threading.Event()

    def on_state(state):
        states.append(state)
        if state == "blocked":
            done.set()

    monitor = make_monitor(probe, pipeline, on_state=on_state,
                           should_pause=lambda: True)
    monitor.start()
    try:
        assert done.wait(2.0)
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 0
    assert "blocked" in states


def test_unreadable_result_retries_once():
    probe = ScriptedProbe([10, 10] + [90] * 50)
    pipeline = FakePipeline([QuizResult("unreadable"), QuizResult("unreadable")])
    results = []
    done = threading.Event()

    def on_result(result):
        results.append(result)
        if len(results) >= 2:
            done.set()

    monitor = make_monitor(probe, pipeline, on_result=on_result)
    monitor.start()
    try:
        assert done.wait(2.0)
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 2


def test_capture_failure_does_not_call_pipeline():
    probe = ScriptedProbe([10] * 10)
    pipeline = FakePipeline([])
    states = []
    done = threading.Event()

    def on_state(state):
        states.append(state)
        if state == "capture_failed":
            done.set()

    monitor = make_monitor(probe, pipeline, on_state=on_state,
                           capture=lambda: None)
    monitor.start()
    try:
        assert done.wait(2.0)
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 0
    assert "capture_failed" in states


def test_fallback_ocr_runs_when_probe_never_triggers():
    probe = ScriptedProbe([10] * 50)
    pipeline = FakePipeline([QuizResult("waiting")])
    states = []
    done = threading.Event()

    def on_state(state):
        states.append(state)

    def on_result(_result):
        done.set()

    monitor = make_monitor(probe, pipeline, on_state=on_state,
                           on_result=on_result, fallback_interval=0.0)
    monitor.start()
    try:
        assert done.wait(2.0)
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 1
    assert "answering" in states


def test_preflight_rejection_stops_before_probe():
    probe = ScriptedProbe([90] * 10)
    pipeline = FakePipeline([])
    states = []
    done = threading.Event()

    def on_state(state):
        states.append(state)
        if state == "not_quiz":
            done.set()

    monitor = make_monitor(probe, pipeline, on_state=on_state,
                           preflight=lambda _frame: False)
    monitor.start()
    try:
        assert done.wait(2.0)
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 0
    assert "not_quiz" in states


def test_preflight_acceptance_keeps_monitoring():
    probe = ScriptedProbe([10, 10, 90])
    pipeline = FakePipeline([QuizResult("answered", submit_box=SUBMIT_BOX)])
    done = threading.Event()

    monitor = make_monitor(probe, pipeline, on_result=lambda _r: done.set(),
                           preflight=lambda _frame: True)
    monitor.start()
    try:
        assert done.wait(2.0)
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 1


def test_warm_up_failure_stops_monitor():
    probe = ScriptedProbe([90] * 10)
    pipeline = FakePipeline([])
    errors = []
    states = []
    done = threading.Event()

    def warm_up():
        raise RuntimeError("模型加载失败")

    def on_state(state):
        states.append(state)
        if state == "paused":
            done.set()

    monitor = make_monitor(probe, pipeline, on_state=on_state,
                           on_error=errors.append, warm_up=warm_up)
    monitor.start()
    try:
        assert done.wait(2.0)
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 0
    assert errors and isinstance(errors[0], RuntimeError)


def test_consecutive_unreadable_fallbacks_stop_with_not_quiz():
    """离开答题页后连续多次兜底识图均为 unreadable，应自动报 not_quiz 并停下。"""
    probe = ScriptedProbe([10] * 100)
    pipeline = FakePipeline([QuizResult("unreadable")] * 5)
    states = []
    done = threading.Event()

    def on_state(state):
        states.append(state)
        if state == "not_quiz":
            done.set()

    monitor = make_monitor(
        probe,
        pipeline,
        on_state=on_state,
        fallback_interval=0.0,
        max_unreadable_fallbacks=3,
    )
    monitor.start()
    try:
        assert done.wait(2.0), "连续 unreadable 未触发 not_quiz 自动停止"
        assert monitor._thread is not None
        monitor._thread.join(1.0)
        assert not monitor._thread.is_alive()
    finally:
        monitor.stop(1.0)

    assert pipeline.calls == 3
    assert states[-1] == "not_quiz"


def test_stuck_cooldown_recovers_on_new_question_or_screen_change():
    """探针持续卡在高位时，cooldown 超时重检能识别新题或重校准基线回到 waiting。"""
    from types import SimpleNamespace

    from lvjiang.apps.yysls_quiz.core.quiz import QuizQuestion

    class ObservingProbe(ScriptedProbe):
        def __init__(self, scores):
            super().__init__(scores)
            self.observed: list[float] = []

        def observe(self, score):
            self.observed.append(score)

    class ReadablePipeline(FakePipeline):
        def __init__(self, results, reads):
            super().__init__(results)
            self._reads = list(reads)

        def read(self, _frame):
            return self._reads.pop(0)

    q1 = QuizQuestion("第一题", ())
    q2 = QuizQuestion("第二题", ())
    probe = ObservingProbe([10, 10] + [90] * 100)
    pipeline = ReadablePipeline(
        [
            QuizResult("answered", question=q1, submit_box=SUBMIT_BOX),
            QuizResult("answered", question=q2, submit_box=SUBMIT_BOX),
        ],
        [
            SimpleNamespace(status="question", question=q2),
            SimpleNamespace(status="waiting", question=None),
        ],
    )
    results = []
    states = []
    waiting_again = threading.Event()

    def on_state(state):
        states.append(state)
        if len(results) >= 2 and state == "waiting":
            waiting_again.set()

    ticks = {"t": 0.0}

    def fake_clock():
        ticks["t"] += 1.0
        return ticks["t"]

    monitor = make_monitor(
        probe,
        pipeline,
        on_result=results.append,
        on_state=on_state,
        cooldown_timeout=2.0,
        clock=fake_clock,
    )
    monitor.start()
    try:
        assert waiting_again.wait(2.0), "cooldown 超时重检未能恢复"
    finally:
        monitor.stop(1.0)

    assert len(results) == 2
    assert results[1].question.text == "第二题"
    assert probe.observed, "离开答题页时应调用 observe 重新校准背景基线"
