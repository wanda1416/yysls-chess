"""答题监控状态机：廉价探针触发一次完整识图，循环跑在后台线程。

判定完全基于提交按钮区域（出题中/揭晓时隐藏，题目显示时出现）：
连续两次「有按钮」才触发答题，连续两次「无按钮」才重新布防。整道题只调用
一次 OCR（不可识别或可重试的 AI 错误最多补一次），等待期间不碰识别引擎。
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from lvjiang.core.ai import AIError

from .pipeline import QuizPipeline, QuizResult
from .probe import SubmitProbe

#: scrcpy 流式截图下的探测间隔；8Hz 足够，检测延迟约 0.4 秒。
POLL_INTERVAL = 0.12
#: 连续多少次相同判定才切换状态。
STABLE_SAMPLES = 2
#: 按钮出现后等题目渲染完成。
SETTLE_DELAY = 0.15
#: 不可识别时的重试间隔。
OCR_RETRY_DELAY = 0.8
#: 可重试 AI 错误（超时/网络/限流）的补试间隔。
AI_RETRY_DELAY = 1.5
#: 每题最多补试次数。
MAX_RETRIES = 1
#: 探针长时间不触发时的兜底 OCR 间隔。
FALLBACK_INTERVAL = 8.0
#: 连续多少次兜底 OCR 都未识别到题目后自动判非答题页并停止，避免离开页面后无限双 OCR。
MAX_UNREADABLE_FALLBACKS = 3
#: cooldown 状态下探针持续判「有按钮」的超时重检间隔（秒），防止永久卡死在冷却态。
COOLDOWN_TIMEOUT = 30.0
#: 值得补试的 AI 错误码；鉴权、配置、模型不存在等重试没有意义。
TRANSIENT_AI_ERRORS = frozenset({"timeout", "network", "rate_limit"})


class ProbePort(Protocol):
    def score(self, frame: np.ndarray) -> float: ...
    def present(self, score: float) -> bool: ...
    def observe(self, score: float) -> None: ...
    def refine(self, box: tuple[int, int, int, int],
               frame_size: tuple[int, int]) -> None: ...


class QuizMonitor:
    def __init__(
        self,
        *,
        capture: Callable[[], np.ndarray | None],
        pipeline: QuizPipeline,
        auto: bool,
        probe: ProbePort | None = None,
        warm_up: Callable[[], None] | None = None,
        preflight: Callable[[np.ndarray], bool] | None = None,
        should_pause: Callable[[], bool] | None = None,
        on_state: Callable[[str], None] | None = None,
        on_result: Callable[[QuizResult], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        interval: float = POLL_INTERVAL,
        settle_delay: float = SETTLE_DELAY,
        ocr_retry_delay: float = OCR_RETRY_DELAY,
        ai_retry_delay: float = AI_RETRY_DELAY,
        fallback_interval: float = FALLBACK_INTERVAL,
        stable_samples: int = STABLE_SAMPLES,
        max_unreadable_fallbacks: int = MAX_UNREADABLE_FALLBACKS,
        cooldown_timeout: float = COOLDOWN_TIMEOUT,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._capture = capture
        self._pipeline = pipeline
        self._auto = auto
        self._probe: ProbePort = probe if probe is not None else SubmitProbe()
        self._warm_up = warm_up
        self._preflight = preflight
        self._should_pause = should_pause
        self._on_state = on_state
        self._on_result = on_result
        self._on_error = on_error
        self._interval = interval
        self._settle_delay = settle_delay
        self._ocr_retry_delay = ocr_retry_delay
        self._ai_retry_delay = ai_retry_delay
        self._fallback_interval = fallback_interval
        self._stable_samples = max(1, stable_samples)
        self._max_unreadable_fallbacks = max(1, int(max_unreadable_fallbacks))
        self._cooldown_timeout = max(0.0, float(cooldown_timeout))
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="yysls-quiz-monitor", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """请求停止；在监控线程内部调用时只置位，不 join 自己。"""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    @property
    def running(self) -> bool:
        thread = self._thread
        return bool(
            thread is not None and thread.is_alive() and not self._stop.is_set())

    # ─── 循环 ─────────────────────────────────────────────

    def _run(self) -> None:
        self._emit("warming")
        if self._warm_up is not None:
            try:
                self._warm_up()
            except Exception as error:  # noqa: BLE001 - 预热失败上报后停止
                self._error(error)
                self._emit("paused")
                return

        if self._preflight is not None:
            self._emit("preflight")
            frame = self._capture()
            if frame is None:
                self._emit("capture_failed")
                self._emit("paused")
                return
            try:
                ready = self._preflight(frame)
            except Exception as error:  # noqa: BLE001 - 启动检查失败按错误上报后停止
                self._error(error)
                self._emit("paused")
                return
            if not ready:
                self._emit("not_quiz")
                return

        state = "waiting"
        present_hits = 0
        absent_hits = 0
        retries = 0
        retry_at = 0.0
        cooldown_since = 0.0
        consecutive_unreadable = 0
        last_question_text = ""
        last_poll = self._clock()
        self._emit("waiting")

        while not self._stop.is_set():
            if self._blocked():
                self._emit("blocked")
                return

            frame = self._capture()
            now = self._clock()
            if frame is None:
                present_hits = absent_hits = 0
                last_poll = now
                self._emit("capture_failed")
            else:
                score = self._probe.score(frame)
                present = self._probe.present(score)
                if not present:
                    self._probe.observe(score)
                present_hits = present_hits + 1 if present else 0
                absent_hits = absent_hits + 1 if not present else 0

                if state == "waiting":
                    if present_hits >= self._stable_samples:
                        state = "answering"
                        present_hits = absent_hits = 0
                        self._stop.wait(self._settle_delay)
                        if self._stop.is_set():
                            return
                        state = "cooldown"
                        result, retries, retry_at, last_poll = self._answer_once(frame)
                        cooldown_since = last_poll
                        if result is not None and result.question is not None:
                            last_question_text = result.question.text
                        if result is not None and result.status != "unreadable":
                            consecutive_unreadable = 0
                    elif now - last_poll >= self._fallback_interval:
                        present_hits = absent_hits = 0
                        result, retries, retry_at, last_poll = self._answer_once(frame)
                        if result is not None and result.question is not None:
                            last_question_text = result.question.text
                        if result is not None and result.status == "unreadable":
                            consecutive_unreadable += 1
                            if consecutive_unreadable >= self._max_unreadable_fallbacks:
                                self._emit("not_quiz")
                                return
                        elif result is not None:
                            consecutive_unreadable = 0
                        if result is None or result.status != "waiting":
                            state = "cooldown"
                            cooldown_since = last_poll
                else:  # cooldown：等按钮消失才重新布防，避免同一题答两次
                    if absent_hits >= self._stable_samples:
                        state = "waiting"
                        retries = 0
                        retry_at = 0.0
                        cooldown_since = 0.0
                        last_poll = now
                        self._emit("waiting")
                    elif (retry_at and present and now >= retry_at
                          and retries <= MAX_RETRIES):
                        retry_at = 0.0
                        result, retries, retry_at, last_poll = self._answer_once(
                            frame, retries=retries + 1)
                        cooldown_since = last_poll
                        if result is not None and result.question is not None:
                            last_question_text = result.question.text
                        if result is not None and result.status != "unreadable":
                            consecutive_unreadable = 0
                    elif (present and not retry_at and self._cooldown_timeout > 0
                          and now - cooldown_since >= self._cooldown_timeout):
                        cooldown_since = now
                        read_fn = getattr(self._pipeline, "read", None)
                        if callable(read_fn):
                            try:
                                parsed = read_fn(frame)
                            except Exception as error:  # noqa: BLE001
                                self._error(error)
                                parsed = None
                            if parsed is not None:
                                if (parsed.status == "question"
                                        and parsed.question is not None):
                                    if parsed.question.text != last_question_text:
                                        result, retries, retry_at, last_poll = self._answer_once(frame)
                                        cooldown_since = last_poll
                                        if result is not None and result.question is not None:
                                            last_question_text = result.question.text
                                        if result is not None and result.status != "unreadable":
                                            consecutive_unreadable = 0
                                else:
                                    self._probe.observe(score)
                                    state = "waiting"
                                    retries = 0
                                    retry_at = 0.0
                                    cooldown_since = 0.0
                                    last_poll = now
                                    self._emit("waiting")

            self._stop.wait(self._interval)

    def _answer_once(
        self, frame: np.ndarray, *, retries: int = 1,
    ) -> tuple[QuizResult | None, int, float, float]:
        self._emit("answering")
        result, error = self._answer(frame)
        finished = self._clock()
        retry_at = self._retry_time(result, error, finished)
        return result, retries, retry_at, finished

    def _answer(
        self, frame: np.ndarray,
    ) -> tuple[QuizResult | None, Exception | None]:
        try:
            result = self._pipeline.run(
                auto=self._auto,
                progress=self._emit,
                should_stop=self._should_stop,
            )
        except Exception as error:  # noqa: BLE001 - 错误交给 UI 展示并决定是否补试
            self._error(error)
            return None, error
        if result.submit_box is not None:
            self._probe.refine(
                result.submit_box, (frame.shape[1], frame.shape[0]))
        if self._on_result is not None:
            self._on_result(result)
        return result, None

    def _retry_time(
        self, result: QuizResult | None, error: Exception | None, now: float,
    ) -> float:
        if error is not None:
            if isinstance(error, AIError) and error.code in TRANSIENT_AI_ERRORS:
                return now + self._ai_retry_delay
            return 0.0
        if result is not None and result.status == "unreadable":
            return now + self._ocr_retry_delay
        return 0.0

    def _should_stop(self) -> bool:
        return self._stop.is_set() or self._blocked()

    def _blocked(self) -> bool:
        return bool(self._should_pause is not None and self._should_pause())

    def _emit(self, state: str) -> None:
        if self._on_state is not None:
            self._on_state(state)

    def _error(self, error: Exception) -> None:
        if self._on_error is not None:
            self._on_error(error)
