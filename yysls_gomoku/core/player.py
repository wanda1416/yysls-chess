"""自动对弈状态机：识别棋盘 → 判轮次 → 算落点 → 点击落子并校验。

循环跑在后台线程里，外部能力（截图、点击、OCR）全部注入。落子要点两下同一
交叉点：第一下只落下「确定坐标」的光标（金色瞄点 + 十字准线），隔一小段
时间第二下才真正落子；少数版本第二下换成画面上的确认按钮，两下都没生效时
再按 OCR 找按钮补一次。
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .board import (
    BLACK,
    DEFAULT_LAYOUT,
    WHITE,
    BoardLayout,
    BoardState,
    board_present,
    read_board,
)
from .engine import RULE_FREE, choose_move, judge_winner

#: 轮询间隔；120ms 级只用于按钮，这里还有识别与点击开销。
DEFAULT_INTERVAL = 0.35
#: 两次点击之间的间隔：第一下只把「确定坐标」光标落到交叉点上，第二下才落子。
PLACE_TAP_GAP = 0.5
#: 第二下点击之后等棋子出现的时间。
PLACE_TIMEOUT = 1.2
#: 点完确认按钮后的等待时间。
CONFIRM_TIMEOUT = 0.9
#: 等确认按钮出现的总时长（个别版本用画面按钮代替第二次点击）。
CONFIRM_WAIT = 2.0
#: 二段确认最多尝试几次（「确定坐标」→「落子」需要两轮）。
CONFIRM_ROUNDS = 2
#: 观战/结算态的轮询间隔，没必要按对局节奏取帧。
IDLE_INTERVAL = 1.0

#: 确认按钮的 OCR 关键字，按点击顺序排列：先确定坐标，再落子。
CONFIRM_KEYWORDS = ("确定坐标", "确认坐标", "确定", "落子", "确认")

#: 结算页主标记：画面出现「再来一局」就是本局结束。
RESULT_PRIMARY = ("再来一局",)
#: 结算页副标记「继续」太常见，必须和奖励/对局字样同屏才算数。
RESULT_SECONDARY = ("继续",)
RESULT_CONTEXT = ("奖励", "对局")
#: 看不到棋盘时，多久做一次结算页识别（OCR 不便宜，不能每帧都跑）。
RESULT_CHECK_INTERVAL = 2.0


@dataclass(frozen=True)
class MoveRecord:
    """一次成功落子。"""

    row: int
    col: int
    color: int
    confirmed: bool


class GomokuPlayer:
    """自动对弈循环；回调都在工作线程里触发，UI 侧自行切回主线程。"""

    def __init__(
        self,
        *,
        capture: Callable[[], np.ndarray | None],
        tap: Callable[[int, int], None],
        our_color: int = BLACK,
        rules: str = RULE_FREE,
        layout: BoardLayout = DEFAULT_LAYOUT,
        confirm: Callable[[np.ndarray], tuple[int, int] | None] | None = None,
        result: Callable[[np.ndarray], bool] | None = None,
        read: Callable[[np.ndarray, BoardLayout], BoardState] = read_board,
        present: Callable[[np.ndarray, BoardLayout], bool] = board_present,
        choose: Callable[..., tuple[int, int] | None] = choose_move,
        on_state: Callable[[str], None] | None = None,
        on_board: Callable[[BoardState], None] | None = None,
        on_move: Callable[[MoveRecord], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_failure_frame: Callable[[np.ndarray, str], None] | None = None,
        should_pause: Callable[[], bool] | None = None,
        interval: float = DEFAULT_INTERVAL,
        tap_gap: float = PLACE_TAP_GAP,
        place_timeout: float = PLACE_TIMEOUT,
        confirm_timeout: float = CONFIRM_TIMEOUT,
        confirm_wait: float = CONFIRM_WAIT,
        confirm_rounds: int = CONFIRM_ROUNDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._capture = capture
        self._tap = tap
        self._our_color = our_color
        self._rules = rules
        self._layout = layout
        self._confirm = confirm
        self._result = result
        self._read = read
        self._present = present
        self._choose = choose
        self._on_state = on_state
        self._on_board = on_board
        self._on_move = on_move
        self._on_error = on_error
        self._on_failure_frame = on_failure_frame
        self._should_pause = should_pause
        self._interval = interval
        self._tap_gap = tap_gap
        self._place_timeout = place_timeout
        self._confirm_timeout = confirm_timeout
        self._confirm_wait = confirm_wait
        self._confirm_rounds = max(0, confirm_rounds)
        self._sleep = sleep
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._warmed = False
        self._last_result_check = 0.0

    # ─── 生命周期 ─────────────────────────────────────────

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._warmed = False
        self._thread = threading.Thread(
            target=self._run, name="yysls-gomoku-player", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """请求停止；在自身线程里调用时只置位，不 join 自己。"""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)

    @property
    def running(self) -> bool:
        thread = self._thread
        return bool(
            thread is not None and thread.is_alive() and not self._stop.is_set())

    # ─── 主循环 ───────────────────────────────────────────

    def _run(self) -> None:
        self._emit("scanning")
        while not self._stop.is_set():
            if self._paused():
                self._emit("blocked")
                return
            frame = self._capture()
            if frame is None:
                self._emit("capture_failed")
                self._stop.wait(self._interval)
                continue
            if not self._warmed:
                ok, frame = self._warm_up(frame)
                if not ok:
                    return
                if frame is None:
                    self._stop.wait(self._interval)
                    continue
            try:
                inside = self._present(frame, self._layout)
            except Exception as error:  # noqa: BLE001 - 识别异常上报后停在原地
                self._error(error)
                self._emit("paused")
                return
            if not inside:
                if self._result_ended(frame):
                    self._emit("finished")
                    return
                self._emit("not_in_game")
                self._stop.wait(IDLE_INTERVAL)
                continue

            try:
                board = self._read(frame, self._layout)
            except Exception as error:  # noqa: BLE001
                self._error(error)
                self._emit("paused")
                return
            self._notify_board(board)

            winner = judge_winner(board.cells, self._rules)
            if winner is not None:
                if not self._settle(winner):
                    return
                continue

            to_move = board.to_move()
            if to_move is None:
                self._emit("unknown")
                self._stop.wait(IDLE_INTERVAL)
                continue
            if to_move != self._our_color:
                self._emit("waiting_opponent")
                self._stop.wait(self._interval)
                continue
            try:
                if not self._step(frame, board):
                    return
            except Exception as error:  # noqa: BLE001 - 意外异常不能悄悄结束线程
                self._error(error)
                self._emit("paused")
                return
        self._emit("paused")

    def _warm_up(self, frame: np.ndarray) -> tuple[bool, np.ndarray | None]:
        """首次进入时先跑一次 OCR：模型加载要两秒多，不能塞进确认窗口。"""
        self._warmed = True
        if self._confirm is None:
            return True, frame
        try:
            self._confirm(frame)
        except Exception as error:  # noqa: BLE001 - 识别引擎不可用时直接停下
            self._error(error)
            self._emit("paused")
            return False, None
        self._stop.wait(self._interval)
        return True, self._capture()

    def _step(self, frame: np.ndarray, board: BoardState) -> bool:
        """走一手；落子没生效时返回 False，由调用方停止循环。"""
        move = self._choose(board.cells, self._our_color, rules=self._rules)
        if move is None:
            self._emit("no_move")
            self._stop.wait(IDLE_INTERVAL)
            return True
        row, col = move
        self._emit("placing")
        placed, confirmed = self._place(row, col, frame)
        if not placed:
            self._emit("place_failed")
            return False
        if self._on_move is not None:
            self._on_move(MoveRecord(row, col, self._our_color, confirmed))
        self._emit("placed")
        self._stop.wait(self._interval)
        return True

    # ─── 落子 ─────────────────────────────────────────────

    def _place(self, row: int, col: int,
               frame: np.ndarray) -> tuple[bool, bool]:
        """点两下同一交叉点：第一下确定坐标，隔一会儿第二下才落子。"""
        height, width = frame.shape[:2]
        x, y = self._layout.point(row, col, width, height)
        self._tap(x, y)
        self._stop.wait(self._tap_gap)
        if self._stop.is_set():
            return False, False
        self._tap(x, y)
        if self._wait_stone(row, col, self._place_timeout):
            return True, False
        if self._confirm is None or self._confirm_rounds <= 0:
            self._report_failure(row, col, x, y, "连点两下后没有出现棋子")
            return False, False
        point = self._await_confirm(self._confirm_wait)
        if self._stop.is_set():
            return False, False
        if point is None:
            if self._our_stone_at(row, col):
                return True, False
            self._report_failure(row, col, x, y, "连点两下后既没有棋子也没有确认按钮")
            return False, False
        placed, confirmed = self._confirm_from(row, col, point)
        if not placed:
            self._report_failure(row, col, x, y, "点了确认按钮后棋子仍未出现")
        return placed, confirmed

    def _report_failure(self, row: int, col: int, x: int, y: int,
                        note: str) -> None:
        """落子失败时把当前帧交给 UI 留证，下次复现能直接看画面。"""
        if self._on_failure_frame is None:
            return
        frame = self._capture()
        if frame is None:
            return
        try:
            self._on_failure_frame(
                frame, f"目标({row},{col}) 坐标({x},{y})：{note}")
        except Exception as error:  # noqa: BLE001 - 留证失败不能盖掉失败上报
            self._error(error)

    def _await_confirm(self, timeout: float) -> tuple[int, int] | None:
        """在限定时间内等确认按钮出现。没有按钮返回 None。"""
        deadline = time.monotonic() + max(0.0, timeout)
        while not self._stop.is_set():
            frame = self._capture()
            if frame is not None and self._confirm is not None:
                point = self._confirm(frame)
                if point is not None:
                    return point
            if time.monotonic() >= deadline:
                return None
            self._stop.wait(0.15)
        return None

    def _confirm_from(self, row: int, col: int,
                      first: tuple[int, int]) -> tuple[bool, bool]:
        self._tap(first[0], first[1])
        if self._wait_stone(row, col, self._confirm_timeout):
            return True, True
        for _round in range(self._confirm_rounds - 1):
            if self._stop.is_set():
                return False, False
            current = self._capture()
            if current is None or self._confirm is None:
                return False, False
            point = self._confirm(current)
            if point is None:
                return False, False
            self._tap(point[0], point[1])
            if self._wait_stone(row, col, self._confirm_timeout):
                return True, True
        return False, False

    def _our_stone_at(self, row: int, col: int) -> bool:
        frame = self._capture()
        if frame is None:
            return False
        try:
            board = self._read(frame, self._layout)
        except Exception as error:  # noqa: BLE001
            self._error(error)
            return False
        self._notify_board(board)
        return board.cell(row, col) == self._our_color

    def _wait_stone(self, row: int, col: int, timeout: float) -> bool:
        """等目标交叉点出现我方棋子；期间把棋盘状态同步给界面。"""
        deadline = time.monotonic() + max(0.0, timeout)
        while not self._stop.is_set():
            frame = self._capture()
            if frame is not None:
                try:
                    board = self._read(frame, self._layout)
                except Exception as error:  # noqa: BLE001
                    self._error(error)
                    return False
                self._notify_board(board)
                if board.cell(row, col) == self._our_color:
                    return True
            if time.monotonic() >= deadline:
                return False
            self._stop.wait(0.15)
        return False

    def _settle(self, winner: int) -> bool:
        """一方已成五连：报结果，等结算页或棋盘清空（下一局）。"""
        self._emit("won" if winner == self._our_color else "lost")
        while not self._stop.is_set():
            self._stop.wait(IDLE_INTERVAL)
            if self._stop.is_set():
                break
            if self._paused():
                self._emit("blocked")
                return False
            frame = self._capture()
            if frame is None:
                continue
            if self._result_ended(frame):
                self._emit("finished")
                return False
            try:
                inside = self._present(frame, self._layout)
                if not inside:
                    continue
                board = self._read(frame, self._layout)
            except Exception as error:  # noqa: BLE001
                self._error(error)
                self._emit("paused")
                return False
            self._notify_board(board)
            if board.is_empty():
                self._emit("scanning")
                return True
        self._emit("paused")
        return False

    def _result_ended(self, frame: np.ndarray) -> bool:
        """看不到棋盘时，按结算页按钮判断本局是否已结束（限频，OCR 不便宜）。"""
        if self._result is None:
            return False
        now = time.monotonic()
        if now - self._last_result_check < RESULT_CHECK_INTERVAL:
            return False
        self._last_result_check = now
        try:
            return self._result(frame)
        except Exception as error:  # noqa: BLE001 - 识别失败只上报，不误判结束
            self._error(error)
            return False

    # ─── 回调 ─────────────────────────────────────────────

    def _paused(self) -> bool:
        return bool(self._should_pause is not None and self._should_pause())

    def _emit(self, state: str) -> None:
        if self._on_state is not None:
            self._on_state(state)

    def _notify_board(self, board: BoardState) -> None:
        if self._on_board is not None:
            self._on_board(board)

    def _error(self, error: Exception) -> None:
        if self._on_error is not None:
            self._on_error(error)


def build_confirm_finder(
    ocr: object,
) -> Callable[[np.ndarray], tuple[int, int] | None]:
    """把 OCR 引擎包成「在整帧里找确认按钮」的可调用对象。

    按钮文字命中 ``CONFIRM_KEYWORDS`` 时返回其中心点；OCR 没有结果就返回 None，
    由调用方判定为「这个游戏版本点一下就落子」。
    """

    def find(frame: np.ndarray) -> tuple[int, int] | None:
        recognize = getattr(ocr, "recognize", None)
        if not callable(recognize):
            return None
        hits: list[tuple[int, str, tuple[int, int, int, int]]] = []
        for result in recognize(frame):
            # OCR 常在汉字之间插空格（「落 子」「确定 坐标」），匹配前先去掉空白。
            text = "".join(str(getattr(result, "text", "") or "").split())
            box = _result_box(result)
            if not text or box is None:
                continue
            for index, keyword in enumerate(CONFIRM_KEYWORDS):
                if keyword in text:
                    hits.append((index, text, box))
                    break
        if not hits:
            return None
        _index, _text, box = min(hits, key=lambda hit: hit[0])
        return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2

    return find


def _result_box(result: object) -> tuple[int, int, int, int] | None:
    points = getattr(result, "bbox", None) or []
    if not points:
        return None
    xs = [int(point[0]) for point in points]
    ys = [int(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def build_result_detector(ocr: object) -> Callable[[np.ndarray], bool]:
    """把 OCR 引擎包成「这一帧是不是结算页」的判断。

    结算页固定有「再来一局」和「继续」。「继续」在很多界面都会出现，所以只有
    它和「奖励 / 对局」同屏时才认，避免在别的页面上误判本局结束。
    """

    def detect(frame: np.ndarray) -> bool:
        recognize = getattr(ocr, "recognize", None)
        if not callable(recognize):
            return False
        joined = "".join(
            "".join(str(getattr(result, "text", "") or "").split())
            for result in recognize(frame)
        )
        if any(keyword in joined for keyword in RESULT_PRIMARY):
            return True
        return (any(keyword in joined for keyword in RESULT_SECONDARY)
                and any(keyword in joined for keyword in RESULT_CONTEXT))

    return detect


__all__ = [
    "BLACK",
    "WHITE",
    "GomokuPlayer",
    "MoveRecord",
    "build_confirm_finder",
    "build_result_detector",
]
