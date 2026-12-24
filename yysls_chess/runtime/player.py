"""自动落子状态机：截图 → 识别 → 同步局面 → 求解 → 点两下落子 → 校验。

循环跑在后台线程里，截图、点击、OCR 全部注入，单测可以直接喂假实现，
``_tick`` 是单步入口，不依赖线程。

局面同步按「单子位移」推导：正常对局每次只有一枚棋子从一格挪到另一格，识别只用来
确认占位与颜色，兵种从跟踪的局面里继承，因此除了开局那一次，不需要反复识字。
一旦变化解释不通（多格同时变化、颜色翻转），就退回整盘重新识别兵种。
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core.eval import best_move
from ..core.rules import KING, RED, SQUARES, Position, piece_kind, piece_side
from ..core.search import MateSolution, solve_mate
from ..core.vision import (
    COLOR_BLACK,
    COLOR_EMPTY,
    COLOR_RED,
    DEFAULT_GEOMETRY,
    BoardGeometry,
    BoardReading,
    GlyphReader,
    board_present,
    build_position,
    color_of_piece,
    next_round_point,
    next_round_present,
    read_board,
)

#: 轮询间隔：只在两次采样之间留出识别与点击开销。
DEFAULT_INTERVAL = 0.35
#: 未进棋局、断帧或识别重试时的空闲退避间隔。
IDLE_INTERVAL = 1.0
#: 连续认不出兵种的最大尝试次数，超过后停手避免无限 OCR 与写留证。
MAX_UNKNOWN_RETRIES = 3
#: 重同步时若变化格数达到该阈值，视为换局/重开，轮次复位为我方先手。
RESYNC_RESET_DIFFS = 4
#: 两次点击的间隔：第一下选中棋子，第二下才落到目标点。
TAP_GAP = 0.35
#: 落子后等盘面变化的时间。
SETTLE_TIMEOUT = 1.6
#: 等待盘面变化时的轮询间隔。
SETTLE_POLL = 0.15
#: 求解默认深度与预算：实测将死到 5 步（9 个半步）需要十几秒，浅预算会直接漏解。
SOLVE_MAX_PLIES = 11
SOLVE_TIME_BUDGET = 15.0
#: 自动下一局：等胜负面板弹出的上限、等新残局铺好的上限。
NEXT_PANEL_TIMEOUT = 8.0
NEXT_READY_TIMEOUT = 15.0
#: 点完「再来一局」后的轮询间隔与换局安定时间（躲开切场景的中间帧）。
NEXT_POLL = 0.25
NEXT_SETTLE = 0.8
#: 本局结局 → 还要继续下一局时上报的状态键（非终局，界面不能当收尾处理）。
_ROUND_STATES = {
    "won": "round_won",
    "lost": "round_lost",
    "finished": "round_finished",
}


@dataclass(frozen=True)
class MoveRecord:
    """一次被识别确认的走子。"""

    source: tuple[int, int]
    target: tuple[int, int]
    piece: int


def _opposite(color: int) -> int:
    """红黑互换。"""
    return COLOR_BLACK if color == COLOR_RED else COLOR_RED


class ChessPlayer:
    """自动对局循环；回调都在工作线程里触发，UI 侧自行切回主线程。"""

    def __init__(
        self,
        *,
        capture: Callable[[], np.ndarray | None],
        tap: Callable[[int, int], None],
        our_side: int = RED,
        geometry: BoardGeometry = DEFAULT_GEOMETRY,
        glyphs: GlyphReader | None = None,
        read: Callable[[np.ndarray, BoardGeometry], BoardReading] = read_board,
        present: Callable[[np.ndarray, BoardGeometry], bool] = board_present,
        solve: Callable[..., MateSolution | None] = solve_mate,
        solve_plies: int = SOLVE_MAX_PLIES,
        solve_budget: float = SOLVE_TIME_BUDGET,
        fallback: Callable[..., tuple[tuple[int, int], int] | None] = best_move,
        eval_depth: int = 3,
        eval_budget: float = 1.5,
        on_state: Callable[[str], None] | None = None,
        on_board: Callable[[BoardReading], None] | None = None,
        on_move: Callable[[MoveRecord], None] | None = None,
        on_solution: Callable[[MateSolution], None] | None = None,
        on_fallback: Callable[[tuple[int, int], int], None] | None = None,
        on_position: Callable[[tuple[int, ...]], None] | None = None,
        place_moves: bool = True,
        on_error: Callable[[Exception], None] | None = None,
        on_failure_frame: Callable[[np.ndarray, str], None] | None = None,
        should_pause: Callable[[], bool] | None = None,
        auto_next: bool = False,
        next_limit: int = 0,
        next_present: Callable[[np.ndarray], bool] = next_round_present,
        next_point: Callable[[int, int], tuple[int, int]] = next_round_point,
        next_timeout: float = NEXT_PANEL_TIMEOUT,
        next_ready_timeout: float = NEXT_READY_TIMEOUT,
        on_round: Callable[[int], None] | None = None,
        interval: float = DEFAULT_INTERVAL,
        idle_interval: float = IDLE_INTERVAL,
        unknown_retries: int = MAX_UNKNOWN_RETRIES,
        tap_gap: float = TAP_GAP,
        settle_timeout: float = SETTLE_TIMEOUT,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._capture = capture
        self._tap = tap
        self._our_side = our_side
        self._geometry = geometry
        self._glyphs = glyphs
        self._read = read
        self._present = present
        self._solve = solve
        self._solve_plies = solve_plies
        self._solve_budget = solve_budget
        self._fallback = fallback
        self._eval_depth = eval_depth
        self._eval_budget = eval_budget
        self._on_state = on_state
        self._on_board = on_board
        self._on_move = on_move
        self._on_solution = on_solution
        self._on_fallback = on_fallback
        self._on_position = on_position
        self._place_moves = place_moves
        self._on_error = on_error
        self._on_failure_frame = on_failure_frame
        self._should_pause = should_pause
        self._auto_next = auto_next
        self._next_limit = max(0, int(next_limit))
        self._next_present = next_present
        self._next_point = next_point
        self._next_timeout = next_timeout
        self._next_ready_timeout = next_ready_timeout
        self._on_round = on_round
        self._interval = interval
        self._idle_interval = idle_interval
        self._unknown_retries = max(1, int(unknown_retries))
        self._tap_gap = tap_gap
        self._settle_timeout = settle_timeout
        self._sleep = sleep
        self._position: Position | None = None
        self._last_fingerprint: str | None = None
        self._hint_hash: int | None = None
        self._rounds = 0
        self._unknown_attempts = 0
        self._unknown_reported = False
        self._next_wait = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ─── 生命周期 ─────────────────────────────────────

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._unknown_attempts = 0
        self._unknown_reported = False
        self._next_wait = self._interval
        self._thread = threading.Thread(
            target=self._run, name="yysls-chess-player", daemon=True)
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

    @property
    def position(self) -> Position | None:
        return self._position

    def _run(self) -> None:
        self._emit("scanning")
        while not self._stop.is_set():
            self._next_wait = self._interval
            if self._paused():
                self._emit("blocked")
                return
            if not self._tick():
                return
            self._stop.wait(self._next_wait)
        self._emit("paused")

    # ─── 单步 ─────────────────────────────────────────

    def _tick(self) -> bool:
        """跑一轮采样与决策；返回 False 表示循环应当结束。"""
        frame = self._capture()
        if frame is None:
            self._next_wait = self._idle_interval
            self._emit("capture_failed")
            return True
        if not self._present(frame, self._geometry):
            if self._position is not None:
                # 已经开局后棋盘消失：吃将收局后的胜负面板、或对局被关掉。
                done = self._finish_round(frame, "finished")
                return True if done is None else done
            self._next_wait = self._idle_interval
            self._emit("not_in_game")
            return True
        try:
            reading = self._read(frame, self._geometry)
        except Exception as error:  # noqa: BLE001 - 识别异常上报后停在原地
            self._error(error)
            self._emit("paused")
            return False
        self._notify_board(reading)
        fingerprint = reading.fingerprint()
        if self._last_fingerprint is not None and fingerprint != self._last_fingerprint:
            # 落子动画、选中高亮都会让盘面连续变化；拿中间帧建局面会把棋子读丢，
            # 实机上正是这样把已经成杀的局面读成「还没走」，于是又补了一手。
            self._last_fingerprint = fingerprint
            self._emit("settling")
            return True
        self._last_fingerprint = fingerprint

        if self._position is None:
            return self._bootstrap(frame, reading)
        return self._advance(frame, reading)

    # ─── 首次识别 ─────────────────────────────────────

    def _bootstrap(self, frame: np.ndarray, reading: BoardReading) -> bool:
        """逐子读兵种并建立跟踪局面；有认不出的棋子就留证后重试。"""
        if self._glyphs is None:
            self._error(RuntimeError("缺少兵种识别，无法建立局面"))
            self._emit("paused")
            return False
        kinds = [0] * SQUARES
        for index, color in enumerate(reading.cells):
            if color == COLOR_EMPTY:
                continue
            row, col = divmod(index, 9)
            kind = self._glyphs.read_kind(frame, row, col, color)
            if kind is None:
                self._unknown_attempts += 1
                if not self._unknown_reported:
                    self._report_failure(frame, f"交点({row},{col}) 认不出兵种")
                    self._unknown_reported = True
                if self._unknown_attempts >= self._unknown_retries:
                    self._emit("unknown_piece")
                    return False
                self._next_wait = self._idle_interval
                return True
            kinds[index] = kind
        self._unknown_attempts = 0
        self._unknown_reported = False
        try:
            # 重读兵种时保留原来的轮次：静止的盘面本身看不出该谁走。
            side = self._position.side if self._position is not None else self._our_side
            self._position = build_position(reading, kinds, side)
        except ValueError as error:
            self._error(error)
            self._emit("paused")
            return False
        self._emit("ready")
        self._notify_position()
        return self._advance(frame, reading)

    # ─── 同步与决策 ───────────────────────────────────

    def _advance(self, frame: np.ndarray, reading: BoardReading) -> bool:
        position = self._position
        if position is None:
            return self._bootstrap(frame, reading)

        changed, record, diff_count = self._diff_move_detail(reading, position)
        if not changed:
            return self._decide(frame, reading)

        if record is None:
            # 变化解释不通：整盘重读兵种，避免带着错误局面继续走。
            # 大幅变动（如换局/重开）时复位轮次到我方，避免永久卡在等待对方。
            if diff_count >= RESYNC_RESET_DIFFS:
                self._position = None
            self._emit("resync")
            return self._bootstrap(frame, reading)

        source = record.source[0] * 9 + record.source[1]
        target = record.target[0] * 9 + record.target[1]

        # 游戏本身是权威：实测对手会走进被我方控制的格子，按象棋规则属于非法着法，
        # 但盘面就是这样变的。这里只认「单子位移」，不拿规则去否决它。
        moved = position.board[source]
        position.make((source, target))
        self._notify_move(MoveRecord(record.source, record.target, moved))
        self._notify_position()
        self._emit("placed" if piece_side(moved) == self._our_side
                   else "opponent_moved")
        result = self._settle_result(frame)
        if result is None:
            return True
        if not result:
            return False
        return self._decide(frame, reading)

    def _settle_result(self, frame: np.ndarray) -> bool | None:
        """按将位存亡判定胜负；燕云以吃掉将帅收局，困毙不会结束对局。

        返回 True 继续对局、False 结束循环、None 表示已经切到下一局。
        """
        position = self._position
        if position is None:
            return True
        enemy = 1 - self._our_side
        our_king = any(
            piece and piece_side(piece) == self._our_side and piece_kind(piece) == KING
            for piece in position.board
        )
        enemy_king = any(
            piece and piece_side(piece) == enemy and piece_kind(piece) == KING
            for piece in position.board
        )
        if not enemy_king:
            return self._finish_round(frame, "won")
        if not our_king:
            return self._finish_round(frame, "lost")
        return True

    def _finish_round(self, frame: np.ndarray, result: str) -> bool | None:
        """一局收尾：开了自动下一局就去点右下角「再来一局」，否则结束循环。"""
        self._rounds += 1
        if not self._auto_next:
            self._emit(result)
            return False
        if self._next_limit and self._rounds >= self._next_limit:
            self._emit(result)
            self._emit("limit_reached")
            return False
        self._emit(_ROUND_STATES[result])
        if not self._wait_next_panel():
            self._emit("next_timeout")
            return False
        width, height = frame.shape[1], frame.shape[0]
        x, y = self._next_point(width, height)
        self._emit("next_round")
        self._tap(x, y)
        if not self._wait_next_board():
            self._emit("next_timeout")
            return False
        # 新残局的棋子、兵种与轮次全部重读，别把上一盘的局面带过去。
        self._position = None
        self._last_fingerprint = None
        self._hint_hash = None
        self._unknown_attempts = 0
        self._unknown_reported = False
        if self._on_round is not None:
            self._on_round(self._rounds)
        return None

    def _wait_next_panel(self) -> bool:
        """等胜负面板弹出：右下角出现浅色的「再来一局」按钮。"""
        deadline = time.monotonic() + max(0.0, self._next_timeout)
        while not self._stop.is_set():
            frame = self._capture()
            if frame is not None and self._next_present(frame):
                return True
            if time.monotonic() >= deadline:
                return False
            self._sleep(NEXT_POLL)
        return False

    def _wait_next_board(self) -> bool:
        """等新残局铺好：面板收起、棋盘重新出现且连读两帧一致。"""
        deadline = time.monotonic() + max(0.0, self._next_ready_timeout)
        self._sleep(NEXT_SETTLE)
        last = ""
        while not self._stop.is_set():
            frame = self._capture()
            if frame is not None and not self._next_present(frame):
                if self._present(frame, self._geometry):
                    try:
                        reading = self._read(frame, self._geometry)
                    except Exception as error:  # noqa: BLE001
                        self._error(error)
                        return False
                    self._notify_board(reading)
                    fingerprint = reading.fingerprint()
                    if fingerprint == last:
                        return True
                    last = fingerprint
            if time.monotonic() >= deadline:
                return False
            self._sleep(NEXT_POLL)
        return False

    def _diff_move(
        self, reading: BoardReading, position: Position
    ) -> tuple[bool, MoveRecord | None]:
        changed, record, _ = self._diff_move_detail(reading, position)
        return changed, record

    def _diff_move_detail(
        self, reading: BoardReading, position: Position
    ) -> tuple[bool, MoveRecord | None, int]:
        """把识别结果与跟踪局面比对，推导出唯一可能的单子位移与差异格数。"""
        expected = tuple(
            COLOR_EMPTY if not piece else color_of_piece(piece)
            for piece in position.board
        )
        diffs = [index for index in range(SQUARES) if reading.cells[index] != expected[index]]
        diff_count = len(diffs)
        if not diffs:
            return False, None, 0
        if diff_count != 2:
            return True, None, diff_count
        emptied = [index for index in diffs if reading.cells[index] == COLOR_EMPTY]
        filled = [index for index in diffs if reading.cells[index] != COLOR_EMPTY]
        if len(emptied) != 1 or len(filled) != 1:
            return True, None, diff_count
        source, target = emptied[0], filled[0]
        piece = position.board[source]
        if not piece:
            return True, None, diff_count
        if expected[target] not in (COLOR_EMPTY, _opposite(color_of_piece(piece))):
            # 目标格原先只能是自己人之外的空点或对方棋子
            return True, None, diff_count
        return True, MoveRecord(
            (source // 9, source % 9), (target // 9, target % 9), piece), diff_count

    def _decide(self, frame: np.ndarray, reading: BoardReading) -> bool:
        position = self._position
        if position is None:
            return self._bootstrap(frame, reading)
        if position.side != self._our_side:
            self._emit("waiting_opponent")
            return True
        if not self._place_moves:
            return self._hint(position)
        capture = self._king_capture_move()
        if capture is not None:
            # 实测燕云以吃将收局：能直接吃将就立即收，不再证明将死。
            return self._place(frame, reading, capture, None)
        return self._solve_and_place(frame, reading)

    def _hint(self, position: Position) -> bool:
        """只提示模式：解一次就停，把解法交给界面，等盘面变化后再解。"""
        if self._hint_hash == position.hash:
            return True
        self._hint_hash = position.hash
        solution = self._solve_position()
        if solution is not None and solution.line:
            if self._on_solution is not None:
                self._on_solution(solution)
            self._emit("hint_ready")
            return True
        plan = self._plan_fallback()
        if plan is None:
            self._emit("no_mate")
            return True
        move, score = plan
        if self._on_fallback is not None:
            self._on_fallback(move, score)
        self._emit("fallback")
        return True

    def _plan_fallback(self) -> tuple[tuple[int, int], int] | None:
        """没有将死时的兜底：按子力与位置给出最好的一手。"""
        if self._position is None:
            return None
        try:
            return self._fallback(self._position.copy(), depth=self._eval_depth,
                                  time_budget=self._eval_budget)
        except Exception as error:  # noqa: BLE001
            self._error(error)
            return None

    def _solve_position(self) -> MateSolution | None:
        self._emit("solving")
        try:
            return self._solve(
                self._position.copy(),
                max_plies=self._solve_plies,
                time_budget=self._solve_budget,
            )
        except Exception as error:  # noqa: BLE001
            self._error(error)
            return None

    def _king_capture_move(self) -> tuple[int, int] | None:
        """找一步能直接吃到对方将帅的着法；找不到返回 None。"""
        position = self._position
        if position is None:
            return None
        side = position.side
        enemy = 1 - side
        king = position.kings[enemy]
        if king < 0:
            return None
        for move in position.pseudo_moves(side, allow_king_capture=True):
            if move[1] != king:
                continue
            position.make(move)
            safe = not position.is_attacked(position.kings[side], enemy)
            position.unmake()
            if safe:
                return move
        return None

    def _solve_and_place(self, frame: np.ndarray, reading: BoardReading) -> bool:
        solution = self._solve_position()
        if solution is not None and solution.line:
            if self._on_solution is not None:
                self._on_solution(solution)
            return self._place(frame, reading, solution.line[0], solution)
        plan = self._plan_fallback()
        if plan is None:
            self._emit("no_mate")
            return False
        move, score = plan
        self._emit("fallback")
        if self._on_fallback is not None:
            self._on_fallback(move, score)
        return self._place(frame, reading, move, None)

    def _place(self, frame: np.ndarray, reading: BoardReading, move: tuple[int, int],
               solution: MateSolution | None) -> bool:
        height = frame.shape[0]
        source = divmod(move[0], 9)
        target = divmod(move[1], 9)
        piece = self._position.board[move[0]]
        color = color_of_piece(piece)
        x0, y0 = self._geometry.point(source[0], source[1], height)
        x1, y1 = self._geometry.point(target[0], target[1], height)
        self._emit("placing")
        self._tap(x0, y0)
        self._sleep(self._tap_gap)
        if self._stop.is_set():
            return False
        self._tap(x1, y1)
        if not self._wait_arrival(move[0], move[1], color):
            self._emit("place_failed")
            note = (f"首着 {move} 点了没有反应" if solution is None
                    else f"{solution.mate_in} 步杀首着 {move} 点了没有反应")
            self._report_failure(frame, note)
            return False
        # 我方这步已按「起点空、落点是我方该子」在盘面上确认，直接并入局面，
        # 不必再等一次差分——实机上正是多等一帧，把动画当成了另一手棋。
        self._position.make(move)
        self._notify_move(MoveRecord(source, target, piece))
        self._notify_position()
        self._emit("placed")
        result = self._settle_result(frame)
        return True if result is None else result

    def _wait_arrival(self, source_sq: int, target_sq: int, color: int) -> bool:
        """等这步真正落到盘面上：起点空了、落点出现了我方该子。"""
        source = divmod(source_sq, 9)
        target = divmod(target_sq, 9)
        deadline = time.monotonic() + max(0.0, self._settle_timeout)
        while not self._stop.is_set():
            frame = self._capture()
            if frame is not None:
                if not self._present(frame, self._geometry):
                    # 吃将后游戏会盖上胜利面板，棋盘被遮住也算这步成功。
                    return True
                try:
                    reading = self._read(frame, self._geometry)
                except Exception as error:  # noqa: BLE001
                    self._error(error)
                    return False
                self._notify_board(reading)
                if (reading.at(source[0], source[1]) == COLOR_EMPTY
                        and reading.at(target[0], target[1]) == color):
                    return True
            if time.monotonic() >= deadline:
                return False
            self._sleep(SETTLE_POLL)
        return False

    # ─── 回调 ─────────────────────────────────────────

    def _paused(self) -> bool:
        return bool(self._should_pause is not None and self._should_pause())

    def _emit(self, state: str) -> None:
        if self._on_state is not None:
            self._on_state(state)

    def _notify_board(self, reading: BoardReading) -> None:
        if self._on_board is not None:
            self._on_board(reading)

    def _notify_move(self, record: MoveRecord) -> None:
        if self._on_move is not None:
            self._on_move(record)

    def _notify_position(self) -> None:
        """把跟踪的局面快照发给界面；元组不可变，跨线程读也安全。"""
        if self._on_position is not None and self._position is not None:
            self._on_position(tuple(self._position.board))

    def _error(self, error: Exception) -> None:
        if self._on_error is not None:
            self._on_error(error)

    def _report_failure(self, frame: np.ndarray, note: str) -> None:
        if self._on_failure_frame is None:
            return
        try:
            self._on_failure_frame(frame, note)
        except Exception as error:  # noqa: BLE001 - 留证失败不能盖掉失败上报
            self._error(error)


def build_glyph_reader(ocr: object, geometry: BoardGeometry = DEFAULT_GEOMETRY) -> GlyphReader:
    """把宿主 OCR 引擎包成兵种识别器：按可信度从高到低取第一条命中兵种的文本。"""

    def recognize(patch: np.ndarray) -> list[str]:
        recognize_method = getattr(ocr, "recognize", None)
        if not callable(recognize_method):
            return []
        results = list(recognize_method(patch))
        results.sort(
            key=lambda item: float(getattr(item, "confidence", 0.0) or 0.0),
            reverse=True,
        )
        return [str(getattr(item, "text", "") or "") for item in results]

    return GlyphReader(recognize, geometry)


__all__ = [
    "DEFAULT_INTERVAL",
    "NEXT_PANEL_TIMEOUT",
    "NEXT_READY_TIMEOUT",
    "SOLVE_MAX_PLIES",
    "SOLVE_TIME_BUDGET",
    "TAP_GAP",
    "ChessPlayer",
    "MoveRecord",
    "build_glyph_reader",
]
