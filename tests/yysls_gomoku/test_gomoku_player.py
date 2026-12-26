"""对弈状态机：一回合只落一子、非我方回合不点、二段确认与失败即停。"""
from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
from lvjiang.apps.yysls_gomoku.core.board import (
    BLACK,
    EMPTY,
    BoardLayout,
    BoardState,
)
from lvjiang.apps.yysls_gomoku.core.player import (
    GomokuPlayer,
    MoveRecord,
    build_confirm_finder,
    build_result_detector,
)

FRAME = np.zeros((1260, 2800, 3), dtype=np.uint8)
LAYOUT = BoardLayout()
CONFIRM_POINT = (2400, 1100)


class FakeGame:
    """把「点坐标 → 棋盘出现棋子」的真实交互简化成可脚本化的假棋盘。"""

    def __init__(self, stones: dict[tuple[int, int], int] | None = None,
                 *, our_color: int = BLACK, taps_to_place: int = 1,
                 confirm_point: tuple[int, int] | None = None) -> None:
        self.grid = [[EMPTY] * 15 for _ in range(15)]
        for (row, col), color in (stones or {}).items():
            self.grid[row][col] = color
        self.our_color = our_color
        self.taps_to_place = taps_to_place
        self.confirm_point = confirm_point
        self.taps: list[tuple[int, int]] = []
        self._pending: tuple[int, int] | None = None
        self._cell: tuple[int, int] | None = None
        self._cell_taps = 0

    def capture(self) -> np.ndarray:
        return FRAME

    def present(self, frame: np.ndarray, layout: BoardLayout) -> bool:
        return True

    def read(self, frame: np.ndarray, layout: BoardLayout) -> BoardState:
        return BoardState(tuple(tuple(line) for line in self.grid))

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))
        if self.confirm_point is not None and (x, y) == self.confirm_point:
            if self._pending is not None:
                row, col = self._pending
                self.grid[row][col] = self.our_color
            return
        cell = self._cell_at(x, y)
        self._pending = cell
        if cell == self._cell:
            self._cell_taps += 1
        else:
            self._cell = cell
            self._cell_taps = 1
        if self._cell_taps >= self.taps_to_place:
            self.grid[cell[0]][cell[1]] = self.our_color

    @staticmethod
    def _cell_at(x: int, y: int) -> tuple[int, int]:
        height, width = FRAME.shape[:2]
        col = int(round((x / width - LAYOUT.left) / LAYOUT.step_x))
        row = int(round((y / height - LAYOUT.top) / LAYOUT.step_y))
        return row, col


def make_player(game: FakeGame, recorder: Recorder, *, our_color: int = BLACK,
                confirm=None, result=None, present=None,
                place_timeout: float = 0.05,
                confirm_wait: float = 0.05,
                on_failure_frame=None) -> GomokuPlayer:
    return GomokuPlayer(
        capture=game.capture,
        tap=game.tap,
        our_color=our_color,
        confirm=confirm,
        result=result,
        read=game.read,
        present=present if present is not None else game.present,
        should_pause=lambda: False,
        on_state=recorder.on_state,
        on_move=recorder.on_move,
        on_failure_frame=on_failure_frame,
        tap_gap=0.0,
        place_timeout=place_timeout,
        confirm_timeout=place_timeout,
        confirm_wait=confirm_wait,
        interval=0.005,
    )


class Recorder:
    def __init__(self) -> None:
        self.states: list[str] = []
        self.moves: list[MoveRecord] = []
        self._event = threading.Event()
        self._wanted: set[str] = set()
        self._want_move = False

    def expect(self, *states: str, move: bool = False) -> None:
        self._wanted = set(states)
        self._want_move = move
        self._event.clear()

    def on_state(self, state: str) -> None:
        self.states.append(state)
        if state in self._wanted:
            self._event.set()

    def on_move(self, record: MoveRecord) -> None:
        self.moves.append(record)
        if self._want_move:
            self._event.set()

    def wait(self, timeout: float = 3.0) -> bool:
        return self._event.wait(timeout)


def run_until(player: GomokuPlayer, recorder: Recorder, timeout: float = 3.0) -> bool:
    player.start()
    try:
        return recorder.wait(timeout)
    finally:
        player.stop(timeout=1.0)


def test_places_exactly_one_move_per_turn() -> None:
    game = FakeGame()
    recorder = Recorder()
    player = make_player(game, recorder)

    recorder.expect(move=True)
    assert run_until(player, recorder), "没有在轮到我方时落子"
    assert len(game.taps) == 2, "落子要点两下：先确定坐标，再落子"
    assert game.taps[0] == game.taps[1] == LAYOUT.point(7, 7, 2800, 1260)
    assert recorder.moves[0] == MoveRecord(7, 7, BLACK, False)


def test_second_tap_is_what_places_the_stone() -> None:
    """第一下只落光标：游戏要两下同一交叉点才真正落子。"""
    game = FakeGame(taps_to_place=2)
    recorder = Recorder()
    player = make_player(game, recorder)

    recorder.expect(move=True)
    assert run_until(player, recorder), "第二下点击没有落子"
    assert len(game.taps) == 2
    assert recorder.moves[0].confirmed is False


def test_waits_when_opponent_to_move() -> None:
    game = FakeGame({(7, 7): BLACK}, our_color=BLACK)
    recorder = Recorder()
    player = make_player(game, recorder)

    recorder.expect("waiting_opponent")
    assert run_until(player, recorder), "对方回合应停在等待态"
    assert game.taps == []


def test_two_step_confirm_places_stone_after_button() -> None:
    """两根点击都不落子时，去点画面上的「落子」按钮并算作确认落子。"""
    game = FakeGame(taps_to_place=99, confirm_point=CONFIRM_POINT)
    recorder = Recorder()
    player = make_player(game, recorder, confirm=lambda _frame: CONFIRM_POINT)

    recorder.expect(move=True)
    assert run_until(player, recorder), "二段确认没有落子"
    assert game.taps[0] == game.taps[1] == LAYOUT.point(7, 7, 2800, 1260)
    assert game.taps[-1] == CONFIRM_POINT
    assert recorder.moves[0].confirmed is True


def test_failed_placement_stops_instead_of_clicking_again() -> None:
    game = FakeGame(taps_to_place=99)
    recorder = Recorder()
    player = make_player(game, recorder, confirm=None, place_timeout=0.0)

    recorder.expect("place_failed")
    assert run_until(player, recorder), "落子失败没有上报"
    assert len(game.taps) == 2, "同一局面不允许反复点击"
    assert recorder.states.count("placing") == 1


def test_reports_win_without_placing() -> None:
    stones = {(7, col): BLACK for col in range(5, 10)}
    game = FakeGame(stones, our_color=BLACK)
    recorder = Recorder()
    player = make_player(game, recorder)

    recorder.expect("won")
    assert run_until(player, recorder), "五连后应报告获胜"
    assert game.taps == []


class FakeOcr:
    """只回放固定文本的 OCR 假实现，用来验证按钮文字的匹配规则。"""

    def __init__(self, items: list[tuple[str, tuple[int, int, int, int]]]):
        self._items = items

    def recognize(self, frame: np.ndarray) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                text=text,
                bbox=[(box[0], box[1]), (box[2], box[1]),
                      (box[2], box[3]), (box[0], box[3])],
            )
            for text, box in self._items
        ]


def test_confirm_finder_ignores_spaces_in_button_text() -> None:
    """OCR 常把「落子」读成「落 子」，匹配前必须去掉空白。"""
    finder = build_confirm_finder(FakeOcr([("落 子", (100, 20, 200, 60))]))
    assert finder(FRAME) == (150, 40)


def test_confirm_finder_prefers_coordinate_button() -> None:
    """两个按钮都在时先点「确定坐标」，再点「落子」。"""
    finder = build_confirm_finder(FakeOcr([
        ("落 子", (900, 20, 1000, 60)),
        ("确定坐标", (100, 20, 300, 60)),
    ]))
    assert finder(FRAME) == (200, 40)


def test_confirm_button_appearing_later_is_still_clicked() -> None:
    """按钮跟着光标动画淡入，出现得比第一帧晚也不能直接判失败。"""
    game = FakeGame(taps_to_place=99, confirm_point=CONFIRM_POINT)
    recorder = Recorder()
    calls = {"count": 0}

    def confirm(_frame):
        calls["count"] += 1
        return None if calls["count"] <= 2 else CONFIRM_POINT

    player = make_player(game, recorder, confirm=confirm, confirm_wait=0.6)

    recorder.expect(move=True)
    assert run_until(player, recorder), "确认按钮晚出现时没有落子"
    assert recorder.moves[0].confirmed is True


def test_failure_reports_frame_for_diagnostics() -> None:
    """落子失败要把画面留证，否则线上只能看到一句「落子失败」。"""
    game = FakeGame(taps_to_place=99)
    recorder = Recorder()
    notes: list[str] = []
    player = make_player(
        game, recorder,
        confirm=lambda _frame: None,
        place_timeout=0.0,
        on_failure_frame=lambda _frame, note: notes.append(note),
    )

    recorder.expect("place_failed")
    assert run_until(player, recorder), "落子失败没有上报"
    assert notes and "确认按钮" in notes[0]


def test_result_screen_ends_the_match() -> None:
    """棋盘看不见且画面是结算页时，本局要结束而不是一直空转。"""
    game = FakeGame()
    recorder = Recorder()
    player = make_player(
        game, recorder,
        present=lambda _frame, _layout: False,
        result=lambda _frame: True,
    )

    recorder.expect("finished")
    assert run_until(player, recorder), "结算页没有结束本局"
    assert game.taps == []


def test_result_detector_requires_gomoku_context_for_continue() -> None:
    """「继续」在很多界面都有，必须和奖励/对局同屏才算结算页。"""
    only_continue = build_result_detector(FakeOcr([("继 续", (0, 0, 40, 20))]))
    assert only_continue(FRAME) is False
    with_reward = build_result_detector(FakeOcr([
        ("继 续", (0, 0, 40, 20)),
        ("获得奖励", (100, 400, 300, 440)),
    ]))
    assert with_reward(FRAME) is True
    replay = build_result_detector(FakeOcr([("再来一局", (0, 0, 120, 40))]))
    assert replay(FRAME) is True


def test_warm_up_exception_terminates_thread() -> None:
    """预热阶段异常时必须退出线程，不能成为脱离 UI 的孤儿线程。"""
    game = FakeGame()
    recorder = Recorder()
    errors: list[Exception] = []

    def bad_confirm(_frame):
        raise RuntimeError("OCR 引擎不可用")

    player = GomokuPlayer(
        capture=game.capture,
        tap=game.tap,
        confirm=bad_confirm,
        read=game.read,
        present=game.present,
        should_pause=lambda: False,
        on_state=recorder.on_state,
        on_error=errors.append,
        interval=0.005,
    )
    recorder.expect("paused")
    player.start()
    try:
        assert recorder.wait(2.0)
        assert player._thread is not None
        player._thread.join(1.0)
        assert not player._thread.is_alive()
    finally:
        player.stop(timeout=1.0)
    assert errors and isinstance(errors[0], RuntimeError)
    assert game.taps == []


def test_settle_finished_terminates_thread_even_when_board_visible(monkeypatch) -> None:
    """五连后即使棋盘仍可见，识别到结算页后必须真正退出线程。"""
    from lvjiang.apps.yysls_gomoku.core import player as player_mod

    monkeypatch.setattr(player_mod, "IDLE_INTERVAL", 0.01)
    monkeypatch.setattr(player_mod, "RESULT_CHECK_INTERVAL", 0.0)
    stones = {(7, col): BLACK for col in range(5, 10)}
    game = FakeGame(stones, our_color=BLACK)
    recorder = Recorder()
    player = make_player(game, recorder, result=lambda _frame: True)

    recorder.expect("finished")
    player.start()
    try:
        assert recorder.wait(2.0)
        assert player._thread is not None
        player._thread.join(1.0)
        assert not player._thread.is_alive()
    finally:
        player.stop(timeout=1.0)
    assert "won" in recorder.states
    assert "finished" in recorder.states


def test_settle_respects_should_pause(monkeypatch) -> None:
    """结算等待期收到宿主运行暂停信号时，应上报 blocked 并退出线程。"""
    from lvjiang.apps.yysls_gomoku.core import player as player_mod

    monkeypatch.setattr(player_mod, "IDLE_INTERVAL", 0.01)
    stones = {(7, col): BLACK for col in range(5, 10)}
    game = FakeGame(stones, our_color=BLACK)
    recorder = Recorder()
    paused = {"flag": False}

    def on_state(state: str) -> None:
        if state == "won":
            paused["flag"] = True
        recorder.on_state(state)

    player = GomokuPlayer(
        capture=game.capture,
        tap=game.tap,
        our_color=BLACK,
        read=game.read,
        present=game.present,
        should_pause=lambda: paused["flag"],
        on_state=on_state,
        interval=0.005,
    )
    recorder.expect("blocked")
    player.start()
    try:
        assert recorder.wait(2.0)
        assert player._thread is not None
        player._thread.join(1.0)
        assert not player._thread.is_alive()
    finally:
        player.stop(timeout=1.0)
