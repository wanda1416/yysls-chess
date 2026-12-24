"""落子状态机回归：用假游戏驱动整条链路，不启线程、不碰真实像素。"""
from __future__ import annotations

import numpy as np

from yysls_chess.core.rules import (
    BLACK,
    CHARIOT,
    KING,
    RED,
    Position,
    make_piece,
    piece_kind,
    piece_side,
    square,
)
from yysls_chess.core.vision import (
    COLOR_EMPTY,
    DEFAULT_GEOMETRY,
    BoardReading,
    color_of_piece,
)
from yysls_chess.runtime.player import ChessPlayer

FRAME_HEIGHT = 1260
FRAME = np.zeros((FRAME_HEIGHT, 2800, 3), dtype=np.uint8)

#: 红方车(5,0) 平到 (5,4) 即成杀。
MATE_IN_ONE_FEN = "4k4/3P1P3/9/9/9/R8/9/9/9/3K5 r"
#: 双车错：红方先走，两步成杀，黑方在第一手后还有应着。
MATE_IN_TWO_FEN = "3k5/9/R8/9/9/R8/9/9/9/5K3 r"
#: 只剩两个将，红方走不出杀。
NO_MATE_FEN = "9/4k4/9/9/9/9/9/9/9/3K5 r"
#: 自动下一局后点出来的新残局。
NEXT_FEN = "4k4/3P1P3/9/9/9/R8/9/9/9/3K5 r"
#: 「再来一局」按钮中心（实机 2800×1260 标定）。
NEXT_POINT = (2225, 1136)


def _square_at(x: int, y: int) -> int:
    """按交点最近的规则反查截图坐标对应的格号。"""
    best = (10 ** 9, 0)
    for index in range(90):
        row, col = divmod(index, 9)
        px, py = DEFAULT_GEOMETRY.point(row, col, FRAME_HEIGHT)
        distance = abs(px - x) + abs(py - y)
        if distance < best[0]:
            best = (distance, index)
    return best[1]


class FakeGame:
    """假游戏：点两次就把这步走到盘面上，可选择对点击不作反应。"""

    def __init__(self, position: Position, *, responsive: bool = True) -> None:
        self.position = position
        self.responsive = responsive
        self.pending_source: int | None = None
        self.taps: list[tuple[int, int]] = []
        self.moves: list[tuple[int, int]] = []

    def reading(self) -> BoardReading:
        return BoardReading(tuple(
            COLOR_EMPTY if not piece else color_of_piece(piece)
            for piece in self.position.board))

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))
        if not self.responsive:
            return
        index = _square_at(x, y)
        if self.pending_source is None:
            self.pending_source = index
            return
        source, target = self.pending_source, index
        self.pending_source = None
        self.moves.append((source, target))
        self.position.make((source, target))

    def tap_square(self, row: int, col: int) -> None:
        x, y = DEFAULT_GEOMETRY.point(row, col, FRAME_HEIGHT)
        self.tap(x, y)


class FakeGlyphs:
    """兵种直接取自假游戏的局面，等价于 OCR 全部认对。"""

    def __init__(self, game: FakeGame) -> None:
        self._game = game
        self.reads = 0

    def read_kind(self, frame: np.ndarray, row: int, col: int,
                  color: int) -> int | None:
        self.reads += 1
        piece = self._game.position.at(row, col)
        return piece & 7 if piece else None


def _build(position: Position, *, responsive: bool = True, place_moves: bool = True):
    game = FakeGame(position, responsive=responsive)
    states: list[str] = []
    moves: list = []
    solutions: list = []
    player = ChessPlayer(
        capture=lambda: FRAME,
        tap=game.tap,
        glyphs=FakeGlyphs(game),
        read=lambda frame, geometry: game.reading(),
        present=lambda frame, geometry: True,
        on_state=states.append,
        on_move=moves.append,
        on_solution=solutions.append,
        settle_timeout=0.0,
        solve_plies=5,
        solve_budget=5.0,
        place_moves=place_moves,
        sleep=lambda seconds: None,
    )
    return game, player, states, moves, solutions


def test_places_mating_move_then_waits() -> None:
    game, player, states, moves, solutions = _build(Position.from_fen(MATE_IN_ONE_FEN))
    assert player._tick() is True
    assert "placing" in states and "placed" in states
    assert solutions and solutions[0].mate_in == 1
    assert len(game.taps) == 2
    assert len(game.moves) == 1
    first = solutions[0].line[0]
    assert moves[0].source == divmod(first[0], 9)
    assert moves[0].target == divmod(first[1], 9)

    # 燕云不以困毙收局，将还在就继续等对手
    assert player._tick() is True            # 落子后画面变了，先等稳定
    assert "settling" in states
    assert player._tick() is True
    assert "waiting_opponent" in states


def test_captures_the_general_to_finish() -> None:
    """实测燕云以吃掉将帅收局，因此吃将优先于证明杀棋。"""
    game, player, states, moves, _solutions = _build(
        Position.from_fen("4k4/9/9/9/9/9/9/9/4R4/4K4 r"))
    assert player._tick() is False
    assert "won" in states
    assert len(game.moves) == 1
    assert len(moves) == 1
    assert moves[0].target == (0, 4)


def test_settles_instead_of_placing_a_second_move() -> None:
    """实机踩过的坑：落子后画面还在变，不能据此再补一手。"""
    game, player, states, _moves, _solutions = _build(
        Position.from_fen(MATE_IN_TWO_FEN))
    for _ in range(6):
        assert player._tick() is True
    assert len(game.taps) == 2               # 只点了首着那一对
    assert "waiting_opponent" in states
    assert "place_failed" not in states


def test_place_failure_stops_the_loop() -> None:
    game, player, states, _moves, solutions = _build(
        Position.from_fen(MATE_IN_ONE_FEN), responsive=False)
    assert player._tick() is False
    assert "placing" in states
    assert "place_failed" in states
    assert game.moves == []
    assert solutions and solutions[0].mate_in == 1


def test_unexplained_change_triggers_resync() -> None:
    game, player, states, _moves, _solutions = _build(
        Position.from_fen(MATE_IN_TWO_FEN))
    assert player._tick() is True            # 首轮：识别 + 落子
    assert player._tick() is True            # 落子后画面变了，先等稳定
    assert player._tick() is True            # 轮到黑方，只等待
    assert "waiting_opponent" in states
    assert len(game.taps) == 2

    # 凭空多出一枚红兵：不可能是单子位移
    game.position.board[square(4, 4)] = make_piece(RED, 7)
    assert player._tick() is True            # 画面变了，先等稳定
    assert "settling" in states
    assert player._tick() is True            # 稳定后整盘重读
    assert "resync" in states
    assert player.position is not None
    assert player.position.at(4, 4) == make_piece(RED, 7)
    assert player.position.side == 1         # 重读后仍记得该黑方走


def test_opponent_illegal_move_is_accepted() -> None:
    """实测对手会走进被控制的格子，插件按盘面认账而不是判错停手。"""
    game, player, states, _moves, _solutions = _build(
        Position.from_fen(MATE_IN_TWO_FEN))
    assert player._tick() is True
    assert player._tick() is True
    assert player._tick() is True
    assert "waiting_opponent" in states

    game.tap_square(0, 3)                    # 黑将从 (0,3) 直接飞到宫外 (3,3)
    game.tap_square(3, 3)
    assert player._tick() is True            # 等画面稳定
    assert player._tick() is False           # 认下这步，随即吃将收局
    assert "opponent_moved" in states
    assert "won" in states
    assert player.position is not None
    assert player.position.at(3, 3) == make_piece(RED, CHARIOT)   # 车吃掉了将


def test_hint_mode_never_taps_and_solves_once() -> None:
    """只提示模式：给解法但一下都不点，同一局面不重复求解。"""
    game, player, states, _moves, solutions = _build(
        Position.from_fen(MATE_IN_TWO_FEN), place_moves=False)
    for _ in range(4):
        assert player._tick() is True
    assert game.taps == []
    assert len(solutions) == 1
    assert "hint_ready" in states


def test_no_mate_falls_back_to_best_move() -> None:
    """没有将死时不再停手：按子力给出一手，照常落子。"""
    game, player, states, _moves, solutions = _build(Position.from_fen(NO_MATE_FEN))
    assert player._tick() is True
    assert "fallback" in states
    assert "no_mate" not in states
    assert len(game.taps) == 2
    assert solutions == []


def test_board_gone_after_start_finishes_the_game() -> None:
    """吃将后游戏会盖上胜利面板，棋盘消失即视为对局结束。"""
    game = FakeGame(Position.from_fen(MATE_IN_TWO_FEN))
    visible = {"value": True}
    states: list[str] = []
    player = ChessPlayer(
        capture=lambda: FRAME,
        tap=game.tap,
        glyphs=FakeGlyphs(game),
        read=lambda frame, geometry: game.reading(),
        present=lambda frame, geometry: visible["value"],
        on_state=states.append,
        settle_timeout=0.0,
        solve_plies=5,
        solve_budget=5.0,
        sleep=lambda seconds: None,
    )
    assert player._tick() is True
    visible["value"] = False
    assert player._tick() is False
    assert "finished" in states


class RoundsGame:
    """假对局 + 胜负面板：点「再来一局」就换一盘新残局。"""

    def __init__(self, position: Position) -> None:
        self.game = FakeGame(position)
        self.panel = False
        self.panel_enabled = True
        self.next_taps: list[tuple[int, int]] = []

    def panel_open(self) -> bool:
        return self.panel and self.panel_enabled

    def reading(self) -> BoardReading:
        return self.game.reading()

    def tap(self, x: int, y: int) -> None:
        if (x, y) == NEXT_POINT:
            self.next_taps.append((x, y))
            self.panel = False
            self.game.position = Position.from_fen(NEXT_FEN)
            return
        self.game.tap(x, y)
        self.panel = not self._both_kings_alive()

    def _both_kings_alive(self) -> bool:
        sides = {
            piece_side(piece)
            for piece in self.game.position.board
            if piece and piece_kind(piece) == KING
        }
        return sides == {RED, BLACK}


def _build_rounds(
    position: Position,
    *,
    next_limit: int = 10,
    next_timeout: float = 8.0,
    place_moves: bool = True,
):
    fake = RoundsGame(position)
    states: list[str] = []
    rounds: list[int] = []
    player = ChessPlayer(
        capture=lambda: FRAME,
        tap=fake.tap,
        glyphs=FakeGlyphs(fake.game),
        read=lambda frame, geometry: fake.reading(),
        present=lambda frame, geometry: not fake.panel_open(),
        next_present=lambda frame: fake.panel_open(),
        next_point=lambda width, height: NEXT_POINT,
        on_state=states.append,
        on_round=rounds.append,
        settle_timeout=0.0,
        solve_plies=5,
        solve_budget=5.0,
        auto_next=True,
        next_limit=next_limit,
        next_timeout=next_timeout,
        place_moves=place_moves,
        sleep=lambda seconds: None,
    )
    return fake, player, states, rounds


def test_auto_next_taps_play_again_and_starts_a_new_round() -> None:
    """吃掉将帅后自动点右下角「再来一局」，新残局要重新整盘识别。"""
    fake, player, states, rounds = _build_rounds(
        Position.from_fen("4k4/9/9/9/9/9/9/9/4R4/4K4 r"))
    assert player._tick() is True
    assert "round_won" in states
    assert "next_round" in states
    assert fake.next_taps == [NEXT_POINT]
    assert rounds == [1]
    assert player.position is None           # 新残局还没重读

    assert player._tick() is True            # 重读新残局，照常接着走
    assert "ready" in states
    assert player.position is not None


def test_auto_next_stops_at_the_round_limit() -> None:
    """局数上限挡住无限刷：走满就停，不再点面板。"""
    fake, player, states, _rounds = _build_rounds(
        Position.from_fen("4k4/9/9/9/9/9/9/9/4R4/4K4 r"), next_limit=1)
    assert player._tick() is False
    assert "won" in states
    assert "limit_reached" in states
    assert fake.next_taps == []


def test_auto_next_gives_up_when_the_panel_never_shows() -> None:
    """面板没弹出来就别乱点：报「没等到下一局」并停手。"""
    fake, player, states, _rounds = _build_rounds(
        Position.from_fen("4k4/9/9/9/9/9/9/9/4R4/4K4 r"), next_timeout=0.0)
    fake.panel_enabled = False
    assert player._tick() is False
    assert "next_timeout" in states
    assert fake.next_taps == []


def test_auto_next_continues_after_a_panel_without_a_king_capture() -> None:
    """只提示模式下用户自己赢了：棋盘先被面板盖住，也要能接着下一局。"""
    fake, player, states, rounds = _build_rounds(
        Position.from_fen(MATE_IN_TWO_FEN), place_moves=False)
    assert player._tick() is True            # 建局面 + 给提示
    assert "hint_ready" in states
    fake.panel = True                        # 用户把对方将吃掉，面板盖住棋盘
    assert player._tick() is True
    assert "round_finished" in states
    assert fake.next_taps == [NEXT_POINT]
    assert rounds == [1]


def test_external_engine_mode_plays_the_engine_move() -> None:
    """外部引擎模式：内置求解让位，直接走引擎给的一手。"""
    import sys
    from pathlib import Path

    from yysls_chess.runtime.ucci import UcciEngine, engine_fallback

    fixture = Path(__file__).resolve().parent / "fixtures" / "fake_ucci_engine.py"
    # a4a1：红车(5,0) 沿直线退到 (8,0)，在这个局面里是合法着法
    engine = UcciEngine(sys.executable, args=[str(fixture), "a4a1"], timeout=10.0)
    game = FakeGame(Position.from_fen("4k4/3P1P3/9/9/9/R8/9/9/9/3K5 r"))
    states: list[str] = []
    player = ChessPlayer(
        capture=lambda: FRAME,
        tap=game.tap,
        glyphs=FakeGlyphs(game),
        read=lambda frame, geometry: game.reading(),
        present=lambda frame, geometry: True,
        solve=lambda position, **kwargs: None,
        fallback=engine_fallback(engine, movetime_ms=50),
        on_state=states.append,
        settle_timeout=0.0,
        sleep=lambda seconds: None,
    )
    try:
        assert player._tick() is True
    finally:
        engine.close()
    assert "fallback" in states
    assert game.moves == [(5 * 9 + 0, 8 * 9 + 0)]


def test_unknown_piece_stops_after_retry_limit_with_single_failure_frame() -> None:
    """兵种连续认不出达到上限时必须停手，且只写一次留证图，避免无限 OCR 与刷盘。"""

    class AlwaysUnknownGlyphs:
        def read_kind(self, frame, row, col, color):
            return None

    game = FakeGame(Position.from_fen(MATE_IN_ONE_FEN))
    states: list[str] = []
    failure_frames: list[str] = []
    player = ChessPlayer(
        capture=lambda: FRAME,
        tap=game.tap,
        glyphs=AlwaysUnknownGlyphs(),
        read=lambda frame, geometry: game.reading(),
        present=lambda frame, geometry: True,
        on_state=states.append,
        on_failure_frame=lambda _frame, note: failure_frames.append(note),
        unknown_retries=3,
        sleep=lambda seconds: None,
    )
    assert player._tick() is True
    assert player._tick() is True
    assert "unknown_piece" not in states
    assert player._tick() is False
    assert states[-1] == "unknown_piece"
    assert len(failure_frames) == 1


def test_large_resync_while_waiting_opponent_resets_side_to_our_turn() -> None:
    """在等待对方时发生大面积盘面重同步（>=4 格变动），应复位为我方先手。"""
    game, player, states, _moves, _solutions = _build(
        Position.from_fen(MATE_IN_TWO_FEN))
    assert player._tick() is True            # 我方落子
    assert player._tick() is True            # settling
    assert player._tick() is True            # waiting_opponent (side == 1)
    assert player.position is not None
    assert player.position.side == 1

    # 换一盘完全不同的残局（>= 4 格差异）
    game.position = Position.from_fen(MATE_IN_ONE_FEN)
    assert player._tick() is True            # settling
    assert player._tick() is True            # resync + 复位为红方先手并直接求解落子
    assert "resync" in states
    assert len(game.taps) == 4               # 再次落子，未卡死在 waiting_opponent
