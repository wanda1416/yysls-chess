"""规则层回归：以设备实测标定的残局盘面为主，另配各兵种的边界局面。"""
from __future__ import annotations

from yysls_chess.core.rules import (
    BLACK,
    CHARIOT,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    RED,
    Position,
    make_piece,
    square,
)

#: 2800×1260 实机截图读出的盘面：黑将(2,5)，红帅(9,3)、相(7,4)、相(9,6)、
#: 马(8,7)、车(8,8)、车(9,8)、兵(6,8)，红先。
CALIBRATED_FEN = "9/9/5k3/9/9/9/8P/4B4/7NR/3K2B1R r"


def _moves_from(position: Position, row: int, col: int) -> set[tuple[int, int]]:
    start = square(row, col)
    return {
        divmod(target, 9) for source, target in position.legal_moves()
        if source == start
    }


def test_standard_opening_has_forty_four_moves() -> None:
    """独立校验：中国象棋开局红方的合法着法公认是 44 步。"""
    position = Position.from_fen(
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR r")
    assert len(position.legal_moves()) == 44


def test_calibrated_position_round_trips() -> None:
    position = Position.from_fen(CALIBRATED_FEN)
    assert position.fen() == CALIBRATED_FEN
    assert position.side == RED


def test_calibrated_position_pieces() -> None:
    position = Position.from_fen(CALIBRATED_FEN)
    assert position.at(2, 5) == make_piece(BLACK, KING)
    assert position.at(9, 3) == make_piece(RED, KING)
    assert position.at(7, 4) == make_piece(RED, ELEPHANT)
    assert position.at(9, 6) == make_piece(RED, ELEPHANT)
    assert position.at(8, 7) == make_piece(RED, HORSE)
    assert position.at(8, 8) == make_piece(RED, CHARIOT)
    assert position.at(9, 8) == make_piece(RED, CHARIOT)
    assert position.at(6, 8) == make_piece(RED, PAWN)
    assert position.at(0, 0) == 0
    assert not position.in_check()


def test_calibrated_position_legal_moves() -> None:
    """整盘合法着法快照：识别与规则任何一侧走样都会在这里露出来。"""
    position = Position.from_fen(CALIBRATED_FEN)
    expected = {
        (62, 53),                                        # 兵(6,8) → (5,8)
        (67, 47), (67, 51), (67, 83),                    # 相(7,4) → (5,2)(5,6)(9,2)
        (79, 60), (79, 68), (79, 86),                    # 马(8,7) → (6,6)(7,5)(9,5)
        (80, 71),                                        # 车(8,8) → (7,8)
        (89, 88),                                        # 车(9,8) → (9,7)
        (84, 75), (84, 85),                              # 帅(9,3) → (8,3)(9,4)
    }
    assert set(position.legal_moves()) == expected


def test_calibrated_position_piece_moves() -> None:
    position = Position.from_fen(CALIBRATED_FEN)
    assert _moves_from(position, 6, 8) == {(5, 8)}        # 兵未过河，不能横走
    assert _moves_from(position, 8, 7) == {(6, 6), (7, 5), (9, 5)}
    assert _moves_from(position, 7, 4) == {(5, 2), (5, 6), (9, 2)}
    assert _moves_from(position, 9, 3) == {(8, 3), (9, 4)}  # 帅不出九宫
    assert _moves_from(position, 8, 8) == {(7, 8)}          # 左右下都被己子堵住
    assert _moves_from(position, 9, 8) == {(9, 7)}
    assert _moves_from(position, 9, 6) == set()             # 象眼被马塞住


def test_horse_leg_blocks_forward_jump() -> None:
    position = Position.from_fen("4k4/9/9/9/9/9/4P4/4N4/9/4K4 r")
    moves = _moves_from(position, 7, 4)
    assert (5, 3) not in moves and (5, 5) not in moves
    assert (6, 2) in moves


def test_elephant_eye_blocked_and_never_crosses_river() -> None:
    position = Position.from_fen("3k5/9/9/9/9/4B4/3P5/9/9/5K3 r")
    moves = _moves_from(position, 5, 4)
    assert moves == {(7, 6)}
    assert all(row >= 5 for row, _col in moves)


def test_advisor_stays_in_palace() -> None:
    position = Position.from_fen("3k5/9/9/9/9/9/9/9/4A4/4K4 r")
    assert _moves_from(position, 8, 4) == {(7, 3), (7, 5), (9, 3), (9, 5)}
    # 帅往 (9,3) 会与黑将同列照面，只剩一侧可走
    assert _moves_from(position, 9, 4) == {(9, 5)}


def test_cannon_needs_exactly_one_screen() -> None:
    with_screen = Position.from_fen("3k5/r8/9/9/9/P8/9/9/9/C3K4 r")
    assert (1, 0) in _moves_from(with_screen, 9, 0)

    without_screen = Position.from_fen("3k5/r8/9/9/9/9/9/9/9/C3K4 r")
    moves = _moves_from(without_screen, 9, 0)
    assert (1, 0) not in moves
    assert (6, 0) in moves


def test_pawn_gains_sideways_only_after_crossing() -> None:
    crossed = Position.from_fen("3k5/9/9/9/4P4/9/9/9/9/4K4 r")
    assert _moves_from(crossed, 4, 4) == {(3, 4), (4, 3), (4, 5)}

    home = Position.from_fen("3k5/9/9/9/9/4P4/9/9/9/4K4 r")
    assert _moves_from(home, 5, 4) == {(4, 4)}


def test_chariot_may_not_expose_facing_kings() -> None:
    position = Position.from_fen("4k4/9/9/9/9/4R4/9/9/9/4K4 r")
    moves = _moves_from(position, 5, 4)
    assert (5, 5) not in moves       # 离开中线就会让将帅照面
    assert (4, 4) in moves           # 沿线挪动仍然挡在中间
    assert (1, 4) in moves
    assert (0, 4) not in moves       # 不会生成吃将的着法


def test_double_chariot_checkmate() -> None:
    position = Position.from_fen("R3k4/1R3P3/9/9/9/9/9/9/9/3K5 b")
    assert position.in_check()
    assert position.legal_moves() == []
    assert position.is_mate()


def test_stalemate_also_loses() -> None:
    """困毙：将没被将军，但一步也走不了，象棋同样判负。"""
    position = Position.from_fen("4k4/3P1P3/9/9/9/9/9/9/9/3K5 b")
    assert not position.in_check()
    assert position.is_mate()


def test_make_and_unmake_restore_everything() -> None:
    position = Position.from_fen(CALIBRATED_FEN)
    before_fen = position.fen()
    before_hash = position.hash
    for move in position.legal_moves():
        position.make(move)
        position.unmake()
        assert position.fen() == before_fen
        assert position.hash == before_hash


def test_repetition_is_detected() -> None:
    position = Position.from_fen("3k5/9/9/9/9/R8/9/9/9/4K4 r")
    cycle = [
        (square(5, 0), square(5, 1)),   # 车(5,0) → (5,1)
        (square(0, 3), square(1, 3)),   # 将(0,3) → (1,3)
        (square(5, 1), square(5, 0)),   # 车回位
        (square(1, 3), square(0, 3)),   # 将回位
    ]
    assert not position.is_repetition()
    for move in cycle:
        assert move in position.legal_moves()
        position.make(move)
    assert position.is_repetition()
