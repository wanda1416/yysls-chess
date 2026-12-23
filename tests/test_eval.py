"""兜底评估回归：子力打分、吃子优先与「无着可走」的边界。"""
from __future__ import annotations

from yysls_chess.core.eval import PIECE_VALUE, best_move, evaluate
from yysls_chess.core.rules import CHARIOT, HORSE, KING, PAWN, Position, piece_kind


def test_material_is_counted_from_the_side_to_move() -> None:
    # 红方多一个车，轮到红走时为正
    position = Position.from_fen("3k5/9/9/9/9/9/9/9/9/3KR4 r")
    assert evaluate(position) == PIECE_VALUE[CHARIOT]
    # 同一局面轮到黑走时为负
    mirror = Position.from_fen("3k5/9/9/9/9/9/9/9/9/3KR4 b")
    assert evaluate(mirror) == -PIECE_VALUE[CHARIOT]


def test_crossed_pawn_is_worth_more() -> None:
    home = Position.from_fen("3k5/9/9/9/9/9/4P4/9/9/4K4 r")
    crossed = Position.from_fen("3k5/9/9/9/4P4/9/9/9/9/4K4 r")
    assert evaluate(crossed) > evaluate(home)


def test_best_move_takes_a_free_chariot() -> None:
    # 红车(8,4) 正对着黑车(5,4)，中间没有子
    position = Position.from_fen("3k5/9/9/9/9/4r4/9/9/4R4/4K4 r")
    plan = best_move(position, depth=3, time_budget=5.0)
    assert plan is not None
    move, score = plan
    assert position.board[move[1]] != 0                  # 确实是一步吃子
    assert piece_kind(position.board[move[1]]) == CHARIOT
    assert score > 0


def test_best_move_returns_none_when_stuck() -> None:
    # 黑将无着可走（将死），轮到黑方
    position = Position.from_fen("4k4/3P1P3/9/9/9/9/9/9/9/3K5 b")
    assert best_move(position) is None


def test_fallback_prefers_saving_the_horse() -> None:
    """白送子会被两三层搜索看出来，优先选不吃亏的走法。"""
    position = Position.from_fen("3k5/9/9/9/3r5/9/9/9/4N4/3K5 r")
    plan = best_move(position, depth=3, time_budget=5.0)
    assert plan is not None
    move, _score = plan
    assert piece_kind(position.board[move[0]]) == HORSE
    # 马不能停在黑车的攻击线上（即原地挨吃）
    assert move[1] != move[0]


def test_king_has_no_material_value() -> None:
    assert PIECE_VALUE[KING] == 0
    assert PIECE_VALUE[PAWN] > 0
