"""兜底评估与最佳着：没有将死可证时，按子力与位置走，保证每回合都有着法。

燕云的残局多数能给到将死，但也有走不到将死、只需要「先吃子、先占位」的局面。
没有这一层，插件在搜不到将死时就只能停手——实测第一局就是这样卡住的。

这里只做最朴素的一层：子力价值 + 过河兵加分，配一轮浅层 αβ（吃子优先、走两三层）。
它不追求棋力，只保证「不会白送、能吃到嘴边的东西、有子可走」。
"""
from __future__ import annotations

import time
from collections.abc import Callable

from .rules import (
    ADVISOR,
    CANNON,
    CHARIOT,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    RED,
    Position,
    piece_kind,
    piece_side,
)

#: 子力价值：车最大，炮略高于马，士象偏防守，兵过河才算数。
PIECE_VALUE = {
    KING: 0,
    ADVISOR: 200,
    ELEPHANT: 200,
    HORSE: 400,
    CANNON: 450,
    CHARIOT: 900,
    PAWN: 100,
}
#: 兵过河后的额外价值。
CROSSED_PAWN_BONUS = 100
#: 将死分，保证「有杀先杀」压过任何子力收益。
MATE = 1_000_000

DEFAULT_DEPTH = 3
DEFAULT_TIME_BUDGET = 1.5

Move = tuple[int, int]


class _Timeout(Exception):
    """超出评估预算，由 best_move 吞掉并返回当前最好的一手。"""


def evaluate(position: Position) -> int:
    """行棋方视角的静态分：正数表示我方占优。"""
    side = position.side
    score = 0
    for sq, piece in enumerate(position.board):
        if not piece:
            continue
        value = PIECE_VALUE.get(piece_kind(piece), 0)
        if piece_kind(piece) == PAWN:
            row = sq // 9
            crossed = row <= 4 if piece_side(piece) == RED else row >= 5
            if crossed:
                value += CROSSED_PAWN_BONUS
        score += value if piece_side(piece) == side else -value
    return score


def best_move(
    position: Position,
    *,
    depth: int = DEFAULT_DEPTH,
    time_budget: float = DEFAULT_TIME_BUDGET,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Move, int] | None:
    """浅层搜索给出（着法, 评估分）；无着可走时返回 None。"""
    deadline = clock() + max(0.0, time_budget)
    moves = position.legal_moves()
    if not moves:
        return None
    moves.sort(key=lambda move: -_capture_value(position, move))
    best: tuple[Move, int] | None = None
    alpha = -MATE - 1
    for move in moves:
        position.make(move)
        try:
            score = -_search(position, depth - 1, -MATE - 1, -alpha, 1, deadline, clock)
        except _Timeout:
            position.unmake()
            return best if best is not None else (move, 0)
        position.unmake()
        if best is None or score > best[1]:
            best = (move, score)
            alpha = max(alpha, score)
    return best


def _search(position: Position, depth: int, alpha: int, beta: int, ply: int,
            deadline: float, clock: Callable[[], float]) -> int:
    if clock() > deadline:
        raise _Timeout
    moves = position.legal_moves()
    if not moves:
        return -MATE + ply
    if depth <= 0:
        return evaluate(position)
    moves.sort(key=lambda move: -_capture_value(position, move))
    best = -MATE - 1
    for move in moves:
        position.make(move)
        try:
            score = -_search(position, depth - 1, -beta, -alpha, ply + 1,
                             deadline, clock)
        finally:
            position.unmake()
        if score > best:
            best = score
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    break
    return best


def _capture_value(position: Position, move: Move) -> int:
    """吃子排序用：被吃棋子的价值，空着为 0。"""
    target = position.board[move[1]]
    if not target:
        return 0
    return PIECE_VALUE.get(piece_kind(target), 0)


__all__ = [
    "CROSSED_PAWN_BONUS",
    "DEFAULT_DEPTH",
    "DEFAULT_TIME_BUDGET",
    "PIECE_VALUE",
    "best_move",
    "evaluate",
]
