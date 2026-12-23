"""杀棋搜索：迭代加深 + αβ + 置换表，证明「我方还剩几步杀」。

分数只有两类取值：``MATE - ply`` 表示「第 ply 个半步成杀」，0 表示在给定深度内
没找到杀。于是根节点拿到不低于 ``MATE_THRESHOLD`` 的分数就等于证明了强制杀棋，
``MATE - score`` 就是成杀所在的半步数。

重复局面按 0 分处理：燕云棋局和局算输，长将与循环着法都不能算杀棋成立。

攻击方走全部合法着法而不是只走将军——残局里首着常是静着（引离、等着），只搜将军
会漏杀；但排序把将军放在最前面，让 αβ 尽早拿到下方界。
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from .rules import Position

#: 分数上限，真正的杀棋分是 ``MATE - ply``，越短越高。
MATE = 100_000
#: 达到这个分数即认为已证成杀棋；留出的余量要大于最大搜索深度。
MATE_THRESHOLD = MATE - 1_000

DEFAULT_MAX_PLIES = 11
#: 实测 5 步将死（9 个半步）要十几秒，预算给低了会直接漏解。
DEFAULT_TIME_BUDGET = 20.0
DEFAULT_NODE_BUDGET = 2_000_000
#: 每多少节点检查一次时间，避免每节点都读时钟。
_BUDGET_CHECK_STRIDE = 1024

Move = tuple[int, int]
#: 置换表条目：分数、最佳着、分数是否精确（发生 β 截断时只是下方界）。
_Entry = tuple[int, Move | None, bool]


@dataclass(frozen=True)
class MateSolution:
    """一次成功的杀棋证明。"""

    #: 我方还需要走的着数（1 步杀就是 1）。
    mate_in: int
    #: 主变，从当前局面开始，长度是 ``2 * mate_in - 1``。
    line: tuple[Move, ...]
    #: 本次求解展开的节点数。
    nodes: int
    #: 本次求解耗时（秒）。
    elapsed: float
    #: 证成时使用的深度（半步数）。
    plies: int


class _BudgetExceeded(Exception):
    """超时或超节点预算；由 ``solve`` 吞掉并返回未证明。"""


class MateSolver:
    """在单个局面上做杀棋证明；``solve`` 结束后局面保持原样。"""

    def __init__(
        self,
        position: Position,
        *,
        max_plies: int = DEFAULT_MAX_PLIES,
        time_budget: float = DEFAULT_TIME_BUDGET,
        node_budget: int = DEFAULT_NODE_BUDGET,
        stalemate_counts: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._position = position
        self._max_plies = max(1, max_plies)
        self._time_budget = max(0.0, time_budget)
        self._node_budget = max(1, node_budget)
        self._stalemate_counts = stalemate_counts
        self._clock = clock
        self._tt: dict[tuple[int, int], _Entry] = {}
        self._nodes = 0
        self._deadline = 0.0
        self._next_check = 0

    @property
    def nodes(self) -> int:
        return self._nodes

    def solve(self) -> MateSolution | None:
        """证明杀棋；未在深度、时间或节点预算内证成时返回 None。"""
        started = self._clock()
        self._deadline = started + self._time_budget
        self._nodes = 0
        self._next_check = _BUDGET_CHECK_STRIDE
        try:
            for depth in range(1, self._max_plies + 1, 2):
                score = self._search(depth, -MATE, MATE, 0)
                if score >= MATE_THRESHOLD:
                    plies = MATE - score
                    return MateSolution(
                        mate_in=(plies + 1) // 2,
                        line=self._principal_line(depth),
                        nodes=self._nodes,
                        elapsed=self._clock() - started,
                        plies=plies,
                    )
        except _BudgetExceeded:
            return None
        return None

    # ─── 搜索主体 ─────────────────────────────────────

    def _search(self, depth: int, alpha: int, beta: int, ply: int) -> int:
        self._nodes += 1
        if self._nodes >= self._next_check:
            self._next_check = self._nodes + _BUDGET_CHECK_STRIDE
            if self._nodes >= self._node_budget or self._clock() > self._deadline:
                raise _BudgetExceeded

        position = self._position
        if position.is_repetition():
            return 0

        moves = self._legal_moves_with_check()
        if not moves:
            # 默认只认将死：燕云棋局实测不认困毙，被「闷死」的一方照样能走子，
            # 因此困毙要按「没杀成」处理，由调用方另找将死的路线。
            if self._stalemate_counts or position.in_check():
                return -(MATE - ply)
            return 0
        if depth <= 0:
            return 0

        key = (position.hash, depth)
        cached = self._tt.get(key)
        if cached is not None:
            score, _move, exact = cached
            if exact:
                return score
        tt_move = cached[1] if cached is not None else None

        best = -MATE
        best_move: Move | None = None
        cutoff = False
        for move in self._ordered(moves, tt_move):
            position.make(move)
            try:
                score = -self._search(depth - 1, -beta, -alpha, ply + 1)
            finally:
                position.unmake()
            if score > best:
                best = score
                best_move = move
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        cutoff = True
                        break

        self._tt[key] = (best, best_move, not cutoff)
        return best

    def _legal_moves_with_check(self) -> list[tuple[Move, bool]]:
        """一次 make/unmake 同时拿到合法性与「是否将军」，比先判定再重算省一半。"""
        position = self._position
        side = position.side
        enemy = 1 - side
        kings = position.kings
        result: list[tuple[Move, bool]] = []
        for move in position.pseudo_moves(side):
            position.make(move)
            legal = kings[side] >= 0 and not position.is_attacked(kings[side], enemy)
            gives_check = legal and position.in_check()
            position.unmake()
            if legal:
                result.append((move, gives_check))
        return result

    def _ordered(
        self, moves: list[tuple[Move, bool]], tt_move: Move | None
    ) -> list[Move]:
        """将军 → 置换表着法 → 吃子 → 其余；杀棋搜索里将军的顺序最关键。"""
        checks: list[Move] = []
        captures: list[Move] = []
        others: list[Move] = []
        board = self._position.board
        for move, gives_check in moves:
            if tt_move is not None and move == tt_move:
                continue
            if gives_check:
                checks.append(move)
            elif board[move[1]]:
                captures.append(move)
            else:
                others.append(move)
        ordered = checks
        if tt_move is not None:
            ordered.append(tt_move)
        ordered.extend(captures)
        ordered.extend(others)
        return ordered

    def _principal_line(self, depth: int) -> tuple[Move, ...]:
        """沿置换表的最佳着法回放主变；条目缺失时提前收尾。"""
        line: list[Move] = []
        position = self._position.copy()
        remaining = depth
        while remaining > 0:
            entry = self._tt.get((position.hash, remaining))
            if entry is None or entry[1] is None:
                break
            move = entry[1]
            line.append(move)
            position.make(move)
            remaining -= 1
        return tuple(line)


def solve_mate(
    position: Position,
    *,
    max_plies: int = DEFAULT_MAX_PLIES,
    time_budget: float = DEFAULT_TIME_BUDGET,
    node_budget: int = DEFAULT_NODE_BUDGET,
    stalemate_counts: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> MateSolution | None:
    """便捷入口：为一行棋方证明将死。"""
    return MateSolver(
        position,
        max_plies=max_plies,
        time_budget=time_budget,
        node_budget=node_budget,
        stalemate_counts=stalemate_counts,
        clock=clock,
    ).solve()


__all__ = [
    "MATE",
    "MATE_THRESHOLD",
    "MateSolution",
    "MateSolver",
    "solve_mate",
]
