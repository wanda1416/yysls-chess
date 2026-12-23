"""杀棋搜索回归：引擎结论与全宽暴力法互相对照。"""
from __future__ import annotations

from yysls_chess.core.rules import Position
from yysls_chess.core.search import solve_mate

#: 2800×1260 实机截图读出的残局：黑将(2,5)，红帅(9,3)、相(7,4)、相(9,6)、
#: 马(8,7)、车(8,8)、车(9,8)、兵(6,8)，红先。
CALIBRATED_FEN = "9/9/5k3/9/9/9/8P/4B4/7NR/3K2B1R r"
#: 双车错：车(5,0) 平到 (5,4) 即成杀。
MATE_IN_ONE_FEN = "4k4/3P1P3/9/9/9/R8/9/9/9/3K5 r"
#: 暴力法筛出来的两步杀：车(2,0) 平到 (2,3) 将军，黑将被迫挪出。
MATE_IN_TWO_FEN = "3k5/9/R8/9/9/R8/9/9/9/5K3 r"


def forced_mate(position: Position, plies: int) -> bool:
    """行棋方能否在 plies 个半步内强制将死：全宽枚举，不用剪枝与置换表。"""
    moves = position.legal_moves()
    if not moves or plies <= 0:
        return False
    for move in moves:
        position.make(move)
        try:
            proved = _defender_all_mated(position, plies - 1)
        finally:
            position.unmake()
        if proved:
            return True
    return False


def _defender_all_mated(position: Position, plies: int) -> bool:
    """轮到守方：每一着都必须让攻方仍能在剩余步数内成杀。"""
    moves = position.legal_moves()
    if not moves:
        return True
    if plies <= 0:
        return False
    for move in moves:
        position.make(move)
        try:
            proved = forced_mate(position, plies - 1)
        finally:
            position.unmake()
        if not proved:
            return False
    return True


def _replay(fen: str, line: tuple[tuple[int, int], ...]) -> Position:
    position = Position.from_fen(fen)
    for move in line:
        assert move in position.legal_moves(), f"主变里出现非法着法 {move}"
        position.make(move)
    return position


def test_mate_in_one_matches_brute_force() -> None:
    """一步杀往往不止一种走法，因此只校验「报出来的这一手确实将死」。"""
    solution = solve_mate(Position.from_fen(MATE_IN_ONE_FEN))
    assert solution is not None
    assert solution.mate_in == 1
    assert solution.plies == 1
    assert len(solution.line) == 1
    assert _replay(MATE_IN_ONE_FEN, solution.line).legal_moves() == []
    assert forced_mate(Position.from_fen(MATE_IN_ONE_FEN), 1)


def test_mate_in_two_matches_brute_force() -> None:
    solution = solve_mate(Position.from_fen(MATE_IN_TWO_FEN))
    assert solution is not None
    assert solution.mate_in == 2
    assert solution.plies == 3
    assert len(solution.line) == 3
    # 暴力法独立确认：三步之内能杀，且一步杀不掉
    assert forced_mate(Position.from_fen(MATE_IN_TWO_FEN), 3)
    assert not forced_mate(Position.from_fen(MATE_IN_TWO_FEN), 1)


def test_calibrated_endgame_needs_a_deep_checkmate() -> None:
    """实机残局最短将死是 5 步（9 个半步）：3 秒预算下会漏解，放开深度才拿得到。"""
    shallow = solve_mate(Position.from_fen(CALIBRATED_FEN), max_plies=9,
                         time_budget=3.0)
    assert shallow is None

    solution = solve_mate(Position.from_fen(CALIBRATED_FEN), max_plies=11,
                          time_budget=30.0)
    assert solution is not None
    assert solution.mate_in == 5
    final = _replay(CALIBRATED_FEN, solution.line)
    assert final.legal_moves() == []
    assert final.in_check()          # 正将死，不是困毙


def test_calibrated_endgame_stalemate_line_is_shorter() -> None:
    """按标准象棋把困毙也算负时，同一残局 4 步就够——燕云不认，所以默认不用。"""
    solution = solve_mate(Position.from_fen(CALIBRATED_FEN), stalemate_counts=True)
    assert solution is not None
    assert solution.mate_in == 4
    final = _replay(CALIBRATED_FEN, solution.line)
    assert final.legal_moves() == []
    assert not final.in_check()


def test_calibrated_endgame_not_mated_in_two() -> None:
    """同一残局不可能两步解决，避免搜索把「看似杀」误报成短杀。"""
    solver = solve_mate(Position.from_fen(CALIBRATED_FEN), max_plies=3)
    assert solver is None


def test_no_mate_returns_none() -> None:
    """单兵单帅对单将，没有强制杀。"""
    assert solve_mate(Position.from_fen("4k4/9/9/9/9/9/9/9/4P4/4K4 r"),
                      max_plies=5) is None


def test_solver_leaves_position_untouched() -> None:
    position = Position.from_fen(CALIBRATED_FEN)
    before_fen = position.fen()
    before_hash = position.hash
    solution = solve_mate(position, stalemate_counts=True)
    assert solution is not None
    assert solution.nodes > 0
    assert solution.elapsed >= 0.0
    assert position.fen() == before_fen
    assert position.hash == before_hash


def test_node_budget_stops_the_search() -> None:
    """预算耗尽时必须干净退出，且不把局面留在走过子的状态。"""
    position = Position.from_fen(CALIBRATED_FEN)
    before_fen = position.fen()
    assert solve_mate(position, max_plies=9, node_budget=1) is None
    assert position.fen() == before_fen
