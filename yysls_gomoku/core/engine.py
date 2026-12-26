"""落点选择：先判即时胜负与必防点，再按四方向棋型打分取最高。

纯函数、无外部依赖：给定棋盘与执子颜色返回 (行, 列)。分数表按「连子数 ×
活头数」给分，四个方向相加后双三、双四这类复合威胁会自然胜出；防守方的
得分乘一个略小于 1 的系数，因此同等威胁下优先自己成杀。
"""
from __future__ import annotations

from .board import BLACK, BOARD_SIZE, EMPTY, WHITE

#: 五连（含已被挡住的五连，判定前已经先走即时胜负）。
FIVE = 10_000_000.0
#: 防守分权重：同等棋型下先手进攻略优先，但仍然会去堵对手的活四/冲四。
DEFEND_WEIGHT = 0.9
#: 候选点离天元的距离惩罚，只在同分时起作用。
CENTER_BIAS = 0.5

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

#: 普通：双方只要连成五子（或更长）即胜。禁手：只约束黑棋的长连、三三、四四。
RULE_FREE = "free"
RULE_RENJU = "renju"

_OPEN_THREES = (".XXX.", ".XX.X.", ".X.XX.")


def choose_move(
    cells: tuple[tuple[int, ...], ...],
    me: int,
    *,
    opponent: int | None = None,
    rules: str = RULE_FREE,
) -> tuple[int, int] | None:
    """返回我方最佳落点；棋盘已满或没有可用点时返回 None。"""
    size = len(cells)
    rival = opponent if opponent is not None else (WHITE if me == BLACK else BLACK)
    candidates = _candidates(cells, size)
    if rules == RULE_RENJU and me == BLACK:
        candidates = [
            (row, col) for row, col in candidates
            if not is_forbidden(cells, row, col)
        ]
    if not candidates:
        return None

    for row, col in candidates:
        if _wins(cells, row, col, me):
            return row, col
    for row, col in candidates:
        if _wins(cells, row, col, rival):
            return row, col

    center = (size - 1) / 2
    best: tuple[float, int, int] | None = None
    for row, col in candidates:
        attack = _point_score(cells, row, col, me)
        defence = _point_score(cells, row, col, rival)
        distance = abs(row - center) + abs(col - center)
        total = attack + defence * DEFEND_WEIGHT - distance * CENTER_BIAS
        if best is None or total > best[0]:
            best = (total, row, col)
    if best is None:
        return None
    return best[1], best[2]


def _candidates(cells: tuple[tuple[int, ...], ...], size: int) -> list[tuple[int, int]]:
    """空点，且两格内已有棋子；空盘时只考虑天元。"""
    occupied = [(r, c) for r in range(size) for c in range(size)
                if cells[r][c] != EMPTY]
    if not occupied:
        middle = size // 2
        return [(middle, middle)]
    points: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for row, col in occupied:
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r, c = row + dr, col + dc
                if not (0 <= r < size and 0 <= c < size):
                    continue
                if cells[r][c] != EMPTY or (r, c) in seen:
                    continue
                seen.add((r, c))
                points.append((r, c))
    return points


def _wins(cells: tuple[tuple[int, ...], ...], row: int, col: int, color: int) -> bool:
    """在该点落子是否立刻成五。"""
    size = len(cells)
    for dr, dc in _DIRECTIONS:
        length = 1
        for sign in (1, -1):
            step = 1
            while True:
                r = row + dr * step * sign
                c = col + dc * step * sign
                if not (0 <= r < size and 0 <= c < size) or cells[r][c] != color:
                    break
                length += 1
                step += 1
        if length >= 5:
            return True
    return False


def _point_score(cells: tuple[tuple[int, ...], ...], row: int, col: int,
                 color: int) -> float:
    grid = [list(line) for line in cells]
    grid[row][col] = color
    total = 0.0
    for dr, dc in _DIRECTIONS:
        total += _direction_score(grid, row, col, dr, dc, color)
    return total


def _direction_score(grid: list[list[int]], row: int, col: int, dr: int, dc: int,
                     color: int) -> float:
    size = len(grid)
    run = 1
    open_ends = 0
    for sign in (1, -1):
        step = 1
        while True:
            r = row + dr * step * sign
            c = col + dc * step * sign
            if not (0 <= r < size and 0 <= c < size):
                break
            if grid[r][c] == color:
                run += 1
                step += 1
                continue
            if grid[r][c] == EMPTY:
                open_ends += 1
            break
    return _run_score(run, open_ends)


def _run_score(run: int, open_ends: int) -> float:
    """「连子数 × 活头数」→ 分值；两端都被堵死只有零分。"""
    if run >= 5:
        return FIVE
    if open_ends == 0:
        return 0.0
    if run == 4:
        return 1_000_000.0 if open_ends == 2 else 12_000.0
    if run == 3:
        return 10_000.0 if open_ends == 2 else 900.0
    if run == 2:
        return 600.0 if open_ends == 2 else 120.0
    return 40.0 if open_ends == 2 else 12.0


def judge_winner(
    cells: tuple[tuple[int, ...], ...],
    rules: str = RULE_FREE,
) -> int | None:
    """按规则判定胜负。禁手下黑棋长连算负，正好五连仍算胜。"""
    if rules != RULE_RENJU:
        return _side_reaches(cells, BLACK, 5) or _side_reaches(cells, WHITE, 5)
    if _max_run(cells, BLACK) >= 6:
        return WHITE
    if _max_run(cells, BLACK) == 5:
        return BLACK
    if _max_run(cells, WHITE) >= 5:
        return WHITE
    return None


def _side_reaches(
    cells: tuple[tuple[int, ...], ...], color: int, length: int,
) -> int | None:
    if _max_run(cells, color) >= length:
        return color
    return None


def is_forbidden(
    cells: tuple[tuple[int, ...], ...], row: int, col: int,
) -> bool:
    """黑棋落在空点是否为禁手。正好五连优先于禁手；白棋没有禁手。"""
    size = len(cells)
    if not (0 <= row < size and 0 <= col < size) or cells[row][col] != EMPTY:
        return False
    grid = [list(line) for line in cells]
    grid[row][col] = BLACK
    lengths = [
        _run_length(grid, row, col, dr, dc, BLACK) for dr, dc in _DIRECTIONS
    ]
    if any(length >= 6 for length in lengths):
        return True
    if any(length == 5 for length in lengths):
        return False
    fours = 0
    threes = 0
    for dr, dc in _DIRECTIONS:
        seq = _line_text(grid, row, col, dr, dc)
        if _has_four(seq):
            fours += 1
        elif _has_open_three(seq):
            threes += 1
    return fours >= 2 or threes >= 2


def _max_run(cells: tuple[tuple[int, ...], ...], color: int) -> int:
    best = 0
    size = len(cells)
    grid = [list(line) for line in cells]
    for row in range(size):
        for col in range(size):
            if cells[row][col] != color:
                continue
            for dr, dc in _DIRECTIONS:
                best = max(best, _run_length(grid, row, col, dr, dc, color))
    return best


def _run_length(
    grid: list[list[int]], row: int, col: int, dr: int, dc: int, color: int,
) -> int:
    size = len(grid)
    length = 1
    for sign in (1, -1):
        step = 1
        while True:
            r = row + dr * step * sign
            c = col + dc * step * sign
            if not (0 <= r < size and 0 <= c < size) or grid[r][c] != color:
                break
            length += 1
            step += 1
    return length


def _line_text(
    grid: list[list[int]], row: int, col: int, dr: int, dc: int,
) -> str:
    """以落点为中心、两侧各 5 格的棋型。X 是黑子，. 是空点，O 是边界或白子。"""
    size = len(grid)
    chars: list[str] = []
    for offset in range(-5, 6):
        r = row + dr * offset
        c = col + dc * offset
        if not (0 <= r < size and 0 <= c < size):
            chars.append("O")
        elif grid[r][c] == BLACK:
            chars.append("X")
        elif grid[r][c] == EMPTY:
            chars.append(".")
        else:
            chars.append("O")
    return "".join(chars)


def _has_four(seq: str) -> bool:
    """这一方向上是否有一个四（再填一个空点就成五）。活四也只计一次。"""
    center = 5
    for start in range(center - 4, center + 1):
        window = seq[start:start + 5]
        if window.count("X") == 4 and window.count(".") == 1:
            return True
    return False


def _has_open_three(seq: str) -> bool:
    """这一方向上落点是否参与一个活三。"""
    center = 5
    for pattern in _OPEN_THREES:
        length = len(pattern)
        for start in range(0, len(seq) - length + 1):
            if not (start <= center < start + length):
                continue
            if pattern[center - start] != "X":
                continue
            if seq[start:start + length] == pattern:
                return True
    return False


__all__ = [
    "choose_move", "is_forbidden", "judge_winner",
    "FIVE", "BOARD_SIZE", "RULE_FREE", "RULE_RENJU",
]
