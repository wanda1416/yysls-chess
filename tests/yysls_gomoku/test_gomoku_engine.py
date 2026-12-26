"""落点选择：成五、堵四、空盘开局与满盘无解。"""
from __future__ import annotations

from lvjiang.apps.yysls_gomoku.core.board import BLACK, EMPTY, WHITE
from lvjiang.apps.yysls_gomoku.core.engine import (
    RULE_RENJU,
    choose_move,
    is_forbidden,
    judge_winner,
)


def cells_with(stones: dict[tuple[int, int], int]) -> tuple[tuple[int, ...], ...]:
    grid = [[EMPTY] * 15 for _ in range(15)]
    for (row, col), color in stones.items():
        grid[row][col] = color
    return tuple(tuple(line) for line in grid)


def test_finishes_five_before_anything_else() -> None:
    """我方已有四连时直接成五，不去管对手的威胁。"""
    cells = cells_with({
        (7, 5): BLACK, (7, 6): BLACK, (7, 7): BLACK, (7, 8): BLACK,
        (9, 3): WHITE, (9, 4): WHITE, (9, 5): WHITE, (9, 6): WHITE,
    })
    assert choose_move(cells, BLACK) in {(7, 4), (7, 9)}


def test_blocks_opponent_five() -> None:
    cells = cells_with({
        (7, 5): WHITE, (7, 6): WHITE, (7, 7): WHITE, (7, 8): WHITE,
        (2, 2): BLACK,
    })
    assert choose_move(cells, BLACK) in {(7, 4), (7, 9)}


def test_opens_in_the_center() -> None:
    assert choose_move(cells_with({}), BLACK) == (7, 7)


def test_never_returns_occupied_point() -> None:
    cells = cells_with({
        (7, 7): BLACK, (7, 8): WHITE, (6, 7): BLACK, (8, 7): WHITE,
    })
    move = choose_move(cells, BLACK)
    assert move is not None
    row, col = move
    assert cells[row][col] == EMPTY


def test_full_board_has_no_move() -> None:
    cells = cells_with({
        (row, col): BLACK if (row + col) % 2 else WHITE
        for row in range(15) for col in range(15)
    })
    assert choose_move(cells, BLACK) is None


def test_renju_rejects_double_three_for_black() -> None:
    """横竖各一个活三，交点是黑棋三三禁手；普通模式仍可下在这里。"""
    cells = cells_with({
        (7, 5): BLACK, (7, 6): BLACK,
        (5, 7): BLACK, (6, 7): BLACK,
    })
    assert is_forbidden(cells, 7, 7)
    assert choose_move(cells, BLACK, rules=RULE_RENJU) != (7, 7)
    assert choose_move(cells, BLACK) == (7, 7)


def test_renju_rejects_double_four_and_overline() -> None:
    four = cells_with({
        (7, 4): BLACK, (7, 5): BLACK, (7, 6): BLACK,
        (4, 7): BLACK, (5, 7): BLACK, (6, 7): BLACK,
    })
    assert is_forbidden(four, 7, 7)
    overline = cells_with({
        (7, 3): BLACK, (7, 4): BLACK, (7, 5): BLACK,
        (7, 6): BLACK, (7, 7): BLACK,
    })
    assert is_forbidden(overline, 7, 8)
    assert choose_move(overline, BLACK, rules=RULE_RENJU) != (7, 8)


def test_exact_five_overrides_forbidden_shape() -> None:
    """正好五连优先于禁手，即使另一方向同时形成活三。"""
    cells = cells_with({
        (7, 4): BLACK, (7, 5): BLACK, (7, 6): BLACK, (7, 7): BLACK,
        (5, 8): BLACK, (6, 8): BLACK,
    })
    assert not is_forbidden(cells, 7, 8)
    assert choose_move(cells, BLACK, rules=RULE_RENJU) == (7, 8)


def test_renju_overline_is_a_loss_for_black() -> None:
    cells = cells_with({
        (7, col): BLACK for col in range(3, 9)
    })
    assert judge_winner(cells, RULE_RENJU) == WHITE
    assert judge_winner(cells) == BLACK


def test_white_ignores_renju_forbidden_points() -> None:
    cells = cells_with({
        (7, 5): WHITE, (7, 6): WHITE,
        (5, 7): WHITE, (6, 7): WHITE,
    })
    assert choose_move(cells, WHITE, rules=RULE_RENJU) == (7, 7)


def test_prefers_own_open_four_over_smaller_threat() -> None:
    """自己做出活四（下一手必胜）时不该去堵对手的活三。"""
    cells = cells_with({
        (5, 5): BLACK, (5, 6): BLACK, (5, 7): BLACK,
        (11, 5): WHITE, (11, 6): WHITE, (11, 7): WHITE,
    })
    move = choose_move(cells, BLACK)
    assert move in {(5, 4), (5, 8)}
