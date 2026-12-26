"""棋盘识别：几何映射、黑白判定与「是否停在棋盘上」的护栏。"""
from __future__ import annotations

import cv2
import numpy as np
from lvjiang.apps.yysls_gomoku.core.board import (
    BLACK,
    EMPTY,
    WHITE,
    BoardLayout,
    BoardState,
    board_present,
    read_board,
)

WIDTH, HEIGHT = 2800, 1260
BACKGROUND = 60
LINE_GRAY = 130


def make_frame(stones: dict[tuple[int, int], int] | None = None) -> np.ndarray:
    """按实测几何画一张合成棋盘：灰底、灰线、四角星位与指定棋子。"""
    frame = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
    layout = BoardLayout()
    for index in range(layout.size):
        x, _y = layout.point(0, index, WIDTH, HEIGHT)
        _x, y = layout.point(index, 0, WIDTH, HEIGHT)
        cv2.line(frame, (x, 89), (x, 1181), (LINE_GRAY,) * 3, 2)
        cv2.line(frame, (855, y), (1947, y), (LINE_GRAY,) * 3, 2)
    # 星位小点：比白子暗、比背景亮，不能被判成白子。
    for row, col in ((3, 3), (3, 11), (11, 3), (11, 11), (7, 7)):
        x, y = layout.point(row, col, WIDTH, HEIGHT)
        cv2.circle(frame, (x, y), 7, (185, 185, 185), -1)
    for (row, col), color in (stones or {}).items():
        x, y = layout.point(row, col, WIDTH, HEIGHT)
        if color == BLACK:
            cv2.circle(frame, (x, y), 29, (12, 12, 12), -1)
            cv2.circle(frame, (x, y), 31, (90, 90, 90), 2)
        else:
            cv2.circle(frame, (x, y), 29, (225, 225, 225), -1)
    return frame


def test_layout_maps_to_recorded_pixels() -> None:
    layout = BoardLayout()
    assert layout.point(0, 0, WIDTH, HEIGHT) == (855, 89)
    assert layout.point(14, 14, WIDTH, HEIGHT) == (1947, 1181)
    assert layout.point(7, 7, WIDTH, HEIGHT) == (1401, 635)


def test_ignores_gold_aim_marker() -> None:
    """落子前的金色瞄准标记又亮又偏色，不能算成白子。"""
    frame = make_frame({(7, 7): BLACK})
    layout = BoardLayout()
    x, y = layout.point(7, 8, WIDTH, HEIGHT)
    cv2.circle(frame, (x, y), 29, (40, 180, 250), -1)
    board = read_board(frame)
    assert board.cell(7, 7) == BLACK
    assert board.cell(7, 8) == EMPTY
    assert board.to_move() == WHITE


def test_reads_stones_and_ignores_star_points() -> None:
    frame = make_frame({(7, 7): BLACK, (8, 7): WHITE, (7, 8): BLACK})
    board = read_board(frame)
    assert board.cell(7, 7) == BLACK
    assert board.cell(8, 7) == WHITE
    assert board.cell(7, 8) == BLACK
    assert board.cell(3, 3) == EMPTY
    assert board.cell(11, 11) == EMPTY
    assert board.count(BLACK) == 2
    assert board.count(WHITE) == 1


def test_reads_stones_after_downscale() -> None:
    frame = make_frame({(7, 7): BLACK, (6, 6): WHITE})
    small = cv2.resize(frame, (1400, 630), interpolation=cv2.INTER_AREA)
    board = read_board(small)
    assert board.cell(7, 7) == BLACK
    assert board.cell(6, 6) == WHITE
    assert board.count(BLACK) == 1


def test_board_present_only_on_board() -> None:
    assert board_present(make_frame())
    plain = np.full((HEIGHT, WIDTH, 3), 35, dtype=np.uint8)
    assert not board_present(plain)


def test_to_move_follows_stone_counts() -> None:
    board = BoardState.empty()
    assert board.to_move() == BLACK
    cells = [list(line) for line in board.cells]
    cells[7][7] = BLACK
    board = BoardState(tuple(tuple(line) for line in cells))
    assert board.to_move() == WHITE
    cells[8][7] = WHITE
    board = BoardState(tuple(tuple(line) for line in cells))
    assert board.to_move() == BLACK


def test_to_move_rejects_inconsistent_board() -> None:
    """双方手数差超过 1 说明识别出错，不能继续落子。"""
    cells = [[EMPTY] * 15 for _ in range(15)]
    cells[7][7] = BLACK
    cells[7][8] = BLACK
    assert BoardState(tuple(tuple(line) for line in cells)).to_move() is None


def test_winner_detects_horizontal_five() -> None:
    cells = [[EMPTY] * 15 for _ in range(15)]
    for col in range(5, 10):
        cells[6][col] = WHITE
    assert BoardState(tuple(tuple(line) for line in cells)).winner() == WHITE
