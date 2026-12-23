"""识别层回归：两帧实机截图做真值，另配负样本、字形映射与 OCR 缓存。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from yysls_chess.core.rules import (
    ADVISOR,
    CANNON,
    CHARIOT,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    SQUARES,
    square,
)
from yysls_chess.core.vision import (
    COLOR_BLACK,
    COLOR_EMPTY,
    COLOR_RED,
    GlyphReader,
    board_present,
    build_position,
    kind_from_text,
    next_round_point,
    next_round_present,
    read_board,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: 实机第一帧：黑将(2,5)；红 兵(6,8)、相(7,4)、马(8,7)、车(8,8)、帅(9,3)、相(9,6)、车(9,8)。
FRAME_ONE_PIECES = {
    (2, 5): COLOR_BLACK,
    (6, 8): COLOR_RED,
    (7, 4): COLOR_RED,
    (8, 7): COLOR_RED,
    (8, 8): COLOR_RED,
    (9, 3): COLOR_RED,
    (9, 6): COLOR_RED,
    (9, 8): COLOR_RED,
}
FRAME_ONE_FEN = "9/9/5k3/9/9/9/8P/4B4/7NR/3K2B1R r"
FRAME_ONE_KINDS = {
    (2, 5): KING,
    (6, 8): PAWN,
    (7, 4): ELEPHANT,
    (8, 7): HORSE,
    (8, 8): CHARIOT,
    (9, 3): KING,
    (9, 6): ELEPHANT,
    (9, 8): CHARIOT,
}

#: 实机第二帧（另一局）：黑将(2,5)；红 马(1,4)、相(7,4)、帅(8,3)、车(9,3)、马(9,5)。
FRAME_TWO_PIECES = {
    (1, 4): COLOR_RED,
    (2, 5): COLOR_BLACK,
    (7, 4): COLOR_RED,
    (8, 3): COLOR_RED,
    (9, 3): COLOR_RED,
    (9, 5): COLOR_RED,
}
FRAME_TWO_FEN = "9/4N4/5k3/9/9/9/9/4B4/3K5/3R1N3 r"
FRAME_TWO_KINDS = {
    (1, 4): HORSE,
    (2, 5): KING,
    (7, 4): ELEPHANT,
    (8, 3): KING,
    (9, 3): CHARIOT,
    (9, 5): HORSE,
}


def _frame(name: str) -> np.ndarray:
    frame = cv2.imread(str(FIXTURES / f"{name}.jpg"))
    assert frame is not None, f"缺少夹具 {name}.jpg"
    return frame


def _occupied(reading) -> dict[tuple[int, int], int]:
    return {
        divmod(index, 9): cell
        for index, cell in enumerate(reading.cells)
        if cell != COLOR_EMPTY
    }


def _kinds(pieces: dict[tuple[int, int], int], kinds: dict[tuple[int, int], int]) -> list[int]:
    board = [0] * SQUARES
    for position, kind in kinds.items():
        assert position in pieces
        board[square(*position)] = kind
    return board


@pytest.mark.parametrize(
    ("name", "expected"),
    [("chess_01", FRAME_ONE_PIECES), ("chess_02", FRAME_TWO_PIECES)],
)
def test_real_frames_read_positions(name: str, expected: dict[tuple[int, int], int]) -> None:
    reading = read_board(_frame(name))
    assert _occupied(reading) == expected
    assert reading.count(COLOR_RED) + reading.count(COLOR_BLACK) == len(expected)


@pytest.mark.parametrize("name", ["chess_01", "chess_02"])
def test_real_frames_are_detected_as_board(name: str) -> None:
    assert board_present(_frame(name))


def test_board_present_rejects_non_board_frames() -> None:
    frame = _frame("chess_01")
    # 右侧信息面板不含棋盘格线
    assert not board_present(frame[:, 1700:])
    assert not board_present(np.zeros((1260, 2800, 3), dtype=np.uint8))


def test_board_present_rejects_victory_overlay() -> None:
    """吃将后游戏盖上胜利面板，棋盘被遮住，必须判成不在棋盘页。"""
    assert not board_present(_frame("victory"))


def test_next_round_button_is_found_on_the_result_panel_only() -> None:
    """胜负面板右下角「再来一局」是浅色长条：面板上有，对局中同一块是深色。"""
    assert next_round_present(_frame("victory"))
    assert not next_round_present(_frame("chess_01"))
    assert not next_round_present(_frame("chess_02"))
    assert next_round_point(2800, 1260) == (2225, 1136)


def test_fingerprints_distinguish_positions() -> None:
    first = read_board(_frame("chess_01")).fingerprint()
    second = read_board(_frame("chess_02")).fingerprint()
    assert len(first) == SQUARES and len(second) == SQUARES
    assert first != second


def test_reading_builds_the_calibrated_position() -> None:
    """识别 + 兵种 → 局面，必须与规则层用例里的标定 FEN 完全一致。"""
    reading = read_board(_frame("chess_01"))
    kinds = _kinds(FRAME_ONE_PIECES, FRAME_ONE_KINDS)
    assert build_position(reading, kinds).fen() == FRAME_ONE_FEN

    reading = read_board(_frame("chess_02"))
    kinds = _kinds(FRAME_TWO_PIECES, FRAME_TWO_KINDS)
    assert build_position(reading, kinds).fen() == FRAME_TWO_FEN


def test_build_position_requires_every_piece_kind() -> None:
    reading = read_board(_frame("chess_01"))
    kinds = _kinds(FRAME_ONE_PIECES, FRAME_ONE_KINDS)
    kinds[square(2, 5)] = 0
    with pytest.raises(ValueError):
        build_position(reading, kinds)


def test_glyph_reader_maps_text_and_caches_by_glyph() -> None:
    frame = _frame("chess_01")
    calls: list[int] = []

    def recognize(patch: np.ndarray) -> list[str]:
        calls.append(1)
        return [" 将 "]

    reader = GlyphReader(recognize)
    assert reader.read_kind(frame, 2, 5, COLOR_BLACK) == KING
    assert reader.read_kind(frame, 2, 5, COLOR_BLACK) == KING
    assert len(calls) == 1          # 同一字形只跑一次 OCR


def test_glyph_reader_returns_none_for_unknown_glyph() -> None:
    reader = GlyphReader(lambda patch: ["落子"])
    assert reader.read_kind(_frame("chess_01"), 2, 5, COLOR_BLACK) is None


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("帅", KING), ("帥", KING), ("将", KING), ("將", KING),
        ("仕", ADVISOR), ("士", ADVISOR),
        ("相", ELEPHANT), ("象", ELEPHANT),
        ("马", HORSE), ("馬", HORSE),
        ("车", CHARIOT), ("車", CHARIOT), ("俥", CHARIOT),
        ("炮", CANNON), ("砲", CANNON),
        ("兵", PAWN), ("卒", PAWN),
        (" 车 车 ", CHARIOT),
        ("炮 二 平 五", CANNON),
    ],
)
def test_kind_from_text_mapping(text: str, kind: int) -> None:
    assert kind_from_text(text) == kind


def test_kind_from_text_ignores_unrelated_text() -> None:
    assert kind_from_text("") is None
    assert kind_from_text("王大演的棋局") is None
