"""UCCI 适配回归：坐标换算、FEN 转换，以及与假引擎的握手与着法解析。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from yysls_chess.core.eval import MATE
from yysls_chess.core.rules import Position
from yysls_chess.runtime.ucci import (
    UcciEngine,
    UcciEngineError,
    from_ucci_move,
    to_ucci_fen,
    to_ucci_move,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
FAKE_ENGINE = FIXTURES / "fake_ucci_engine.py"
START_FEN = "4k4/3P1P3/9/9/9/R8/9/9/9/3K5 r"


@pytest.mark.parametrize(
    ("square", "text"),
    [((9, 0), "a0"), ((9, 8), "i0"), ((0, 0), "a9"), ((0, 8), "i9"), ((5, 4), "e4")],
)
def test_square_conversion(square: tuple[int, int], text: str) -> None:
    row, col = square
    index = row * 9 + col
    assert to_ucci_move((index, index)) == text + text
    assert from_ucci_move(text + text) == (index, index)


def test_move_round_trip() -> None:
    move = (9 * 9 + 3, 5 * 9 + 3)
    assert from_ucci_move(to_ucci_move(move)) == move


def test_rejects_garbage_move() -> None:
    assert from_ucci_move("") is None
    assert from_ucci_move("zz99") is None
    assert from_ucci_move("h2") is None


def test_fen_uses_ucci_side_field() -> None:
    red = Position.from_fen(START_FEN)
    assert to_ucci_fen(red).endswith(" w - - 0 1")
    black = Position.from_fen(START_FEN.replace(" r", " b"))
    assert to_ucci_fen(black).endswith(" b - - 0 1")


def test_fake_engine_reports_score_and_move() -> None:
    engine = UcciEngine(sys.executable, args=[str(FAKE_ENGINE), "d0d1"], timeout=10.0)
    try:
        plan = engine.best_move(Position.from_fen(START_FEN), movetime_ms=50)
    finally:
        engine.close()
    assert plan is not None
    assert plan.move == from_ucci_move("d0d1")
    assert plan.mate_in is None
    assert plan.score == 42


def test_fake_engine_reports_mate() -> None:
    engine = UcciEngine(sys.executable, args=[str(FAKE_ENGINE), "d0d1", "mate3"],
                        timeout=10.0)
    try:
        plan = engine.best_move(Position.from_fen(START_FEN), movetime_ms=50)
    finally:
        engine.close()
    assert plan is not None
    assert plan.mate_in == 3
    assert plan.score == MATE - 3


def test_missing_engine_raises() -> None:
    engine = UcciEngine(str(FIXTURES / "does-not-exist.exe"))
    with pytest.raises(UcciEngineError):
        engine.start()


def test_falls_back_to_uci_handshake() -> None:
    """Pikafish 是 Stockfish 分支，只认 uci/uciok，握手要能回落。"""
    engine = UcciEngine(sys.executable,
                        args=[str(FAKE_ENGINE), "d0d1", "", "uci"], timeout=10.0)
    try:
        plan = engine.best_move(Position.from_fen(START_FEN), movetime_ms=50)
    finally:
        engine.close()
    assert plan is not None
    assert plan.move == from_ucci_move("d0d1")
