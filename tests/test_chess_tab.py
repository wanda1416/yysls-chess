"""ChessTab UI 回归测试：分段控制、建议着法箭头、引擎配置弹窗与主题切换不写盘。"""
from __future__ import annotations

from lvjiang.apps.yysls_chess.core.rules import (
    ADVISOR,
    BLACK,
    CANNON,
    CHARIOT,
    KING,
    RED,
    make_piece,
)
from lvjiang.apps.yysls_chess.core.search import MateSolution
from lvjiang.apps.yysls_chess.ui.chess_tab import ChessTab, _EngineConfigDialog
from lvjiang.ui.widgets.theme import THEME_ORDER, get_theme_manager
from PyQt6.QtWidgets import QWidget


class _DummyTarget:
    id = "adb:127.0.0.1:7555"
    kind = "adb"
    display_name = "TestDevice"
    ready = True
    capture_method = "scrcpy"


class _FakeHost(QWidget):
    is_running = False
    plugin_runtime = None

    def _active_execution_target(self):
        return _DummyTarget()

    def register_cleanup(self, _fn):
        pass


def test_chess_tab_solution_and_arrow_updates(qtbot, monkeypatch, tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(ChessTab, "_settings_path", lambda self: settings_file)

    host = _FakeHost()
    qtbot.addWidget(host)
    tab = ChessTab(host)
    qtbot.addWidget(tab)

    assert tab.mode_segment.value() is False
    assert tab.engine_segment.value() is False
    assert not tab.engine_summary_row.isVisible()

    board = [0] * 90
    board[0 * 9 + 4] = make_piece(BLACK, KING)
    board[0 * 9 + 3] = make_piece(BLACK, ADVISOR)
    board[1 * 9 + 7] = make_piece(RED, CHARIOT)
    board[2 * 9 + 4] = make_piece(RED, CANNON)
    board[9 * 9 + 4] = make_piece(RED, KING)
    tab._on_position(tab._generation, tuple(board))

    sol = MateSolution(
        mate_in=2,
        plies=3,
        line=((1 * 9 + 7, 0 * 9 + 7), (0 * 9 + 4, 1 * 9 + 4)),
        nodes=120,
        elapsed=0.15,
    )
    tab._on_solution(tab._generation, sol)

    assert "车" in tab.next_move.text()
    assert tab.line_list.count() == 2
    assert tab.board_view._suggested_move == (1 * 9 + 7, 0 * 9 + 7)
    assert tab.solve_tag.text() == "2 步将死"


def test_chess_tab_theme_switch_does_not_write_settings(qtbot, qapp, monkeypatch, tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(ChessTab, "_settings_path", lambda self: settings_file)

    host = _FakeHost()
    qtbot.addWidget(host)
    tab = ChessTab(host)
    qtbot.addWidget(tab)
    tab.resize(900, 600)
    tab.show()

    assert not settings_file.exists()
    tm = get_theme_manager(qapp)
    for theme in THEME_ORDER:
        tm.apply(theme)
        qapp.processEvents()
        assert tab.start_button.height() == 32
    assert not settings_file.exists()


def test_engine_config_dialog_fields(qtbot) -> None:
    dlg = _EngineConfigDialog(engine_path=r"C:\engines\pikafish.exe", think_ms=1500)
    qtbot.addWidget(dlg)
    assert dlg.path_edit.text() == r"C:\engines\pikafish.exe"
    assert dlg.think_spin.value() == 1500
    dlg.think_spin.setValue(2200)
    path, ms = dlg.result_values()
    assert path == r"C:\engines\pikafish.exe"
    assert ms == 2200
