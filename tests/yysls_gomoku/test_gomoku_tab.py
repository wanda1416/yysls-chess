"""GomokuTab UI 回归测试：分段器切换、态势指标、落子记录、重置与主题切换。"""
from __future__ import annotations

from lvjiang.apps.yysls_gomoku.core.board import BLACK, WHITE, BoardState
from lvjiang.apps.yysls_gomoku.core.engine import RULE_FREE, RULE_RENJU
from lvjiang.apps.yysls_gomoku.core.player import MoveRecord
from lvjiang.apps.yysls_gomoku.ui.gomoku_tab import GomokuTab
from PyQt6.QtWidgets import QWidget

from lvjiang.ui.widgets.theme import THEME_ORDER, get_theme_manager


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


def test_gomoku_tab_segments_and_state_updates(qtbot) -> None:
    host = _FakeHost()
    qtbot.addWidget(host)
    tab = GomokuTab(host)
    qtbot.addWidget(tab)

    assert tab.color_segment.value() == BLACK
    assert tab.rule_segment.value() == RULE_FREE

    white_btn = tab.color_segment.button(WHITE)
    renju_btn = tab.rule_segment.button(RULE_RENJU)
    assert white_btn is not None and renju_btn is not None
    white_btn.click()
    renju_btn.click()
    assert tab._our_color == WHITE
    assert tab._rules == RULE_RENJU

    board = BoardState.empty()
    grid = [list(r) for r in board.cells]
    grid[7][7] = BLACK
    grid[7][8] = WHITE
    b2 = BoardState(tuple(tuple(r) for r in grid))
    tab._on_board(tab._generation, b2)
    tab._on_move(tab._generation, MoveRecord(row=7, col=8, color=WHITE, confirmed=True))

    assert tab.metric_black.value_label.text() == "1"
    assert tab.metric_white.value_label.text() == "1"
    assert tab.metric_last.value_label.text() == "I8"
    assert tab.moves_list.count() == 1

    tab._paused = True
    tab._end()
    assert tab.moves_list.count() == 0
    assert tab.metric_black.value_label.text() == "0"
    assert tab.metric_last.value_label.text() == "—"


def test_gomoku_tab_theme_and_paint(qtbot, qapp) -> None:
    host = _FakeHost()
    qtbot.addWidget(host)
    tab = GomokuTab(host)
    qtbot.addWidget(tab)
    tab.resize(880, 560)
    tab.show()

    tm = get_theme_manager(qapp)
    for theme in THEME_ORDER:
        tm.apply(theme)
        qapp.processEvents()
        assert tab.start_button.height() == 32
        assert tab.pause_button.height() == 32
        assert tab.end_button.height() == 32
