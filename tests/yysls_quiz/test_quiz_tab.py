"""QuizTab UI 回归测试：分段模式切换、答案与历史记录联动、清空与主题切换。"""
from __future__ import annotations

from lvjiang.apps.yysls_quiz.core.pipeline import QuizResult
from lvjiang.apps.yysls_quiz.core.quiz import QuizOption, QuizQuestion
from lvjiang.apps.yysls_quiz.ui.quiz_tab import QuizTab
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


def _make_result(question_text: str, chosen_idx: int) -> QuizResult:
    opts = tuple(
        QuizOption(label, f"选项{label}", (0, 0, 0, 0))
        for label in ("甲", "乙", "丙", "丁")
    )
    return QuizResult(
        status="answered",
        question=QuizQuestion(question_text, opts),
        answer=opts[chosen_idx],
        ocr_ms=180,
        ai_ms=920,
        taps=(),
    )


def test_quiz_tab_mode_and_history_recall(qtbot) -> None:
    host = _FakeHost()
    qtbot.addWidget(host)
    tab = QuizTab(host)
    qtbot.addWidget(tab)

    assert tab.mode_segment.value() == "display"
    assert not tab._is_auto_mode()
    auto_btn = tab.mode_segment.button("auto")
    assert auto_btn is not None
    auto_btn.click()
    assert tab._is_auto_mode()

    r1 = _make_result("第一题题干", 0)
    r2 = _make_result("第二题题干", 2)
    tab._done(r1)
    tab._done(r2)

    assert tab.history_list.count() == 2
    assert tab.clear_history_button.isEnabled()
    assert tab.quiz_label.text() == "第二题题干"
    assert tab.answer_badge.text() == "丙"

    # 点击第二行（第一题）回看
    tab.history_list.setCurrentRow(1)
    assert tab.quiz_label.text() == "第一题题干"
    assert tab.answer_badge.text() == "甲"

    # 清空历史
    tab.clear_history_button.click()
    assert tab.history_list.count() == 0
    assert not tab.clear_history_button.isEnabled()
    assert tab.history_empty_label.isVisible() or not tab.isVisible()


def test_quiz_tab_theme_switch(qtbot, qapp) -> None:
    host = _FakeHost()
    qtbot.addWidget(host)
    tab = QuizTab(host)
    qtbot.addWidget(tab)
    tab.show()
    tm = get_theme_manager(qapp)
    for theme in THEME_ORDER:
        tm.apply(theme)
        qapp.processEvents()
        assert tab.toggle_button.height() == 32
