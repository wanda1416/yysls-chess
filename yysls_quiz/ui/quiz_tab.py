"""答题助手页签：单行顶栏 + 左题面主舞台 + 右固定宽设置与本轮记录栏。"""
from __future__ import annotations

import threading

from loguru import logger
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from lvjiang.core.ai import AIError
from lvjiang.core.ocr.engine import OCREngine
from lvjiang.i18n import tr
from lvjiang.ui.async_ops import AsyncTaskScope
from lvjiang.ui.widgets import SegmentedControl
from lvjiang.ui.widgets.button_styles import (
    apply_compact_button_style,
    apply_execution_button_style,
)
from lvjiang.ui.widgets.theme import ThemeTokens, get_theme_manager

from ..core.answerer import AiAnswerer
from ..core.monitor import QuizMonitor
from ..core.pipeline import QuizPipeline, QuizResult
from ..core.probe import SubmitProbe
from ..core.quiz import LABELS


def quiz_stylesheet(t: ThemeTokens) -> str:
    """答题助手专属语义样式，全部派生自宿主 ThemeTokens（纯白/宣纸/玄墨自适应）。"""
    badge_fg = t.window if t.is_dark else "#ffffff"
    return f"""
QLabel[quizSection="true"] {{
    color: {t.text};
    font-size: 13px;
    font-weight: 600;
}}
QLabel[quizHeroBadge="true"] {{
    background-color: {t.success};
    color: {badge_fg};
    border-radius: 8px;
    font-size: 18px;
    font-weight: 700;
    min-width: 36px;
    max-width: 36px;
    min-height: 36px;
    max-height: 36px;
}}
QLabel[quizHeroText="true"] {{
    color: {t.text};
    font-size: 16px;
    font-weight: 700;
}}
QLabel[quizHeroSub="true"] {{
    color: {t.text_muted};
    font-size: 12px;
}}
QFrame[quizDivider="true"] {{
    background-color: {t.border};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}
QLabel[quizBadge="true"] {{
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[quizBadge="true"][quizTone="idle"] {{
    background-color: {t.surface_alt};
    color: {t.text_muted};
    border: 1px solid {t.border};
}}
QLabel[quizBadge="true"][quizTone="info"] {{
    background-color: {t.info_surface};
    color: {t.info};
    border: 1px solid {t.info};
}}
QLabel[quizBadge="true"][quizTone="success"] {{
    background-color: {t.success_surface};
    color: {t.success};
    border: 1px solid {t.success};
}}
QLabel[quizBadge="true"][quizTone="warning"] {{
    background-color: {t.warning_surface};
    color: {t.warning};
    border: 1px solid {t.warning};
}}
QLabel[quizBadge="true"][quizTone="danger"] {{
    background-color: {t.danger_surface};
    color: {t.danger};
    border: 1px solid {t.danger};
}}
QLabel[quizDot="true"][quizTone="success"] {{ color: {t.success}; font-size: 11px; }}
QLabel[quizDot="true"][quizTone="warning"] {{ color: {t.warning}; font-size: 11px; }}
QLabel[quizDot="true"][quizTone="idle"] {{ color: {t.text_disabled}; font-size: 11px; }}
QLabel[quizQuestion="true"] {{
    color: {t.text};
    font-size: 15px;
    font-weight: 600;
}}
QFrame[quizOption="true"] {{
    background-color: {t.surface_alt};
    border: 1px solid {t.border};
    border-radius: 6px;
}}
QFrame[quizOption="true"][quizSelected="true"] {{
    background-color: {t.surface};
    border: 2px solid {t.success};
}}
QLabel[quizOptTag="true"] {{
    background-color: {t.surface};
    color: {t.text_muted};
    border: 1px solid {t.border};
    border-radius: 4px;
    font-size: 12px;
    font-weight: 700;
    min-width: 24px;
    max-width: 24px;
    min-height: 24px;
    max-height: 24px;
}}
QLabel[quizOptTag="true"][quizSelected="true"] {{
    background-color: {t.success};
    color: {badge_fg};
    border: none;
}}
QLabel[quizOptText="true"] {{
    color: {t.text};
    font-size: 13px;
}}
QLabel[quizOptText="true"][quizSelected="true"] {{
    font-weight: 700;
}}
QLabel[quizOptCheck="true"] {{
    color: {t.success};
    font-size: 14px;
    font-weight: 700;
}}
QListWidget[quizHistoryList="true"] {{
    background-color: {t.surface};
    border: 1px solid {t.border};
    border-radius: 6px;
    padding: 4px;
    outline: none;
}}
QListWidget[quizHistoryList="true"]::item {{
    padding: 6px 8px;
    border-radius: 4px;
    border-bottom: 1px solid {t.surface_alt};
}}
QListWidget[quizHistoryList="true"]::item:hover {{
    background-color: {t.surface_hover};
}}
QListWidget[quizHistoryList="true"]::item:selected {{
    background-color: {t.selection_bg};
    color: {t.selection_text};
}}
QFrame[quizNotice="true"] {{
    border-radius: 6px;
}}
QFrame[quizNotice="true"][quizTone="info"] {{
    background-color: {t.info_surface};
    border: 1px solid {t.info};
}}
QFrame[quizNotice="true"][quizTone="warning"] {{
    background-color: {t.warning_surface};
    border: 1px solid {t.warning};
}}
QFrame[quizNotice="true"][quizTone="danger"] {{
    background-color: {t.danger_surface};
    border: 1px solid {t.danger};
}}
QLabel[quizNoticeText="true"][quizTone="info"] {{ color: {t.info}; font-size: 12px; }}
QLabel[quizNoticeText="true"][quizTone="warning"] {{ color: {t.warning}; font-size: 12px; }}
QLabel[quizNoticeText="true"][quizTone="danger"] {{ color: {t.danger}; font-size: 12px; }}
"""


def _repolish(*widgets: QWidget) -> None:
    for widget in widgets:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)


def _badge_meta(key: str) -> tuple[str, str]:
    """返回状态胶囊的 (短文案, 语义色)。"""
    mapping = {
        "idle": (tr("未启动"), "idle"),
        "warming": (tr("加载模型…"), "info"),
        "preflight": (tr("检查界面…"), "info"),
        "waiting": (tr("等待出题…"), "info"),
        "answering": (tr("识别中…"), "info"),
        "capture": (tr("截屏中…"), "info"),
        "retry": (tr("无损重试…"), "info"),
        "ai": (tr("请求 AI…"), "info"),
        "click": (tr("自动点击…"), "info"),
        "answered": (tr("已作答"), "success"),
        "revealed": (tr("已提交"), "info"),
        "paused": (tr("已暂停"), "idle"),
        "blocked": (tr("已自动暂停"), "warning"),
        "not_quiz": (tr("非答题页"), "warning"),
        "unreadable": (tr("未识别"), "warning"),
        "bad_answer": (tr("回复异常"), "warning"),
        "capture_failed": (tr("截图失败"), "danger"),
        "error": (tr("出错"), "danger"),
        "cancelled": (tr("已取消"), "idle"),
    }
    return mapping.get(key, (tr("未启动"), "idle"))


def _status_message(key: str) -> str:
    """返回提示条对应的完整可读文案。"""
    mapping = {
        "warming": tr("正在加载识别模型…"),
        "preflight": tr("正在检查答题界面…"),
        "waiting": tr("等待出题…"),
        "answering": tr("开始识别…"),
        "blocked": tr("任务运行中，已自动暂停"),
        "paused": tr("已暂停"),
        "capture": tr("正在截屏…"),
        "retry": tr("正在用无损截图重试…"),
        "ai": tr("正在请求 AI…"),
        "click": tr("正在点击…"),
        "revealed": tr("本题已提交（画面显示答案），等待下一题"),
        "unreadable": tr("未识别到题目：请确认画面在答题页，或稍后重试"),
        "capture_failed": tr("截图失败：请确认设备已连接且游戏在前台"),
        "cancelled": tr("已取消"),
    }
    return mapping.get(key, "")


def _excerpt(text: str, limit: int = 24) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1] + "…"


class _QuizSignals(QObject):
    monitor_state = pyqtSignal(int, str)
    monitor_result = pyqtSignal(int, object)
    monitor_error = pyqtSignal(int, object)


class _OptionCard(QFrame):
    """2×2 选项网格里的单张选项卡片。"""

    def __init__(self, label: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("quizOption", "true")
        self.setProperty("quizSelected", "false")

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 9, 10, 9)
        row.setSpacing(8)

        self.tag = QLabel(label)
        self.tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tag.setProperty("quizOptTag", "true")
        self.tag.setProperty("quizSelected", "false")
        row.addWidget(self.tag, 0, Qt.AlignmentFlag.AlignTop)

        self.text_label = QLabel()
        self.text_label.setWordWrap(True)
        self.text_label.setProperty("quizOptText", "true")
        self.text_label.setProperty("quizSelected", "false")
        row.addWidget(self.text_label, 1)

        self.check_label = QLabel("✓")
        self.check_label.setProperty("quizOptCheck", "true")
        self.check_label.setVisible(False)
        row.addWidget(self.check_label, 0, Qt.AlignmentFlag.AlignTop)

    def set_option(self, text: str, *, selected: bool) -> None:
        self.text_label.setText(text)
        flag = "true" if selected else "false"
        self.setProperty("quizSelected", flag)
        self.tag.setProperty("quizSelected", flag)
        self.text_label.setProperty("quizSelected", flag)
        self.check_label.setVisible(selected)
        _repolish(self, self.tag, self.text_label)


class QuizTab(QWidget):
    def __init__(self, host):
        super().__init__(host)
        self._host = host
        self._scope = AsyncTaskScope(self)
        self._ocr: OCREngine | None = None
        self._busy = False
        self._running = False
        self._monitor: QuizMonitor | None = None
        self._monitor_generation = 0
        self._monitor_target_id = ""
        self._run_gate = threading.Event()
        self._unsubscribe = None
        self._theme_connected = False
        self._alive = True
        self._answered_count = 0
        self._last_timing_text = ""
        self._history: list[tuple[int, QuizResult]] = []

        self._signals = _QuizSignals(self)
        self._signals.monitor_state.connect(self._on_monitor_state)
        self._signals.monitor_result.connect(self._on_monitor_result)
        self._signals.monitor_error.connect(self._on_monitor_error)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ─── 1. 顶部单行紧凑工作栏 ────────────────────────
        top_card = QFrame()
        top_card.setProperty("surface", "card")
        top_row = QHBoxLayout(top_card)
        top_row.setContentsMargins(10, 7, 10, 7)
        top_row.setSpacing(8)

        self.target_dot = QLabel("●")
        self.target_dot.setProperty("quizDot", "true")
        self.target_dot.setProperty("quizTone", "idle")
        top_row.addWidget(self.target_dot)

        self.target_label = QLabel(tr("目标：未连接安卓设备"))
        self.target_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.target_label, 1)

        self.state_badge = QLabel()
        self.state_badge.setProperty("quizBadge", "true")
        self.state_badge.setProperty("quizTone", "idle")
        top_row.addWidget(self.state_badge)

        self.once_button = QPushButton(tr("单次识图"))
        apply_compact_button_style(self.once_button, variant="neutral")
        self.once_button.setFixedHeight(32)
        top_row.addWidget(self.once_button)

        self.toggle_button = QPushButton(tr("启动自动答题"))
        self.toggle_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        fm = self.toggle_button.fontMetrics()
        toggle_w = max(
            fm.horizontalAdvance(tr("启动自动答题")),
            fm.horizontalAdvance(tr("暂停监听")),
            fm.horizontalAdvance(tr("识图中…")),
        ) + 28
        self.toggle_button.setMinimumWidth(toggle_w)
        top_row.addWidget(self.toggle_button)
        root.addWidget(top_card)

        # ─── 2. 内联提示条（仅异常/提醒时显示）────────────
        self.notice_bar = QFrame()
        self.notice_bar.setProperty("quizNotice", "true")
        self.notice_bar.setProperty("quizTone", "info")
        notice_layout = QHBoxLayout(self.notice_bar)
        notice_layout.setContentsMargins(10, 7, 10, 7)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setProperty("quizNoticeText", "true")
        self.status_label.setProperty("quizTone", "info")
        notice_layout.addWidget(self.status_label)
        self.notice_bar.setVisible(False)
        root.addWidget(self.notice_bar)

        # ─── 3. 主体双栏：左题面主舞台 + 右固定宽侧栏 ────
        body = QHBoxLayout()
        body.setSpacing(8)

        # 左栏：当前题目与选项舞台
        self.question_card = QFrame()
        self.question_card.setProperty("surface", "card")
        q_layout = QVBoxLayout(self.question_card)
        q_layout.setContentsMargins(16, 14, 16, 14)
        q_layout.setSpacing(12)

        # 空态占位：垂直与水平居中
        self.empty_box = QWidget()
        empty_layout = QVBoxLayout(self.empty_box)
        empty_layout.setContentsMargins(16, 16, 16, 16)
        empty_layout.setSpacing(6)
        empty_layout.addStretch(1)
        self.empty_title = QLabel(tr("点击「启动自动答题」开始监听"))
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_title.setProperty("quizQuestion", "true")
        empty_layout.addWidget(self.empty_title)

        self.empty_hint = QLabel(tr("进入活动答题页后自动识图作答，暂停后支持单次识图"))
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setWordWrap(True)
        self.empty_hint.setProperty("tone", "muted")
        empty_layout.addWidget(self.empty_hint)
        empty_layout.addStretch(1)
        q_layout.addWidget(self.empty_box, 1)

        # 题目展示态：答案条 + 题干 + 2×2 选项网格
        self.question_box = QWidget()
        qb_layout = QVBoxLayout(self.question_box)
        qb_layout.setContentsMargins(0, 0, 0, 0)
        qb_layout.setSpacing(12)

        self.answer_banner = QWidget()
        banner_row = QHBoxLayout(self.answer_banner)
        banner_row.setContentsMargins(0, 0, 0, 0)
        banner_row.setSpacing(10)

        self.answer_badge = QLabel()
        self.answer_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.answer_badge.setProperty("quizHeroBadge", "true")
        banner_row.addWidget(self.answer_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        banner_text = QVBoxLayout()
        banner_text.setSpacing(2)
        self.answer_label = QLabel()
        self.answer_label.setWordWrap(True)
        self.answer_label.setProperty("quizHeroText", "true")
        banner_text.addWidget(self.answer_label)

        self.answer_meta_label = QLabel()
        self.answer_meta_label.setWordWrap(True)
        self.answer_meta_label.setProperty("quizHeroSub", "true")
        banner_text.addWidget(self.answer_meta_label)
        banner_row.addLayout(banner_text, 1)
        self.answer_banner.setVisible(False)
        qb_layout.addWidget(self.answer_banner)

        self.answer_sep = QFrame()
        self.answer_sep.setProperty("quizDivider", "true")
        self.answer_sep.setVisible(False)
        qb_layout.addWidget(self.answer_sep)

        self.quiz_label = QLabel()
        self.quiz_label.setWordWrap(True)
        self.quiz_label.setProperty("quizQuestion", "true")
        self.quiz_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        qb_layout.addWidget(self.quiz_label)

        grid = QGridLayout()
        grid.setSpacing(10)
        self.option_cards: dict[str, _OptionCard] = {}
        for index, label in enumerate(LABELS):
            card = _OptionCard(label)
            self.option_cards[label] = card
            grid.addWidget(card, index // 2, index % 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        qb_layout.addLayout(grid)
        qb_layout.addStretch(1)
        self.question_box.setVisible(False)
        q_layout.addWidget(self.question_box, 1)
        body.addWidget(self.question_card, 1)

        # 右栏：固定宽侧栏（作答设置 + 本轮记录）
        side_panel = QWidget()
        side_panel.setFixedWidth(268)
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(8)

        # 卡 1：作答设置
        settings_card = QFrame()
        settings_card.setProperty("surface", "card")
        settings_layout = QVBoxLayout(settings_card)
        settings_layout.setContentsMargins(12, 10, 12, 10)
        settings_layout.setSpacing(8)

        settings_title = QLabel(tr("作答设置"))
        settings_title.setProperty("quizSection", "true")
        settings_layout.addWidget(settings_title)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        mode_lbl = QLabel(tr("方式"))
        mode_lbl.setProperty("tone", "muted")
        mode_row.addWidget(mode_lbl)

        self.mode_segment = SegmentedControl(
            [("display", tr("只展示答案")), ("auto", tr("自动点击"))],
            current="display",
        )
        mode_row.addWidget(self.mode_segment, 1)
        settings_layout.addLayout(mode_row)

        self.thinking_check = QCheckBox(tr("关闭思考"))
        self.thinking_check.setChecked(False)
        self.thinking_check.setToolTip(
            tr("仅部分模型支持（如 kimi-k2.6）；kimi-k2.7-code 只允许开启思考"))
        settings_layout.addWidget(self.thinking_check)
        side_layout.addWidget(settings_card)

        # 卡 2：本轮记录
        history_card = QFrame()
        history_card.setProperty("surface", "card")
        history_layout = QVBoxLayout(history_card)
        history_layout.setContentsMargins(12, 10, 12, 10)
        history_layout.setSpacing(8)

        history_header = QHBoxLayout()
        history_header.setSpacing(6)
        history_title = QLabel(tr("本轮记录"))
        history_title.setProperty("quizSection", "true")
        history_header.addWidget(history_title)

        self.history_count_label = QLabel(tr("{count} 题").format(count=0))
        self.history_count_label.setProperty("tone", "muted")
        history_header.addWidget(self.history_count_label)
        history_header.addStretch(1)

        self.clear_history_button = QPushButton(tr("清空"))
        apply_compact_button_style(self.clear_history_button, variant="neutral")
        self.clear_history_button.setEnabled(False)
        self.clear_history_button.clicked.connect(self._clear_history)
        history_header.addWidget(self.clear_history_button)
        history_layout.addLayout(history_header)

        self.history_empty_label = QLabel(tr("作答记录会显示在这里"))
        self.history_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.history_empty_label.setWordWrap(True)
        self.history_empty_label.setProperty("tone", "muted")
        history_layout.addWidget(self.history_empty_label, 1)

        self.history_list = QListWidget()
        self.history_list.setProperty("quizHistoryList", "true")
        self.history_list.setWordWrap(True)
        self.history_list.setVisible(False)
        self.history_list.currentRowChanged.connect(self._on_history_selected)
        history_layout.addWidget(self.history_list, 1)

        self.timing_label = QLabel()
        self.timing_label.setWordWrap(True)
        self.timing_label.setProperty("tone", "muted")
        self.timing_label.setVisible(False)
        history_layout.addWidget(self.timing_label)

        side_layout.addWidget(history_card, 1)
        body.addWidget(side_panel)
        root.addLayout(body, 1)

        self.toggle_button.clicked.connect(self._toggle_monitor)
        self.once_button.clicked.connect(self._snapshot_once)
        self.destroyed.connect(self._on_destroyed)
        register_cleanup = getattr(self._host, "register_cleanup", None)
        if callable(register_cleanup):
            register_cleanup(self._shutdown)
        self._subscribe_run_events()
        self._connect_theme_change()
        self._set_badge("idle")
        self._refresh_buttons()

    def showEvent(self, event):  # noqa: N802 - Qt API
        super().showEvent(event)
        self._refresh_target()

    # ─── 目标与运行事件 ───────────────────────────────────

    def _refresh_target(self) -> None:
        target = self._host._active_execution_target()
        if target is None:
            self._set_target_display(tr("目标：未连接安卓设备"), "idle")
        elif target.kind != "adb":
            self._set_target_display(
                tr("目标：{name}（仅支持安卓设备）").format(name=target.display_name),
                "warning",
            )
        else:
            self._set_target_display(
                tr("目标：{name}").format(name=target.display_name),
                "success" if target.ready else "warning",
            )

    def _set_target_display(self, text: str, tone: str) -> None:
        self.target_label.setText(text)
        self.target_dot.setProperty("quizTone", tone)
        _repolish(self.target_dot)

    def _subscribe_run_events(self) -> None:
        runtime = getattr(self._host, "plugin_runtime", None)
        if runtime is None:
            return
        try:
            self._unsubscribe = runtime.subscribe_run_events(self)
        except Exception:
            logger.opt(exception=True).warning("[yysls_quiz] 订阅运行事件失败")

    def _connect_theme_change(self) -> None:
        try:
            get_theme_manager().theme_changed.connect(self._on_theme_changed)
            self._theme_connected = True
        except Exception:
            self._theme_connected = False

    def _on_theme_changed(self, _theme: str) -> None:
        if self._alive:
            apply_compact_button_style(self.once_button, variant="neutral")
            apply_compact_button_style(self.clear_history_button, variant="neutral")
            self._refresh_buttons()

    def on_run_started(self, event) -> None:
        if self._monitor_target_id and event.target_id == self._monitor_target_id:
            self._run_gate.set()

    def on_run_finished(self, event) -> None:
        if not self._monitor_target_id or event.target_id == self._monitor_target_id:
            self._run_gate.clear()

    def on_stop_requested(self, event) -> None:
        pass

    def on_run_control_changed(self, event) -> None:
        pass

    def _shutdown(self) -> None:
        self._alive = False
        monitor, self._monitor = self._monitor, None
        self._monitor_generation += 1
        self._monitor_target_id = ""
        if monitor is not None:
            monitor.stop(timeout=0.0)
        unsubscribe, self._unsubscribe = self._unsubscribe, None
        if unsubscribe is not None:
            try:
                unsubscribe()
            except Exception:
                pass
        if self._theme_connected:
            self._theme_connected = False
            try:
                get_theme_manager().theme_changed.disconnect(self._on_theme_changed)
            except Exception:
                pass
        ocr, self._ocr = self._ocr, None
        if ocr is not None:
            try:
                ocr.close()
            except Exception:
                pass

    def _on_destroyed(self, *_args) -> None:
        self._shutdown()

    # ─── 启动 / 暂停 ──────────────────────────────────────

    def _toggle_monitor(self) -> None:
        if self._running:
            self._pause_monitor()
        else:
            self._start_monitor()

    def _prepare(self):
        target = self._host._active_execution_target()
        if target is None or not target.ready:
            self._show_notice(tr("请先连接安卓设备"), tone="warning")
            return None, None
        if target.kind != "adb":
            self._show_notice(
                tr("答题助手仅支持安卓目标，请在主窗口切换到安卓设备"), tone="warning")
            return None, None
        if self._host.is_running:
            self._show_notice(tr("任务运行中，暂不可启动"), tone="warning")
            return None, None
        answerer = AiAnswerer()
        settings = answerer.settings()
        if not settings.base_url.strip() or not settings.model.strip():
            self._show_notice(
                tr("请先在「配置管理 → AI 设置」配置接口和模型"), tone="warning")
            return None, None
        return target, answerer

    def _is_auto_mode(self) -> bool:
        return self.mode_segment.value() == "auto"

    def _start_monitor(self) -> None:
        if self._running or self._busy:
            return
        target, answerer = self._prepare()
        if target is None or answerer is None:
            return
        snapshot = target.snapshot()
        auto = self._is_auto_mode()
        thinking_disabled = self.thinking_check.isChecked()
        pipeline = self._build_pipeline(snapshot, answerer, thinking_disabled, auto)

        self._monitor_generation += 1
        generation = self._monitor_generation
        self._monitor_target_id = target.id
        self._run_gate.clear()
        interval = 0.12 if target.capture_method == "scrcpy" else 0.6
        monitor = QuizMonitor(
            capture=lambda: snapshot.capture.capture(),
            pipeline=pipeline,
            auto=auto,
            probe=SubmitProbe(),
            preflight=lambda frame: pipeline.read(frame).status != "unreadable",
            should_pause=self._run_gate.is_set,
            on_state=lambda key: self._signals.monitor_state.emit(generation, key),
            on_result=lambda result: self._signals.monitor_result.emit(
                generation, result),
            on_error=lambda error: self._signals.monitor_error.emit(
                generation, error),
            interval=interval,
        )
        self._monitor = monitor
        self._set_target_display(
            tr("目标：{name}").format(name=target.display_name), "success")
        self._hide_notice()
        self._set_running(True)
        self._set_badge("warming")
        monitor.start()

    def _pause_monitor(self) -> None:
        monitor = self._monitor
        if monitor is None:
            return
        self._monitor = None
        self._monitor_generation += 1
        self._monitor_target_id = ""
        monitor.stop(timeout=0.0)
        self._set_running(False)
        self._set_badge("paused")

    def _build_pipeline(self, snapshot, answerer, thinking_disabled, auto):
        return QuizPipeline(
            capture=lambda: snapshot.capture.capture(),
            lossless=lambda: snapshot.capture.capture_lossless(5.0),
            ocr=self._ensure_ocr(),
            ask=lambda question: answerer.answer(
                question, thinking_disabled=thinking_disabled),
            tap=(lambda x, y: snapshot.input_ctrl.click_screen(x, y, "yysls_quiz"))
            if auto else None,
        )

    # ─── 单次识图 ─────────────────────────────────────────

    def _snapshot_once(self) -> None:
        if self._running or self._busy:
            return
        target, answerer = self._prepare()
        if target is None or answerer is None:
            return
        snapshot = target.snapshot()
        auto = self._is_auto_mode()
        thinking_disabled = self.thinking_check.isChecked()
        pipeline = self._build_pipeline(snapshot, answerer, thinking_disabled, auto)

        self._set_target_display(
            tr("目标：{name}").format(name=target.display_name), "success")
        self._hide_notice()
        self._set_busy(True)
        self._set_badge("capture")
        self._scope.run_progress(
            lambda token, report: pipeline.run(
                auto=auto, progress=report, should_stop=token.is_cancelled),
            on_progress=self._show_progress,
            on_success=self._done,
            on_error=self._failed,
            on_done=self._finish,
            key="quiz",
            lane="compute",
        )

    # ─── 监控回调（主线程）────────────────────────────────

    def _on_monitor_state(self, generation: int, key: str) -> None:
        if not self._alive or generation != self._monitor_generation:
            return
        if key in {"blocked", "not_quiz", "paused"}:
            self._monitor = None
            self._monitor_generation += 1
            self._monitor_target_id = ""
            self._set_running(False)
            if key == "blocked":
                self._set_badge("blocked")
                self._show_notice(tr("任务运行中，已自动暂停"), tone="warning")
            elif key == "not_quiz":
                self._set_badge("not_quiz")
                self._show_notice(
                    tr("未识别到答题界面，请先进入答题活动"), tone="warning")
            return

        self._set_badge(key)
        if key == "capture_failed":
            self._show_notice(_status_message(key), tone="danger")
        elif key in {"waiting", "answering", "capture", "ai", "click"}:
            self._hide_notice()

    def _on_monitor_result(self, generation: int, result: object) -> None:
        if not self._alive or generation != self._monitor_generation:
            return
        if isinstance(result, QuizResult):
            self._done(result)

    def _on_monitor_error(self, generation: int, error: object) -> None:
        if not self._alive or generation != self._monitor_generation:
            return
        if isinstance(error, Exception):
            self._failed(error)

    # ─── 结果展示与历史记录 ───────────────────────────────

    def _show_progress(self, key: object) -> None:
        self._set_badge(str(key))

    def _render_result(self, result: QuizResult) -> None:
        selected = result.answer.label if result.answer else ""
        if result.question is not None:
            self.quiz_label.setText(result.question.text)
            option_map = {opt.label: opt.text for opt in result.question.options}
            for label, card in self.option_cards.items():
                card.set_option(option_map.get(label, ""), selected=(label == selected))
            self.empty_box.setVisible(False)
            self.question_box.setVisible(True)

        if result.status == "answered" and result.answer is not None:
            self.answer_badge.setText(result.answer.label)
            self.answer_label.setText(result.answer.text)
            action_text = (
                tr("已自动点击并提交") if result.taps
                else tr("请在游戏内点选")
            )
            timing = ""
            if result.ocr_ms or result.ai_ms:
                timing = tr("OCR {ocr:.2f}s · AI {ai:.2f}s").format(
                    ocr=result.ocr_ms / 1000.0, ai=result.ai_ms / 1000.0)
            meta = f"{action_text} · {timing}" if timing else action_text
            self.answer_meta_label.setText(meta)
            self.answer_banner.setVisible(True)
            self.answer_sep.setVisible(True)
        else:
            self.answer_banner.setVisible(False)
            self.answer_sep.setVisible(False)

    def _append_history(self, result: QuizResult) -> None:
        if result.answer is None or result.question is None:
            return
        index = self._answered_count
        self._history.insert(0, (index, result))
        item_text = f"#{index} [{result.answer.label}] {result.answer.text}\n{_excerpt(result.question.text)}"
        item = QListWidgetItem(item_text)
        item.setData(Qt.ItemDataRole.UserRole, result)
        item.setToolTip(f"{result.question.text}\n→ {result.answer.label}. {result.answer.text}")
        was_blocked = self.history_list.blockSignals(True)
        try:
            self.history_list.insertItem(0, item)
            self.history_list.setCurrentRow(0)
        finally:
            self.history_list.blockSignals(was_blocked)
        self._refresh_history_header()

    def _on_history_selected(self, row: int) -> None:
        if row < 0:
            return
        item = self.history_list.item(row)
        if item is None:
            return
        result = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(result, QuizResult):
            self._render_result(result)

    def _clear_history(self) -> None:
        self._history.clear()
        self._answered_count = 0
        was_blocked = self.history_list.blockSignals(True)
        try:
            self.history_list.clear()
        finally:
            self.history_list.blockSignals(was_blocked)
        self._refresh_history_header()

    def _refresh_history_header(self) -> None:
        count = len(self._history)
        has_items = count > 0
        self.history_count_label.setText(tr("{count} 题").format(count=count))
        self.clear_history_button.setEnabled(has_items)
        self.history_empty_label.setVisible(not has_items)
        self.history_list.setVisible(has_items)

    def _done(self, result: QuizResult) -> None:
        if result.ocr_ms or result.ai_ms:
            self._last_timing_text = tr("OCR {ocr:.2f}s · AI {ai:.2f}s").format(
                ocr=result.ocr_ms / 1000.0, ai=result.ai_ms / 1000.0)

        self._render_result(result)

        if result.status == "answered" and result.answer is not None:
            self._answered_count += 1
            self._append_history(result)
            self._hide_notice()
            self._set_badge("answered")
            self._refresh_footer()
            return

        if result.status == "bad_answer":
            self._set_badge("bad_answer")
            self._show_notice(
                tr("AI 回复无法解析为选项：{raw}").format(raw=result.raw_reply),
                tone="warning",
            )
        elif result.status == "capture_failed":
            self._set_badge("capture_failed")
            self._show_notice(_status_message("capture_failed"), tone="danger")
        elif result.status == "unreadable":
            self._set_badge("unreadable")
            self._show_notice(_status_message("unreadable"), tone="warning")
        elif result.status == "revealed":
            self._set_badge("revealed")
            self._show_notice(_status_message("revealed"), tone="info")
        else:
            self._set_badge(result.status)
            msg = _status_message(result.status)
            if msg and result.status != "waiting":
                self._show_notice(msg, tone="info")
        self._refresh_footer()

    def _failed(self, error: Exception) -> None:
        if isinstance(error, AIError):
            text = tr(str(error))
            if error.code == "http" and self.thinking_check.isChecked():
                text = (
                    text + " "
                    + tr("若接口不支持 thinking 参数，请关闭「关闭思考」后重试")
                )
        else:
            logger.opt(exception=error).warning("[yysls_quiz] 识图流水线失败: {}", error)
            text = tr("识图失败：{error}").format(error=error)
        self._set_badge("error")
        self._show_notice(text, tone="danger")

    def _finish(self) -> None:
        self._set_busy(False)
        if not self._running and self.state_badge.property("quizTone") == "info":
            self._set_badge("idle")

    # ─── 状态与按钮 ───────────────────────────────────────

    def _ensure_ocr(self) -> OCREngine:
        if self._ocr is None:
            self._ocr = OCREngine()
        return self._ocr

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._refresh_buttons()

    def _set_running(self, running: bool) -> None:
        self._running = running
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        idle = not self._running and not self._busy
        if self._running:
            self.toggle_button.setText(tr("暂停监听"))
            self.toggle_button.setEnabled(True)
            apply_execution_button_style(self.toggle_button, "pause")
        elif self._busy:
            self.toggle_button.setText(tr("识图中…"))
            self.toggle_button.setEnabled(False)
            apply_execution_button_style(self.toggle_button, "disabled")
        else:
            self.toggle_button.setText(tr("启动自动答题"))
            self.toggle_button.setEnabled(True)
            apply_execution_button_style(self.toggle_button, "run")
        self.toggle_button.setFixedHeight(32)

        self.once_button.setEnabled(idle)
        self.mode_segment.setEnabled(idle)
        self.thinking_check.setEnabled(idle)

    def _set_badge(self, key: str) -> None:
        text, tone = _badge_meta(key)
        self.state_badge.setText(text)
        self.state_badge.setProperty("quizTone", tone)
        _repolish(self.state_badge)

    def _show_notice(self, text: str, *, tone: str = "info") -> None:
        self.status_label.setText(text)
        self.notice_bar.setProperty("quizTone", tone)
        self.status_label.setProperty("quizTone", tone)
        _repolish(self.notice_bar, self.status_label)
        self.notice_bar.setVisible(True)

    def _hide_notice(self) -> None:
        self.notice_bar.setVisible(False)

    def _refresh_footer(self) -> None:
        parts: list[str] = []
        if self._answered_count:
            parts.append(tr("本轮已答 {count} 题").format(count=self._answered_count))
        if self._last_timing_text:
            parts.append(self._last_timing_text)
        if parts:
            self.timing_label.setText(" · ".join(parts))
            self.timing_label.setVisible(True)
        else:
            self.timing_label.setVisible(False)
