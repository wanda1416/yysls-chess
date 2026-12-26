"""五子棋助手页签：单行顶栏 + 左木纹棋盘舞台 + 右固定宽设置与态势栏。"""
from __future__ import annotations

import threading
import time

import cv2
from loguru import logger
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from lvjiang.constants import PROJECT_ROOT
from lvjiang.core.ocr.engine import OCREngine
from lvjiang.i18n import tr
from lvjiang.ui.widgets import SegmentedControl
from lvjiang.ui.widgets.button_styles import (
    apply_compact_button_style,
    apply_execution_button_style,
    fit_button_width,
)
from lvjiang.ui.widgets.theme import ThemeTokens, current_tokens, get_theme_manager

from ..core.board import BLACK, EMPTY, WHITE, BoardState
from ..core.engine import RULE_FREE, RULE_RENJU
from ..core.player import (
    GomokuPlayer,
    MoveRecord,
    build_confirm_finder,
    build_result_detector,
)

#: 预览棋盘的棋子配色不跟主题走：黑白子本身就是棋局信息。
_STONE_BLACK = "#1c1b18"
_STONE_WHITE = "#f5f1e6"
_STAR_POINTS = ((3, 3), (3, 11), (7, 7), (11, 3), (11, 11))


def _coord_text(row: int, col: int) -> str:
    return f"{chr(ord('A') + col)}{row + 1}"


def gomoku_stylesheet(t: ThemeTokens) -> str:
    """页签专属语义样式，颜色全部派生自宿主 ThemeTokens。"""
    return f"""
QLabel[gomokuSection="true"] {{
    color: {t.text};
    font-size: 13px;
    font-weight: 600;
}}
QLabel[gomokuBadge="true"] {{
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[gomokuBadge="true"][gomokuTone="idle"] {{
    background-color: {t.surface_alt};
    color: {t.text_muted};
    border: 1px solid {t.border};
}}
QLabel[gomokuBadge="true"][gomokuTone="info"] {{
    background-color: {t.info_surface};
    color: {t.info};
    border: 1px solid {t.info};
}}
QLabel[gomokuBadge="true"][gomokuTone="success"] {{
    background-color: {t.success_surface};
    color: {t.success};
    border: 1px solid {t.success};
}}
QLabel[gomokuBadge="true"][gomokuTone="warning"] {{
    background-color: {t.warning_surface};
    color: {t.warning};
    border: 1px solid {t.warning};
}}
QLabel[gomokuBadge="true"][gomokuTone="danger"] {{
    background-color: {t.danger_surface};
    color: {t.danger};
    border: 1px solid {t.danger};
}}
QLabel[gomokuDot="true"][gomokuTone="success"] {{ color: {t.success}; font-size: 11px; }}
QLabel[gomokuDot="true"][gomokuTone="warning"] {{ color: {t.warning}; font-size: 11px; }}
QLabel[gomokuDot="true"][gomokuTone="idle"] {{ color: {t.text_disabled}; font-size: 11px; }}
QFrame[gomokuMetric="true"] {{
    background-color: {t.surface_alt};
    border: 1px solid {t.border};
    border-radius: 6px;
}}
QLabel[gomokuMetricValue="true"] {{
    color: {t.text};
    font-size: 16px;
    font-weight: 700;
}}
QLabel[gomokuMetricLabel="true"] {{
    color: {t.text_muted};
    font-size: 11px;
}}
QListWidget[gomokuMoveList="true"] {{
    background-color: {t.surface};
    border: 1px solid {t.border};
    border-radius: 6px;
    padding: 4px;
    font-family: "Consolas", "Menlo", monospace;
    font-size: 12px;
    outline: none;
}}
QListWidget[gomokuMoveList="true"]::item {{
    padding: 4px 8px;
    border-radius: 4px;
}}
QListWidget[gomokuMoveList="true"]::item:hover {{
    background-color: {t.surface_hover};
}}
QFrame[gomokuNotice="true"] {{ border-radius: 6px; }}
QFrame[gomokuNotice="true"][gomokuTone="info"] {{
    background-color: {t.info_surface};
    border: 1px solid {t.info};
}}
QFrame[gomokuNotice="true"][gomokuTone="warning"] {{
    background-color: {t.warning_surface};
    border: 1px solid {t.warning};
}}
QFrame[gomokuNotice="true"][gomokuTone="danger"] {{
    background-color: {t.danger_surface};
    border: 1px solid {t.danger};
}}
QLabel[gomokuNoticeText="true"][gomokuTone="info"] {{ color: {t.info}; font-size: 12px; }}
QLabel[gomokuNoticeText="true"][gomokuTone="warning"] {{ color: {t.warning}; font-size: 12px; }}
QLabel[gomokuNoticeText="true"][gomokuTone="danger"] {{ color: {t.danger}; font-size: 12px; }}
"""


def _repolish(*widgets: QWidget) -> None:
    for widget in widgets:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)


def _badge_meta(key: str) -> tuple[str, str]:
    """状态胶囊的 (短文案, 语义色)。"""
    mapping = {
        "idle": (tr("未开始"), "idle"),
        "scanning": (tr("扫描棋盘…"), "info"),
        "waiting_opponent": (tr("等待对方"), "info"),
        "placing": (tr("落子中…"), "info"),
        "placed": (tr("已落子"), "success"),
        "won": (tr("已获胜"), "success"),
        "lost": (tr("已失败"), "warning"),
        "finished": (tr("已结束"), "idle"),
        "paused": (tr("已暂停"), "idle"),
        "blocked": (tr("已自动暂停"), "warning"),
        "not_in_game": (tr("未进入棋局"), "warning"),
        "unknown": (tr("识别异常"), "warning"),
        "no_move": (tr("无可用落点"), "warning"),
        "place_failed": (tr("落子失败"), "warning"),
        "capture_failed": (tr("截图失败"), "danger"),
        "error": (tr("出错"), "danger"),
    }
    return mapping.get(key, (tr("未开始"), "idle"))


def _status_message(key: str) -> str:
    """提示条对应的完整文案；空串表示不需要提示。"""
    mapping = {
        "blocked": tr("任务运行中，已自动暂停"),
        "not_in_game": tr("未识别到棋盘：请先进入五子棋对局"),
        "unknown": tr("棋子数目对不上，可能被遮挡：请确认棋盘完整可见"),
        "no_move": tr("棋盘已满或没有可用落点"),
        "place_failed": tr("落子没有生效：请确认坐标点击与「落子」按钮后重新开始"),
        "capture_failed": tr("截图失败：请确认设备已连接且游戏在前台"),
        "won": tr("本局获胜，等待新对局"),
        "lost": tr("本局失败，等待新对局"),
        "finished": tr("本局已结束：点「再来一局」后可按「开始」继续"),
    }
    return mapping.get(key, "")


class _MetricTile(QFrame):
    """右侧态势面板中的 2×2 单项指标卡。"""

    def __init__(self, label: str, initial: str = "0", parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("gomokuMetric", "true")
        col = QVBoxLayout(self)
        col.setContentsMargins(10, 8, 10, 8)
        col.setSpacing(2)

        self.value_label = QLabel(initial)
        self.value_label.setProperty("gomokuMetricValue", "true")
        col.addWidget(self.value_label)

        self.title_label = QLabel(label)
        self.title_label.setProperty("gomokuMetricLabel", "true")
        col.addWidget(self.title_label)

    def set_value(self, text: str) -> None:
        self.value_label.setText(text)


class BoardView(QWidget):
    """识别结果预览：绘制 15×15 木纹棋盘、坐标刻度、星位点、双方棋子与最后一手。"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._board = BoardState.empty()
        self._last_move: tuple[int, int] | None = None
        self._our_color = BLACK
        self.setMinimumSize(240, 240)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

    def set_board(
        self,
        board: BoardState,
        last_move: tuple[int, int] | None = None,
        our_color: int = BLACK,
    ) -> None:
        self._board = board
        self._last_move = last_move
        self._our_color = our_color
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt API
        super().paintEvent(event)
        tokens = current_tokens()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if tokens.is_dark:
            board_bg = QColor("#2d2720")
            board_border = QColor("#52473a")
            grid_color = QColor("#6b5d4c")
            coord_color = QColor("#9b9080")
            black_rim = QColor("#6b655c")
            white_rim = QColor("#8f8778")
        else:
            board_bg = QColor("#e6d2aa")
            board_border = QColor("#b89c6e")
            grid_color = QColor("#7d6643")
            coord_color = QColor("#7a684c")
            black_rim = QColor("#4a4338")
            white_rim = QColor("#b0a48e")

        side = float(min(self.width(), self.height()))
        left = (self.width() - side) / 2.0
        top = (self.height() - side) / 2.0

        coord_gutter = max(16.0, side * 0.065)
        board_side = max(40.0, side - coord_gutter - side * 0.025)
        board_left = left + coord_gutter
        board_top = top + coord_gutter
        inner_pad = board_side * 0.045
        grid_side = board_side - inner_pad * 2.0
        step = grid_side / (self._board.size - 1)
        grid_left = board_left + inner_pad
        grid_top = board_top + inner_pad
        grid_right = grid_left + grid_side
        grid_bottom = grid_top + grid_side

        # 棋盘木底
        painter.setBrush(board_bg)
        painter.setPen(QPen(board_border, max(1.0, side / 280.0)))
        painter.drawRoundedRect(
            QRectF(board_left, board_top, board_side, board_side),
            6.0,
            6.0,
        )

        # 坐标刻度（上方 A-O，左侧 1-15）
        coord_font = QFont(painter.font())
        coord_font.setPixelSize(max(9, int(coord_gutter * 0.48)))
        painter.setFont(coord_font)
        painter.setPen(coord_color)
        for index in range(self._board.size):
            x = grid_left + step * index
            y = grid_top + step * index
            painter.drawText(
                QRectF(x - step * 0.5, top, step, coord_gutter),
                Qt.AlignmentFlag.AlignCenter,
                chr(ord("A") + index),
            )
            painter.drawText(
                QRectF(left, y - step * 0.5, coord_gutter - 2.0, step),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                str(index + 1),
            )

        # 网格线
        painter.setPen(QPen(grid_color, max(1.0, side / 360.0)))
        for index in range(self._board.size):
            offset = step * index
            painter.drawLine(
                QPointF(grid_left, grid_top + offset),
                QPointF(grid_right, grid_top + offset),
            )
            painter.drawLine(
                QPointF(grid_left + offset, grid_top),
                QPointF(grid_left + offset, grid_bottom),
            )

        # 五星位（天元 + 四角星）
        star_r = max(2.0, step * 0.14)
        painter.setBrush(grid_color)
        painter.setPen(Qt.PenStyle.NoPen)
        for s_row, s_col in _STAR_POINTS:
            sx = grid_left + step * s_col
            sy = grid_top + step * s_row
            painter.drawEllipse(QPointF(sx, sy), star_r, star_r)

        # 棋子
        radius = max(2.0, step * 0.42)
        for row in range(self._board.size):
            for col in range(self._board.size):
                color = self._board.cell(row, col)
                if color == EMPTY:
                    continue
                cx = grid_left + step * col
                cy = grid_top + step * row
                is_black = color == BLACK
                fill = QColor(_STONE_BLACK if is_black else _STONE_WHITE)
                rim = black_rim if is_black else white_rim
                painter.setBrush(fill)
                painter.setPen(QPen(rim, max(1.0, side / 360.0)))
                painter.drawEllipse(
                    QRectF(cx - radius, cy - radius, radius * 2, radius * 2)
                )

        # 末手高亮环
        if self._last_move is not None:
            row, col = self._last_move
            cx = grid_left + step * col
            cy = grid_top + step * row
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(tokens.accent), max(1.8, side / 170.0)))
            painter.drawEllipse(
                QRectF(
                    cx - radius * 0.56,
                    cy - radius * 0.56,
                    radius * 1.12,
                    radius * 1.12,
                )
            )


class _GomokuSignals(QObject):
    state = pyqtSignal(int, str)
    board = pyqtSignal(int, object)
    move = pyqtSignal(int, object)
    error = pyqtSignal(int, object)


class GomokuTab(QWidget):
    """控制器：开始 / 暂停 / 结束；左棋盘舞台 + 右固定宽设置与态势侧栏。"""

    def __init__(self, host):
        super().__init__(host)
        self._host = host
        self._ocr: OCREngine | None = None
        self._player: GomokuPlayer | None = None
        self._generation = 0
        self._target_id = ""
        self._running = False
        self._paused = False
        self._our_color = BLACK
        self._rules = RULE_FREE
        self._moves = 0
        self._last_move: tuple[int, int] | None = None
        self._board = BoardState.empty()
        self._run_gate = threading.Event()
        self._unsubscribe = None
        self._theme_connected = False
        self._alive = True

        self._signals = _GomokuSignals(self)
        self._signals.state.connect(self._on_state)
        self._signals.board.connect(self._on_board)
        self._signals.move.connect(self._on_move)
        self._signals.error.connect(self._on_error)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ─── 1. 顶部单行紧凑工作栏 ────────────────────
        top_card = QFrame()
        top_card.setProperty("surface", "card")
        top_row = QHBoxLayout(top_card)
        top_row.setContentsMargins(10, 7, 10, 7)
        top_row.setSpacing(8)

        self.target_dot = QLabel("●")
        self.target_dot.setProperty("gomokuDot", "true")
        self.target_dot.setProperty("gomokuTone", "idle")
        top_row.addWidget(self.target_dot)

        self.target_label = QLabel(tr("目标：未连接安卓设备"))
        self.target_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.target_label, 1)

        self.state_badge = QLabel()
        self.state_badge.setProperty("gomokuBadge", "true")
        self.state_badge.setProperty("gomokuTone", "idle")
        top_row.addWidget(self.state_badge)

        self.start_button = QPushButton(tr("开始"))
        self.pause_button = QPushButton(tr("暂停"))
        self.end_button = QPushButton(tr("结束"))
        apply_execution_button_style(self.start_button, "run")
        self.start_button.setFixedHeight(32)
        apply_compact_button_style(self.pause_button, variant="neutral")
        self.pause_button.setFixedHeight(32)
        apply_compact_button_style(self.end_button, variant="neutral")
        self.end_button.setFixedHeight(32)
        fit_button_width(
            self.start_button, self.pause_button, self.end_button, minimum=72)
        for button in (self.start_button, self.pause_button, self.end_button):
            top_row.addWidget(button)
        root.addWidget(top_card)

        # ─── 2. 内联提示条（仅异常/结果时出现）─────────
        self.notice_bar = QFrame()
        self.notice_bar.setProperty("gomokuNotice", "true")
        self.notice_bar.setProperty("gomokuTone", "info")
        notice_layout = QHBoxLayout(self.notice_bar)
        notice_layout.setContentsMargins(10, 7, 10, 7)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setProperty("gomokuNoticeText", "true")
        self.status_label.setProperty("gomokuTone", "info")
        notice_layout.addWidget(self.status_label)
        self.notice_bar.setVisible(False)
        root.addWidget(self.notice_bar)

        # ─── 3. 主体双栏：左棋盘舞台 + 右固定宽侧栏 ───
        body = QHBoxLayout()
        body.setSpacing(8)

        board_card = QFrame()
        board_card.setProperty("surface", "card")
        board_layout = QVBoxLayout(board_card)
        board_layout.setContentsMargins(12, 10, 12, 10)
        board_layout.setSpacing(8)

        board_header = QHBoxLayout()
        board_header.setSpacing(8)
        self.board_title = QLabel(tr("识别到的棋盘"))
        self.board_title.setProperty("gomokuSection", "true")
        board_header.addWidget(self.board_title)
        board_header.addStretch(1)
        self.board_hint = QLabel(tr("进入五子棋对局后点「开始」"))
        self.board_hint.setProperty("tone", "muted")
        board_header.addWidget(self.board_hint)
        board_layout.addLayout(board_header)

        self.board_view = BoardView()
        board_layout.addWidget(self.board_view, 1)
        body.addWidget(board_card, 1)

        # 右栏：固定宽侧栏
        side_panel = QWidget()
        side_panel.setFixedWidth(268)
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(8)

        # 卡 1：对局设置
        settings_card = QFrame()
        settings_card.setProperty("surface", "card")
        settings_layout = QVBoxLayout(settings_card)
        settings_layout.setContentsMargins(12, 10, 12, 10)
        settings_layout.setSpacing(8)

        settings_title = QLabel(tr("对局设置"))
        settings_title.setProperty("gomokuSection", "true")
        settings_layout.addWidget(settings_title)

        color_row = QHBoxLayout()
        color_row.setSpacing(8)
        color_lbl = QLabel(tr("执子"))
        color_lbl.setProperty("tone", "muted")
        color_row.addWidget(color_lbl)
        self.color_segment = SegmentedControl(
            [(BLACK, tr("执黑")), (WHITE, tr("执白"))],
            current=BLACK,
        )
        self.color_segment.current_changed.connect(self._on_color_changed)
        color_row.addWidget(self.color_segment, 1)
        settings_layout.addLayout(color_row)

        rule_row = QHBoxLayout()
        rule_row.setSpacing(8)
        rule_lbl = QLabel(tr("规则"))
        rule_lbl.setProperty("tone", "muted")
        rule_row.addWidget(rule_lbl)
        self.rule_segment = SegmentedControl(
            [(RULE_FREE, tr("普通")), (RULE_RENJU, tr("禁手"))],
            current=RULE_FREE,
        )
        self.rule_segment.current_changed.connect(self._on_rule_changed)
        rule_row.addWidget(self.rule_segment, 1)
        settings_layout.addLayout(rule_row)
        side_layout.addWidget(settings_card)

        # 卡 2：当前态势（2×2 指标网格）
        metrics_card = QFrame()
        metrics_card.setProperty("surface", "card")
        metrics_layout = QVBoxLayout(metrics_card)
        metrics_layout.setContentsMargins(12, 10, 12, 10)
        metrics_layout.setSpacing(8)

        metrics_title = QLabel(tr("当前态势"))
        metrics_title.setProperty("gomokuSection", "true")
        metrics_layout.addWidget(metrics_title)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(6)
        self.metric_black = _MetricTile(tr("黑子"), "0")
        self.metric_white = _MetricTile(tr("白子"), "0")
        self.metric_moves = _MetricTile(tr("我方已落"), tr("{moves} 手").format(moves=0))
        self.metric_last = _MetricTile(tr("最近落子"), "—")
        metrics_grid.addWidget(self.metric_black, 0, 0)
        metrics_grid.addWidget(self.metric_white, 0, 1)
        metrics_grid.addWidget(self.metric_moves, 1, 0)
        metrics_grid.addWidget(self.metric_last, 1, 1)
        metrics_grid.setColumnStretch(0, 1)
        metrics_grid.setColumnStretch(1, 1)
        metrics_layout.addLayout(metrics_grid)
        side_layout.addWidget(metrics_card)

        # 卡 3：落子记录
        moves_card = QFrame()
        moves_card.setProperty("surface", "card")
        moves_layout = QVBoxLayout(moves_card)
        moves_layout.setContentsMargins(12, 10, 12, 10)
        moves_layout.setSpacing(8)

        moves_title = QLabel(tr("落子记录"))
        moves_title.setProperty("gomokuSection", "true")
        moves_layout.addWidget(moves_title)

        self.moves_empty_label = QLabel(tr("落子记录会显示在这里"))
        self.moves_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.moves_empty_label.setWordWrap(True)
        self.moves_empty_label.setProperty("tone", "muted")
        moves_layout.addWidget(self.moves_empty_label, 1)

        self.moves_list = QListWidget()
        self.moves_list.setProperty("gomokuMoveList", "true")
        self.moves_list.setVisible(False)
        moves_layout.addWidget(self.moves_list, 1)
        side_layout.addWidget(moves_card, 1)

        body.addWidget(side_panel)
        root.addLayout(body, 1)

        self.start_button.clicked.connect(self._start)
        self.pause_button.clicked.connect(self._pause)
        self.end_button.clicked.connect(self._end)
        self.destroyed.connect(self._on_destroyed)
        register_cleanup = getattr(self._host, "register_cleanup", None)
        if callable(register_cleanup):
            register_cleanup(self._shutdown)
        self._subscribe_run_events()
        self._connect_theme_change()
        self._set_badge("idle")
        self._refresh_buttons()
        self._refresh_stats()

    def showEvent(self, event):  # noqa: N802 - Qt API
        super().showEvent(event)
        self._refresh_target()

    # ─── 目标与运行事件 ───────────────────────────────

    def _refresh_target(self) -> None:
        target = self._host._active_execution_target()
        if target is None:
            self._set_target_display(tr("目标：未连接安卓设备"), "idle")
        elif target.kind != "adb":
            self._set_target_display(
                tr("目标：{name}（五子棋仅支持安卓设备）").format(
                    name=target.display_name),
                "warning",
            )
        else:
            self._set_target_display(
                tr("目标：{name}").format(name=target.display_name),
                "success" if target.ready else "warning",
            )

    def _set_target_display(self, text: str, tone: str) -> None:
        self.target_label.setText(text)
        self.target_dot.setProperty("gomokuTone", tone)
        _repolish(self.target_dot)

    def _subscribe_run_events(self) -> None:
        runtime = getattr(self._host, "plugin_runtime", None)
        if runtime is None:
            return
        try:
            self._unsubscribe = runtime.subscribe_run_events(self)
        except Exception:
            logger.opt(exception=True).warning("[yysls_gomoku] 订阅运行事件失败")

    def _connect_theme_change(self) -> None:
        try:
            get_theme_manager().theme_changed.connect(self._on_theme_changed)
            self._theme_connected = True
        except Exception:
            self._theme_connected = False

    def _on_color_changed(self, value: object) -> None:
        if isinstance(value, int):
            self._our_color = value
            self.board_view.set_board(self._board, self._last_move, self._our_color)
            self._refresh_stats()

    def _on_rule_changed(self, value: object) -> None:
        if isinstance(value, str):
            self._rules = value

    def _on_theme_changed(self, _theme: str) -> None:
        if not self._alive:
            return
        self._refresh_buttons()
        self.board_view.update()

    def on_run_started(self, event) -> None:
        if self._target_id and event.target_id == self._target_id:
            self._run_gate.set()

    def on_run_finished(self, event) -> None:
        if not self._target_id or event.target_id == self._target_id:
            self._run_gate.clear()

    def on_stop_requested(self, event) -> None:
        pass

    def on_run_control_changed(self, event) -> None:
        pass

    # ─── 开始 / 暂停 / 结束 ───────────────────────────

    def _prepare_target(self):
        target = self._host._active_execution_target()
        if target is None or not target.ready:
            self._show_notice(tr("请先连接安卓设备"), tone="warning")
            return None
        if target.kind != "adb":
            self._show_notice(
                tr("五子棋助手仅支持安卓目标，请在主窗口切换到安卓设备"),
                tone="warning",
            )
            return None
        if self._host.is_running:
            self._show_notice(tr("任务运行中，暂不可开始"), tone="warning")
            return None
        return target

    def _start(self) -> None:
        if self._running:
            return
        target = self._prepare_target()
        if target is None:
            return
        snapshot = target.snapshot()

        color_val = self.color_segment.value()
        self._our_color = color_val if isinstance(color_val, int) else BLACK
        rule_val = self.rule_segment.value()
        self._rules = rule_val if isinstance(rule_val, str) else RULE_FREE
        self._generation += 1
        generation = self._generation
        finder = build_confirm_finder(self._ensure_ocr())
        result_detector = build_result_detector(self._ensure_ocr())
        player = GomokuPlayer(
            capture=lambda: snapshot.capture.capture(),
            # 随机小偏移由宿主 click_screen 的 random_offset 提供
            # （半径取「设置 → 输入模拟 → 点击随机偏移」，默认 ±3px）。
            tap=lambda x, y: snapshot.input_ctrl.click_screen(
                x, y, "yysls_gomoku", random_offset=True),
            our_color=self._our_color,
            rules=self._rules,
            confirm=finder,
            result=result_detector,
            should_pause=self._run_gate.is_set,
            on_state=lambda key: self._signals.state.emit(generation, key),
            on_board=lambda board: self._signals.board.emit(generation, board),
            on_move=lambda record: self._signals.move.emit(generation, record),
            on_error=lambda error: self._signals.error.emit(generation, error),
            on_failure_frame=self._save_failure_frame,
        )
        self._target_id = target.id
        self._player = player
        self._run_gate.clear()
        self._paused = False
        self._moves = 0
        self._last_move = None
        self._board = BoardState.empty()
        self._clear_moves_list()
        self.board_view.set_board(self._board, None, self._our_color)
        self._set_target_display(
            tr("目标：{name}").format(name=target.display_name), "success")
        self._hide_notice()
        self._set_running(True)
        self._set_badge("scanning")
        self._refresh_stats()
        player.start()

    def _pause(self) -> None:
        if not self._running:
            return
        self._paused = True
        self._stop_player()
        self._set_badge("paused")
        self._refresh_stats()

    def _end(self) -> None:
        if not self._running and not self._paused:
            return
        self._paused = False
        self._stop_player()
        self._moves = 0
        self._last_move = None
        self._board = BoardState.empty()
        self._clear_moves_list()
        self.board_view.set_board(self._board, None, self._our_color)
        self._set_badge("idle")
        self._hide_notice()
        self._refresh_stats()

    def _stop_player(self) -> None:
        player, self._player = self._player, None
        self._generation += 1
        self._target_id = ""
        self._run_gate.clear()
        if player is not None:
            player.stop(timeout=1.0)
        self._set_running(False)

    # ─── 回调（主线程）────────────────────────────────

    def _on_state(self, generation: int, key: str) -> None:
        if not self._alive or generation != self._generation:
            return
        if key in {"paused", "place_failed", "blocked", "finished"}:
            # 循环自己收尾（异常、落子失败、结算页或被宿主任务打断）：清掉线程引用。
            self._player = None
            self._paused = True
            self._set_running(False)
        if key != "paused":
            self._set_badge(key)
        elif self.state_badge.property("gomokuTone") == "info":
            self._set_badge("idle")
        message = _status_message(key)
        if message and key in {"blocked", "not_in_game", "unknown", "no_move",
                               "place_failed", "capture_failed", "finished"}:
            tone = ("info" if key == "finished"
                    else "danger" if key == "capture_failed" else "warning")
            self._show_notice(message, tone=tone)
        elif key in {"scanning", "placing", "placed", "waiting_opponent"}:
            self._hide_notice()
        self._refresh_stats()

    def _on_board(self, generation: int, board: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(board, BoardState):
            return
        self._board = board
        self.board_view.set_board(board, self._last_move, self._our_color)
        self._refresh_stats()

    def _on_move(self, generation: int, record: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(record, MoveRecord):
            return
        self._moves += 1
        self._last_move = (record.row, record.col)
        color_text = tr("黑") if record.color == BLACK else tr("白")
        coord = _coord_text(record.row, record.col)
        self.moves_list.insertItem(0, f"#{self._moves:<2d}  {color_text}  {coord}")
        self.moves_empty_label.setVisible(False)
        self.moves_list.setVisible(True)
        self.board_view.set_board(self._board, self._last_move, self._our_color)
        self._refresh_stats()

    def _on_error(self, generation: int, error: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(error, Exception):
            return
        logger.opt(exception=error).warning("[yysls_gomoku] 对弈循环失败: {}", error)
        self._set_badge("error")
        self._show_notice(tr("识别失败：{error}").format(error=error), tone="danger")

    def _save_failure_frame(self, frame, note: str) -> None:
        """落子失败时把当时画面存到 logs/diagnostics/gomoku，按实图定位。"""
        try:
            target_dir = PROJECT_ROOT / "logs" / "diagnostics" / "gomoku"
            target_dir.mkdir(parents=True, exist_ok=True)
            path = target_dir / f"place_failed_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), frame)
        except Exception:
            logger.opt(exception=True).warning("[yysls_gomoku] 保存落子失败留证图失败")
            return
        logger.warning("[yysls_gomoku] 落子失败留证：{}（{}）", path, note)

    # ─── 状态与文案 ───────────────────────────────────

    def _ensure_ocr(self) -> OCREngine:
        if self._ocr is None:
            self._ocr = OCREngine()
        return self._ocr

    def _clear_moves_list(self) -> None:
        self.moves_list.clear()
        self.moves_list.setVisible(False)
        self.moves_empty_label.setVisible(True)

    def _set_running(self, running: bool) -> None:
        self._running = running
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        idle = not self._running
        can_end = self._running or self._paused
        self.start_button.setEnabled(idle)
        self.pause_button.setEnabled(self._running)
        self.end_button.setEnabled(can_end)
        self.color_segment.setEnabled(idle)
        self.rule_segment.setEnabled(idle)
        apply_execution_button_style(
            self.start_button, "run" if idle else "disabled")
        self.start_button.setFixedHeight(32)
        apply_compact_button_style(self.pause_button, variant="neutral")
        self.pause_button.setFixedHeight(32)
        apply_compact_button_style(
            self.end_button, variant="danger" if can_end else "neutral")
        self.end_button.setFixedHeight(32)
        self.start_button.setText(tr("开始"))

    def _set_badge(self, key: str) -> None:
        text, tone = _badge_meta(key)
        self.state_badge.setText(text)
        self.state_badge.setProperty("gomokuTone", tone)
        _repolish(self.state_badge)

    def _show_notice(self, text: str, *, tone: str = "info") -> None:
        self.status_label.setText(text)
        self.notice_bar.setProperty("gomokuTone", tone)
        self.status_label.setProperty("gomokuTone", tone)
        _repolish(self.notice_bar, self.status_label)
        self.notice_bar.setVisible(True)

    def _hide_notice(self) -> None:
        self.notice_bar.setVisible(False)

    def _refresh_stats(self) -> None:
        self.metric_black.set_value(str(self._board.count(BLACK)))
        self.metric_white.set_value(str(self._board.count(WHITE)))
        self.metric_moves.set_value(tr("{moves} 手").format(moves=self._moves))
        if self._last_move is not None:
            self.metric_last.set_value(_coord_text(*self._last_move))
        else:
            self.metric_last.set_value("—")

    # ─── 生命周期 ─────────────────────────────────────

    def _shutdown(self) -> None:
        self._alive = False
        self._stop_player()
        unsubscribe, self._unsubscribe = self._unsubscribe, None
        if unsubscribe is not None:
            try:
                unsubscribe()
            except Exception:
                pass
        if self._theme_connected:
            self._theme_connected = False
            try:
                get_theme_manager().theme_changed.disconnect(
                    self._on_theme_changed)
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
