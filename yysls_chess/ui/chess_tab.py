"""残局助手页签：开始 / 暂停 / 结束，只提示或自动落子，实时预览识别的棋盘与解法。"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
from loguru import logger
from lvjiang.constants import PROJECT_ROOT
from lvjiang.core.ocr.engine import OCREngine
from lvjiang.i18n import tr
from lvjiang.runtime.plugins import plugin_config_path
from lvjiang.ui.widgets.button_styles import (
    apply_compact_button_style,
    apply_execution_button_style,
    fit_button_width,
)
from lvjiang.ui.widgets.theme import ThemeTokens, current_tokens, get_theme_manager
from PyQt6.QtCore import QObject, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.eval import best_move
from ..core.player import ChessPlayer, MoveRecord, build_glyph_reader
from ..core.rules import (
    ADVISOR,
    BLACK,
    CANNON,
    CHARIOT,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    RED,
    Position,
    piece_kind,
    piece_side,
)
from ..core.search import MateSolution, solve_mate
from ..core.settings import load_settings, save_settings
from ..core.ucci import UcciEngine, engine_fallback
from ..core.vision import COLOR_BLACK, COLOR_RED, BoardReading

#: 棋子字形不跟主题走：红黑双方的字本身就是棋盘信息。
_RED_GLYPHS = {KING: "帅", ADVISOR: "仕", ELEPHANT: "相",
               HORSE: "马", CHARIOT: "车", CANNON: "炮", PAWN: "兵"}
_BLACK_GLYPHS = {KING: "将", ADVISOR: "士", ELEPHANT: "象",
                 HORSE: "马", CHARIOT: "车", CANNON: "炮", PAWN: "卒"}
_LINES = 9
_RANKS = 10
#: 棋子半径占格距的比例；末手高亮圈在此基础上放大 15%。
_PIECE_RATIO = 0.40
#: 边缘额外留白（抗锯齿描边不能被视图边界切到）。
_EDGE_PAD = 3.0
#: 外部引擎的下载与配置说明；指向本仓库文档目录。
_ENGINE_DOC_URL = "https://github.com/wanda1416/yysls-chess/blob/main/docs/engine.md"


def glyph_of(piece: int) -> str:
    """棋子 → 盘面字形。"""
    table = _RED_GLYPHS if piece_side(piece) == RED else _BLACK_GLYPHS
    return table.get(piece_kind(piece), "?")


def chess_stylesheet(t: ThemeTokens) -> str:
    """页签专属语义样式，颜色全部派生自宿主 ThemeTokens。"""
    return f"""
QFrame[chessCard="true"] {{
    background-color: {t.surface};
    border: 1px solid {t.border};
    border-radius: 8px;
}}
QLabel[chessTitle="true"] {{
    color: {t.text};
    font-size: 13px;
    font-weight: 600;
}}
QLabel[chessBadge="true"] {{
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
}}
QLabel[chessBadge="true"][chessTone="idle"] {{
    background-color: {t.surface_alt};
    color: {t.text_muted};
    border: 1px solid {t.border};
}}
QLabel[chessBadge="true"][chessTone="info"] {{
    background-color: {t.info_surface};
    color: {t.info};
    border: 1px solid {t.info};
}}
QLabel[chessBadge="true"][chessTone="success"] {{
    background-color: {t.success_surface};
    color: {t.success};
    border: 1px solid {t.success};
}}
QLabel[chessBadge="true"][chessTone="warning"] {{
    background-color: {t.warning_surface};
    color: {t.warning};
    border: 1px solid {t.warning};
}}
QLabel[chessBadge="true"][chessTone="danger"] {{
    background-color: {t.danger_surface};
    color: {t.danger};
    border: 1px solid {t.danger};
}}
QLabel[chessDot="true"][chessTone="success"] {{ color: {t.success}; font-size: 11px; }}
QLabel[chessDot="true"][chessTone="warning"] {{ color: {t.warning}; font-size: 11px; }}
QLabel[chessDot="true"][chessTone="idle"] {{ color: {t.text_disabled}; font-size: 11px; }}
QFrame[chessNotice="true"] {{ border-radius: 6px; }}
QFrame[chessNotice="true"][chessTone="info"] {{
    background-color: {t.info_surface};
    border: 1px solid {t.info};
}}
QFrame[chessNotice="true"][chessTone="warning"] {{
    background-color: {t.warning_surface};
    border: 1px solid {t.warning};
}}
QFrame[chessNotice="true"][chessTone="danger"] {{
    background-color: {t.danger_surface};
    border: 1px solid {t.danger};
}}
QLabel[chessNoticeText="true"][chessTone="info"] {{ color: {t.info}; font-size: 12px; }}
QLabel[chessNoticeText="true"][chessTone="warning"] {{ color: {t.warning}; font-size: 12px; }}
QLabel[chessNoticeText="true"][chessTone="danger"] {{ color: {t.danger}; font-size: 12px; }}
QLabel[chessLine="true"] {{
    color: {t.text_muted};
    font-family: "Consolas", "Menlo", monospace;
    font-size: 12px;
}}
QLabel[chessNext="true"] {{
    color: {t.text};
    font-size: 22px;
    font-weight: 600;
}}
"""


def _repolish(*widgets: QWidget) -> None:
    for widget in widgets:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)


def _badge_meta(key: str) -> tuple[str, str]:
    mapping = {
        "idle": (tr("未开始"), "idle"),
        "scanning": (tr("扫描棋盘…"), "info"),
        "ready": (tr("已识别盘面"), "success"),
        "solving": (tr("求解中…"), "info"),
        "hint_ready": (tr("解法已就绪"), "success"),
        "placing": (tr("落子中…"), "info"),
        "placed": (tr("已落子"), "success"),
        "settling": (tr("画面变化中"), "info"),
        "waiting_opponent": (tr("等待对方"), "info"),
        "won": (tr("已获胜"), "success"),
        "lost": (tr("已失败"), "warning"),
        "round_won": (tr("本局获胜"), "success"),
        "round_lost": (tr("本局失败"), "warning"),
        "round_finished": (tr("本局结束"), "idle"),
        "next_round": (tr("进入下一局…"), "info"),
        "limit_reached": (tr("已达局数上限"), "idle"),
        "next_timeout": (tr("没等到下一局"), "warning"),
        "finished": (tr("已结束"), "idle"),
        "paused": (tr("已暂停"), "idle"),
        "blocked": (tr("已自动暂停"), "warning"),
        "not_in_game": (tr("未进入棋局"), "warning"),
        "no_mate": (tr("未找到将死"), "warning"),
        "fallback": (tr("按子力走"), "info"),
        "unknown_piece": (tr("兵种认不出"), "warning"),
        "place_failed": (tr("落子失败"), "warning"),
        "capture_failed": (tr("截图失败"), "danger"),
        "error": (tr("出错"), "danger"),
    }
    return mapping.get(key, (tr("未开始"), "idle"))


def _status_message(key: str) -> str:
    mapping = {
        "blocked": tr("任务运行中，已自动暂停"),
        "not_in_game": tr("未识别到棋盘：请先进入棋局"),
        "no_mate": tr("没有搜到将死：可以换个思路，或在不换线的情况下继续走"),
        "fallback": tr("没有将死：先按子力与位置走，优先吃子、不白送"),
        "unknown_piece": tr("有棋子的兵种认不出：请让棋盘完整可见后重试"),
        "place_failed": tr("落子没有生效：已停手，请人工确认盘面"),
        "capture_failed": tr("截图失败：请确认设备已连接且游戏在前台"),
        "finished": tr("对局已结束"),
        "won": tr("吃掉将帅，本局获胜"),
        "lost": tr("我方帅被吃掉"),
        "round_won": tr("本局获胜，准备下一局"),
        "round_lost": tr("本局失败，准备下一局"),
        "round_finished": tr("本局结束，准备下一局"),
        "next_round": tr("已点「再来一局」，等待新残局"),
        "limit_reached": tr("已达本轮的局数上限，已停止"),
        "next_timeout": tr("没点成「再来一局」：没等到胜负面板或新残局，请人工确认"),
    }
    return mapping.get(key, "")


class BoardView(QWidget):
    """棋盘预览：按可用空间等比绘制 9×10 棋盘，格子始终保持正方形。

    底部还有按钮、解法与统计，所以这里只要求一个很小的最小尺寸：空间不够时棋盘先
    缩，而不是把下面的内容顶出面板。
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._board: tuple[int, ...] = tuple(0 for _ in range(_LINES * _RANKS))
        self._last_move: tuple[int, int] | None = None
        self.setMinimumSize(120, 132)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(270, 300)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        """高度跟着宽度走（8:9 的格数 + 上下留白），别让卡片撑出大片空白。"""
        return max(132, int((max(40, width) - 32) * 9 / 8) + 32)

    def set_board(self, board: tuple[int, ...],
                  last_move: tuple[int, int] | None = None) -> None:
        self._board = board
        self._last_move = last_move
        self.update()

    def _layout(self) -> tuple[float, float, float]:
        """返回（左边距, 上边距, 格距）：格子取正方形，整盘居中。

        边缘棋子有一半在格线之外，所以留白必须按棋子半径算，否则最后一行的棋子会
        被视图裁掉半截：先按固定留白估一版格距，再用「棋子半径 + 抗锯齿余量」迭代
        收缩，保证最外圈棋子（含末手高亮圈）完整落在视图内。
        """
        width, height = float(self.width()), float(self.height())
        step = min(max(4.0, (width - 24) / (_LINES - 1)),
                   max(4.0, (height - 24) / (_RANKS - 1)))
        for _ in range(3):
            margin = step * (_PIECE_RATIO * 1.15) + _EDGE_PAD
            step = min(max(4.0, (width - margin * 2) / (_LINES - 1)),
                       max(4.0, (height - margin * 2) / (_RANKS - 1)))
        left = (width - step * (_LINES - 1)) / 2
        top = (height - step * (_RANKS - 1)) / 2
        return left, top, step

    def paintEvent(self, event):  # noqa: N802 - Qt API
        super().paintEvent(event)
        tokens = current_tokens()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(QRectF(0, 0, self.width(), self.height()),
                         QColor(tokens.surface_alt))

        left, top, step = self._layout()
        right = left + step * (_LINES - 1)
        bottom = top + step * (_RANKS - 1)

        line_pen = QPen(QColor(tokens.border_strong), max(1.0, step / 40))
        painter.setPen(line_pen)
        for row in range(_RANKS):
            y = top + step * row
            painter.drawLine(int(left), int(y), int(right), int(y))
        for col in range(_LINES):
            x = left + step * col
            if col in (0, _LINES - 1):
                painter.drawLine(int(x), int(top), int(x), int(bottom))
                continue
            # 中间竖线在河界断开
            painter.drawLine(int(x), int(top), int(x), int(top + step * 4))
            painter.drawLine(int(x), int(top + step * 5), int(x), int(bottom))

        painter.setPen(QPen(QColor(tokens.border), max(1.0, step / 60)))
        for top_row, bottom_row in ((0, 2), (7, 9)):
            painter.drawLine(
                int(left + step * 3), int(top + step * top_row),
                int(left + step * 5), int(top + step * bottom_row))
            painter.drawLine(
                int(left + step * 5), int(top + step * top_row),
                int(left + step * 3), int(top + step * bottom_row))

        radius = step * _PIECE_RATIO
        font = QFont(painter.font())
        font.setPixelSize(max(7, int(radius * 1.25)))
        font.setBold(True)
        painter.setFont(font)
        for index, piece in enumerate(self._board):
            if not piece:
                continue
            row, col = divmod(index, _LINES)
            cx = left + step * col
            cy = top + step * row
            painter.setBrush(QColor("#f3efe4"))
            painter.setPen(QPen(QColor(tokens.border_strong), max(1.0, step / 40)))
            painter.drawEllipse(QRectF(cx - radius, cy - radius, radius * 2, radius * 2))
            painter.setPen(QColor("#b3281f") if piece_side(piece) == RED
                           else QColor("#1c1b18"))
            painter.drawText(QRectF(cx - radius, cy - radius, radius * 2, radius * 2),
                             Qt.AlignmentFlag.AlignCenter, glyph_of(piece))

        if self._last_move is not None:
            row, col = divmod(self._last_move[1], _LINES)
            cx = left + step * col
            cy = top + step * row
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(tokens.accent), max(1.5, step / 14)))
            painter.drawEllipse(QRectF(cx - radius * 1.15, cy - radius * 1.15,
                                       radius * 2.3, radius * 2.3))


class _ChessSignals(QObject):
    state = pyqtSignal(int, str)
    board = pyqtSignal(int, object)
    position = pyqtSignal(int, object)
    move = pyqtSignal(int, object)
    solution = pyqtSignal(int, object)
    fallback = pyqtSignal(int, object, int)
    error = pyqtSignal(int, object)
    round = pyqtSignal(int, int)


class ChessTab(QWidget):
    """控制器：开始 / 暂停 / 结束，运行期实时展示盘面与解法。"""

    def __init__(self, host):
        super().__init__(host)
        self._host = host
        self._ocr: OCREngine | None = None
        self._player: ChessPlayer | None = None
        self._generation = 0
        self._target_id = ""
        self._running = False
        self._paused = False
        self._auto = False
        self._rounds = 0
        self._board: tuple[int, ...] = tuple(0 for _ in range(_LINES * _RANKS))
        self._solution: MateSolution | None = None
        self._last_move: tuple[int, int] | None = None
        self._reading: BoardReading | None = None
        self._engine: UcciEngine | None = None
        self._run_gate = threading.Event()
        self._unsubscribe = None
        self._theme_connected = False
        self._alive = True

        self._signals = _ChessSignals(self)
        self._signals.state.connect(self._on_state)
        self._signals.board.connect(self._on_board)
        self._signals.position.connect(self._on_position)
        self._signals.move.connect(self._on_move)
        self._signals.solution.connect(self._on_solution)
        self._signals.fallback.connect(self._on_fallback)
        self._signals.error.connect(self._on_error)
        self._signals.round.connect(self._on_round)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # 顶部：目标与状态，横跨两栏
        header = QHBoxLayout()
        header.setSpacing(6)
        self.target_dot = QLabel("●")
        self.target_dot.setProperty("chessDot", "true")
        self.target_dot.setProperty("chessTone", "idle")
        header.addWidget(self.target_dot)
        self.target_label = QLabel(tr("目标：未连接安卓设备"))
        self.target_label.setWordWrap(True)
        header.addWidget(self.target_label, 1)
        self.state_badge = QLabel()
        self.state_badge.setProperty("chessBadge", "true")
        self.state_badge.setProperty("chessTone", "idle")
        header.addWidget(self.state_badge)
        root.addLayout(header)

        # 左右分区：左栏放状态、下一手与控制，右栏只放缩小的棋盘。
        # 棋盘用来核对识别，不需要大；每步该走什么才是主输出。
        body = QHBoxLayout()
        body.setSpacing(10)
        left = QVBoxLayout()
        left.setSpacing(8)

        next_card = QFrame()
        next_card.setProperty("chessCard", "true")
        next_layout = QVBoxLayout(next_card)
        next_layout.setContentsMargins(12, 10, 12, 10)
        next_layout.setSpacing(4)
        self.next_caption = QLabel(tr("下一手"))
        self.next_caption.setProperty("chessTitle", "true")
        next_layout.addWidget(self.next_caption)
        self.next_move = QLabel(tr("等待识别"))
        self.next_move.setProperty("chessNext", "true")
        self.next_move.setWordWrap(True)
        next_layout.addWidget(self.next_move)
        self.next_meta = QLabel("")
        self.next_meta.setWordWrap(True)
        self.next_meta.setProperty("tone", "muted")
        next_layout.addWidget(self.next_meta)
        self.line_label = QLabel(tr("尚未求解"))
        self.line_label.setProperty("chessLine", "true")
        self.line_label.setWordWrap(True)
        next_layout.addWidget(self.line_label)
        left.addWidget(next_card)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.start_button = QPushButton(tr("开始"))
        self.pause_button = QPushButton(tr("暂停"))
        self.end_button = QPushButton(tr("结束"))
        apply_execution_button_style(self.start_button, "run")
        apply_execution_button_style(self.pause_button, "pause")
        apply_execution_button_style(self.end_button, "stop")
        for button in (self.start_button, self.pause_button, self.end_button):
            buttons.addWidget(button, 1)
        left.addLayout(buttons)

        options = QHBoxLayout()
        options.setSpacing(6)
        self.hint_button = QPushButton(tr("只提示"))
        self.hint_button.setCheckable(True)
        self.hint_button.setChecked(True)
        self.auto_button = QPushButton(tr("自动落子"))
        self.auto_button.setCheckable(True)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self.hint_button)
        self._mode_group.addButton(self.auto_button)
        self._mode_group.buttonToggled.connect(self._sync_mode_buttons)
        if load_settings(self._settings_path()).get("auto_mode"):
            self.auto_button.setChecked(True)
        self._sync_mode_buttons()
        fit_button_width(self.hint_button, self.auto_button, minimum=78)
        options.addWidget(self.hint_button)
        options.addWidget(self.auto_button)
        options.addStretch(1)
        left.addLayout(options)

        # 自动下一局：一局结束后点胜负面板右下角的「再来一局」，走满上限就停。
        next_row = QHBoxLayout()
        next_row.setSpacing(6)
        self.auto_next_button = QPushButton(tr("自动下一局"))
        self.auto_next_button.setCheckable(True)
        self.auto_next_button.setToolTip(
            tr("一局结束后自动点右下角的「再来一局」；走满设定局数就停"))
        self.auto_next_button.setChecked(
            bool(load_settings(self._settings_path()).get("auto_next")))
        self.auto_next_button.toggled.connect(self._sync_next_buttons)
        next_row.addWidget(self.auto_next_button)
        self.limit_spin = QSpinBox()
        self.limit_spin.setRange(1, 99)
        self.limit_spin.setFixedWidth(72)
        self.limit_spin.setSuffix(" " + tr("局"))
        self.limit_spin.setValue(self._load_next_limit())
        self.limit_spin.setToolTip(tr("这一轮最多走多少局；到上限就停手，避免无限刷"))
        self.limit_spin.valueChanged.connect(self._save_next_limit)
        next_row.addWidget(self.limit_spin)
        next_row.addStretch(1)
        left.addLayout(next_row)
        self._sync_next_buttons()
        fit_button_width(self.auto_next_button, minimum=78)

        engine_row = QHBoxLayout()
        engine_row.setSpacing(6)
        self.builtin_button = QPushButton(tr("内置求解"))
        self.builtin_button.setCheckable(True)
        self.builtin_button.setChecked(True)
        self.external_button = QPushButton(tr("外部引擎"))
        self.external_button.setCheckable(True)
        self.external_button.setToolTip(
            tr("引擎由你自行下载并自负其责，插件只按 UCCI 协议调用，不打包也不分发引擎"))
        self._engine_group = QButtonGroup(self)
        self._engine_group.setExclusive(True)
        self._engine_group.addButton(self.builtin_button)
        self._engine_group.addButton(self.external_button)
        self._engine_group.buttonToggled.connect(self._sync_engine_buttons)
        engine_row.addWidget(self.builtin_button)
        engine_row.addWidget(self.external_button)
        self.download_link = QLabel(f'<a href="{_ENGINE_DOC_URL}">{tr("下载说明")}</a>')
        self.download_link.setOpenExternalLinks(True)
        self.download_link.setTextFormat(Qt.TextFormat.RichText)
        self.download_link.setToolTip(
            tr("打开插件文档：该下载哪个引擎、NNUE 放哪、路径怎么填"))
        engine_row.addWidget(self.download_link)
        engine_row.addStretch(1)
        left.addLayout(engine_row)

        # 引擎相关控件只在外部模式出现：用内置求解时它们全是噪音。
        self.engine_box = QWidget()
        engine_layout = QVBoxLayout(self.engine_box)
        engine_layout.setContentsMargins(0, 0, 0, 0)
        engine_layout.setSpacing(6)
        path_row = QHBoxLayout()
        path_row.setSpacing(6)
        self.engine_path = QLineEdit(self._load_engine_path())
        self.engine_path.setPlaceholderText(tr("选择引擎可执行文件…"))
        path_row.addWidget(self.engine_path, 1)
        self.browse_button = QPushButton(tr("浏览…"))
        apply_compact_button_style(self.browse_button)
        self.browse_button.clicked.connect(self._browse_engine)
        fit_button_width(self.browse_button, minimum=64)
        path_row.addWidget(self.browse_button)
        engine_layout.addLayout(path_row)

        think_row = QHBoxLayout()
        think_row.setSpacing(6)
        self.think_label = QLabel(tr("思考时间"))
        think_row.addWidget(self.think_label)
        self.think_spin = QSpinBox()
        self.think_spin.setRange(200, 10000)
        self.think_spin.setSingleStep(100)
        self.think_spin.setSuffix(" ms")
        self.think_spin.setFixedWidth(96)
        self.think_spin.setValue(self._load_think_ms())
        self.think_spin.setToolTip(
            tr("外部引擎每步的思考时间；内置求解时用作兜底着法的搜索预算"))
        self.think_spin.valueChanged.connect(self._save_think_ms)
        think_row.addWidget(self.think_spin)
        think_row.addStretch(1)
        engine_layout.addLayout(think_row)
        left.addWidget(self.engine_box)

        self.notice_bar = QFrame()
        self.notice_bar.setProperty("chessNotice", "true")
        self.notice_bar.setProperty("chessTone", "info")
        notice_layout = QHBoxLayout(self.notice_bar)
        notice_layout.setContentsMargins(10, 7, 10, 7)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setProperty("chessNoticeText", "true")
        self.status_label.setProperty("chessTone", "info")
        notice_layout.addWidget(self.status_label)
        self.notice_bar.setVisible(False)
        left.addWidget(self.notice_bar)
        left.addStretch(1)

        board_card = QFrame()
        board_card.setProperty("chessCard", "true")
        board_layout = QVBoxLayout(board_card)
        board_layout.setContentsMargins(8, 8, 8, 8)
        board_layout.setSpacing(0)
        self.board_view = BoardView()
        board_layout.addWidget(self.board_view)
        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(board_card)
        right.addStretch(1)

        body.addLayout(left, 4)
        body.addLayout(right, 6)
        root.addLayout(body, 1)

        saved = load_settings(self._settings_path())
        if saved.get("engine_mode"):
            self.external_button.setChecked(True)
        fit_button_width(self.builtin_button, self.external_button, minimum=78)
        self._sync_engine_buttons()

        self.stats_label = QLabel()
        self.stats_label.setWordWrap(True)
        self.stats_label.setProperty("tone", "muted")
        root.addWidget(self.stats_label)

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
                tr("目标：{name}（残局助手仅支持安卓设备）").format(
                    name=target.display_name), "warning")
        else:
            self._set_target_display(
                tr("目标：{name}").format(name=target.display_name),
                "success" if target.ready else "warning")

    def _set_target_display(self, text: str, tone: str) -> None:
        self.target_label.setText(text)
        self.target_dot.setProperty("chessTone", tone)
        _repolish(self.target_dot)

    def _subscribe_run_events(self) -> None:
        runtime = getattr(self._host, "plugin_runtime", None)
        if runtime is None:
            return
        try:
            self._unsubscribe = runtime.subscribe_run_events(self)
        except Exception:
            logger.opt(exception=True).warning("[yysls_chess] 订阅运行事件失败")

    def _connect_theme_change(self) -> None:
        try:
            get_theme_manager().theme_changed.connect(self._on_theme_changed)
            self._theme_connected = True
        except Exception:
            self._theme_connected = False

    def _on_theme_changed(self, _theme: str) -> None:
        if not self._alive:
            return
        self._sync_mode_buttons()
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

    def _sync_mode_buttons(self, *_args) -> None:
        apply_compact_button_style(
            self.hint_button,
            variant="action" if self.hint_button.isChecked() else "neutral")
        apply_compact_button_style(
            self.auto_button,
            variant="action" if self.auto_button.isChecked() else "neutral")
        self._auto = self.auto_button.isChecked()
        self._update_setting("auto_mode", self._auto)

    def _sync_engine_buttons(self, *_args) -> None:
        external = self.external_button.isChecked()
        apply_compact_button_style(
            self.builtin_button,
            variant="action" if not external else "neutral")
        apply_compact_button_style(
            self.external_button,
            variant="action" if external else "neutral")
        fit_button_width(self.builtin_button, self.external_button, minimum=78)
        self.engine_box.setVisible(external)
        self.download_link.setVisible(external)
        self._update_setting("engine_mode", external)

    def _sync_next_buttons(self, *_args) -> None:
        enabled = self.auto_next_button.isChecked()
        apply_compact_button_style(
            self.auto_next_button, variant="action" if enabled else "neutral")
        self.limit_spin.setEnabled(enabled and not self._running)
        self._update_setting("auto_next", enabled)

    def _load_next_limit(self) -> int:
        value = load_settings(self._settings_path()).get("next_limit", 10)
        try:
            return max(1, min(99, int(value)))
        except (TypeError, ValueError):
            return 10

    def _save_next_limit(self, value: int) -> None:
        self._update_setting("next_limit", int(value))

    def _load_think_ms(self) -> int:
        data = load_settings(self._settings_path())
        value = data.get("think_ms", 1200)
        try:
            return max(200, min(10000, int(value)))
        except (TypeError, ValueError):
            return 1200

    def _save_think_ms(self, value: int) -> None:
        self._update_setting("think_ms", int(value))

    def _browse_engine(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, tr("选择引擎可执行文件"), str(Path.home()),
            tr("可执行文件 (*.exe);;所有文件 (*)"))
        if path:
            self.engine_path.setText(path)
            self._save_engine_path(path)

    def _settings_path(self) -> Path:
        """设置文件走宿主的插件配置入口：``config/session/yysls_chess/settings.json``。"""
        return plugin_config_path("yysls_chess", "settings.json")

    def _update_setting(self, key: str, value: object) -> None:
        target = self._settings_path()
        data = load_settings(target)
        data[key] = value
        try:
            save_settings(target, data)
        except OSError:
            logger.opt(exception=True).warning("[yysls_chess] 保存设置失败: {}", key)

    def _load_engine_path(self) -> str:
        data = load_settings(self._settings_path())
        return str(data.get("engine_path", "") or "")

    def _save_engine_path(self, path: str) -> None:
        self._update_setting("engine_path", path)

    def _prepare_target(self):
        target = self._host._active_execution_target()
        if target is None or not target.ready:
            self._show_notice(tr("请先连接安卓设备"), tone="warning")
            return None
        if target.kind != "adb":
            self._show_notice(tr("残局助手仅支持安卓目标，请在主窗口切换到安卓设备"),
                              tone="warning")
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
        engine: UcciEngine | None = None
        if self.external_button.isChecked():
            path = self.engine_path.text().strip()
            if not path or not Path(path).is_file():
                self._show_notice(tr("请先选择引擎可执行文件"), tone="warning")
                return
            self._save_engine_path(path)
            engine = UcciEngine(path)
            try:
                engine.start()
            except Exception as error:  # noqa: BLE001 - 启动失败要留在界面上
                self._show_notice(
                    tr("引擎启动失败：{error}").format(error=error), tone="danger")
                return
        self._engine = engine
        think_ms = int(self.think_spin.value())
        solver = solve_mate if engine is None else (lambda position, **kwargs: None)
        fallback = (best_move if engine is None
                    else engine_fallback(engine, movetime_ms=think_ms))
        self._generation += 1
        generation = self._generation
        self._auto = self.auto_button.isChecked()
        player = ChessPlayer(
            capture=lambda: snapshot.capture.capture(),
            tap=lambda x, y: snapshot.input_ctrl.click_screen(
                x, y, "yysls_chess", random_offset=True),
            glyphs=build_glyph_reader(self._ensure_ocr()),
            place_moves=self._auto,
            solve=solver,
            fallback=fallback,
            eval_budget=max(0.3, think_ms / 1000.0),
            should_pause=self._run_gate.is_set,
            on_state=lambda key: self._signals.state.emit(generation, key),
            on_board=lambda reading: self._signals.board.emit(generation, reading),
            on_position=lambda board: self._signals.position.emit(generation, board),
            on_move=lambda record: self._signals.move.emit(generation, record),
            on_solution=lambda solution: self._signals.solution.emit(generation, solution),
            on_fallback=lambda move, score: self._signals.fallback.emit(
                generation, move, score),
            on_error=lambda error: self._signals.error.emit(generation, error),
            on_failure_frame=self._save_failure_frame,
            auto_next=self.auto_next_button.isChecked(),
            next_limit=int(self.limit_spin.value()),
            on_round=lambda rounds: self._signals.round.emit(generation, rounds),
        )
        self._target_id = target.id
        self._player = player
        self._run_gate.clear()
        self._paused = False
        self._rounds = 0
        self._solution = None
        self._last_move = None
        self._board = tuple(0 for _ in range(_LINES * _RANKS))
        self.board_view.set_board(self._board, None)
        self.next_move.setText(tr("等待识别"))
        self.next_meta.setText("")
        self.line_label.setText(tr("尚未求解"))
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

    def _end(self) -> None:
        if not self._running and not self._paused:
            return
        self._paused = False
        self._stop_player()
        self._rounds = 0
        self._board = tuple(0 for _ in range(_LINES * _RANKS))
        self._solution = None
        self._last_move = None
        self.board_view.set_board(self._board, None)
        self.next_move.setText(tr("等待识别"))
        self.next_meta.setText("")
        self.line_label.setText(tr("尚未求解"))
        self._set_badge("idle")
        self._hide_notice()
        self._refresh_stats()

    def _stop_player(self) -> None:
        player, self._player = self._player, None
        engine, self._engine = self._engine, None
        self._generation += 1
        self._target_id = ""
        self._run_gate.clear()
        if player is not None:
            player.stop(timeout=1.0)
        if engine is not None:
            try:
                engine.close()
            except Exception:
                logger.opt(exception=True).warning("[yysls_chess] 关闭引擎失败")
        self._set_running(False)

    # ─── 回调（主线程）────────────────────────────────

    def _on_state(self, generation: int, key: str) -> None:
        if not self._alive or generation != self._generation:
            return
        if key in {"paused", "place_failed", "blocked", "finished", "won", "lost",
                   "limit_reached", "next_timeout"}:
            # 循环自己收尾（将死、失败、被宿主任务打断）：不是用户暂停，
            # 因此不能把 _paused 留着，否则「结束」会在对局结束后仍然可点。
            self._player = None
            self._paused = False
            self._set_running(False)
        self._set_badge(key)
        if key == "next_round":
            # 换局了：上一盘的末手高亮与解法都不能留到新残局上。
            self._solution = None
            self._last_move = None
            self.board_view.set_board(self._board, None)
            self.next_move.setText(tr("等待识别"))
            self.next_meta.setText("")
            self.line_label.setText(tr("尚未求解"))
        message = _status_message(key)
        if message:
            tone = ("info" if key in {"finished", "won", "round_won", "round_finished",
                                      "next_round", "limit_reached"}
                    else "danger" if key == "capture_failed" else "warning")
            self._show_notice(message, tone=tone)
        elif key in {"scanning", "solving", "placing", "placed", "settling"}:
            self._hide_notice()
        self._refresh_stats()

    def _on_board(self, generation: int, reading: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(reading, BoardReading):
            return
        self._reading = reading
        self._refresh_stats()

    def _on_position(self, generation: int, board: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(board, tuple):
            return
        self._board = board
        self.board_view.set_board(board, self._last_move)
        self._refresh_stats()

    def _on_move(self, generation: int, record: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(record, MoveRecord):
            return
        self._last_move = record.target
        self.board_view.set_board(self._board, self._last_move)

    def _on_solution(self, generation: int, solution: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(solution, MateSolution):
            return
        self._solution = solution
        meta, first, rest = self._format_solution(solution)
        self.next_move.setText(first)
        self.next_meta.setText(meta)
        self.line_label.setText(rest)

    def _on_fallback(self, generation: int, move: object, score: int) -> None:
        """没有将死时给出的按子力着法。"""
        if not self._alive or generation != self._generation:
            return
        if not isinstance(move, tuple) or len(move) != 2:
            return
        self._solution = None
        self.next_move.setText(self._format_move(move))
        self.next_meta.setText(tr("按子力走 · 评估 {score}").format(score=score))
        self.line_label.setText("")

    def _format_move(self, move: tuple[int, int]) -> str:
        piece = self._board[move[0]] if 0 <= move[0] < len(self._board) else 0
        glyph = glyph_of(piece) if piece else tr("空")
        source_row, source_col = divmod(move[0], _LINES)
        target_row, target_col = divmod(move[1], _LINES)
        return f"{glyph} {source_row + 1},{source_col + 1} → {target_row + 1},{target_col + 1}"

    def _on_error(self, generation: int, error: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(error, Exception):
            return
        logger.opt(exception=error).warning("[yysls_chess] 对局循环失败: {}", error)
        self._set_badge("error")
        self._show_notice(tr("识别失败：{error}").format(error=error), tone="danger")

    def _on_round(self, generation: int, rounds: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(rounds, int):
            return
        self._rounds = rounds
        self._refresh_stats()

    def _format_solution(self, solution: MateSolution) -> tuple[str, str, str]:
        """把主变拆成（概要, 第一手, 后续着法）；第一手要单独放大显示。"""
        position = Position(self._board)
        entries: list[str] = []
        for move in solution.line:
            piece = position.board[move[0]]
            if not piece:
                break
            source_row, source_col = divmod(move[0], _LINES)
            target_row, target_col = divmod(move[1], _LINES)
            entries.append(f"{glyph_of(piece)} {source_row + 1},{source_col + 1}"
                           f" → {target_row + 1},{target_col + 1}")
            position.make(move)
        meta = tr("{mate} 步将死 · {nodes} 节点 · {seconds} 秒").format(
            mate=solution.mate_in, nodes=solution.nodes,
            seconds=f"{solution.elapsed:.1f}")
        first = entries[0] if entries else tr("等待识别")
        return meta, first, "\n".join(entries[1:])

    def _save_failure_frame(self, frame, note: str) -> None:
        """落子失败时把当时画面存到 logs/diagnostics/chess，按实图定位。"""
        try:
            target_dir = PROJECT_ROOT / "logs" / "diagnostics" / "chess"
            target_dir.mkdir(parents=True, exist_ok=True)
            path = target_dir / f"chess_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), frame)
        except Exception:
            logger.opt(exception=True).warning("[yysls_chess] 保存留证图失败")
            return
        logger.warning("[yysls_chess] 留证：{}（{}）", path, note)

    # ─── 状态与文案 ───────────────────────────────────

    def _ensure_ocr(self) -> OCREngine:
        if self._ocr is None:
            self._ocr = OCREngine()
        return self._ocr

    def _set_running(self, running: bool) -> None:
        self._running = running
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        idle = not self._running
        self.start_button.setEnabled(idle)
        self.pause_button.setEnabled(self._running)
        self.end_button.setEnabled(self._running or self._paused)
        self.hint_button.setEnabled(idle)
        self.auto_button.setEnabled(idle)
        self.builtin_button.setEnabled(idle)
        self.external_button.setEnabled(idle)
        self.engine_box.setEnabled(idle)
        self.auto_next_button.setEnabled(idle)
        self.limit_spin.setEnabled(idle and self.auto_next_button.isChecked())
        apply_execution_button_style(
            self.start_button, "run" if idle else "disabled")
        apply_execution_button_style(
            self.pause_button, "pause" if self._running else "disabled")
        apply_execution_button_style(
            self.end_button, "stop" if (self._running or self._paused) else "disabled")
        self.start_button.setText(tr("开始"))

    def _set_badge(self, key: str) -> None:
        text, tone = _badge_meta(key)
        self.state_badge.setText(text)
        self.state_badge.setProperty("chessTone", tone)
        _repolish(self.state_badge)

    def _show_notice(self, text: str, *, tone: str = "info") -> None:
        self.status_label.setText(text)
        self.notice_bar.setProperty("chessTone", tone)
        self.status_label.setProperty("chessTone", tone)
        _repolish(self.notice_bar, self.status_label)
        self.notice_bar.setVisible(True)

    def _hide_notice(self) -> None:
        self.notice_bar.setVisible(False)

    def _refresh_stats(self) -> None:
        red = sum(1 for piece in self._board if piece and piece_side(piece) == RED)
        black = sum(1 for piece in self._board if piece and piece_side(piece) == BLACK)
        parts = [
            tr("模式：{mode}").format(mode=tr("自动落子") if self._auto else tr("只提示")),
            tr("求解器：{name}").format(
                name=tr("外部引擎") if self.external_button.isChecked()
                else tr("内置求解")),
            tr("盘面：红 {red} 子 / 黑 {black} 子").format(red=red, black=black),
        ]
        if self._reading is not None:
            parts.append(tr("画面：红 {red} / 黑 {black}").format(
                red=self._reading.count(COLOR_RED),
                black=self._reading.count(COLOR_BLACK)))
        if self.auto_next_button.isChecked():
            parts.append(tr("本轮 {done}/{limit} 局").format(
                done=self._rounds, limit=self.limit_spin.value()))
        self.stats_label.setText(" · ".join(parts))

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
