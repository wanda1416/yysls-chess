"""残局助手页签：单行顶栏 + 左木纹棋盘舞台（含走子箭头）+ 右固定宽解法与设置栏。"""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import cv2
from loguru import logger
from lvjiang.constants import PROJECT_ROOT
from lvjiang.core.ocr.engine import OCREngine
from lvjiang.i18n import tr
from lvjiang.runtime.plugins import plugin_config_path
from lvjiang.ui.widgets import SegmentedControl
from lvjiang.ui.widgets.button_styles import (
    apply_compact_button_style,
    apply_dialog_button_box_style,
    apply_execution_button_style,
    fit_button_width,
)
from lvjiang.ui.widgets.theme import ThemeTokens, current_tokens, get_theme_manager
from PyQt6.QtCore import QObject, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.eval import best_move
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
from ..core.vision import COLOR_BLACK, COLOR_RED, BoardReading
from ..runtime.player import ChessPlayer, MoveRecord, build_glyph_reader
from ..runtime.ucci import UcciEngine, engine_fallback

#: 棋子字形不跟主题走：红黑双方的字本身就是棋盘信息。
_RED_GLYPHS = {KING: "帅", ADVISOR: "仕", ELEPHANT: "相",
               HORSE: "马", CHARIOT: "车", CANNON: "炮", PAWN: "兵"}
_BLACK_GLYPHS = {KING: "将", ADVISOR: "士", ELEPHANT: "象",
                 HORSE: "马", CHARIOT: "车", CANNON: "炮", PAWN: "卒"}
_LINES = 9
_RANKS = 10
#: 棋子半径占格距的比例。
_PIECE_RATIO = 0.40
#: 外部引擎的下载与配置说明；指向本仓库文档目录。
_ENGINE_DOC_URL = "https://github.com/wanda1416/yysls-chess/blob/main/docs/engine.md"


def glyph_of(piece: int) -> str:
    """棋子 → 盘面字形。"""
    table = _RED_GLYPHS if piece_side(piece) == RED else _BLACK_GLYPHS
    return table.get(piece_kind(piece), "?")


def chess_stylesheet(t: ThemeTokens) -> str:
    """页签专属语义样式，颜色全部派生自宿主 ThemeTokens。"""
    return f"""
QLabel[chessSection="true"] {{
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
QFrame[chessDivider="true"] {{
    background-color: {t.border};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}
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
QLabel[chessNext="true"] {{
    color: {t.text};
    font-size: 20px;
    font-weight: 700;
}}
QListWidget[chessLineList="true"] {{
    background-color: {t.surface};
    border: 1px solid {t.border};
    border-radius: 6px;
    padding: 4px;
    font-family: "Consolas", "Menlo", monospace;
    font-size: 12px;
    outline: none;
}}
QListWidget[chessLineList="true"]::item {{
    padding: 4px 8px;
    border-radius: 4px;
}}
QListWidget[chessLineList="true"]::item:hover {{
    background-color: {t.surface_hover};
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


class _EngineConfigDialog(QDialog):
    """外部 UCCI 引擎配置弹窗：路径、思考时间与下载说明。"""

    def __init__(
        self,
        *,
        engine_path: str,
        think_ms: int,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("外部引擎配置"))
        self.setMinimumWidth(440)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        path_label = QLabel(tr("引擎可执行文件"))
        root.addWidget(path_label)

        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        self.path_edit = QLineEdit(engine_path)
        self.path_edit.setPlaceholderText(tr("选择引擎可执行文件…"))
        path_row.addWidget(self.path_edit, 1)

        self.browse_button = QPushButton(tr("浏览…"))
        apply_compact_button_style(self.browse_button, variant="neutral")
        self.browse_button.clicked.connect(self._browse)
        path_row.addWidget(self.browse_button)
        root.addLayout(path_row)

        think_row = QHBoxLayout()
        think_row.setSpacing(8)
        think_row.addWidget(QLabel(tr("思考时间")))
        self.think_spin = QSpinBox()
        self.think_spin.setRange(200, 10000)
        self.think_spin.setSingleStep(100)
        self.think_spin.setSuffix(" ms")
        self.think_spin.setFixedWidth(104)
        self.think_spin.setValue(think_ms)
        self.think_spin.setToolTip(
            tr("外部引擎每步的思考时间；内置求解时用作兜底着法的搜索预算"))
        think_row.addWidget(self.think_spin)
        think_row.addStretch(1)
        root.addLayout(think_row)

        hint_row = QHBoxLayout()
        hint_row.setSpacing(8)
        disclaimer = QLabel(
            tr("引擎由你自行下载并自负其责，插件只按 UCCI 协议调用，不打包也不分发引擎"))
        disclaimer.setWordWrap(True)
        disclaimer.setProperty("tone", "muted")
        hint_row.addWidget(disclaimer, 1)
        self.download_link = QLabel(
            f'<a href="{_ENGINE_DOC_URL}">{tr("下载说明")}</a>')
        self.download_link.setOpenExternalLinks(True)
        self.download_link.setTextFormat(Qt.TextFormat.RichText)
        self.download_link.setToolTip(
            tr("打开插件文档：该下载哪个引擎、NNUE 放哪、路径怎么填"))
        hint_row.addWidget(self.download_link, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(hint_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        apply_dialog_button_box_style(buttons)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _browse(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, tr("选择引擎可执行文件"), str(Path.home()),
            tr("可执行文件 (*.exe);;所有文件 (*)"))
        if path:
            self.path_edit.setText(path)

    def result_values(self) -> tuple[str, int]:
        return self.path_edit.text().strip(), int(self.think_spin.value())


class BoardView(QWidget):
    """棋盘预览：在可用空间内等比居中绘制 9×10 棋盘、坐标、楚河汉界与建议着法箭头。"""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._board: tuple[int, ...] = tuple(0 for _ in range(_LINES * _RANKS))
        self._last_move: tuple[int, int] | None = None
        self._suggested_move: tuple[int, int] | None = None
        self.setMinimumSize(220, 240)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

    def set_board(
        self,
        board: tuple[int, ...],
        last_move: tuple[int, int] | None = None,
    ) -> None:
        self._board = board
        self._last_move = last_move
        self.update()

    def set_suggested_move(self, move: tuple[int, int] | None) -> None:
        self._suggested_move = move
        self.update()

    def _layout(self) -> tuple[float, float, float, float, float, float, float]:
        """返回（棋盘底left, 棋盘底top, 棋盘底w, 棋盘底h, 格线left, 格线top, 格距）。"""
        w, h = float(self.width()), float(self.height())
        # 左侧与上方留出坐标刻度区
        gutter = max(16.0, min(w, h) * 0.055)
        avail_w = max(40.0, w - gutter - 8.0)
        avail_h = max(40.0, h - gutter - 8.0)

        # 格子保持正方形，外加棋子半径留白
        step = min(avail_w / _LINES, avail_h / _RANKS)
        pad = step * (_PIECE_RATIO * 1.15) + 4.0
        step = min(
            max(4.0, (avail_w - pad * 2.0) / (_LINES - 1)),
            max(4.0, (avail_h - pad * 2.0) / (_RANKS - 1)),
        )
        grid_w = step * (_LINES - 1)
        grid_h = step * (_RANKS - 1)
        board_w = grid_w + pad * 2.0
        board_h = grid_h + pad * 2.0

        total_w = gutter + board_w
        total_h = gutter + board_h
        origin_x = (w - total_w) / 2.0
        origin_y = (h - total_h) / 2.0

        board_left = origin_x + gutter
        board_top = origin_y + gutter
        grid_left = board_left + pad
        grid_top = board_top + pad
        return board_left, board_top, board_w, board_h, grid_left, grid_top, step

    def paintEvent(self, event):  # noqa: N802 - Qt API
        super().paintEvent(event)
        tokens = current_tokens()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if tokens.is_dark:
            board_bg = QColor("#2d2720")
            board_border = QColor("#52473a")
            line_color = QColor("#736452")
            coord_color = QColor("#9b9080")
            river_color = QColor("#8d806d")
        else:
            board_bg = QColor("#ebd8b3")
            board_border = QColor("#b89c6e")
            line_color = QColor("#7a5e3b")
            coord_color = QColor("#7a684c")
            river_color = QColor("#8b6f47")

        board_left, board_top, board_w, board_h, left, top, step = self._layout()
        right = left + step * (_LINES - 1)
        bottom = top + step * (_RANKS - 1)

        # 棋盘木底
        painter.setBrush(board_bg)
        painter.setPen(QPen(board_border, max(1.0, step / 36.0)))
        painter.drawRoundedRect(QRectF(board_left, board_top, board_w, board_h), 6.0, 6.0)

        # 坐标刻度（顶 1-9，左 1-10，与文字着法「行,列」严格对应）
        gutter = max(14.0, board_left - max(0.0, board_left - step * 0.85))
        coord_font = QFont(painter.font())
        coord_font.setPixelSize(max(9, int(step * 0.34)))
        painter.setFont(coord_font)
        painter.setPen(coord_color)
        for col in range(_LINES):
            cx = left + step * col
            painter.drawText(
                QRectF(cx - step * 0.45, board_top - gutter, step * 0.9, gutter),
                Qt.AlignmentFlag.AlignCenter,
                str(col + 1),
            )
        for row in range(_RANKS):
            cy = top + step * row
            painter.drawText(
                QRectF(board_left - gutter - 2.0, cy - step * 0.45, gutter, step * 0.9),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                str(row + 1),
            )

        # 格线
        painter.setPen(QPen(line_color, max(1.0, step / 40.0)))
        for row in range(_RANKS):
            y = top + step * row
            painter.drawLine(QPointF(left, y), QPointF(right, y))
        for col in range(_LINES):
            x = left + step * col
            if col in (0, _LINES - 1):
                painter.drawLine(QPointF(x, top), QPointF(x, bottom))
                continue
            painter.drawLine(QPointF(x, top), QPointF(x, top + step * 4))
            painter.drawLine(QPointF(x, top + step * 5), QPointF(x, bottom))

        # 九宫斜线
        painter.setPen(QPen(line_color, max(1.0, step / 50.0)))
        for top_row, bottom_row in ((0, 2), (7, 9)):
            painter.drawLine(
                QPointF(left + step * 3, top + step * top_row),
                QPointF(left + step * 5, top + step * bottom_row),
            )
            painter.drawLine(
                QPointF(left + step * 5, top + step * top_row),
                QPointF(left + step * 3, top + step * bottom_row),
            )

        # 楚河 汉界
        river_font = QFont(painter.font())
        river_font.setPixelSize(max(10, int(step * 0.44)))
        river_font.setBold(True)
        painter.setFont(river_font)
        painter.setPen(river_color)
        river_y = top + step * 4.0
        painter.drawText(
            QRectF(left + step * 0.8, river_y, step * 2.8, step),
            Qt.AlignmentFlag.AlignCenter,
            "楚 河",
        )
        painter.drawText(
            QRectF(left + step * 4.4, river_y, step * 2.8, step),
            Qt.AlignmentFlag.AlignCenter,
            "汉 界",
        )

        # 棋子（双圈木棋质感）
        radius = step * _PIECE_RATIO
        piece_font = QFont(painter.font())
        piece_font.setPixelSize(max(8, int(radius * 1.18)))
        piece_font.setBold(True)
        painter.setFont(piece_font)
        for index, piece in enumerate(self._board):
            if not piece:
                continue
            row, col = divmod(index, _LINES)
            cx = left + step * col
            cy = top + step * row
            ink = QColor("#b3281f") if piece_side(piece) == RED else QColor("#1c1b18")
            painter.setBrush(QColor("#f5efe2"))
            painter.setPen(QPen(QColor("#8c7355"), max(1.0, step / 38.0)))
            painter.drawEllipse(QRectF(cx - radius, cy - radius, radius * 2, radius * 2))
            inner_r = radius * 0.82
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(ink, max(1.0, step / 46.0)))
            painter.drawEllipse(
                QRectF(cx - inner_r, cy - inner_r, inner_r * 2, inner_r * 2))
            painter.setPen(ink)
            painter.drawText(
                QRectF(cx - radius, cy - radius, radius * 2, radius * 2),
                Qt.AlignmentFlag.AlignCenter,
                glyph_of(piece),
            )

        # 末手落子圈
        if self._last_move is not None:
            row, col = divmod(self._last_move[1], _LINES)
            cx = left + step * col
            cy = top + step * row
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(tokens.accent), max(1.8, step / 15.0)))
            painter.drawEllipse(
                QRectF(cx - radius * 1.15, cy - radius * 1.15,
                       radius * 2.3, radius * 2.3))

        # 建议着法箭头（起手 → 落点）
        if self._suggested_move is not None:
            src_idx, dst_idx = self._suggested_move
            if 0 <= src_idx < _LINES * _RANKS and 0 <= dst_idx < _LINES * _RANKS:
                sr, sc = divmod(src_idx, _LINES)
                dr, dc = divmod(dst_idx, _LINES)
                sx, sy = left + step * sc, top + step * sr
                dx, dy = left + step * dc, top + step * dr
                self._draw_move_arrow(painter, sx, sy, dx, dy, step, tokens.accent)

    @staticmethod
    def _draw_move_arrow(
        painter: QPainter,
        sx: float,
        sy: float,
        dx: float,
        dy: float,
        step: float,
        accent_hex: str,
    ) -> None:
        arrow_color = QColor(accent_hex)
        arrow_color.setAlpha(215)
        ring_r = step * (_PIECE_RATIO * 1.16)

        # 起手虚线框 + 落点靶环
        painter.setBrush(Qt.BrushStyle.NoBrush)
        src_pen = QPen(arrow_color, max(1.8, step / 16.0), Qt.PenStyle.DashLine)
        painter.setPen(src_pen)
        painter.drawEllipse(
            QRectF(sx - ring_r, sy - ring_r, ring_r * 2, ring_r * 2))

        dst_pen = QPen(arrow_color, max(2.0, step / 14.0))
        painter.setPen(dst_pen)
        painter.drawEllipse(
            QRectF(dx - ring_r, dy - ring_r, ring_r * 2, ring_r * 2))

        # 箭头主干与三角箭头
        vx, vy = dx - sx, dy - sy
        dist = math.hypot(vx, vy)
        if dist < 1.0:
            return
        ux, uy = vx / dist, vy / dist
        start_pt = QPointF(sx + ux * (ring_r * 0.65), sy + uy * (ring_r * 0.65))
        head_len = max(8.0, step * 0.34)
        tip_pt = QPointF(dx - ux * (ring_r * 0.55), dy - uy * (ring_r * 0.55))
        shaft_end = QPointF(tip_pt.x() - ux * head_len * 0.7, tip_pt.y() - uy * head_len * 0.7)

        shaft_pen = QPen(arrow_color, max(2.6, step / 11.0))
        shaft_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(shaft_pen)
        painter.drawLine(start_pt, shaft_end)

        px, py = -uy, ux
        half_w = head_len * 0.48
        base_pt = QPointF(tip_pt.x() - ux * head_len, tip_pt.y() - uy * head_len)
        head = QPolygonF([
            tip_pt,
            QPointF(base_pt.x() + px * half_w, base_pt.y() + py * half_w),
            QPointF(base_pt.x() - px * half_w, base_pt.y() - py * half_w),
        ])
        painter.setBrush(arrow_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(head)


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
    """控制器：开始 / 暂停 / 结束；左棋盘舞台 + 右固定宽解法与设置栏。"""

    def __init__(self, host):
        super().__init__(host)
        self._host = host
        self._ocr: OCREngine | None = None
        self._player: ChessPlayer | None = None
        self._generation = 0
        self._target_id = ""
        self._running = False
        self._paused = False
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

        saved = load_settings(self._settings_path())
        self._auto = bool(saved.get("auto_mode", False))
        self._external_engine = bool(saved.get("engine_mode", False))
        self._engine_path = str(saved.get("engine_path", "") or "")
        self._think_ms = self._parse_think_ms(saved.get("think_ms", 1200))
        auto_next_init = bool(saved.get("auto_next", False))
        next_limit_init = self._parse_next_limit(saved.get("next_limit", 10))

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
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ─── 1. 顶部单行紧凑工作栏 ────────────────────
        top_card = QFrame()
        top_card.setProperty("surface", "card")
        top_row = QHBoxLayout(top_card)
        top_row.setContentsMargins(10, 7, 10, 7)
        top_row.setSpacing(8)

        self.target_dot = QLabel("●")
        self.target_dot.setProperty("chessDot", "true")
        self.target_dot.setProperty("chessTone", "idle")
        top_row.addWidget(self.target_dot)

        self.target_label = QLabel(tr("目标：未连接安卓设备"))
        self.target_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.target_label, 1)

        self.state_badge = QLabel()
        self.state_badge.setProperty("chessBadge", "true")
        self.state_badge.setProperty("chessTone", "idle")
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
        board_title = QLabel(tr("识别棋盘"))
        board_title.setProperty("chessSection", "true")
        board_header.addWidget(board_title)
        board_header.addStretch(1)
        self.board_stats_label = QLabel()
        self.board_stats_label.setProperty("tone", "muted")
        board_header.addWidget(self.board_stats_label)
        board_layout.addLayout(board_header)

        self.board_view = BoardView()
        board_layout.addWidget(self.board_view, 1)
        body.addWidget(board_card, 1)

        # 右栏：固定宽侧栏（运行设置在上，建议着法在下占满剩余高度）
        side_panel = QWidget()
        side_panel.setFixedWidth(304)
        side_layout = QVBoxLayout(side_panel)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(8)

        # 建议着法卡：占满侧栏剩余高度，运行设置卡固定排在它上面。
        solution_card = QFrame()
        solution_card.setProperty("surface", "card")
        sol_layout = QVBoxLayout(solution_card)
        sol_layout.setContentsMargins(12, 10, 12, 10)
        sol_layout.setSpacing(8)

        sol_header = QHBoxLayout()
        sol_header.setSpacing(6)
        self.next_caption = QLabel(tr("建议着法"))
        self.next_caption.setProperty("chessSection", "true")
        sol_header.addWidget(self.next_caption)
        sol_header.addStretch(1)
        self.solve_tag = QLabel()
        self.solve_tag.setProperty("chessBadge", "true")
        self.solve_tag.setProperty("chessTone", "info")
        self.solve_tag.setVisible(False)
        sol_header.addWidget(self.solve_tag)
        sol_layout.addLayout(sol_header)

        self.next_move = QLabel(tr("等待识别"))
        self.next_move.setProperty("chessNext", "true")
        self.next_move.setWordWrap(True)
        sol_layout.addWidget(self.next_move)

        self.next_meta = QLabel("")
        self.next_meta.setWordWrap(True)
        self.next_meta.setProperty("tone", "muted")
        self.next_meta.setVisible(False)
        sol_layout.addWidget(self.next_meta)

        sol_sep = QFrame()
        sol_sep.setProperty("chessDivider", "true")
        sol_layout.addWidget(sol_sep)

        self.line_empty_label = QLabel(tr("尚未求解"))
        self.line_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.line_empty_label.setWordWrap(True)
        self.line_empty_label.setProperty("tone", "muted")
        sol_layout.addWidget(self.line_empty_label, 1)

        self.line_list = QListWidget()
        self.line_list.setProperty("chessLineList", "true")
        self.line_list.setVisible(False)
        sol_layout.addWidget(self.line_list, 1)
        side_layout.addWidget(solution_card, 1)

        # 运行设置卡：插到侧栏顶部，免得窗口一矮就被挤到看不见的底部。
        settings_card = QFrame()
        settings_card.setProperty("surface", "card")
        settings_layout = QVBoxLayout(settings_card)
        settings_layout.setContentsMargins(12, 10, 12, 10)
        settings_layout.setSpacing(8)

        settings_title = QLabel(tr("运行设置"))
        settings_title.setProperty("chessSection", "true")
        settings_layout.addWidget(settings_title)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        mode_lbl = QLabel(tr("模式"))
        mode_lbl.setProperty("tone", "muted")
        mode_row.addWidget(mode_lbl)
        self.mode_segment = SegmentedControl(
            [(False, tr("只提示")), (True, tr("自动落子"))],
            current=self._auto,
        )
        self.mode_segment.current_changed.connect(self._on_mode_changed)
        mode_row.addWidget(self.mode_segment, 1)
        settings_layout.addLayout(mode_row)

        next_row = QHBoxLayout()
        next_row.setSpacing(6)
        self.auto_next_check = QCheckBox(tr("自动下一局"))
        self.auto_next_check.setToolTip(
            tr("一局结束后自动点右下角的「再来一局」；走满设定局数就停"))
        self.auto_next_check.setChecked(auto_next_init)
        self.auto_next_check.toggled.connect(self._on_auto_next_toggled)
        next_row.addWidget(self.auto_next_check)
        next_row.addStretch(1)

        self.round_badge = QLabel()
        self.round_badge.setProperty("tone", "muted")
        self.round_badge.setVisible(False)
        next_row.addWidget(self.round_badge)

        self.limit_spin = QSpinBox()
        self.limit_spin.setRange(1, 99)
        self.limit_spin.setFixedWidth(72)
        self.limit_spin.setSuffix(" " + tr("局"))
        self.limit_spin.setValue(next_limit_init)
        self.limit_spin.setEnabled(auto_next_init)
        self.limit_spin.setToolTip(tr("这一轮最多走多少局；到上限就停手，避免无限刷"))
        self.limit_spin.valueChanged.connect(self._save_next_limit)
        next_row.addWidget(self.limit_spin)
        settings_layout.addLayout(next_row)

        engine_row = QHBoxLayout()
        engine_row.setSpacing(8)
        engine_lbl = QLabel(tr("求解"))
        engine_lbl.setProperty("tone", "muted")
        engine_row.addWidget(engine_lbl)
        self.engine_segment = SegmentedControl(
            [(False, tr("内置求解")), (True, tr("外部引擎"))],
            current=self._external_engine,
        )
        self.engine_segment.current_changed.connect(self._on_engine_mode_changed)
        engine_row.addWidget(self.engine_segment, 1)
        settings_layout.addLayout(engine_row)

        # 单行紧凑外部引擎摘要 + 配置入口（无多行高度跳动）
        self.engine_summary_row = QWidget()
        summary_layout = QHBoxLayout(self.engine_summary_row)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        summary_layout.setSpacing(6)
        self.engine_summary_label = QLabel()
        self.engine_summary_label.setProperty("tone", "muted")
        self.engine_summary_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        summary_layout.addWidget(self.engine_summary_label, 1)

        self.engine_config_button = QPushButton(tr("配置…"))
        apply_compact_button_style(self.engine_config_button, variant="neutral")
        self.engine_config_button.clicked.connect(self._open_engine_config)
        summary_layout.addWidget(self.engine_config_button)
        self.engine_summary_row.setVisible(self._external_engine)
        settings_layout.addWidget(self.engine_summary_row)
        self._refresh_engine_summary()

        side_layout.insertWidget(0, settings_card)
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
        self._refresh_buttons()
        apply_compact_button_style(self.engine_config_button, variant="neutral")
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

    # ─── 设置变更（仅用户交互触发写盘）─────────────────

    def _on_mode_changed(self, value: object) -> None:
        self._auto = bool(value)
        self._update_setting("auto_mode", self._auto)

    def _on_engine_mode_changed(self, value: object) -> None:
        self._external_engine = bool(value)
        self.engine_summary_row.setVisible(self._external_engine)
        self._update_setting("engine_mode", self._external_engine)

    def _on_auto_next_toggled(self, checked: bool) -> None:
        self.limit_spin.setEnabled(checked and not self._running)
        self._update_setting("auto_next", bool(checked))
        self._refresh_stats()

    def _open_engine_config(self) -> None:
        dialog = _EngineConfigDialog(
            engine_path=self._engine_path,
            think_ms=self._think_ms,
            parent=self,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            path, think_ms = dialog.result_values()
            self._engine_path = path
            self._think_ms = think_ms
            self._update_setting("engine_path", path)
            self._update_setting("think_ms", think_ms)
            self._refresh_engine_summary()

    def _refresh_engine_summary(self) -> None:
        if self._engine_path:
            name = Path(self._engine_path).name
            self.engine_summary_label.setText(f"{name} · {self._think_ms} ms")
            self.engine_summary_label.setToolTip(self._engine_path)
        else:
            self.engine_summary_label.setText(
                tr("未选择引擎 · {ms} ms").format(ms=self._think_ms))
            self.engine_summary_label.setToolTip("")

    @staticmethod
    def _parse_next_limit(value: object) -> int:
        try:
            return max(1, min(99, int(value)))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 10

    @staticmethod
    def _parse_think_ms(value: object) -> int:
        try:
            return max(200, min(10000, int(value)))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 1200

    def _save_next_limit(self, value: int) -> None:
        self._update_setting("next_limit", int(value))
        self._refresh_stats()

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

    # ─── 开始 / 暂停 / 结束 ───────────────────────────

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
        if self._external_engine:
            path = self._engine_path.strip()
            if not path or not Path(path).is_file():
                self._show_notice(tr("请先选择引擎可执行文件"), tone="warning")
                return
            engine = UcciEngine(path)
            try:
                engine.start()
            except Exception as error:  # noqa: BLE001 - 启动失败要留在界面上
                self._show_notice(
                    tr("引擎启动失败：{error}").format(error=error), tone="danger")
                return
        self._engine = engine
        think_ms = int(self._think_ms)
        solver = solve_mate if engine is None else (lambda position, **kwargs: None)
        fallback = (best_move if engine is None
                    else engine_fallback(engine, movetime_ms=think_ms))
        self._generation += 1
        generation = self._generation
        self._auto = bool(self.mode_segment.value())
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
            auto_next=self.auto_next_check.isChecked(),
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
        self.board_view.set_suggested_move(None)
        self._clear_solution_display()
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
        self.board_view.set_suggested_move(None)
        self._clear_solution_display()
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
                   "limit_reached", "next_timeout", "unknown_piece"}:
            self._player = None
            self._paused = False
            self._set_running(False)
        self._set_badge(key)
        if key == "next_round":
            self._solution = None
            self._last_move = None
            self.board_view.set_board(self._board, None)
            self.board_view.set_suggested_move(None)
            self._clear_solution_display()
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
        self.board_view.set_suggested_move(None)

    def _on_solution(self, generation: int, solution: object) -> None:
        if not self._alive or generation != self._generation:
            return
        if not isinstance(solution, MateSolution):
            return
        self._solution = solution
        meta, first, entries = self._format_solution(solution)
        self.next_move.setText(first)
        self.next_meta.setText(meta)
        self.next_meta.setVisible(True)
        self.solve_tag.setText(tr("{mate} 步将死").format(mate=solution.mate_in))
        self.solve_tag.setProperty("chessTone", "success")
        _repolish(self.solve_tag)
        self.solve_tag.setVisible(True)
        self._populate_line_list(entries)
        suggested = solution.line[0] if solution.line else None
        self.board_view.set_suggested_move(suggested)

    def _on_fallback(self, generation: int, move: object, score: int) -> None:
        """没有将死时给出的按子力着法。"""
        if not self._alive or generation != self._generation:
            return
        if not isinstance(move, tuple) or len(move) != 2:
            return
        self._solution = None
        formatted = self._format_move(move)
        self.next_move.setText(formatted)
        self.next_meta.setText(tr("按子力走 · 评估 {score}").format(score=score))
        self.next_meta.setVisible(True)
        self.solve_tag.setText(tr("按子力走"))
        self.solve_tag.setProperty("chessTone", "info")
        _repolish(self.solve_tag)
        self.solve_tag.setVisible(True)
        self._populate_line_list([formatted])
        self.board_view.set_suggested_move((int(move[0]), int(move[1])))

    def _populate_line_list(self, entries: list[str]) -> None:
        self.line_list.clear()
        if not entries:
            self.line_list.setVisible(False)
            self.line_empty_label.setVisible(True)
            return
        for idx, text in enumerate(entries, start=1):
            item = QListWidgetItem(f"{idx}. {text}")
            if idx == 1:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.line_list.addItem(item)
        self.line_empty_label.setVisible(False)
        self.line_list.setVisible(True)

    def _clear_solution_display(self) -> None:
        self.next_move.setText(tr("等待识别"))
        self.next_meta.setText("")
        self.next_meta.setVisible(False)
        self.solve_tag.setVisible(False)
        self.line_list.clear()
        self.line_list.setVisible(False)
        self.line_empty_label.setVisible(True)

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

    def _format_solution(self, solution: MateSolution) -> tuple[str, str, list[str]]:
        """把主变拆成（概要, 第一手, 全部着法列表）。"""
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
        return meta, first, entries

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
        can_end = self._running or self._paused
        self.start_button.setEnabled(idle)
        self.pause_button.setEnabled(self._running)
        self.end_button.setEnabled(can_end)
        self.mode_segment.setEnabled(idle)
        self.engine_segment.setEnabled(idle)
        self.engine_config_button.setEnabled(idle)
        self.auto_next_check.setEnabled(idle)
        self.limit_spin.setEnabled(idle and self.auto_next_check.isChecked())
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
        parts = [tr("红 {red} 子 / 黑 {black} 子").format(red=red, black=black)]
        if self._reading is not None:
            parts.append(tr("画面 {red}/{black}").format(
                red=self._reading.count(COLOR_RED),
                black=self._reading.count(COLOR_BLACK)))
        self.board_stats_label.setText(" · ".join(parts))

        if self.auto_next_check.isChecked() and (self._running or self._rounds > 0):
            self.round_badge.setText(f"{self._rounds}/{self.limit_spin.value()}")
            self.round_badge.setVisible(True)
        else:
            self.round_badge.setVisible(False)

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
