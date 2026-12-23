"""残局助手页签：先装配目标连接状态与占位提示，求解链路随后续模块接入。"""
from __future__ import annotations

from lvjiang.i18n import tr
from lvjiang.ui.widgets.theme import ThemeTokens
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget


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
QLabel[chessDot="true"][chessTone="success"] {{ color: {t.success}; font-size: 11px; }}
QLabel[chessDot="true"][chessTone="warning"] {{ color: {t.warning}; font-size: 11px; }}
QLabel[chessDot="true"][chessTone="idle"] {{ color: {t.text_disabled}; font-size: 11px; }}
QFrame[chessNotice="true"] {{ border-radius: 6px; }}
QFrame[chessNotice="true"][chessTone="info"] {{
    background-color: {t.info_surface};
    border: 1px solid {t.info};
}}
QLabel[chessNoticeText="true"][chessTone="info"] {{ color: {t.info}; font-size: 12px; }}
"""


def _repolish(*widgets: QWidget) -> None:
    for widget in widgets:
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)


class ChessTab(QWidget):
    """控制器占位：只负责展示目标连接状态，识别与求解接入后由这里驱动对局。"""

    def __init__(self, host):
        super().__init__(host)
        self._host = host
        self._alive = True

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        card = QFrame()
        card.setProperty("chessCard", "true")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(6)
        self.target_dot = QLabel("●")
        self.target_dot.setProperty("chessDot", "true")
        self.target_dot.setProperty("chessTone", "idle")
        header.addWidget(self.target_dot)

        self.target_label = QLabel(tr("目标：未连接安卓设备"))
        self.target_label.setWordWrap(True)
        header.addWidget(self.target_label, 1)
        card_layout.addLayout(header)

        self.title_label = QLabel(tr("残局助手"))
        self.title_label.setProperty("chessTitle", "true")
        card_layout.addWidget(self.title_label)

        self.notice_bar = QFrame()
        self.notice_bar.setProperty("chessNotice", "true")
        self.notice_bar.setProperty("chessTone", "info")
        notice_layout = QHBoxLayout(self.notice_bar)
        notice_layout.setContentsMargins(10, 7, 10, 7)
        self.notice_label = QLabel(
            tr("尚未接入求解引擎：盘面识别与杀棋搜索将在后续提交接入"))
        self.notice_label.setWordWrap(True)
        self.notice_label.setProperty("chessNoticeText", "true")
        self.notice_label.setProperty("chessTone", "info")
        notice_layout.addWidget(self.notice_label)
        card_layout.addWidget(self.notice_bar)

        root.addWidget(card)
        root.addStretch(1)

        register_cleanup = getattr(self._host, "register_cleanup", None)
        if callable(register_cleanup):
            register_cleanup(self._shutdown)

    def showEvent(self, event):  # noqa: N802 - Qt API
        super().showEvent(event)
        self._refresh_target()

    def _refresh_target(self) -> None:
        target = self._host._active_execution_target()
        if target is None:
            self._set_target_display(tr("目标：未连接安卓设备"), "idle")
        elif target.kind != "adb":
            self._set_target_display(
                tr("目标：{name}（残局助手仅支持安卓设备）").format(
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
        self.target_dot.setProperty("chessTone", tone)
        _repolish(self.target_dot)

    def _shutdown(self) -> None:
        self._alive = False
