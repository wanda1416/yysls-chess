"""棋盘识别：定位 15×15 网格、判定交叉点黑白、映射成点击坐标。

几何比例来自实测录像（2800×1260 横屏安卓帧）：15 条竖线 x=855…1947、
15 条横线 y=89…1181，格距 78 像素，棋盘在画面里是正方形。所有比例按帧尺寸
还原，因此换分辨率时不需要重新标定；``board_present`` 再用同一组线位的明暗
落差确认画面确实停在棋盘上，避免在别的界面里乱点。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

#: 棋盘线数（15 路）。
BOARD_SIZE = 15

#: 归一化几何：首条线与格距（录像 2800×1260 实测）。
GRID_LEFT = 855 / 2800
GRID_TOP = 89 / 1260
GRID_STEP_X = 78 / 2800
GRID_STEP_Y = 78 / 1260

#: 交叉点状态。
EMPTY = 0
BLACK = 1
WHITE = 2

#: 采样半径占格距的比例；录像里格子 78 像素、棋子直径约 60 像素。
SAMPLE_RATIO = 0.22
#: 黑白判定的相对阈值：棋盘背景的灰度中位数按这两种比例向两端分开。
#: 实测背景约 65、黑子 9、白子 202、星位小点 86~111，两侧余量都很宽。
BLACK_RATIO = 0.45
WHITE_RATIO = 0.45
#: 白子三个颜色通道几乎一样。落子前的金色瞄准标记同样很亮，但蓝通道明显更低
#: （录像里灰度约 171、通道差约 74），不能算成白子。
WHITE_CHROMA_MAX = 40.0
#: 背景中位数的钳位区间，防止棋子过半时把中位数算成棋子灰度。
BACKGROUND_FLOOR = 35.0
BACKGROUND_CEIL = 170.0

#: 线位判定：格线比两侧背景亮出的最小灰度差（8bit）。
LINE_CONTRAST = 4.0
#: 横竖各 13 条内线里有几条同时成立才认为停在棋盘上（录像实测 26/26）。
PRESENT_MIN_LINES = 20


@dataclass(frozen=True)
class BoardLayout:
    """棋盘的归一化几何，按帧尺寸换算成像素。"""

    left: float = GRID_LEFT
    top: float = GRID_TOP
    step_x: float = GRID_STEP_X
    step_y: float = GRID_STEP_Y
    size: int = BOARD_SIZE

    def point(self, row: int, col: int, width: int, height: int) -> tuple[int, int]:
        """交叉点 → 截图像素坐标（行 0 在上、列 0 在左）。"""
        return (
            int(round((self.left + col * self.step_x) * width)),
            int(round((self.top + row * self.step_y) * height)),
        )

    def sample_radius(self, width: int) -> int:
        """单点采样半径：随格距缩放，小分辨率下也不会把相邻线采进来。"""
        return max(4, int(round(self.step_x * width * SAMPLE_RATIO)))


@dataclass(frozen=True)
class BoardState:
    """一帧棋盘的交叉点状态（元组不可变，可直接比较与做缓存键）。"""

    cells: tuple[tuple[int, ...], ...]

    @classmethod
    def empty(cls, size: int = BOARD_SIZE) -> BoardState:
        return cls(tuple(tuple(EMPTY for _ in range(size)) for _ in range(size)))

    @property
    def size(self) -> int:
        return len(self.cells)

    def cell(self, row: int, col: int) -> int:
        return self.cells[row][col]

    def count(self, color: int) -> int:
        return sum(1 for line in self.cells for value in line if value == color)

    def is_empty(self) -> bool:
        return self.count(BLACK) == 0 and self.count(WHITE) == 0

    def to_move(self) -> int | None:
        """按双方手数推断该谁走；数目对不上（识别出错）时返回 None。"""
        black = self.count(BLACK)
        white = self.count(WHITE)
        if black == white:
            return BLACK
        if black == white + 1:
            return WHITE
        return None

    def winner(self) -> int | None:
        """五连的一方；没有五连返回 None。"""
        for row in range(self.size):
            for col in range(self.size):
                color = self.cells[row][col]
                if color == EMPTY:
                    continue
                if _has_five(self.cells, row, col, color):
                    return color
        return None

    def row_text(self, row: int) -> str:
        """调试用：一行棋盘的文本表示。"""
        marks = {EMPTY: ".", BLACK: "x", WHITE: "o"}
        return "".join(marks[value] for value in self.cells[row])


#: 默认几何；录像标定后不再变化，函数默认值引用它而不是每次构造。
DEFAULT_LAYOUT = BoardLayout()

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _has_five(cells: tuple[tuple[int, ...], ...], row: int, col: int,
              color: int) -> bool:
    size = len(cells)
    for dr, dc in _DIRECTIONS:
        length = 1
        for sign in (1, -1):
            step = 1
            while True:
                r = row + dr * step * sign
                c = col + dc * step * sign
                if not (0 <= r < size and 0 <= c < size):
                    break
                if cells[r][c] != color:
                    break
                length += 1
                step += 1
        if length >= 5:
            return True
    return False


def read_board(frame: np.ndarray, layout: BoardLayout = DEFAULT_LAYOUT) -> BoardState:
    """整帧截图 → 棋盘状态；黑白按棋盘自身的背景灰度分档判定。"""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    radius = layout.sample_radius(width)

    means: list[list[float]] = []
    chromas: list[list[float]] = []
    for row in range(layout.size):
        line: list[float] = []
        chroma_line: list[float] = []
        for col in range(layout.size):
            x, y = layout.point(row, col, width, height)
            patch = gray[max(0, y - radius):y + radius + 1,
                         max(0, x - radius):x + radius + 1]
            line.append(float(patch.mean()) if patch.size else 0.0)
            chroma_line.append(_center_chroma(frame, x, y, radius))
        means.append(line)
        chromas.append(chroma_line)

    background = _background(means)
    black_max = background * BLACK_RATIO
    white_min = background + (255.0 - background) * WHITE_RATIO
    cells = tuple(
        tuple(
            BLACK if value <= black_max
            else WHITE if value >= white_min and chroma <= WHITE_CHROMA_MAX
            else EMPTY
            for value, chroma in zip(line, chroma_line, strict=True)
        )
        for line, chroma_line in zip(means, chromas, strict=True)
    )
    return BoardState(cells)


def _center_chroma(frame: np.ndarray, x: int, y: int, radius: int) -> float:
    """交叉点中心的通道差。实心棋子接近 0，金色瞄准标记会到几十。"""
    inner = max(2, radius // 3)
    patch = frame[max(0, y - inner):y + inner + 1, max(0, x - inner):x + inner + 1]
    if patch.size == 0:
        return 0.0
    means = patch.reshape(-1, 3).mean(axis=0)
    return float(means.max() - means.min())


def _background(means: list[list[float]]) -> float:
    """棋盘背景灰度：取全部交叉点的中位数（绝大多数交叉点是空的）。"""
    flat = sorted(value for line in means for value in line)
    if not flat:
        return BACKGROUND_FLOOR
    middle = flat[len(flat) // 2]
    return min(BACKGROUND_CEIL, max(BACKGROUND_FLOOR, middle))


def board_present(frame: np.ndarray,
                  layout: BoardLayout = DEFAULT_LAYOUT) -> bool:
    """画面是否停在棋盘上：按内外线位的明暗落差计数。

    录像实测棋盘页 26/26 条内线成立，结算页/角色页最多 3 条——阈值取 20 既能
    容忍棋子压在线上，也不会把别的界面误判成棋盘。
    """
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    inner_x = [layout.point(0, col, width, height)[0] for col in range(1, layout.size - 1)]
    inner_y = [layout.point(row, 0, width, height)[1] for row in range(1, layout.size - 1)]
    if not inner_x or not inner_y:
        return False

    y0, y1 = inner_y[0], inner_y[-1]
    x0, x1 = inner_x[0], inner_x[-1]
    window = max(1, int(round(layout.step_x * width * 0.04)))
    gap = max(4, int(round(layout.step_x * width * 0.14)))

    hits = 0
    for col in range(layout.size):
        x, _y = layout.point(0, col, width, height)
        if _line_contrast(gray, x, y0, y1, window, gap, vertical=True) >= LINE_CONTRAST:
            hits += 1
    for row in range(layout.size):
        _x, y = layout.point(row, 0, width, height)
        if _line_contrast(gray, y, x0, x1, window, gap, vertical=False) >= LINE_CONTRAST:
            hits += 1
    return hits >= PRESENT_MIN_LINES


def _line_contrast(gray: np.ndarray, position: int, start: int, stop: int,
                   window: int, gap: int, *, vertical: bool) -> float:
    """线位与两侧背景的灰度差；线位置允许 ±3 像素误差（缩放后的格子更细）。"""
    best = 0.0
    for offset in range(-3, 4):
        pos = position + offset
        peak = _strip(gray, pos, start, stop, window, vertical).mean()
        left = _strip(gray, pos - gap, start, stop, window, vertical).mean()
        right = _strip(gray, pos + gap, start, stop, window, vertical).mean()
        best = max(best, float(peak - max(left, right)))
    return best


def _strip(gray: np.ndarray, position: int, start: int, stop: int, window: int,
           vertical: bool) -> np.ndarray:
    """取一段沿线方向的条带；越界时返回空数组，由调用方按均值 0 处理。"""
    height, width = gray.shape[:2]
    if vertical:
        lo = max(0, position - window)
        hi = min(width, position + window + 1)
        if hi <= lo:
            return np.zeros(1, dtype=np.float32)
        return gray[start:stop, lo:hi].ravel()
    lo = max(0, position - window)
    hi = min(height, position + window + 1)
    if hi <= lo:
        return np.zeros(1, dtype=np.float32)
    return gray[lo:hi, start:stop].ravel()
