"""盘面识别：按实测标定定位 9×10 交点，判定空点 / 红子 / 黑子，并读兵种。

几何来自 2800×1260 实机帧：首条竖线 x=402、首条横线 y=93、格距 120，棋盘是正方形，
三组比例因此都按画面高度归一化——换分辨率时按同一比例缩放即可，不必重新标定。

有子判定只看交点采样灰度：实测空点 ≤75、棋子 ≥149，取 120 作分界；红黑用 B−G
通道差区分（红子 23~30，黑子 0）。兵种不逐帧识别：开局靠 OCR 字形读一次，之后
按单子位移推导，省掉每帧几十次识字。
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .rules import (
    ADVISOR,
    CANNON,
    CHARIOT,
    ELEPHANT,
    HORSE,
    KING,
    PAWN,
    SQUARES,
    Position,
    make_piece,
    piece_side,
    square,
)
from .rules import (
    BLACK as SIDE_BLACK,
)
from .rules import (
    RED as SIDE_RED,
)

FILES = 9
RANKS = 10

#: 交点颜色标记；与规则层的行棋方编码区分开，避免两套常量混用。
COLOR_EMPTY = 0
COLOR_RED = 1
COLOR_BLACK = 2

_COLOR_TEXT = ".RB"

#: 归一化几何：实机 2800×1260 帧实测（402, 93），格距 120，均以画面高度为单位。
ORIGIN_X = 402 / 1260
ORIGIN_Y = 93 / 1260
GRID_STEP = 120 / 1260

#: 交点采样半径占格距的比例；实机棋子直径约 100 像素、格距 120。
SAMPLE_RATIO = 0.22
#: 有子判定：棋子盘面灰度最低 149，空点最高 75，取中间偏下的 120。
PIECE_MIN_MEAN = 120.0
#: 红子判定：B−G 通道差，实测红子 23~30、黑子 0。
RED_CHROMA_MIN = 12.0
#: 兵种裁片半径占格距的比例，要盖住整个棋子圆盘。
GLYPH_RATIO = 0.42
#: 裁片放大倍数：字形笔画细，放大后 OCR 命中率明显更高；但放大到 3 倍并补白边后，
#: 行书风格的红「马」会被 OCR 整块丢掉（实测三帧 22 枚棋子，2 倍全部命中）。
GLYPH_UPSCALE = 2.0
#: 裁片四周留白，OCR 对贴边文字很不友好。
GLYPH_PAD = 24

#: 线位判定：格线比两侧背景亮出的最小灰度差。
LINE_CONTRAST = 6.0
#: 9 竖 10 横共 19 条线里成立几条才认为停在棋盘上（实机 18~19 条）。
PRESENT_MIN_LINES = 16

#: 胜负面板右下角「再来一局」按钮的中心与尺寸，按画面宽高归一化（实机 2800×1260 实测）。
NEXT_BUTTON_CENTER = (2225 / 2800, 1136 / 1260)
NEXT_BUTTON_SIZE = (301 / 2800, 84 / 1260)
#: 面板按钮是浅色长条：实测亮度均值 221，对局中同一块只有 30，取中间值。
NEXT_BUTTON_MIN_MEAN = 140.0

#: 字形 → 兵种；覆盖繁简与常见异体写法。
_TEXT_TO_KIND = {
    "帅": KING, "將": KING, "将": KING, "帥": KING,
    "仕": ADVISOR, "士": ADVISOR,
    "相": ELEPHANT, "象": ELEPHANT,
    "马": HORSE, "馬": HORSE, "傌": HORSE,
    "车": CHARIOT, "車": CHARIOT, "俥": CHARIOT,
    "炮": CANNON, "砲": CANNON, "包": CANNON,
    "兵": PAWN, "卒": PAWN,
}


@dataclass(frozen=True)
class BoardGeometry:
    """棋盘的归一化几何，按画面高度换算成像素。"""

    origin_x: float = ORIGIN_X
    origin_y: float = ORIGIN_Y
    step: float = GRID_STEP

    def step_pixels(self, height: int) -> float:
        return self.step * height

    def point(self, row: int, col: int, height: int) -> tuple[int, int]:
        """交点 → 截图像素坐标（行 0 在上、列 0 在左）。"""
        step = self.step * height
        return (
            int(round(self.origin_x * height + step * col)),
            int(round(self.origin_y * height + step * row)),
        )

    def sample_radius(self, height: int) -> int:
        return max(4, int(round(self.step_pixels(height) * SAMPLE_RATIO)))

    def glyph_radius(self, height: int) -> int:
        return max(8, int(round(self.step_pixels(height) * GLYPH_RATIO)))


DEFAULT_GEOMETRY = BoardGeometry()


@dataclass(frozen=True)
class BoardReading:
    """一帧盘面的交点颜色（90 格，元组不可变，可直接比较与做缓存键）。"""

    cells: tuple[int, ...]

    @classmethod
    def empty(cls) -> BoardReading:
        return cls(tuple(COLOR_EMPTY for _ in range(SQUARES)))

    def at(self, row: int, col: int) -> int:
        return self.cells[square(row, col)]

    def count(self, color: int) -> int:
        return sum(1 for cell in self.cells if cell == color)

    def is_empty(self) -> bool:
        return not any(self.cells)

    def fingerprint(self) -> str:
        """90 位颜色指纹，用于查残局库或判断盘面是否变化。"""
        return "".join(_COLOR_TEXT[cell] for cell in self.cells)

    def differences(self, other: BoardReading) -> tuple[int, ...]:
        """与另一帧不一致的交点索引。"""
        return tuple(
            index for index in range(SQUARES)
            if self.cells[index] != other.cells[index]
        )


def side_of_color(color: int) -> int:
    """颜色标记 → 规则层的行棋方。"""
    if color == COLOR_RED:
        return SIDE_RED
    if color == COLOR_BLACK:
        return SIDE_BLACK
    raise ValueError("空点没有行棋方")


def color_of_piece(piece: int) -> int:
    """棋子 → 颜色标记。"""
    return COLOR_RED if piece_side(piece) == SIDE_RED else COLOR_BLACK


def read_board(frame: np.ndarray, geometry: BoardGeometry = DEFAULT_GEOMETRY) -> BoardReading:
    """整帧截图 → 交点颜色。"""
    height = frame.shape[0]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    radius = geometry.sample_radius(height)
    cells: list[int] = []
    for row in range(RANKS):
        for col in range(FILES):
            x, y = geometry.point(row, col, height)
            patch = gray[max(0, y - radius):y + radius + 1,
                         max(0, x - radius):x + radius + 1]
            if patch.size == 0 or float(patch.mean()) < PIECE_MIN_MEAN:
                cells.append(COLOR_EMPTY)
                continue
            color = frame[max(0, y - radius):y + radius + 1,
                          max(0, x - radius):x + radius + 1].reshape(-1, 3).mean(axis=0)
            # BGR：index 2 是红通道，红子盘的 R−G 差值实测 23~30，黑子接近 0。
            cells.append(
                COLOR_RED if float(color[2] - color[1]) >= RED_CHROMA_MIN else COLOR_BLACK)
    return BoardReading(tuple(cells))


def board_present(frame: np.ndarray, geometry: BoardGeometry = DEFAULT_GEOMETRY) -> bool:
    """画面是否停在棋盘上：按 19 条格线的明暗落差计数。

    实机棋盘页 18~19 条成立，右侧信息面板整块裁下来只有个位数，阈值取 16。
    """
    height, width = frame.shape[:2]
    if height < 64:
        return False
    step = geometry.step_pixels(height)
    left = int(round(geometry.origin_x * height))
    right = int(round(geometry.origin_x * height + step * (FILES - 1)))
    top = int(round(geometry.origin_y * height))
    bottom = int(round(geometry.origin_y * height + step * (RANKS - 1)))
    if width <= right or height <= bottom:
        return False           # 画面装不下整个棋盘，肯定不是棋盘页

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    window = max(1, int(round(step * 0.02)))
    gap = max(3, int(round(step * 0.08)))

    hits = 0
    for col in range(FILES):
        x, _y = geometry.point(0, col, height)
        if _line_contrast(gray, x, top + window, bottom - window,
                          window, gap, vertical=True) >= LINE_CONTRAST:
            hits += 1
    for row in range(RANKS):
        _x, y = geometry.point(row, 0, height)
        if _line_contrast(gray, y, left + window, right - window,
                          window, gap, vertical=False) >= LINE_CONTRAST:
            hits += 1
    return hits >= PRESENT_MIN_LINES


def next_round_point(width: int, height: int) -> tuple[int, int]:
    """胜负面板「再来一局」的点击坐标。"""
    return (
        int(round(width * NEXT_BUTTON_CENTER[0])),
        int(round(height * NEXT_BUTTON_CENTER[1])),
    )


def next_round_present(frame: np.ndarray) -> bool:
    """胜负面板是否已经弹出：右下角「再来一局」按钮是一块浅色长条。

    对局中同一块区域是深色棋盘底（实测亮度 30），面板弹出后来到 220 左右，
    因此只看这一块的平均灰度就能分清，不必上 OCR。
    """
    height, width = frame.shape[:2]
    if height < 64 or width < 64:
        return False
    center_x, center_y = next_round_point(width, height)
    half_w = max(4, int(round(width * NEXT_BUTTON_SIZE[0] / 2)))
    half_h = max(3, int(round(height * NEXT_BUTTON_SIZE[1] / 2)))
    patch = cv2.cvtColor(
        frame[max(0, center_y - half_h):center_y + half_h,
              max(0, center_x - half_w):center_x + half_w],
        cv2.COLOR_BGR2GRAY,
    )
    return patch.size > 0 and float(patch.mean()) >= NEXT_BUTTON_MIN_MEAN


def _line_contrast(gray: np.ndarray, position: int, start: int, stop: int,
                   window: int, gap: int, *, vertical: bool) -> float:
    """线位与两侧背景的灰度差；线位置允许 ±4 像素误差，越界条带直接跳过。"""
    if stop <= start:
        return 0.0
    best = 0.0
    for offset in range(-4, 5):
        pos = position + offset
        peak = _strip_mean(gray, pos, start, stop, window, vertical)
        left = _strip_mean(gray, pos - gap, start, stop, window, vertical)
        right = _strip_mean(gray, pos + gap, start, stop, window, vertical)
        if peak is None or left is None or right is None:
            continue
        best = max(best, peak - max(left, right))
    return best


def _strip_mean(gray: np.ndarray, position: int, start: int, stop: int,
                window: int, vertical: bool) -> float | None:
    """取一段沿线方向的条带均值；整段落在画面外时返回 None。"""
    height, width = gray.shape[:2]
    if vertical:
        low = max(0, position - window)
        high = min(width, position + window + 1)
        if high <= low:
            return None
        block = gray[start:stop, low:high]
    else:
        low = max(0, position - window)
        high = min(height, position + window + 1)
        if high <= low:
            return None
        block = gray[low:high, start:stop]
    if block.size == 0:
        return None
    return float(block.mean())


def kind_from_text(text: str) -> int | None:
    """OCR 文本 → 兵种；OCR 常在汉字间插空格，先去掉空白。"""
    compact = "".join(str(text).split())
    for char in compact:
        kind = _TEXT_TO_KIND.get(char)
        if kind is not None:
            return kind
    return None


class GlyphReader:
    """把棋子裁片交给 OCR 读兵种。

    ``recognize`` 接收 BGR 图、返回候选文本（可信度高的在前），由调用方接
    ``OCREngine``，这样识别层不直接依赖宿主。

    红字笔画细、饱和度明显高于盘面，黑字笔画深、灰度低于盘面，所以按子色决定先试
    哪种二值化，另一种留作回退——单用原图会漏掉红「车」，单用饱和度抠图会漏掉黑
    「将」，三帧实机盘面共 22 枚棋子实测分流后全部命中。
    """

    def __init__(self, recognize: Callable[[np.ndarray], Sequence[str]],
                 geometry: BoardGeometry = DEFAULT_GEOMETRY) -> None:
        self._recognize = recognize
        self._geometry = geometry
        self._cache: dict[tuple[int, bytes], int | None] = {}

    def read_kind(self, frame: np.ndarray, row: int, col: int,
                  color: int) -> int | None:
        """读出该交点的兵种；认不出来返回 None，由调用方决定重试还是停手。"""
        height = frame.shape[0]
        x, y = self._geometry.point(row, col, height)
        radius = self._geometry.glyph_radius(height)
        patch = frame[max(0, y - radius):y + radius + 1,
                      max(0, x - radius):x + radius + 1]
        if patch.size == 0:
            return None
        key = (color, _patch_key(patch))
        if key in self._cache:
            return self._cache[key]
        kind: int | None = None
        for image in _glyph_images(patch, color):
            for text in self._recognize(image):
                kind = kind_from_text(text)
                if kind is not None:
                    break
            if kind is not None:
                break
        self._cache[key] = kind
        return kind


def _patch_key(patch: np.ndarray) -> bytes:
    """裁片缩到 16×16 灰度作为缓存键：同一字形反复出现时不必重跑 OCR。"""
    small = cv2.resize(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (16, 16),
                       interpolation=cv2.INTER_AREA)
    return small.tobytes()


def _glyph_images(patch: np.ndarray, color: int) -> list[np.ndarray]:
    """按子色给出由优到次的候选图，逐一送 OCR，命中即停。"""
    if color == COLOR_RED:
        return [_saturation_image(patch), _raw_image(patch), _dark_image(patch)]
    return [_raw_image(patch), _dark_image(patch), _saturation_image(patch)]


def _pad(image: np.ndarray) -> np.ndarray:
    return cv2.copyMakeBorder(image, GLYPH_PAD, GLYPH_PAD, GLYPH_PAD, GLYPH_PAD,
                              cv2.BORDER_CONSTANT, value=(255, 255, 255))


def _raw_image(patch: np.ndarray) -> np.ndarray:
    scaled = cv2.resize(patch, None, fx=GLYPH_UPSCALE, fy=GLYPH_UPSCALE,
                        interpolation=cv2.INTER_CUBIC)
    return _pad(scaled)


def _saturation_image(patch: np.ndarray) -> np.ndarray:
    """用饱和度阈值抠出彩色字形，再反成白底黑字。"""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    _, mask = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inverted = cv2.bitwise_not(mask)
    scaled = cv2.resize(inverted, None, fx=GLYPH_UPSCALE, fy=GLYPH_UPSCALE,
                        interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(_pad(scaled), cv2.COLOR_GRAY2BGR)


def _dark_image(patch: np.ndarray) -> np.ndarray:
    """把比盘面暗的像素当字形，黑子字形走这一路。"""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    scaled = cv2.resize(mask, None, fx=GLYPH_UPSCALE, fy=GLYPH_UPSCALE,
                        interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(_pad(scaled), cv2.COLOR_GRAY2BGR)


def build_position(reading: BoardReading, kinds: Sequence[int],
                   side: int = SIDE_RED) -> Position:
    """交点颜色 + 兵种 → 规则层局面；``side`` 是轮到走子的一方，默认红先。"""
    if len(kinds) != SQUARES:
        raise ValueError(f"兵种数组必须是 {SQUARES} 项")
    board = [0] * SQUARES
    for index in range(SQUARES):
        color = reading.cells[index]
        if color == COLOR_EMPTY:
            continue
        kind = kinds[index]
        if not kind:
            raise ValueError(f"交点 {index} 有子但兵种未知")
        board[index] = make_piece(side_of_color(color), kind)
    return Position(board, side)


__all__ = [
    "BoardGeometry",
    "BoardReading",
    "COLOR_BLACK",
    "COLOR_EMPTY",
    "COLOR_RED",
    "DEFAULT_GEOMETRY",
    "FILES",
    "GlyphReader",
    "RANKS",
    "board_present",
    "build_position",
    "color_of_piece",
    "kind_from_text",
    "next_round_point",
    "next_round_present",
    "read_board",
    "side_of_color",
]
