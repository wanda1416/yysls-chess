"""中国象棋规则层：盘面表示、走法生成、将军与终局判定。

坐标沿用屏幕标定的行列：``sq = row * 9 + col``，行 0 是黑方底线、行 9 是红方
底线，列 0 在左。棋子编码 ``side * 8 + kind``：红 1..7、黑 9..15、空点为 0。

规则覆盖马腿、象眼与不过河、士将不出九宫、炮架吃子、兵过河横走，以及将帅照面。
终局只做「无合法着法判负」——将死与困毙在象棋里同样是负，所以统一由
``Position.is_mate()`` 表达。长将判负要按整条搜索线判断，不由单局面决定，放在
search 层处理。
"""
from __future__ import annotations

import random
from collections.abc import Iterable

FILES = 9
RANKS = 10
SQUARES = FILES * RANKS

RED = 0
BLACK = 1

EMPTY = 0
KING = 1
ADVISOR = 2
ELEPHANT = 3
HORSE = 4
CHARIOT = 5
CANNON = 6
PAWN = 7

#: kind → FEN 字母；红方大写、黑方小写。
_LETTERS = ("", "K", "A", "B", "N", "R", "C", "P")
_KINDS = {letter: kind for kind, letter in enumerate(_LETTERS) if letter}

#: 红方半场行 5..9、黑方半场行 0..4；象与兵是否过河都按这条分界判断。
_RIVER_ROW = 4


def piece_side(piece: int) -> int:
    """棋子所属方；空点不应传进来。"""
    return piece >> 3


def piece_kind(piece: int) -> int:
    """棋子兵种。"""
    return piece & 7


def make_piece(side: int, kind: int) -> int:
    """方 + 兵种 → 棋子编码。"""
    return (side << 3) | kind


def square(row: int, col: int) -> int:
    return row * FILES + col


def _on_board(row: int, col: int) -> bool:
    return 0 <= row < RANKS and 0 <= col < FILES


def _in_palace(sq: int, side: int) -> bool:
    row, col = divmod(sq, FILES)
    if not 3 <= col <= 5:
        return False
    return 7 <= row <= 9 if side == RED else 0 <= row <= 2


def _in_own_half(row: int, side: int) -> bool:
    """象的活动范围：红方行 5..9、黑方行 0..4，均不得过河。"""
    return row > _RIVER_ROW if side == RED else row <= _RIVER_ROW


def _ortho_rays(sq: int) -> tuple[tuple[tuple[int, ...], bool], ...]:
    """四条直线射线（上、下、左、右），附带「是否同列」标记，供照面判定使用。"""
    row, col = divmod(sq, FILES)
    up = tuple(square(r, col) for r in range(row - 1, -1, -1))
    down = tuple(square(r, col) for r in range(row + 1, RANKS))
    left = tuple(square(row, c) for c in range(col - 1, -1, -1))
    right = tuple(square(row, c) for c in range(col + 1, FILES))
    return ((up, True), (down, True), (left, False), (right, False))


def _horse_steps(sq: int) -> tuple[tuple[int, int], ...]:
    """马的八个落点与各自的马腿格。"""
    row, col = divmod(sq, FILES)
    steps: list[tuple[int, int]] = []
    for dr, dc in ((-2, -1), (-2, 1), (-1, -2), (-1, 2),
                   (1, -2), (1, 2), (2, -1), (2, 1)):
        target_row, target_col = row + dr, col + dc
        if not _on_board(target_row, target_col):
            continue
        if abs(dr) == 2:
            leg = square(row + dr // 2, col)
        else:
            leg = square(row, col + dc // 2)
        steps.append((square(target_row, target_col), leg))
    return tuple(steps)


def _elephant_steps(sq: int, side: int) -> tuple[tuple[int, int], ...]:
    """象的四个落点与象眼格；落点必须仍在己方半场。"""
    row, col = divmod(sq, FILES)
    if not _in_own_half(row, side):
        return ()
    steps: list[tuple[int, int]] = []
    for dr, dc in ((-2, -2), (-2, 2), (2, -2), (2, 2)):
        target_row, target_col = row + dr, col + dc
        if not _on_board(target_row, target_col):
            continue
        if not _in_own_half(target_row, side):
            continue
        steps.append((
            square(target_row, target_col),
            square(row + dr // 2, col + dc // 2),
        ))
    return tuple(steps)


def _advisor_steps(sq: int, side: int) -> tuple[int, ...]:
    """士的四个斜向落点，必须仍在九宫内。"""
    row, col = divmod(sq, FILES)
    targets: list[int] = []
    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        target_row, target_col = row + dr, col + dc
        if not _on_board(target_row, target_col):
            continue
        target = square(target_row, target_col)
        if _in_palace(target, side):
            targets.append(target)
    return tuple(targets)


def _king_steps(sq: int, side: int) -> tuple[int, ...]:
    """将帅的四方向一步，必须仍在九宫内。"""
    row, col = divmod(sq, FILES)
    targets: list[int] = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        target_row, target_col = row + dr, col + dc
        if not _on_board(target_row, target_col):
            continue
        target = square(target_row, target_col)
        if _in_palace(target, side):
            targets.append(target)
    return tuple(targets)


def _pawn_steps(sq: int, side: int) -> tuple[int, ...]:
    """兵卒永远向前；过河后可以横走，且从不后退。"""
    row, col = divmod(sq, FILES)
    forward = row - 1 if side == RED else row + 1
    targets: list[int] = []
    if _on_board(forward, col):
        targets.append(square(forward, col))
    crossed = row <= _RIVER_ROW if side == RED else row > _RIVER_ROW
    if crossed:
        for target_col in (col - 1, col + 1):
            if _on_board(row, target_col):
                targets.append(square(row, target_col))
    return tuple(targets)


def _invert(
    steps: tuple[tuple[tuple[int, int], ...], ...],
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """把「出发格 → (落点, 中间格)」反转成「落点 → (出发格, 中间格)」，用于受攻判定。"""
    table: list[list[tuple[int, int]]] = [[] for _ in range(SQUARES)]
    for source, entries in enumerate(steps):
        for target, middle in entries:
            table[target].append((source, middle))
    return tuple(tuple(entries) for entries in table)


def _invert_plain(
    steps: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    """只有落点、没有中间格的走法表的反转。"""
    table: list[list[int]] = [[] for _ in range(SQUARES)]
    for source, targets in enumerate(steps):
        for target in targets:
            table[target].append(source)
    return tuple(tuple(entries) for entries in table)


_ORTHO_RAYS = tuple(_ortho_rays(sq) for sq in range(SQUARES))
_HORSE_STEPS = tuple(_horse_steps(sq) for sq in range(SQUARES))
_HORSE_ATTACKERS = _invert(_HORSE_STEPS)
_ELEPHANT_STEPS = {
    side: tuple(_elephant_steps(sq, side) for sq in range(SQUARES))
    for side in (RED, BLACK)
}
_ELEPHANT_ATTACKERS = {side: _invert(steps) for side, steps in _ELEPHANT_STEPS.items()}
_ADVISOR_STEPS = {
    side: tuple(_advisor_steps(sq, side) for sq in range(SQUARES))
    for side in (RED, BLACK)
}
_ADVISOR_ATTACKERS = {side: _invert_plain(steps) for side, steps in _ADVISOR_STEPS.items()}
_KING_STEPS = {
    side: tuple(_king_steps(sq, side) for sq in range(SQUARES))
    for side in (RED, BLACK)
}
_PAWN_STEPS = {
    side: tuple(_pawn_steps(sq, side) for sq in range(SQUARES))
    for side in (RED, BLACK)
}
_PAWN_ATTACKERS = {side: _invert_plain(steps) for side, steps in _PAWN_STEPS.items()}

#: Zobrist 表固定种子：同一局面在进程间、进程内都得到同一个哈希，便于回归断言。
_rng = random.Random(20261223)
_ZOBRIST = tuple(tuple(_rng.getrandbits(64) for _ in range(16)) for _ in range(SQUARES))
_ZOBRIST_SIDE = _rng.getrandbits(64)


class Position:
    """一个中国象棋局面，走子成对使用 ``make`` / ``unmake`` 供搜索复用。"""

    __slots__ = ("board", "side", "kings", "_undo", "_path", "_hash")

    def __init__(self, board: Iterable[int], side: int = RED) -> None:
        cells = list(board)
        if len(cells) != SQUARES:
            raise ValueError(f"棋盘必须是 {SQUARES} 格，收到 {len(cells)} 格")
        if side not in (RED, BLACK):
            raise ValueError(f"非法行棋方: {side}")
        self.board = cells
        self.side = side
        self.kings = [-1, -1]
        for sq, piece in enumerate(cells):
            if piece and piece_kind(piece) == KING:
                self.kings[piece_side(piece)] = sq
        self._undo: list[tuple[int, int, int, int, int, int]] = []
        self._hash = self._compute_hash()
        self._path = [self._hash]

    # ─── 构造与序列化 ─────────────────────────────────

    @classmethod
    def from_fen(cls, text: str) -> Position:
        """解析 ``行/行/…/行 行棋方``；行棋方可省略，省略按红先。"""
        parts = text.split()
        if not parts:
            raise ValueError("空的 FEN")
        rows = parts[0].split("/")
        if len(rows) != RANKS:
            raise ValueError(f"FEN 必须是 {RANKS} 行，收到 {len(rows)} 行")
        side = RED
        if len(parts) > 1:
            token = parts[1].lower()
            if token[:1] in ("r", "w"):
                side = RED
            elif token[:1] == "b":
                side = BLACK
            else:
                raise ValueError(f"无法识别的行棋方: {parts[1]!r}")

        board = [EMPTY] * SQUARES
        for row, chunk in enumerate(rows):
            col = 0
            for char in chunk:
                if char.isdigit():
                    col += int(char)
                    continue
                kind = _KINDS.get(char.upper())
                if kind is None:
                    raise ValueError(f"无法识别的棋子: {char!r}")
                if col >= FILES:
                    raise ValueError(f"第 {row} 行超出 {FILES} 列")
                owner = RED if char.isupper() else BLACK
                board[square(row, col)] = make_piece(owner, kind)
                col += 1
            if col != FILES:
                raise ValueError(f"第 {row} 行只有 {col} 列")
        return cls(board, side)

    def fen(self) -> str:
        """导出 ``行/行/…/行 行棋方``，与 ``from_fen`` 互逆。"""
        rows: list[str] = []
        for row in range(RANKS):
            chunk: list[str] = []
            gap = 0
            for col in range(FILES):
                piece = self.board[square(row, col)]
                if not piece:
                    gap += 1
                    continue
                if gap:
                    chunk.append(str(gap))
                    gap = 0
                letter = _LETTERS[piece_kind(piece)]
                chunk.append(letter if piece_side(piece) == RED else letter.lower())
            if gap:
                chunk.append(str(gap))
            rows.append("".join(chunk))
        return "/".join(rows) + (" r" if self.side == RED else " b")

    def copy(self) -> Position:
        """复制局面；不带历史线，因此不能用于重复局面判断。"""
        return Position(self.board, self.side)

    def at(self, row: int, col: int) -> int:
        """按行列取棋子，越界返回空点。"""
        if not _on_board(row, col):
            return EMPTY
        return self.board[square(row, col)]

    # ─── 走子与撤销 ───────────────────────────────────

    def make(self, move: tuple[int, int]) -> None:
        """执行一步；步长与合法性由调用方保证（``legal_moves`` 已过滤）。"""
        source, target = move
        board = self.board
        piece = board[source]
        if not piece:
            raise ValueError(f"起点 {source} 没有棋子")
        captured = board[target]
        self._undo.append((
            source, target, captured, self._hash,
            self.kings[RED], self.kings[BLACK],
        ))
        board[target] = piece
        board[source] = EMPTY
        self._hash ^= _ZOBRIST[source][piece] ^ _ZOBRIST[target][piece] ^ _ZOBRIST_SIDE
        if captured:
            self._hash ^= _ZOBRIST[target][captured]
        if piece_kind(piece) == KING:
            self.kings[piece_side(piece)] = target
        self.side ^= 1
        self._path.append(self._hash)

    def unmake(self) -> None:
        """撤销最近一步，盘面、将位与哈希都回到走子前。"""
        if not self._undo:
            raise ValueError("没有可撤销的走子")
        source, target, captured, prev_hash, red_king, black_king = self._undo.pop()
        self._path.pop()
        board = self.board
        board[source] = board[target]
        board[target] = captured
        self._hash = prev_hash
        self.kings[RED] = red_king
        self.kings[BLACK] = black_king
        self.side ^= 1

    @property
    def hash(self) -> int:
        """当前局面的 Zobrist 哈希。"""
        return self._hash

    def is_repetition(self) -> bool:
        """当前局面是否在本条搜索线里出现过，用来把长将与循环着法排除在杀棋之外。"""
        return self._path.count(self._hash) > 1

    def _compute_hash(self) -> int:
        value = 0
        for sq, piece in enumerate(self.board):
            if piece:
                value ^= _ZOBRIST[sq][piece]
        if self.side == BLACK:
            value ^= _ZOBRIST_SIDE
        return value

    # ─── 走法生成 ─────────────────────────────────────

    def legal_moves(self) -> list[tuple[int, int]]:
        """当前行棋方的全部合法着法。"""
        side = self.side
        enemy = 1 - side
        legal: list[tuple[int, int]] = []
        for move in self.pseudo_moves(side):
            self.make(move)
            if self.kings[side] >= 0 and not self.is_attacked(self.kings[side], enemy):
                legal.append(move)
            self.unmake()
        return legal

    def has_legal_move(self) -> bool:
        """是否存在合法着法；将死判定用，找到一步就返回。"""
        side = self.side
        enemy = 1 - side
        for move in self.pseudo_moves(side):
            self.make(move)
            allowed = self.kings[side] >= 0 and not self.is_attacked(self.kings[side], enemy)
            self.unmake()
            if allowed:
                return True
        return False

    def is_mate(self) -> bool:
        """行棋方无合法着法：将死与困毙在象棋里都是负。"""
        return not self.has_legal_move()

    def in_check(self, side: int | None = None) -> bool:
        """指定方（默认行棋方）是否正被将军。"""
        owner = self.side if side is None else side
        king = self.kings[owner]
        if king < 0:
            return True
        return self.is_attacked(king, 1 - owner)

    def pseudo_moves(self, side: int, *,
                     allow_king_capture: bool = False) -> list[tuple[int, int]]:
        """不考虑自将的走法。

        默认不生成吃将的着法，碰上即说明对方已无着可应；``allow_king_capture``
        打开后允许直接吃到对方将位——燕云的棋局以吃将收局，也允许对方走进被攻击
        的格子，因此上层需要一个「能不能吃将」的查询。
        """
        board = self.board
        moves: list[tuple[int, int]] = []
        append = moves.append
        for sq in range(SQUARES):
            piece = board[sq]
            if not piece or piece_side(piece) != side:
                continue
            kind = piece_kind(piece)
            if kind == CHARIOT:
                for ray, _vertical in _ORTHO_RAYS[sq]:
                    for target in ray:
                        blocker = board[target]
                        if not blocker:
                            append((sq, target))
                            continue
                        if piece_side(blocker) != side and (
                                allow_king_capture or piece_kind(blocker) != KING):
                            append((sq, target))
                        break
            elif kind == CANNON:
                for ray, _vertical in _ORTHO_RAYS[sq]:
                    screen = False
                    for target in ray:
                        blocker = board[target]
                        if not screen:
                            if not blocker:
                                append((sq, target))
                                continue
                            screen = True
                            continue
                        if blocker:
                            if piece_side(blocker) != side and (
                                    allow_king_capture or piece_kind(blocker) != KING):
                                append((sq, target))
                            break
            elif kind == HORSE:
                for target, leg in _HORSE_STEPS[sq]:
                    if board[leg]:
                        continue
                    blocker = board[target]
                    if blocker and (piece_side(blocker) == side
                                    or (not allow_king_capture
                                        and piece_kind(blocker) == KING)):
                        continue
                    append((sq, target))
            elif kind == ELEPHANT:
                for target, eye in _ELEPHANT_STEPS[side][sq]:
                    if board[eye]:
                        continue
                    blocker = board[target]
                    if blocker and (piece_side(blocker) == side
                                    or (not allow_king_capture
                                        and piece_kind(blocker) == KING)):
                        continue
                    append((sq, target))
            elif kind == ADVISOR:
                for target in _ADVISOR_STEPS[side][sq]:
                    blocker = board[target]
                    if blocker and (piece_side(blocker) == side
                                    or (not allow_king_capture
                                        and piece_kind(blocker) == KING)):
                        continue
                    append((sq, target))
            elif kind == KING:
                for target in _KING_STEPS[side][sq]:
                    blocker = board[target]
                    if blocker and (piece_side(blocker) == side
                                    or (not allow_king_capture
                                        and piece_kind(blocker) == KING)):
                        continue
                    append((sq, target))
            else:
                for target in _PAWN_STEPS[side][sq]:
                    blocker = board[target]
                    if blocker and (piece_side(blocker) == side
                                    or (not allow_king_capture
                                        and piece_kind(blocker) == KING)):
                        continue
                    append((sq, target))
        return moves

    def is_attacked(self, sq: int, by_side: int) -> bool:
        """``sq`` 是否被 ``by_side`` 攻击。

        将帅照面也算受攻：同列且中间无子时，对方将帅直接威胁到这个位置。只用于
        将位安全判定，因此不区分「这个位置本身是不是将位」。
        """
        board = self.board
        base = by_side << 3
        for ray, vertical in _ORTHO_RAYS[sq]:
            index = 0
            length = len(ray)
            while index < length and not board[ray[index]]:
                index += 1
            if index >= length:
                continue
            first = board[ray[index]]
            if piece_side(first) == by_side:
                kind = piece_kind(first)
                if kind == CHARIOT:
                    return True
                if kind == KING and (vertical
                                     or (index == 0 and _in_palace(sq, by_side))):
                    return True
            for extra in range(index + 1, length):
                behind = board[ray[extra]]
                if behind:
                    if behind == base + CANNON:
                        return True
                    break
        for horse_sq, leg in _HORSE_ATTACKERS[sq]:
            if board[horse_sq] == base + HORSE and not board[leg]:
                return True
        for elephant_sq, eye in _ELEPHANT_ATTACKERS[by_side][sq]:
            if board[elephant_sq] == base + ELEPHANT and not board[eye]:
                return True
        for advisor_sq in _ADVISOR_ATTACKERS[by_side][sq]:
            if board[advisor_sq] == base + ADVISOR:
                return True
        for pawn_sq in _PAWN_ATTACKERS[by_side][sq]:
            if board[pawn_sq] == base + PAWN:
                return True
        return False


__all__ = [
    "ADVISOR",
    "BLACK",
    "CANNON",
    "CHARIOT",
    "ELEPHANT",
    "EMPTY",
    "FILES",
    "HORSE",
    "KING",
    "PAWN",
    "Position",
    "RANKS",
    "RED",
    "SQUARES",
    "make_piece",
    "piece_kind",
    "piece_side",
    "square",
]
