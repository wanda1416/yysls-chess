"""外部 UCCI 引擎适配：引擎由用户自备，插件只负责协议调用与坐标换算。

简单模式用内置求解器；复杂模式把局面交给用户自己下载的引擎（例如 Pikafish）。
插件既不打包也不分发任何引擎二进制，许可证与分发边界因此保持干净——引擎的授权、
来源与合法性由用户自行负责。

只做 UCCI 里最少的一组：``ucci`` / ``isready`` / ``position fen`` / ``go movetime`` /
``bestmove``，外加 ``info ... score cp`` 与 ``score mate`` 的解析。
"""
from __future__ import annotations

import queue
import subprocess
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..core.eval import MATE
from ..core.rules import RED, Position

#: 等待引擎回应一行的超时（秒）。
DEFAULT_TIMEOUT = 8.0
#: 每次调用默认给引擎的思考时间（毫秒）。
DEFAULT_MOVETIME_MS = 1200


class UcciEngineError(RuntimeError):
    """引擎不可用、协议对不上或超时。"""


@dataclass(frozen=True)
class EnginePlan:
    """引擎给出的一手棋。"""

    move: tuple[int, int]
    #: 厘兵分；报将杀时用 ``MATE - mate_in``，便于和内置评估共用一套展示。
    score: int
    mate_in: int | None = None


def to_ucci_fen(position: Position) -> str:
    """规则层局面 → UCCI 的 FEN（红方记 ``w``，其余字段给固定值）。"""
    placement = position.fen().split()[0]
    side = "w" if position.side == RED else "b"
    return f"{placement} {side} - - 0 1"


def _square_text(square: int) -> str:
    """格号 → UCCI 坐标：列 a-i（自左），行 0-9（自红方底线向上）。"""
    row, col = divmod(square, 9)
    return f"{chr(ord('a') + col)}{9 - row}"


def to_ucci_move(move: tuple[int, int]) -> str:
    return _square_text(move[0]) + _square_text(move[1])


def from_ucci_move(text: str) -> tuple[int, int] | None:
    """UCCI 着法 → 格号对；长度不对或越界返回 None。"""
    token = text.strip()
    if len(token) < 4:
        return None
    squares: list[int] = []
    for index in (0, 2):
        file_char, rank_char = token[index], token[index + 1]
        if not ("a" <= file_char <= "i") or not rank_char.isdigit():
            return None
        col = ord(file_char) - ord("a")
        rank = int(rank_char)
        if not 0 <= rank <= 9:
            return None
        squares.append((9 - rank) * 9 + col)
    return squares[0], squares[1]


class UcciEngine:
    """一条常驻的引擎子进程；``start`` / ``close`` 成对使用。"""

    def __init__(
        self,
        executable: str | Path,
        *,
        args: Sequence[str] = (),
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self._executable = str(executable)
        self._args = list(args)
        self._timeout = timeout
        self._process: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str] = queue.Queue()
        self._reader: threading.Thread | None = None

    # ─── 生命周期 ─────────────────────────────────────

    def start(self) -> None:
        if self._process is not None:
            return
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._process = subprocess.Popen(  # noqa: S603 - 路径由用户自己填写
                [self._executable, *self._args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=flags,
            )
        except OSError as error:
            raise UcciEngineError(f"无法启动引擎：{error}") from error
        self._reader = threading.Thread(target=self._pump, name="ucci-reader", daemon=True)
        self._reader.start()
        if not self._handshake():
            raise UcciEngineError("引擎没有回应 ucci / uci 握手")

    def _handshake(self) -> bool:
        """先试 UCCI，再试 UCI。

        象眼等老引擎走 ``ucci``/``ucciok``；Pikafish 是 Stockfish 分支，只认
        ``uci``/``uciok``。两种协议在我们要用的部分（position / go / bestmove）
        完全相同，差的只是握手词，所以两个都试一遍即可。
        """
        for token, ok in (("ucci", "ucciok"), ("uci", "uciok")):
            self._send(token)
            try:
                self._await(lambda line, expected=ok: line.strip() == expected,
                            f"{token} 握手", timeout=min(self._timeout, 2.0))
                return True
            except UcciEngineError:
                continue
        return False

    def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        try:
            self._send("quit")
            process.wait(timeout=2.0)
        except Exception:  # noqa: BLE001 - 关闭失败一律强杀，不让它挂住界面
            process.kill()

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    # ─── 协议 ─────────────────────────────────────────

    def best_move(self, position: Position, *,
                  movetime_ms: int = DEFAULT_MOVETIME_MS) -> EnginePlan | None:
        """让引擎在给定思考时间内给出最好的一手。"""
        self.start()
        self._send(f"position fen {to_ucci_fen(position)}")
        self._send(f"go movetime {max(50, int(movetime_ms))}")
        score = 0
        mate_in: int | None = None
        while True:
            line = self._next_line()
            stripped = line.strip()
            if stripped.startswith("info"):
                score, mate_in = _parse_info(stripped, score, mate_in)
            elif stripped.startswith("bestmove"):
                parts = stripped.split()
                move = from_ucci_move(parts[1]) if len(parts) > 1 else None
                if move is None:
                    return None
                reported = MATE - mate_in if mate_in else score
                return EnginePlan(move, reported, mate_in)

    def _send(self, command: str) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise UcciEngineError("引擎未启动")
        try:
            process.stdin.write(command + "\n")
            process.stdin.flush()
        except OSError as error:
            raise UcciEngineError(f"写入引擎失败：{error}") from error

    def _pump(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            self._lines.put(line)

    def _next_line(self, timeout: float | None = None) -> str:
        try:
            return self._lines.get(timeout=self._timeout if timeout is None else timeout)
        except queue.Empty as error:
            raise UcciEngineError("引擎没有响应（超时）") from error

    def _await(self, predicate: Callable[[str], bool], what: str,
               timeout: float | None = None) -> None:
        while True:
            if predicate(self._next_line(timeout)):
                return
            # 其余启动阶段输出（版本号、选项）直接跳过


def _parse_info(line: str, score: int, mate_in: int | None) -> tuple[int, int | None]:
    """从一行 ``info`` 里取 ``score cp`` 或 ``score mate``。"""
    tokens = line.split()
    for index, token in enumerate(tokens):
        if token != "score" or index + 2 >= len(tokens):
            continue
        kind, value = tokens[index + 1], tokens[index + 2]
        try:
            number = int(value)
        except ValueError:
            continue
        if kind == "cp":
            score = number
            mate_in = None
        elif kind == "mate":
            mate_in = abs(number)
    return score, mate_in


def engine_fallback(engine: UcciEngine, *,
                    movetime_ms: int = DEFAULT_MOVETIME_MS
                    ) -> Callable[..., tuple[tuple[int, int], int] | None]:
    """把引擎包成玩家可用的兜底着法回调。"""

    def plan(position: Position, **_kwargs: object) -> tuple[tuple[int, int], int] | None:
        result = engine.best_move(position, movetime_ms=movetime_ms)
        if result is None:
            return None
        return result.move, result.score

    return plan


__all__ = [
    "DEFAULT_MOVETIME_MS",
    "EnginePlan",
    "UcciEngine",
    "UcciEngineError",
    "engine_fallback",
    "from_ucci_move",
    "to_ucci_fen",
    "to_ucci_move",
]
