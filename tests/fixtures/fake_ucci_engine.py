"""假 UCCI 引擎：只为验证协议适配，不含任何棋力。

用法：``python fake_ucci_engine.py <bestmove> [mateN]``
"""
from __future__ import annotations

import sys

BEST = sys.argv[1] if len(sys.argv) > 1 else "h2e2"
MATE = sys.argv[2] if len(sys.argv) > 2 else ""
#: 第三个参数给 "uci" 时只认 UCI 握手，用来模拟 Pikafish 这类 Stockfish 分支。
PROTOCOL = sys.argv[3] if len(sys.argv) > 3 else "ucci"

for line in sys.stdin:
    command = line.strip()
    if command in ("ucci", "uci"):
        expected = "uci" if PROTOCOL == "uci" else "ucci"
        if command != expected:
            continue
        print("id name FakeEngine", flush=True)
        print("ucciok" if expected == "ucci" else "uciok", flush=True)
    elif command == "isready":
        print("readyok", flush=True)
    elif command.startswith("position"):
        if MATE.startswith("mate"):
            print(f"info depth 6 score mate {MATE[4:]} pv {BEST}", flush=True)
        else:
            print(f"info depth 3 score cp 42 pv {BEST}", flush=True)
    elif command.startswith("go"):
        print(f"bestmove {BEST}", flush=True)
    elif command == "quit":
        break
