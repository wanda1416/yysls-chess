"""测试装配：定位 lvjiang 宿主源码，并把本仓库挂成 lvjiang.apps.<插件 id>。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# 页签是 PyQt6 控件，测试进程必须离屏跑，否则会在桌面上弹窗。
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PLUGIN_ROOT = Path(__file__).resolve().parents[1] / "yysls_chess"
HOST_ROOT = Path(os.environ.get("LVJIANG_HOME") or Path.home() / "Githubs" / "lvjiang")
HOST_SRC = HOST_ROOT / "src"

if not HOST_SRC.is_dir():
    raise RuntimeError(
        f"找不到 lvjiang 宿主源码：{HOST_SRC}。请用 LVJIANG_HOME 指向 lvjiang 仓库根目录。")

if str(HOST_SRC) not in sys.path:
    sys.path.insert(0, str(HOST_SRC))
os.environ.setdefault("LVJIANG_HOME", str(HOST_ROOT))

from lvjiang.runtime.plugins import _mount_app  # noqa: E402
from lvjiang.runtime.plugins.manifest import parse_manifest_toml  # noqa: E402

_manifest = parse_manifest_toml(
    (PLUGIN_ROOT / "plugin.toml").read_text(encoding="utf-8"),
    root_path=PLUGIN_ROOT,
)
_mount_app(_manifest.id, PLUGIN_ROOT)
