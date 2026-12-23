"""插件本地设置：存成 JSON 落在宿主的 session 目录，按域分目录。

位置遵循宿主约定 ``config/session/<插件 id>/settings.json``，与 ``yysls/``、``flow/``
等现有域目录并列；不使用 ``QSettings``——它在 Windows 上默认写注册表，设置既不在
项目里也无法查看与备份。
"""
from __future__ import annotations

import json
from pathlib import Path


def settings_file(session_root: Path) -> Path:
    """插件设置文件位置：``<session>/yysls_chess/settings.json``。"""
    return session_root / "yysls_chess" / "settings.json"


def load_settings(path: Path) -> dict:
    """读取设置；文件不存在或写坏时返回空字典，不让界面起不来。"""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(path: Path, data: dict) -> None:
    """写入设置；目录不存在时自动创建。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


__all__ = ["load_settings", "save_settings", "settings_file"]
