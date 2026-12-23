"""插件设置读写回归：坏文件、缺失文件都要能起得来。"""
from __future__ import annotations

import json

from yysls_chess.core.settings import load_settings, save_settings


def test_save_then_load_round_trip(tmp_path) -> None:
    path = tmp_path / "settings.json"
    save_settings(path, {"engine_path": r"C:\tools\pikafish.exe", "auto_mode": True})
    assert path.is_file()
    data = load_settings(path)
    assert data["engine_path"] == r"C:\tools\pikafish.exe"
    assert data["auto_mode"] is True


def test_save_creates_parent_directory(tmp_path) -> None:
    path = tmp_path / "nested" / "settings.json"
    save_settings(path, {"think_ms": 800})
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8"))["think_ms"] == 800


def test_missing_file_returns_empty(tmp_path) -> None:
    assert load_settings(tmp_path / "nope.json") == {}


def test_broken_file_returns_empty(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{ 不是 JSON", encoding="utf-8")
    assert load_settings(path) == {}


def test_non_object_json_returns_empty(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert load_settings(path) == {}
