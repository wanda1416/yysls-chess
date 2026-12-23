"""插件设置读写回归：坏文件、缺失文件都要能起得来。"""
from __future__ import annotations

from yysls_chess.core.settings import load_settings, save_settings, settings_file


def test_save_then_load_round_trip(tmp_path) -> None:
    path = settings_file(tmp_path)
    save_settings(path, {"engine_path": r"C:\tools\pikafish.exe"})
    assert path.is_file()
    assert load_settings(path)["engine_path"] == r"C:\tools\pikafish.exe"


def test_missing_file_returns_empty(tmp_path) -> None:
    assert load_settings(settings_file(tmp_path)) == {}


def test_broken_file_returns_empty(tmp_path) -> None:
    path = settings_file(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ 不是 JSON", encoding="utf-8")
    assert load_settings(path) == {}


def test_settings_file_lives_under_plugin_subdir(tmp_path) -> None:
    path = settings_file(tmp_path)
    assert path.parent.name == "yysls_chess"
    assert path.name == "settings.json"
