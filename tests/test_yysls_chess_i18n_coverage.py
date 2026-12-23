"""插件内 tr() 字面量必须在随包词表里查得到，避免非中文界面静默回退中文。"""
from __future__ import annotations

import ast
import os
from functools import lru_cache
from pathlib import Path

import pytest
import yaml

PLUGIN_ROOT = Path(__file__).resolve().parents[1] / "yysls_chess"
I18N_DIR = PLUGIN_ROOT / "i18n"
HOST_I18N_DIR = Path(os.environ["LVJIANG_HOME"]) / "config" / "i18n"


@lru_cache(maxsize=1)
def _source_files() -> tuple[Path, ...]:
    return tuple(sorted(
        path for path in PLUGIN_ROOT.rglob("*.py")
        if "tests" not in path.relative_to(PLUGIN_ROOT).parts
    ))


@lru_cache(maxsize=1)
def _tr_literals() -> dict[str, str]:
    found: dict[str, str] = {}
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name not in ("tr", "tr_label", "tr_in") or not node.args:
                continue
            first = node.args[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.setdefault(first.value, path.relative_to(PLUGIN_ROOT).as_posix())
    return found


def _string_keys(node: object) -> set[str]:
    if not isinstance(node, dict):
        return set()
    found: set[str] = set()
    for key, value in node.items():
        if isinstance(value, dict):
            found |= _string_keys(value)
        elif isinstance(value, str):
            found.add(str(key))
    return found


@lru_cache(maxsize=None)
def _language_keys(language: str) -> frozenset[str]:
    path = I18N_DIR / f"{language}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    keys = _string_keys(data.get("yysls_chess", data))
    for host_path in sorted(HOST_I18N_DIR.glob(f"{language}*.yaml")):
        keys |= _string_keys(yaml.safe_load(host_path.read_text(encoding="utf-8")) or {})
    host_lang_dir = HOST_I18N_DIR / language
    if host_lang_dir.is_dir():
        for host_path in sorted(host_lang_dir.glob("*.yaml")):
            keys |= _string_keys(
                yaml.safe_load(host_path.read_text(encoding="utf-8")) or {})
    return frozenset(keys)


def _languages() -> list[str]:
    return sorted(path.stem for path in I18N_DIR.glob("*.yaml"))


@pytest.mark.parametrize("language", _languages())
def test_every_tr_literal_has_translation(language: str) -> None:
    keys = _language_keys(language)
    missing = {
        text: where for text, where in _tr_literals().items() if text not in keys
    }
    detail = sorted(f"{text!r} @ {where}" for text, where in missing.items())
    assert not missing, (
        f"{language} 有 {len(missing)} 条 tr() 文案查不到译文（会回退中文）：\n"
        + "\n".join(detail[:20])
    )
