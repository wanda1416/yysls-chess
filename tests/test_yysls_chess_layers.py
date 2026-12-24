"""yysls_chess 插件内部分层方向门禁。

与 lvjiang 内置/外置插件一致：``core ← workflows ← runtime ← ui``；顶层只允许
``__init__.py`` 与分层目录/`i18n`。
"""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = REPO_ROOT / "yysls_chess"
LAYERS = ("core", "workflows", "runtime", "ui")


def _module_name(path: Path) -> str:
    rel = path.relative_to(PLUGIN_ROOT)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(["lvjiang.apps.yysls_chess", *parts])


def _matches(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(prefix + ".")


def _targets(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(PLUGIN_ROOT)
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    pkg = ".".join(["lvjiang.apps.yysls_chess", *parts[:-1]]) if len(parts) > 1 else ""
    if rel.name == "__init__.py":
        pkg = ".".join(["lvjiang.apps.yysls_chess", *parts]) if parts else "lvjiang.apps.yysls_chess"
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                try:
                    base = importlib.util.resolve_name("." * node.level + base, pkg)
                except Exception:
                    continue
            if base:
                out.add(base)
            out.update(f"{base}.{alias.name}" if base else alias.name for alias in node.names)
    return out


def test_plugin_root_layout():
    root_files = sorted(p.name for p in PLUGIN_ROOT.glob("*.py"))
    assert root_files == ["__init__.py"], f"根目录只允许包入口：{root_files}"
    allowed_dirs = set(LAYERS) | {"i18n"}
    for d in PLUGIN_ROOT.iterdir():
        if d.is_dir() and d.name not in allowed_dirs and not d.name.startswith("_"):
            raise AssertionError(f"顶层出现未知目录：{d.name}")
    for layer in ("core", "runtime", "ui"):
        assert (PLUGIN_ROOT / layer).is_dir(), f"缺少层目录：{layer}"


def test_plugin_manifest_paths_stay_in_layers():
    manifest = tomllib.loads((PLUGIN_ROOT / "plugin.toml").read_text(encoding="utf-8"))
    paths: list[str] = []
    ui = manifest.get("ui") or {}
    for key in ("menu_builders", "theme_stylesheets"):
        paths.extend(v for v in (ui.get(key) or ()) if isinstance(v, str))
    for key in ("left_tabs", "right_tabs"):
        paths.extend(
            tab.get("builder", "") for tab in (ui.get(key) or ()) if tab.get("builder")
        )
    for path in paths:
        first = path.lstrip(".").split(".", 1)[0]
        assert first in LAYERS, f"plugin.toml 入口不在层内：{path}"


def test_plugin_layer_dependency_boundaries():
    offenders: list[str] = []
    prefix = "lvjiang.apps.yysls_chess."
    for path in PLUGIN_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(PLUGIN_ROOT)
        layer = rel.parts[0] if len(rel.parts) > 1 else "_root"
        module = _module_name(path)
        for target in sorted(_targets(path)):
            if _matches(target, "lvjiang.app"):
                offenders.append(f"{module} -> {target}")
            if layer == "core" and (
                _matches(target, "PyQt6")
                or _matches(target, prefix + "workflows")
                or _matches(target, prefix + "runtime")
                or _matches(target, prefix + "ui")
                or _matches(target, "lvjiang.workflows")
                or _matches(target, "lvjiang.ui")
                or (
                    _matches(target, "lvjiang.runtime")
                    and not _matches(target, "lvjiang.runtime.plugins")
                )
            ):
                offenders.append(f"{module} -> {target} (core)")
            elif layer == "workflows" and (
                _matches(target, "PyQt6")
                or _matches(target, prefix + "runtime")
                or _matches(target, prefix + "ui")
                or _matches(target, "lvjiang.runtime")
                or _matches(target, "lvjiang.ui")
            ):
                offenders.append(f"{module} -> {target} (workflows)")
            elif layer == "runtime" and (
                _matches(target, "PyQt6")
                or _matches(target, prefix + "ui")
                or _matches(target, "lvjiang.ui")
            ):
                offenders.append(f"{module} -> {target} (runtime)")
    assert not offenders, "yysls_chess 分层依赖边界违规:\n" + "\n".join(sorted(set(offenders)))


def test_package_entry_stays_qt_free():
    targets = _targets(PLUGIN_ROOT / "__init__.py")
    assert not [
        t for t in targets if _matches(t, "PyQt6") or _matches(t, "lvjiang.apps.yysls_chess.ui")
    ]
