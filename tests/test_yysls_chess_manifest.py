"""插件清单必须能被宿主解析，且页签、样式构建器都指向真实对象。"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from lvjiang.runtime.plugins.contracts import PLUGIN_API_VERSION, PluginManifest
from lvjiang.runtime.plugins.loader import _resolve_symbol
from lvjiang.runtime.plugins.manifest import parse_manifest_toml

PLUGIN_ROOT = Path(__file__).resolve().parents[1] / "yysls_chess"


@lru_cache(maxsize=1)
def _manifest() -> PluginManifest:
    return parse_manifest_toml(
        (PLUGIN_ROOT / "plugin.toml").read_text(encoding="utf-8"),
        root_path=PLUGIN_ROOT,
    )


def test_declares_single_right_tab() -> None:
    manifest = _manifest()
    assert manifest.id == "yysls_chess"
    assert manifest.version == "0.1.0"
    assert manifest.plugin_api == PLUGIN_API_VERSION
    assert manifest.i18n_dir == "i18n"
    tabs = manifest.ui.right_tabs
    assert [(tab.id, tab.order) for tab in tabs] == [("yysls_chess.tab", 46)]


def test_tab_and_stylesheet_builders_resolve() -> None:
    manifest = _manifest()
    tab = manifest.ui.right_tabs[0]
    assert tab.builder == "lvjiang.apps.yysls_chess.ui.chess_tab:ChessTab"
    assert callable(_resolve_symbol(tab.builder))
    for ref in manifest.ui.theme_stylesheets:
        assert callable(_resolve_symbol(ref))
