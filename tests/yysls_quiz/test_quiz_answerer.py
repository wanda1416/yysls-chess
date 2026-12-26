"""保护 AI 请求参数：不发模型专属生成参数，thinking 只在勾选时发送。"""
from __future__ import annotations

from lvjiang.apps.yysls_quiz.core.answerer import build_extra


def test_thinking_is_only_sent_when_enabled():
    assert build_extra(thinking_disabled=False) is None
    assert build_extra(thinking_disabled=True) == {"thinking": {"type": "disabled"}}


def test_no_model_specific_generation_params_are_sent():
    extra = build_extra(thinking_disabled=True) or {}

    assert "temperature" not in extra
    assert "max_tokens" not in extra
