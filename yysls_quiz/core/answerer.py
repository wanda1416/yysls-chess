"""AI 答题端口：复用宿主全局 AI 配置，按模型能力关闭思考。

不发送 ``temperature`` / ``max_tokens``：不同模型对取值有硬约束
（例如 kimi-k2.7-code 只接受 temperature=1，kimi-k2.6 只接受 0.6），
回答长度由提示词约束。``thinking`` 仅在用户勾选时发送——kimi-k2.7-code /
kimi-k2.7-code-highspeed 只允许 thinking=enabled，勾选会返回 400。
"""
from __future__ import annotations

import asyncio
from typing import Any

from lvjiang.core.ai import AIService, AISettings, AIStore

from .quiz import QuizQuestion, build_messages

#: 单次答题的连接超时上限；活动每题只有十几秒，等更久没有意义。
MAX_TIMEOUT = 10.0
#: Kimi K2.5/K2.6 等模型关闭思考的请求参数。
THINKING_DISABLED: dict[str, Any] = {"thinking": {"type": "disabled"}}


def build_extra(*, thinking_disabled: bool) -> dict[str, Any] | None:
    """只发 thinking，不发 temperature/max_tokens 这类模型专属参数。"""
    return dict(THINKING_DISABLED) if thinking_disabled else None


class AiAnswerer:
    """每次调用读取最新 AI 配置；Key 只从系统凭据库读取。"""

    def __init__(self, store: AIStore | None = None):
        self._store = store if store is not None else AIStore()

    def settings(self) -> AISettings:
        return self._store.settings()

    def answer(self, question: QuizQuestion, *, thinking_disabled: bool = False) -> str:
        settings = self._store.settings().validated()
        key = self._store.get_key(settings.base_url)
        service = AIService(
            AISettings(settings.base_url, settings.model,
                       min(float(settings.timeout), MAX_TIMEOUT)),
            key,
        )
        reply = asyncio.run(service.complete(
            build_messages(question),
            extra=build_extra(thinking_disabled=thinking_disabled),
        ))
        return reply.text
