"""Deterministic offline LLMs for tests, demos and CI - no API key required."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Any

from ..messages import LLMResponse, Message, Role, ToolCall, Usage
from .base import LLM

Reply = LLMResponse | str


def call(name: str, **arguments: Any) -> LLMResponse:
    """Shorthand for a response that requests one tool call."""
    return LLMResponse(tool_calls=[ToolCall(name, arguments)], stop_reason="tool_use")


def calls(*pairs: tuple[str, dict[str, Any]]) -> LLMResponse:
    """Shorthand for a response that requests several parallel tool calls."""
    return LLMResponse(tool_calls=[ToolCall(n, a) for n, a in pairs], stop_reason="tool_use")


def _estimate(messages: Sequence[Message], system: str | None, out: LLMResponse) -> Usage:
    chars_in = len(system or "") + sum(len(m.content) for m in messages)
    chars_out = len(out.content) + sum(len(str(c.arguments)) for c in out.tool_calls)
    return Usage(max(1, chars_in // 4), max(1, chars_out // 4))


def _coerce(reply: Reply) -> LLMResponse:
    return LLMResponse(content=reply) if isinstance(reply, str) else reply


class ScriptedLLM(LLM):
    """Replays a fixed list of responses in order."""

    name = "scripted"

    def __init__(self, replies: Iterable[Reply]) -> None:
        self._replies = list(replies)
        self.calls: list[list[Message]] = []

    async def complete(self, messages, *, system=None, tools=()):
        self.calls.append(list(messages))
        if not self._replies:
            raise RuntimeError("ScriptedLLM ran out of scripted replies")
        out = _coerce(self._replies.pop(0))
        out.usage = _estimate(messages, system, out)
        return out


PolicyFn = Callable[..., Reply | Awaitable[Reply]]


class FunctionLLM(LLM):
    """Delegates each turn to a Python policy ``fn(ctx) -> reply``.

    ``ctx`` is a :class:`Turn` exposing the task, latest tool results, the
    system prompt and the tool names offered - enough to script realistic
    multi-step behaviour without a real model.
    """

    name = "function"

    def __init__(self, fn: PolicyFn) -> None:
        self.fn = fn

    async def complete(self, messages, *, system=None, tools=()):
        result = self.fn(Turn(list(messages), system or "", [t["name"] for t in tools]))
        if inspect.isawaitable(result):
            result = await result
        out = _coerce(result)
        out.usage = _estimate(messages, system, out)
        return out


class Turn:
    def __init__(self, messages: list[Message], system: str, tools: list[str]) -> None:
        self.messages, self.system, self.tools = messages, system, tools

    @property
    def task(self) -> str:
        return next((m.content for m in self.messages if m.role == Role.USER), "")

    @property
    def last(self) -> Message | None:
        return self.messages[-1] if self.messages else None

    @property
    def tool_results(self) -> dict[str, str]:
        """Tool results returned since the model's most recent turn."""
        out: dict[str, str] = {}
        for m in reversed(self.messages):
            if m.role != Role.TOOL:
                break
            out[m.name or ""] = m.content
        return out

    @property
    def all_tool_results(self) -> dict[str, str]:
        return {m.name or "": m.content for m in self.messages if m.role == Role.TOOL}

    @property
    def step(self) -> int:
        return sum(1 for m in self.messages if m.role == Role.ASSISTANT)
