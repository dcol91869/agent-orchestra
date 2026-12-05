"""Anthropic Claude adapter (``pip install agent-orchestra[anthropic]``)."""

from __future__ import annotations

import os
from typing import Any

from ..messages import LLMResponse, Message, Role, ToolCall, Usage
from .base import LLM


class AnthropicLLM(LLM):
    name = "anthropic"

    def __init__(
        self,
        model: str | None = None,
        *,
        max_tokens: int = 4096,
        temperature: float | None = None,
        client: Any = None,
    ) -> None:
        if client is None:
            from anthropic import AsyncAnthropic  # lazy: optional dependency

            client = AsyncAnthropic()
        self.client = client
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        self.temperature = temperature

    @staticmethod
    def _to_wire(messages: list[Message]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        for m in messages:
            if m.role == Role.TOOL:
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                # Anthropic expects consecutive tool results grouped in one user turn.
                if wire and wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list):
                    wire[-1]["content"].append(block)
                else:
                    wire.append({"role": "user", "content": [block]})
            elif m.role == Role.ASSISTANT:
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m.tool_calls]
                wire.append({"role": "assistant", "content": blocks or m.content})
            elif m.role == Role.USER:
                wire.append({"role": "user", "content": m.content})
        return wire

    async def complete(self, messages, *, system=None, tools=()):
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._to_wire(list(messages)),
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools
            ]
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = await self.client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.name, dict(b.input), b.id) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(
            content=text,
            tool_calls=calls,
            usage=Usage(resp.usage.input_tokens, resp.usage.output_tokens),
            stop_reason=resp.stop_reason or "end_turn",
        )
