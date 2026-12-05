"""OpenAI-compatible adapter (``pip install agent-orchestra[openai]``).

Works with any server exposing the Chat Completions API with tool calling
(OpenAI, Azure OpenAI, vLLM, Ollama, LiteLLM proxies, ...).
"""

from __future__ import annotations

import json
import os
from typing import Any

from ..messages import LLMResponse, Message, Role, ToolCall, Usage
from .base import LLM


class OpenAILLM(LLM):
    name = "openai"

    def __init__(
        self,
        model: str | None = None,
        *,
        temperature: float | None = None,
        client: Any = None,
        **client_kwargs: Any,
    ) -> None:
        if client is None:
            from openai import AsyncOpenAI  # lazy: optional dependency

            client = AsyncOpenAI(**client_kwargs)
        self.client = client
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1")
        self.temperature = temperature

    @staticmethod
    def _to_wire(messages: list[Message], system: str | None) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        for m in messages:
            if m.role == Role.TOOL:
                wire.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            elif m.role == Role.ASSISTANT:
                msg: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in m.tool_calls
                    ]
                wire.append(msg)
            else:
                wire.append({"role": m.role.value, "content": m.content})
        return wire

    async def complete(self, messages, *, system=None, tools=()):
        kwargs: dict[str, Any] = {"model": self.model, "messages": self._to_wire(list(messages), system)}
        if tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        resp = await self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        calls = [
            ToolCall(tc.function.name, json.loads(tc.function.arguments or "{}"), tc.id)
            for tc in (choice.message.tool_calls or [])
        ]
        usage = Usage(resp.usage.prompt_tokens, resp.usage.completion_tokens) if resp.usage else Usage()
        return LLMResponse(
            content=choice.message.content or "",
            tool_calls=calls,
            usage=usage,
            stop_reason=choice.finish_reason or "stop",
        )
