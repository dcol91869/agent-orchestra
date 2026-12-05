from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from ..messages import LLMResponse, Message


class LLM(ABC):
    """Minimal async chat-completion interface with native tool use."""

    name: str = "llm"

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[dict[str, Any]] = (),
    ) -> LLMResponse:
        """Return the model's next turn: text and/or tool calls."""
