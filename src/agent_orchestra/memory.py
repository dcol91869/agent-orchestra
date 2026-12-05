"""Agent memory: windowed conversation history and a shared multi-agent blackboard."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .messages import Message, Role


def window(messages: list[Message], max_messages: int | None) -> list[Message]:
    """Keep the first user message (the task) plus the most recent turns.

    Never splits an assistant tool-call message from its tool results, which
    would produce an invalid transcript for every major provider.
    """
    if max_messages is None or len(messages) <= max_messages:
        return list(messages)
    head, tail = messages[:1], messages[1:]
    keep = tail[-(max_messages - 1) :]
    while keep and keep[0].role == Role.TOOL:
        keep = keep[1:]
    return head + keep


@dataclass
class Entry:
    key: str
    value: Any
    author: str
    ts: float = field(default_factory=time.time)


class Blackboard:
    """Async-safe shared state that agents read from and publish to.

    Implements the classic blackboard architecture: specialists post partial
    results, and other agents (or the orchestrator) react to new entries.
    """

    def __init__(self) -> None:
        self._data: dict[str, Entry] = {}
        self.history: list[Entry] = []
        self._lock = asyncio.Lock()
        self._subscribers: list[Callable[[Entry], Any]] = []
        self._changed = asyncio.Condition(self._lock)

    async def post(self, key: str, value: Any, author: str = "system") -> Entry:
        async with self._changed:
            entry = Entry(key, value, author)
            self._data[key] = entry
            self.history.append(entry)
            self._changed.notify_all()
        for fn in self._subscribers:
            result = fn(entry)
            if asyncio.iscoroutine(result):
                await result
        return entry

    def get(self, key: str, default: Any = None) -> Any:
        entry = self._data.get(key)
        return entry.value if entry else default

    async def wait_for(self, key: str, timeout: float | None = None) -> Any:
        async with self._changed:
            await asyncio.wait_for(self._changed.wait_for(lambda: key in self._data), timeout)
            return self._data[key].value

    def subscribe(self, fn: Callable[[Entry], Any]) -> None:
        self._subscribers.append(fn)

    def snapshot(self) -> dict[str, Any]:
        return {k: e.value for k, e in self._data.items()}

    def render(self) -> str:
        if not self._data:
            return "(blackboard is empty)"
        return "\n".join(f"- {k} (by {e.author}): {e.value}" for k, e in self._data.items())
