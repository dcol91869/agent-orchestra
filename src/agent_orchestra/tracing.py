"""Structured, append-only event tracing for observability across agents."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Event:
    kind: str
    agent: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


class Tracer:
    """Collects events from every agent and orchestrator sharing it.

    Set ``verbose=True`` to stream a compact, human-readable log to stdout.
    """

    def __init__(self, verbose: bool = False) -> None:
        self.events: list[Event] = []
        self.verbose = verbose
        self._t0 = time.time()

    def emit(self, kind: str, agent: str, /, **data: Any) -> Event:
        event = Event(kind, agent, data)
        self.events.append(event)
        if self.verbose:
            print(self._format(event))
        return event

    def _format(self, e: Event) -> str:
        detail = ", ".join(f"{k}={_short(v)}" for k, v in e.data.items())
        return f"[{e.ts - self._t0:7.3f}s] {e.agent:<18} {e.kind:<14} {detail}"

    def filter(self, kind: str | None = None, agent: str | None = None) -> list[Event]:
        return [e for e in self.events if (kind is None or e.kind == kind) and (agent is None or e.agent == agent)]

    def summary(self) -> dict[str, Any]:
        return {
            "events": len(self.events),
            "by_kind": dict(Counter(e.kind for e in self.events)),
            "agents": sorted({e.agent for e in self.events}),
            "tool_calls": dict(Counter(e.data.get("tool") for e in self.filter("tool_call"))),
        }

    def to_json(self, path: str | Path | None = None) -> str:
        payload = json.dumps([asdict(e) for e in self.events], indent=2, default=str)
        if path is not None:
            Path(path).write_text(payload)
        return payload


class NullTracer(Tracer):
    def emit(self, kind: str, agent: str, /, **data: Any) -> Event:  # noqa: D401
        return Event(kind, agent, data)


def _short(value: Any, limit: int = 70) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
