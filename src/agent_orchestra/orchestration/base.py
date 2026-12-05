from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..agent import AgentResult
from ..messages import Usage


@dataclass
class OrchestrationResult:
    """Final output plus every intermediate agent result, keyed by step name."""

    output: str
    steps: dict[str, AgentResult] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def usage(self) -> Usage:
        total = Usage()
        for r in self.steps.values():
            total = total + r.usage
        return total

    def __str__(self) -> str:
        return self.output
