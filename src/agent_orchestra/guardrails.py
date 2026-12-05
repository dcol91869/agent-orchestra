"""Runtime safety controls: budgets, tool approval policies and human-in-the-loop hooks."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field

from .messages import ToolCall, Usage


class GuardrailViolation(RuntimeError):
    """Base class for any guardrail that halts an agent."""


class BudgetExceeded(GuardrailViolation):
    pass


@dataclass
class Budget:
    """Hard ceilings on an agent run. ``None`` disables a limit.

    A single Budget instance may be shared across many agents to enforce a
    global ceiling on an entire multi-agent workflow.
    """

    max_steps: int | None = 12
    max_tool_calls: int | None = 50
    max_tokens: int | None = None
    steps: int = field(default=0, init=False)
    tool_calls: int = field(default=0, init=False)
    usage: Usage = field(default_factory=Usage, init=False)

    def record_step(self, usage: Usage) -> None:
        self.steps += 1
        self.usage = self.usage + usage
        if self.max_steps is not None and self.steps > self.max_steps:
            raise BudgetExceeded(f"step limit {self.max_steps} exceeded")
        if self.max_tokens is not None and self.usage.total > self.max_tokens:
            raise BudgetExceeded(f"token limit {self.max_tokens} exceeded ({self.usage.total})")

    def record_tool_calls(self, n: int) -> None:
        self.tool_calls += n
        if self.max_tool_calls is not None and self.tool_calls > self.max_tool_calls:
            raise BudgetExceeded(f"tool-call limit {self.max_tool_calls} exceeded")


ApprovalFn = Callable[[str, ToolCall], Awaitable[bool] | bool]


class ApprovalPolicy:
    """Decides whether a tool call may run.

    * ``deny`` - tool names that are always blocked.
    * ``allow`` - if given, only these tool names may run.
    * ``reviewer`` - callback (sync or async) consulted for tools marked
      ``requires_approval=True``; this is the human-in-the-loop hook.
    """

    def __init__(
        self,
        *,
        allow: Iterable[str] | None = None,
        deny: Iterable[str] = (),
        reviewer: ApprovalFn | None = None,
    ) -> None:
        self.allow = set(allow) if allow is not None else None
        self.deny = set(deny)
        self.reviewer = reviewer

    async def check(self, agent: str, call: ToolCall, requires_approval: bool) -> tuple[bool, str]:
        if call.name in self.deny:
            return False, f"tool {call.name!r} is denied by policy"
        if self.allow is not None and call.name not in self.allow:
            return False, f"tool {call.name!r} is not on the allow-list"
        if requires_approval:
            if self.reviewer is None:
                return False, f"tool {call.name!r} requires approval and no reviewer is configured"
            verdict = self.reviewer(agent, call)
            if asyncio.iscoroutine(verdict) or isinstance(verdict, Awaitable):
                verdict = await verdict
            if not verdict:
                return False, f"reviewer rejected call to {call.name!r}"
        return True, "ok"


ALLOW_ALL = ApprovalPolicy()
